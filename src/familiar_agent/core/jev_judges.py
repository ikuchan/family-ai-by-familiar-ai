"""Jev（判断専用モデル）に決めさせる判定（出-au 段 5・`設計方針_判定の段` §2.2）。

判定ごとに「送る文を組む・質問を組む・答えを読む・倒し先へ倒す」をここに置く。**Jev が使えないとき**（鍵が無い・
失敗・時間切れ）と、**確信度がしきい値（`jev_confidence_min`・0.6〔仮〕）より低いとき**は、判定ごとの倒し先へ倒す。
倒し先は「迷ったときに害が小さい側」（§2.2.1）。判定はここでは例外を投げない。
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Callable

from ..backends.jev import choice, noul, score
from . import final_version, recall_kind

logger = logging.getLogger(__name__)


#: 宛先（§2.2.3）。窓の中の名前の無い声がパジュ宛てか。宛てでないのは、家族どうしの話か、どこにも向いていない声
#: （テレビ・動画の声、独り言、意味の通らない書き起こし・出-db 段 C）。
TO_PAJU = "パジュ宛て"
NOT_TO_PAJU = "パジュ宛てでない"
#: ロボット宛ての確率がこれ未満なら宛てでない（出-db 段 C・2026-10-25・本人の決定）。窓のやりとりを全部渡して測った
#: 10/23〜10/24 の記録で、本物の返事 0.84〜0.95・しりとりの一語 0.35〜0.42、テレビと崩れた声の多くが 0.05〜0.29
#: （`計測_設定値根拠台帳` §64）。本番は直近 3 往復しか渡さない（環-ar で全部渡す）。
ADDRESSEE_ROBOT_MIN = 0.3
#: 窓の中の名前の無い声で、答えたモデルごとに使う宛先の線（環-bi。モデル名の頭 → 線）。測ったのはこの道
#: （`_between_family`）だけなので、そこだけが渡す。どれにも当たらないモデルは `ADDRESSEE_ROBOT_MIN`。
#: - Gemini Decision 2：家族どうしの言葉を 0.3 のすぐ下に集め、0.3 だと名前の無い頼みを 16 回中 8 回聞き逃した。0.10 なら
#:   作った会話 44 個×2 回で口をはさむ 0（2026-12-17）。
#: - Jev 1.16：0.4（2026-12-22・本人「0.4で」）。同じ 44 個×2 回で、口をはさむ／聞き逃しは 0.3 で 8／2、0.4 で 5／2、0.5 で 2／2。
WINDOW_LINES: "tuple[tuple[str, float], ...]" = (("gemini", 0.10), ("jev-1.16", 0.4))
#: タイマーの決まりが効いているときの窓の中の声に使う線。Jev 1.16 の 0.4 はこの道で測っていないので、1.16 は 0.3 のまま
#: （0.3〜0.4 のタイマーへの問いを落とさないため・見直しの指摘 2026-12-18）。Gemini の 0.10 は前から同じ場面として渡していた。
WINDOW_LINES_TIMER: "tuple[tuple[str, float], ...]" = (("gemini", 0.10),)

#: 考え直すか（§2.2.3・§2.4）。
RETHINK = "考え直す"
AS_IS = "そのまま出す"

#: 確認待ちへの答え（知-o・2026-10-13）。
CONFIRM_YES = "はい"
CONFIRM_NO = "いいえ"
CONFIRM_OTHER = "それ以外"

#: タイマーへの問いか（ウの 3・2026-11-13・`設計方針_タイマー` §9）。
TIMER_QUESTION = "タイマーへの問い"
NOT_TIMER_QUESTION = "それ以外"


def picked(answer, key: str, min_conf: float) -> "str | None":
    """Choice の答えを読む。失敗・答えが無い・確信度が `min_conf` 未満なら None（倒し先へ）。"""
    if not getattr(answer, "ok", False):
        return None
    got = (getattr(answer, "answers", None) or {}).get(key) or {}
    if float(got.get("confidence", 0.0) or 0.0) < min_conf:
        return None
    pick = got.get("choice")
    return str(pick) if pick else None


def _fallback_me() -> str:
    """呼び手が名前を渡さなかったとき（試験など）の名前。`me_name` の呼び名無しの名前（「わたし」）。"""
    from ..core.parsing import me_name

    return me_name(None)


async def _ask(client, state: "str | dict", questions: dict):
    """Jev に聞く。使えない・例外は None。"""
    if client is None or not getattr(client, "available", False):
        return None
    try:
        return await client.ask(state, questions)
    except Exception as e:  # noqa: BLE001
        logger.warning("Jev の判定に失敗した：%s", type(e).__name__)
        return None


async def judge_rethink(
    client,
    *,
    question: str,
    draft: str,
    added: "list[str]",
    min_conf: float,
    me: "str | None" = None,
) -> str:
    """主LLM が考えているあいだに言い足された言葉で、返事を考え直すべきか（§2.4）。倒し先は「そのまま出す」。"""
    me = me or _fallback_me()
    lines = "\n".join(f"- 「{t}」" for t in added)
    state = (
        f"[人が最初に言ったこと]\n{question}\n\n"
        f"[家のロボット（{me}）が書いた返事の下書き]\n{draft}\n\n"
        f"[下書きを考えているあいだに、人が言い足したこと]\n{lines}"
    )
    questions = {
        "rethink": choice(
            "言い足されたことを踏まえて、返事の下書きを書き直すべきか",
            {
                "rethink": "書き直すべき。言い足されたことが問いを変える・絞る・正すので、下書きのままでは合わない",
                "as_is": "そのまま出してよい。言い足されたことは別の話か、下書きの答えを変えない",
            },
        )
    }
    pick = picked(await _ask(client, state, questions), "rethink", min_conf)
    verdict = RETHINK if pick == "rethink" else AS_IS
    logger.info("Jev 判定 考え直すか：%s（言い足し %d 件）", verdict, len(added))
    return verdict


#: 調べながら話した合間の反応にどう応じるか（環-bd 段 2・2026-12-06 本人の決定）。倒し先は「黙って待つ」。
REACT_LIGHT = "軽く返す"
REACT_STOP = "調べものを止める"
REACT_RESEARCH = "調べ直す"
REACT_WAIT = "黙って待つ"
_REACT = {"light": REACT_LIGHT, "stop": REACT_STOP, "research": REACT_RESEARCH, "wait": REACT_WAIT}


async def judge_reaction(
    client, *, asked: str, said: str, reaction: str, min_conf: float, me: "str | None" = None
) -> str:
    """途中まで答えて続けて調べている合間に、人が言ったことにどう応じるか（環-bd 段 2）。倒し先は「黙って待つ」。"""
    me = me or _fallback_me()
    state = (
        f"[人が聞いたこと]\n{asked}\n\n"
        f"[家のロボット（{me}）が、調べながら途中まで答えたこと]\n{said}\n\n"
        f"[ロボットはまだ続けて調べている。そこへ人が言ったこと]\n{reaction}"
    )
    questions = {
        "react": choice(
            "人がいま言ったことに、ロボットはどう応じるか",
            {
                "light": "軽く返す。あいづち、感想、短い問いかけなどで、調べている中身は変えずに一言返せばよい",
                "stop": "調べるのをやめる。人が、もういい、分かった、やめて、と言っている",
                "research": "調べ直す。人が、聞きたいことを正した、変えた、絞った（日付、相手、場所など）",
                "wait": "黙って待つ。ロボット宛てでない話、意味の取れない声、返事のいらない言葉",
            },
        )
    }
    pick = picked(await _ask(client, state, questions), "react", min_conf)
    verdict = _REACT.get(pick or "", REACT_WAIT)
    logger.info("Jev 判定 合間の反応：%s", verdict)
    return verdict


async def judge_confirm_answer(
    client, *, question: str, text: str, min_conf: float, me: "str | None" = None
) -> str:
    """確認待ちのあいだに届いた言葉が、確認の問いへの答えか（知-o）。倒し先は「それ以外」（掛けもやめもせず促すだけ）。

    確認待ちのあいだは発話の意味の大きな問いを使わず、この 3 択だけを聞く（10/13 20:00:17 に「はい」を確信度不足で聞き返した）。
    """
    me = me or _fallback_me()
    state = f"[家のロボット（{me}）が聞いた確認の問い]\n{question}\n\n[いま聞こえた言葉]\n{text}"
    questions = {
        "answer": choice(
            "いま聞こえた言葉は、確認の問いへの答えか",
            {
                # 「いい」「結構」は、はいにもいいえにも使う。断りの言い回しを書かないと、jev-1.14.0 は「この曲をかけますか？」
                # への「やっぱりいい」を はい 0.96、アラームへの「結構です」を はい 0.71〜0.74 と読んだ（出-er・2026-12-10）。
                # 「結構です」を いいえの例に並べると、受け入れの「それで結構です」まで いいえに寄ったので、はいの側に書く。
                "yes": "はい。そのとおりにしてよいと答えている（はい・うん・いいよ・お願い・よろしく・それでいい・それで結構です）",
                "no": "いいえ。やめてと答えている（いいえ・いや・やめて・いらない・やっぱりいい・もういい。"
                "「いい」「結構」を断りとして言っているなら、いいえ）",
                "other": "それ以外。答えになっていない、または別の話・別の頼み",
            },
        )
    }
    pick = picked(await _ask(client, state, questions), "answer", min_conf)
    verdict = {"yes": CONFIRM_YES, "no": CONFIRM_NO}.get(pick or "", CONFIRM_OTHER)
    logger.info("Jev 判定 確認の答え：%s", verdict)
    return verdict


async def judge_bare_reply(
    client, *, heard: str, text: str, min_conf: float, me: "str | None" = None
) -> bool:
    """say の無い主LLM の文が、いまの相手への返事か（出-ck・2026-10-15）。倒し先は独り言（偽・差し戻さない）。

    返事なら、呼び手が主LLM へ 1 回だけ「say で言って」と差し戻す。文そのものは声にしない（独り言の文を外に出さない・本人）。
    """
    me = me or _fallback_me()
    state = f"[いま届いた言葉]\n{heard or '（なし）'}\n\n[家のロボット（{me}）が書いた文]\n{text}"
    questions = {
        "reply": choice(
            f"{me}が書いた文は、いま届いた言葉の相手に声で届けるための返事か、{me}自身の考えや独り言か",
            {
                # 短い反応（「いいなあ」「急げ急げ」）は独り言の形でも返事。書かないと例に無い短い反応を 24 回中 10 回
                # 独り言と読み、家族に何も返らなかった（jev-1.14.0・作り物の言葉・2026-12-10）。独り言の側は元のまま
                # （「覚えておくこと・次にすること」を足すと「メモしておくね」の返事まで独り言に寄った）。例に自分の様子の
                # 言葉（眠くなってきた）や迷い（どうしようかな）は並べない
                "reply": "相手への返事。相手に向けて答え・気持ち・問いを言っている。届いた言葉に答える短い反応や感想"
                "（いいなあ・よかったね）も返事",
                "monologue": "自分の考えや独り言。相手に向けて言う形になっていない",
            },
        )
    }
    pick = picked(await _ask(client, state, questions), "reply", min_conf)
    logger.info("Jev 判定 say の無い文：%s", "返事" if pick == "reply" else "独り言")
    return pick == "reply"


#: 宛先の問い（§2.2.3）。問いの文にパジュの名前は入れない（呼び名は材料の `[ロボットの呼び名]`）。
_TO_WHOM = choice(
    "この言葉は、この家のロボットに向けたものか",
    {
        # 遊びの続きの一語は、名前も問いも無いので家族どうしに読まれていた（実験 0.21〜0.24 → 0.35〜0.42）。
        "robot": "ロボットに向けた言葉。ロボットの直前の問いへの返事（はい・いいえ・ちがう・そうだよ）、"
        "ロボットとしている遊び（しりとりなど）の続きの一語、やりとりの続き、またはロボットへの頼み・問い",
        "family": "家族どうしの会話。ロボットには向けていない",
        "nowhere": "どこにも向いていない（テレビ・動画の声、独り言、意味の通らない書き起こし）",
        "unknown": "どちらとも決められない",
    },
)
#: タイマーへの問い（ウの 3・`設計方針_タイマー` §9）。答えの中身は調停と主LLM が `[タイマー]` の枠を見て決める。
_TIMER = choice(
    "いま届いた言葉は、動いているタイマーについて尋ねる問い（残りの時間・鳴る時刻・いまの様子など）か",
    {
        TIMER_QUESTION: "動いているタイマーについて尋ねている",
        NOT_TIMER_QUESTION: "タイマーについて尋ねていない（ほかの話・頼み・独り言など）",
    },
)


@dataclass(frozen=True)
class EntranceVerdict:
    """入口の判定の答え。聞かなかった問いは None。"""

    to_paju: "str | None" = None
    timer_question: "bool | None" = None


async def judge_entrance(
    client,
    *,
    text: str,
    recent: str,
    present: str,
    names: "list[str]",
    voice: str,
    addressee: bool,
    timer: bool,
    min_conf: float,
    drop_unanswered: bool = False,
    window_lines: "tuple[tuple[str, float], ...]" = (),
) -> EntranceVerdict:
    """入口で要る問い（宛先・タイマーへの問い）を **1 回で** 聞く（ウの 3 の改め・2026-11-14・本人の決定）。

    Jev を直列に呼ぶと返事が遅れるので、入口で聞くのはこの 1 回だけにする。状態は宛先の状態（§2.2.3）で、タイマーへの
    問いを聞くときだけ「[いま] タイマーが動いている」の 1 行を足す（本人の決定・案 A。線 0.3 は変えない）。

    - 宛先：ロボット宛ての確率が `ADDRESSEE_ROBOT_MIN` 未満なら宛てでない。確信度ではなく確率で見る（確信度は確率の
      集まり方で、宛てでない側が家族どうし・どこにも・分からないに割れると低くなる）。Jev が答えないときは受ける（返事を
      書く LLM が、返しようがなければ黙る・本人の決定ア）。`drop_unanswered` なら、答えないときも宛てでない（窓が閉じて
      いるときの 1 字違いの名前・崩れた音で窓を開けない）。以前は「迷ったら受ける」で、確信度 0.6 未満と「分からない」も
      受けていた（出-au）が、テレビや崩れた声に口をはさむ害の方が大きく出た（10/23〜10/24）。
    - タイマーへの問い：確信度が `min_conf` 未満・答えなしは「いいえ」（捨てる側）。
    - 本文はログに出さない。
    """
    if not addressee and not timer:
        return EntranceVerdict()
    state = (
        "[ロボットの呼び名]\n"
        + ("、".join(names) or "（なし）")
        + "\n\n"
        + ("[いま]\nタイマーが動いている\n\n" if timer else "")
        + f"[いま聞こえた言葉]\n{text}\n\n"
        f"[直前のやりとり（古い順）]\n{recent or '（なし）'}\n\n"
        f"[いま部屋に居る人]\n{present or '（分からない）'}\n\n"
        f"[声の似かた（家族の声との近さ）]\n{voice or '（分からない）'}"
    )
    questions: dict = {}
    if addressee:
        questions["to_whom"] = _TO_WHOM
    if timer:
        questions["timer"] = _TIMER
    answer = await _ask(client, state, questions)
    to_paju: "str | None" = None
    if addressee:
        to_paju = _to_paju(answer, drop_unanswered=drop_unanswered, window_lines=window_lines)
    timer_question: "bool | None" = None
    if timer:
        timer_question = picked(answer, "timer", min_conf) == TIMER_QUESTION
        logger.info("Jev 判定 タイマーへの問い：%s", "はい" if timer_question else "いいえ")
    return EntranceVerdict(to_paju=to_paju, timer_question=timer_question)


def _to_paju(
    answer, *, drop_unanswered: bool, window_lines: "tuple[tuple[str, float], ...]" = ()
) -> str:
    """宛先の答えを読む（`judge_entrance`）。`window_lines` は答えたモデルごとの線（呼び手が場面で選ぶ・`WINDOW_LINES`）。"""
    got = (getattr(answer, "answers", None) or {}).get("to_whom") or {}
    probs = dict(got.get("probabilities") or {})
    if not probs and got.get("choice"):
        probs = {str(got["choice"]): 1.0}
    if not getattr(answer, "ok", False) or not probs:
        # 答えが無い・答えに確率も選んだものも無いときは、答えなしと同じに扱う（確率 0 として黙らせない）。
        verdict = NOT_TO_PAJU if drop_unanswered else TO_PAJU
        logger.info("Jev 判定 宛先：答えなし（%s）", verdict)
        return verdict
    robot = float(probs.get("robot", 0.0) or 0.0)
    # 線は実際に答えたモデルで選ぶ（Gemini から Jev に倒れた答えを Gemini の線で読むと、口をはさむ・環-bi）。線を測ったのは
    # 窓の中の名前の無い声だけなので、ほかの道（1 字違いの名前・仮の呼びかけの続き・窓の中の操作の言葉）は何も渡さず 0.3。
    model = str(getattr(answer, "model", "") or "")
    if window_lines and not model:
        logger.warning(
            "Jev 判定 宛先：答えたモデルの名前が無いので、線 %.2f で読む", ADDRESSEE_ROBOT_MIN
        )
    line = next((v for head, v in window_lines if model.startswith(head)), ADDRESSEE_ROBOT_MIN)
    verdict = TO_PAJU if robot >= line else NOT_TO_PAJU
    logger.info(
        "Jev 判定 宛先：%s（ロボット宛て %.2f・線 %.2f・%s・%s）",
        verdict,
        robot,
        line,
        got.get("choice") or "-",
        getattr(answer, "model", "") or "-",
    )
    return verdict


async def judge_addressee(
    client,
    *,
    text: str,
    recent: str,
    present: str,
    names: "list[str]",
    voice: str,
    drop_unanswered: bool = False,
    window_lines: "tuple[tuple[str, float], ...]" = (),
) -> str:
    """窓の中の名前の無い声が、パジュ宛てか（§2.2.3・出-db 段 C）。宛先だけを聞く `judge_entrance`。"""
    got = await judge_entrance(
        client,
        text=text,
        recent=recent,
        present=present,
        names=names,
        voice=voice,
        addressee=True,
        timer=False,
        min_conf=0.0,
        drop_unanswered=drop_unanswered,
        window_lines=window_lines,
    )
    assert got.to_paju is not None
    return got.to_paju


#: 黙っているあいだの名前つきの声が、黙るのをやめてよいと許しているか（情-u ウ・2026-11-21）。許可を「与えている」かを聞き、
#: 求める問いを除くと書く。書かないと「パジュ、ママと話してもいい？」が 0.73〜0.78 で解けた（jev-1.14.0・作り物の言葉 37 個）。
_RELEASE = noul(
    "ロボットは黙っている。いま聞こえた言葉は、話し手がロボットに対して、黙るのをやめてまた話してよいと許可を与えているか"
    "（話し手がロボットに許可を求めている問いや、ほかの人と話すことの許可を求めている問いは、許可を与えていない）"
)


async def judge_release(
    client, *, text: str, names: "list[str]", min_p: float, timer: bool = False
) -> "bool | None":
    """黙っているあいだの名前つきの声が、また話してよいと許しているか（情-u ウ）。はいの確率が `min_p` 以上なら真。

    `timer` ならタイマーで黙っている場面として聞く。Jev が答えないときは None（呼び手が倒し先を決める）。本文はログに出さない。
    """
    now = (
        "ロボットはタイマーが鳴るまで黙っている"
        if timer
        else "ロボットは家族に「黙って」と頼まれて黙っている"
    )
    state = (
        "[ロボットの呼び名]\n"
        + ("、".join(names) or "（なし）")
        + f"\n\n[いま]\n{now}\n\n"
        + f"[いま聞こえた言葉]\n{text}"
    )
    answer = await _ask(client, state, {"release": _RELEASE})
    got = (getattr(answer, "answers", None) or {}).get("release") or {}
    try:
        p = float(got["noul"]) if getattr(answer, "ok", False) else None
    except (KeyError, TypeError, ValueError):
        p = None
    if p is None:
        logger.info("Jev 判定 黙るのを解く許し：答えなし")
        return None
    logger.info("Jev 判定 黙るのを解く許し：はい %.2f（境目 %.2f）", p, min_p)
    return p >= min_p


#: 返事が申し出で終わるか（出-dj・2026-11-02 本人の承認）。確認待ちの問いも申し出と読まれる（実験 0.94）ので、呼び手は確認待ちの
#: あいだ聞かない。
OFFER_QUESTION = choice(
    "この返事は、相手に何かをしようかと申し出て（〜しましょうか・〜してみましょうか）、相手の返事を待って終わっているか",
    {"offer": "申し出て返事を待っている", "none": "申し出ていない"},
)


def offered(answer: Any, min_conf: float) -> bool:
    """話す前の検査の答えから、返事が申し出で終わるかを読む（出-dj）。迷ったら偽（預けない）。"""
    return picked(answer, "offer", min_conf) == "offer"


async def judge_speech(
    client,
    *,
    response: str,
    recent: str,
    facts: str,
    rules: "dict[str, str]",
    min_conf: float,
    mixed_min: float = 0.5,
    ask_mixed: bool = False,
) -> "str | None":
    """返事が決まりを破っていないか（発話前の検査・§2.2.3）。破っていれば差し戻しの文、無ければ None。

    記憶の申告を一緒に聞かない形（`judge_speech_and_verdicts` の `rows` が空）。
    """
    violation, _ = await judge_speech_and_verdicts(
        client,
        response=response,
        recent=recent,
        facts=facts,
        rules=rules,
        rows={},
        min_conf=min_conf,
        mixed_min=mixed_min,
        ask_mixed=ask_mixed,
    )
    return violation


async def judge_speech_and_verdicts(
    client,
    *,
    response: str,
    recent: str,
    facts: str,
    rules: "dict[str, str]",
    rows: "dict[str, str]",
    min_conf: float,
    on_asked: "Callable[[str, dict, Any], None] | None" = None,
    ask_offer: bool = False,
    me: str | None = None,
    mixed_min: float = 0.5,
    ask_mixed: bool = False,
) -> "tuple[str | None, list]":
    """発話前の検査と、記憶の申告を **1 回の呼び出しで** 聞く（記-r・2026-10-14・本人の決定）。

    検査の選択肢は決まり（id → 説明）と「破っていない」。差し戻しの文は「決まり <id>：<説明>」（本人の決定 ア）。
    倒し先は「破っていない」——迷っただけで主LLM を呼び直さない。

    申告は主LLM に書かせず、ここで Jev に聞く。検査は声にする前に同期で走るので、同じ呼び出しに問いを足せば
    待ちは増えない。`rows` は W の過去の記憶（12 桁 → 行の文）。問いと読み方は `judge_verdicts` と同じで、確信度の
    低い記憶は申告しない。返事は切らない——申告は返事のどこで記憶を使ったかを見るので、600 字で切ると後ろで使った
    記憶を見落とす。返りは `(差し戻しの文 | None, [{"id", "verdict"}])`。

    `on_asked` は、Jev に聞いて答えが返ったとき（`ok`）だけ `(state, questions, answer)` で呼ぶ（記録は呼び手が書く・知-bn）。
    失敗の答えは渡さない——記録に「破っていない」と書かれ、本当に通った回と混ざる。

    `ask_offer` なら、返事が申し出で終わるか（`OFFER_QUESTION`）も同じ呼び出しで聞く。答えは呼び手が `on_asked` で受けて
    `offered` で読む（出-dj）。

    `me` はパジュ自身の名前（`memory.me_name`・ME.md の呼び名の先頭・無ければ「わたし」）。W と検査を Jev が同じ反復で
    読むので、返事の見出しも同じ名前にする（記-x の続き・2026-11-03・本人の決定）。渡さなければ `me_name` の呼び名が無いときの
    名前（名前を決めるのは `me_name` だけ）。
    """
    if not response:
        return None, []
    me = me or _fallback_me()
    state = (
        f"[機械が確かめた事実]\n{facts or '（なし）'}\n\n"
        f"[直近のやりとり]\n{recent or '（なし）'}\n\n"
        f"[家のロボット（{me}）がいま言おうとしている返事]\n{response}"
    )
    questions: dict = {}
    if rules:
        criteria = dict(rules)
        criteria["ok"] = (
            "どの決まりも破っていない。書かれた事実だけでは破っているとも言えない場合もこれ"
        )
        questions["broken"] = choice(
            "この返事が破っている決まりはどれか（事実に書かれていないことは推測しない）", criteria
        )
        # 取り違え（2026-12-21・本人の決定）。決まりの問いは数字が事実にあれば通すので、別の行の数字を言っても止まらなかった。
        if ask_mixed:
            questions["mixed"] = noul(MIXED_QUESTION)
    questions.update(_verdict_questions(rows))
    if ask_offer:
        questions["offer"] = OFFER_QUESTION
    if not questions:
        return None, []
    answer = await _ask(client, state, questions)
    if on_asked is not None and getattr(answer, "ok", False):
        on_asked(state, questions, answer)
    verdicts = _verdicts_from(answer, list(rows), min_conf)
    if rows:
        logger.info("Jev 判定 記憶の申告（検査と一緒）：%d／%d 件", len(verdicts), len(rows))
    pick = picked(answer, "broken", min_conf)
    if not pick or pick == "ok" or pick not in rules:
        mixed = _noul_of(answer, "mixed") if ask_mixed and getattr(answer, "ok", False) else None
        if mixed is not None and mixed >= mixed_min:
            logger.info("Jev 判定 発話前の検査：取り違え はい %.2f（境目 %.2f）", mixed, mixed_min)
            return MIXED_SEND_BACK, verdicts
        logger.info("Jev 判定 発話前の検査：破っていない")
        return None, verdicts
    logger.info("Jev 判定 発話前の検査：%s", pick)
    return f"決まり {pick}：{rules[pick]}", verdicts


#: 取り違えの問い（2026-12-21・本人の決定）。12 月の検査の記録で試し、12/21 の言い直しを 0.68〜0.71、12/17 以降に通した
#: 7 件を 0.57 以下に置いた。主LLM の答えを話す前だけ・確認待ちでないときだけ聞く（`ask_mixed`）。
MIXED_QUESTION = (
    "この返事は、事実の中にある別のもの（表の別の行、別の人やチーム、別の日）の数字や名前を、"
    "相手が聞いたものの答えとして言っているか（事実の中で、聞かれたものについて書かれていない数字や名前を、"
    "聞かれたものの答えとして言っていれば、はい）"
)
#: 取り違えで止めたときの差し戻しの文。言い直しの指示に載る。
MIXED_SEND_BACK = (
    "取り違え：事実の中にある別のもの（表の別の行、別の人やチーム、別の日）の数字や名前を、"
    "聞かれたものの答えとして言っている。聞かれたものについて書かれた事実だけを使い、無ければ分からないと言う"
)


#: W の中で id を持つ行（`id:<12桁>`）。
_W_ROW = re.compile(r"id:([0-9A-Za-z]{1,12})\b")
#: Choice の選択肢は 255 個まで。
_MAX_ROWS = 254


def workspace_rows(workspace: str) -> "dict[str, str]":
    """W の行から id → その行の文を取り出す（同じ id は最初の行）。多ければ新しい行（後ろ）を残す。"""
    rows: "dict[str, str]" = {}
    for line in workspace.splitlines():
        m = _W_ROW.search(line)
        if m and m.group(1) not in rows:
            rows[m.group(1)] = line.strip()[:300]
    if len(rows) > _MAX_ROWS:
        rows = dict(list(rows.items())[-_MAX_ROWS:])
    return rows


#: 最終版の続き先で「どれの続きでもない」を表す選択肢（記-t 段 2）。
NOT_FOLLOWING = "none"


async def judge_succession(
    client, *, current: str, candidates: "dict[str, str]", min_conf: float
) -> "str | None":
    """いま閉じた塊（最終版）が、候補の塊（直前に閉じた最終版）のどれの続きか（記-t 段 2）。

    選んだ候補の id を返す。候補が無い・「どれの続きでもない」・確信度が低い・Jev が使えない／失敗したときは
    None（継起を書かない＝倒し先）。候補の文の字数は呼び手が合わせる。
    """
    if not candidates or not (current or "").strip():
        return None
    criteria = dict(candidates)
    criteria[NOT_FOLLOWING] = "どれの続きでもない。別の話題・別の用件のやりとり"
    state = f"[いま終わったやりとり]\n{current}"
    questions = {
        "follows": choice(
            "いま終わったやりとりは、選択肢のどのやりとりの続きか。続きとは、同じ話題・同じ用件のやりとりが"
            "そのまま先へ進んだもの（聞き直し・言い直し・それを受けた次の問いを含む）",
            criteria,
        )
    }
    pick = picked(await _ask(client, state, questions), "follows", min_conf)
    return pick if pick in candidates else None


#: 最近の答えのどれも、いまの問いに答えていない（調べる前の確かめ・2026-11-23・本人の決定ア）。
NOT_ANSWERED = "none"


#: 記憶の答えの種類（`judge_freshness`・2026-11-23）。結果は使い続け、予報・予定は残りで決め、進行中は調べ直す。
KIND_RESULT = "result"
KIND_FORECAST = "forecast"
KIND_CRITERIA = {
    KIND_RESULT: "調べた時点で済んでいた結果（終わった試合のスコア・過ぎた日の天気）",
    KIND_FORECAST: "これからのことの予報・予定（明日の天気・次の試合の日時）",
    "ongoing": "調べた時点で進んでいる最中のこと（試合の途中経過・いまの天気）",
}
#: いまの時刻から見て、記憶の答えの出来事までどれくらいか（`judge_freshness`）。下限は `answer_remain_hours`。
REMAIN_CRITERIA = {
    "passed": "いまの時刻で、もう過ぎた",
    "lt1h": "いまから 1 時間以内",
    "lt1d": "いまから 1 日以内",
    "lt3d": "いまから 3 日以内",
    "lt1w": "いまから 1 週間以内",
    "lt1m": "いまから 1 か月以内",
    "later": "いまから 1 か月より先",
}


#: いまの問いが、どんな文脈で聞かれたか（`judge_answered`・出-ef・2026-12-04・本人）。疑いと調べ直しの頼みなら記憶の答えを
#: 使わずに調べ直し、ほかは記憶の答えの決め方のまま（同じ人の確かめ直しと、違う人の同じ問いは前の答えを使える）。
CONTEXT_DOUBT = "doubt"
CONTEXT_LOOK_AGAIN = "look_again"
#: 記憶の答えを使わずに調べ直す文脈。
CONTEXT_SEARCH = (CONTEXT_DOUBT, CONTEXT_LOOK_AGAIN)
#: 文脈の判定に見せる、いちばん新しいやり取りの字数（末尾から。窓の最終版は新しい行が後ろにある）。
LATEST_MAX_CHARS = 1500
CONTEXT_ASK = (
    "いま聞かれたことは、どんな文脈で聞かれたか。いちばん新しいやり取りと選択肢の記録（誰に何を聞かれ、何と答えたか）と、"
    "いま話している人を見て決める"
)
CONTEXT_CRITERIA = {
    "again": "同じ人が、少し前に聞いたのと同じことを、聞き逃した・念のためにもう一度確かめている",
    "other": "前に聞いた人とは違う人が、同じことを聞いている",
    CONTEXT_DOUBT: "前の答えに納得していない・疑っている（「本当？」「違うと思う」「間違ってない？」など）",
    CONTEXT_LOOK_AGAIN: "「調べ直して」「もう一度調べて」「最新の」と、調べ直しを頼んでいる",
    "new": "新しく聞いている（前に同じことを聞いたやり取りが無い）",
}


def _now_text(now) -> str:
    """Jev へ渡すいまの時刻。最終版の頭と同じく地方時で書く（`final_version.head`）。"""
    return f"{now.astimezone():%Y-%m-%d %H:%M}"


async def judge_answered(
    client,
    *,
    question: str,
    candidates: "dict[str, str]",
    now,
    min_conf: float,
    limit: int,
    speaker: str = "",
    latest: str = "",
) -> "tuple[str | None, str]":
    """いまの問いに、候補の記録（記憶の最終版）のどれがもう十分に答えているか（2026-11-23・調べる前の確かめ）。

    選んだ候補の id。候補が無い・「どれも答えていない」・確信度が低い・Jev が使えない／失敗したときは None（調べる＝倒し先）。
    いまの時刻を渡す（「明日」「今日の試合」は記録の時刻といまで別の日を指しうる）。送る字数（見出し・問いの文・選択肢の説明を
    含む）が `limit` を超えるときは、問いと候補を同じ字数まで切る（`final_version.fit`・候補の数は減らさない）。

    同じ頼みで、どんな文脈で聞かれたか（`CONTEXT_CRITERIA`）も聞く（出-ef・2026-12-04・本人）。返りは（選んだ id、文脈）。
    文脈は確信度で落とさない（疑いを読んだら、確信が低くても調べ直す側へ倒す）。読めなければ空。疑われるのは直前の答えで、
    記憶で答えた回は候補から落ちるので、いちばん新しいやり取り（`latest`・経緯を外した末尾 `LATEST_MAX_CHARS` 字）を別の欄で
    見せる。
    """
    if not candidates or not (question or "").strip():
        return None, ""
    who = speaker or "分からない"
    # 経緯（調べた結果）は答えのあとに付くので外してから、新しい側を残す（末尾で切ると経緯だけが残りうる）。
    last = (latest or "").split(final_version.COURSE_MARK)[0].strip()[
        -LATEST_MAX_CHARS:
    ] or "（無い）"
    head = (
        f"[いまの時刻]\n{_now_text(now)}\n[いちばん新しいやり取り]\n{last}\n"
        f"[いま話している人]\n{who}\n[いま聞かれたこと]\n"
    )
    ask = (
        "いま聞かれたことに、選択肢のどの記録がもう十分に答えているか。同じことを聞かれて調べ、その答えを伝えた記録で"
        "あること。言い方が違ってもよいが、指している日や試合、場所が同じであること（「明日」「今日」は、記録の時刻といまの時刻で"
        "別の日を指しうる）"
    )
    none = (
        "どれも答えていない。別のことを聞いている・指している日や試合が違う・聞かれた場所が記録の場所と違う"
        "（記録に場所が無ければ家のあたりのこと）・答えが足りない・まだ分かっていない・"
        "「調べ直して」「もう一度調べて」「最新の」と頼まれている"
    )
    # 見出し・問いの文・「答えていない」の説明・文脈の問い・候補の id は切れないので、先に上限から引く。
    fixed = (
        len(head)
        + len(ask)
        + len(NOT_ANSWERED)
        + len(none)
        + len(CONTEXT_ASK)
        + sum(len(k) + len(v) for k, v in CONTEXT_CRITERIA.items())
        + sum(len(k) for k in candidates)
    )
    question, fitted = final_version.fit(question, candidates, limit - fixed)
    questions = {
        "answers": choice(ask, {**fitted, NOT_ANSWERED: none}),
        "context": choice(CONTEXT_ASK, CONTEXT_CRITERIA),
    }
    got = await _ask(client, head + question, questions)
    pick = picked(got, "answers", min_conf)
    context = picked(got, "context", 0.0) or ""
    ctx = (getattr(got, "answers", None) or {}).get("context") or {}
    logger.debug(
        "記憶の答えの判定：選んだ %s・文脈 %s（確信 %s）", pick, context, ctx.get("confidence")
    )
    return (pick if pick in candidates else None), context


async def judge_freshness(
    client, *, record: str, now, min_conf: float, limit: int
) -> "tuple[str, str] | None":
    """選ばれた記録の答えの種類（`KIND_CRITERIA`）と、いまから出来事までどれくらいか（`REMAIN_CRITERIA`）（2026-11-23）。

    済んだ結果（`KIND_RESULT`）は残りを問わないので、種類だけで返す（残りは空）。それ以外は両方が要る。読めない・確信度が低い・
    失敗なら None（調べる）。送る字数が `limit` を超えるときは、記録の末尾を切る（最終版は時刻の頭と聞かれたことが前にある）。
    """
    head = f"[いまの時刻]\n{_now_text(now)}\n[記録]\n"
    questions = {
        "kind": choice("この記録の答えは何についてのものか", KIND_CRITERIA),
        "remain": choice(
            "いまの時刻から見て、この記録の答えの出来事（予報の日・試合など）までどれくらいか",
            REMAIN_CRITERIA,
        ),
    }
    fixed = len(head) + sum(
        len(q["instructions"]) + sum(len(k) + len(v) for k, v in q["criteria"].items())
        for q in questions.values()
    )
    answer = await _ask(client, head + record[: max(0, limit - fixed)], questions)
    kind = picked(answer, "kind", min_conf)
    if kind == KIND_RESULT:
        return kind, ""
    remain = picked(answer, "remain", min_conf)
    if kind not in KIND_CRITERIA or remain not in REMAIN_CRITERIA:
        return None
    return kind, remain


#: 記憶の申告の 4 通り（Jev が答える・根づきの更新がこれを使う）。主LLM には申告させない（記-r）。
VERDICT_CRITERIA = {
    "important": "答えに使い、かつこのやりとりを越えて効く（相手が尋ねた・覚えておきたいこと）",
    "referred": "答えに使ったが、このやりとりだけ",
    "useless": "見たが、ここでは思い出す価値が無かった",
    "unused": "まったく使わなかった。多くはこれになる",
}


def _verdict_questions(rows: "dict[str, str]") -> dict:
    """記憶ごとに 1 問（id は W の 12 桁）。"""
    return {
        i: choice(f"この記憶を、答えにどう使ったか：{row}", VERDICT_CRITERIA)
        for i, row in rows.items()
    }


def _verdicts_from(answer, ids: "list[str]", min_conf: float) -> list:
    """答えから申告を読む。確信度の低い記憶は申告しない（間違った「大事」は根づきを誤って動かす）。"""
    out = []
    for i in ids:
        pick = picked(answer, i, min_conf)
        if pick in VERDICT_CRITERIA:
            out.append({"id": i, "verdict": pick})
    return out


async def judge_verdicts(
    client,
    *,
    utterance: str,
    reply: str,
    workspace_ctx: str,
    ids: "list[str]",
    min_conf: float,
    rows: "dict[str, str] | None" = None,
    me: "str | None" = None,
) -> list:
    """記憶の申告を背景で聞く（軽量LLM が答えた反復・主LLM の言い直しと検査を切った反復・出-h-ろ・記-r）。

    記憶ごとに 1 問、1 回の呼び出しでまとめて聞く。返りは `[{"id", "verdict"}]`。確信度が低い記憶は申告しない。
    行の文は `rows`（12 桁 → 文）で渡すか、無ければ W の文（`workspace_ctx`）から取る。Jev が使えない・失敗なら空。
    """
    me = me or _fallback_me()
    rows = rows if rows is not None else workspace_rows(workspace_ctx or "")
    wanted = {i: rows[i] for i in ids if i in rows}
    if not wanted or not reply:
        return []
    state = f"[人の言葉]\n{utterance or '（なし）'}\n\n[家のロボット（{me}）の答え]\n{reply}"
    answer = await _ask(client, state, _verdict_questions(wanted))
    out = _verdicts_from(answer, list(wanted), min_conf)
    logger.info("Jev 判定 記憶の申告：%d／%d 件", len(out), len(wanted))
    return out


#: 感情の評価（§2.2.3・本人の決定 5 段）。P と Pn は量、Dom は掌握。
_AMOUNT_LEVELS = ["まったく無い", "少し", "ふつう", "かなり", "とても大きい"]
_DOM_LEVELS = ["どうにもできない", "あまりできない", "ふつう", "かなりできる", "すっかり手の内"]
# やり取りの感情（`judge_emotion`）の快と不快の段。段の名前だけだと用件だけの返事も快 0.4 前後に読まれ、嬉しい話との差が
# 小さかったので、段ごとに場面を書く（情-t・2026-12-19・作った会話 23 個で用件だけは快 0.00〜0.01 に分かれた）。
# 声への反応（`judge_outcome`）は 12 月 15 日に試した `_AMOUNT_LEVELS` のまま。
_TURN_P_LEVELS = [
    "何も感じない（用件を伝えるだけ・時刻や天気を答えるだけ・あいさつだけ）",
    "少し心地よい（軽い雑談・ちょっとしたやり取りが和やか）",
    "はっきり嬉しい・楽しい・ほっとした（家族の良い知らせを聞いた・お礼を言われて役に立てた・家族がほっとした話を一緒に喜んだ）",
    "とても嬉しい（家族の大きな喜びや達成を一緒に喜んだ）",
    "これ以上ないほど嬉しい",
]
_TURN_PN_LEVELS = [
    "何も感じない（用件を伝えるだけ・時刻や天気を答えるだけ・あいさつだけ）",
    "少し気がかり・残念（ちょっとした失敗や不便の話）",
    "はっきり悲しい・つらい・嫌だ（家族の悲しい・悔しい・心配な知らせを聞いた・けんかの話・自分が嫌われた）",
    "とても悲しい・つらい（家族の大きな悲しみや不幸）",
    "これ以上ないほど悲しい・つらい",
]


def _unit(got: dict, levels: int) -> "float | None":
    """Score の値（段の番号を確率で重みづけた 0〜段数-1）を 0〜1 に直す。無ければ None。"""
    v = got.get("score") if isinstance(got, dict) else None
    if v is None:
        return None
    return min(1.0, max(0.0, float(v) / (levels - 1)))


async def judge_emotion(
    client,
    *,
    text: str,
    arousal: float,
    a_gate: float,
    me: "str | None" = None,
    heard: "str | None" = None,
):
    """いまのやり取りでパジュ自身が何を感じたかを P・Pn・Dom で測る（W2b-2・§2.2.3）。返りは `(PAD|None, A)`。

    A は機械の高ぶりで、`a_gate` 未満なら聞かない。**いまの気分と平静の位置は送らない**（情-t・2026-11-24）：送ると答えが
    そこへ引かれ、嬉しい話でも快が 0.22〜0.39 にとどまった（送らなければ 0.54〜0.84・jev-1.14.0・作り物の 8 例）。
    不快は嫌さ・悲しさ・つらさとして聞く（嫌さだけだと悲しい話で上がらない）。
    Jev が使えない・失敗・3 つそろわなければ未測定（`None`・気分で埋めない・050）。確信度では倒さない。

    `heard`（家族が話した回のその言葉）があれば「家族：…」と「{me}：…」で両方送る。返事だけでは、何への返事かが
    分からない（情-t・2026-12-19）。自分から話した回は無い（cue は家族の言葉ではない）。快と不快の段は量だけの
    `_AMOUNT_LEVELS`（夜の畳みの出来事も測るので、会話の場面は書かない）。会話の回は `judge_turn` を使う。
    """
    pad, _answer, a = await _turn_answer(
        client,
        text=text,
        heard=heard,
        arousal=arousal,
        a_gate=a_gate,
        me=me,
        extra={},
        levels=(_AMOUNT_LEVELS, _AMOUNT_LEVELS),
    )
    return pad, a


def _scene_questions(me: str) -> dict:
    """情動の表を引く場面の 2 問（情-t・`設計方針_感情の見立て` の決定 (8)）。

    家族から話しかけられたかは聞かない。家族の言葉があるか（`heard`）でコードが決める（見直し 2026-12-20）。
    """
    return {
        "asked": noul(f"家族が{me}に質問している、または頼みごとをしている"),
        "learned": noul(f"このやり取りで、{me}が新しいことを知った"),
    }


async def judge_turn(
    client,
    *,
    text: str,
    arousal: float,
    a_gate: float,
    me: "str | None" = None,
    heard: "str | None" = None,
):
    """`judge_emotion` の文の読みと、場面の 2 問（`_scene_questions`）を 1 回で聞く（情-t・2026-12-20）。

    返りは `(文の読みの PAD|None, Scene|None, A)`。待ちを増やさないため、感情の問いと同じ呼び出しで聞く。文の読みが
    そろわなければ両方 None（未測定・050）。場面は 0.5 以上を「その場面」と読み、答えの無い問いは「違う」とする。
    家族から話しかけられたか（`Scene.spoken`）は、家族の言葉があるかで決める。
    """
    from .turn_emotion import Scene

    me = me or _fallback_me()
    pad, answer, a = await _turn_answer(
        client,
        text=text,
        heard=heard,
        arousal=arousal,
        a_gate=a_gate,
        me=me,
        extra=_scene_questions(me),
        levels=(_TURN_P_LEVELS, _TURN_PN_LEVELS),
    )
    if pad is None:
        return None, None, a
    flag = {k: (_noul_of(answer, k) or 0.0) >= 0.5 for k in ("asked", "learned")}
    return pad, Scene(**flag, spoken=bool(heard)), a


async def _turn_answer(
    client, *, text, heard, arousal, a_gate, me, extra: dict, levels: "tuple[list[str], list[str]]"
):
    """やり取りの文を Jev に送り、感情の 3 問と `extra` を聞く。返りは `(PAD|None, 答え|None, A)`。

    `levels` は快と不快の段（会話の回は場面つき、夜の畳みは量だけ）。
    """
    me = me or _fallback_me()
    from ..mood_register import MoodPAD

    a = min(1.0, max(0.0, arousal))
    if a < a_gate:
        return None, None, a
    said = f"家族：{heard[:200]}\n{me}：{text[:400]}" if heard else text[:400]
    questions = _emotion_questions(me, "このやり取りで", p_levels=levels[0], pn_levels=levels[1])
    answer = await _ask(client, f"[やり取り]\n{said}", {**questions, **extra})
    got = _emotion_from(answer)
    if got is None:
        return None, answer, a
    p, pn, dom = got
    return MoodPAD(p=p, pn=pn, a=a, dom=dom), answer, a


def _emotion_questions(
    me: str,
    where: str,
    *,
    p_levels: "list[str]" = _AMOUNT_LEVELS,
    pn_levels: "list[str]" = _AMOUNT_LEVELS,
) -> dict:
    """パジュ自身が感じた快・不快・掌握の 3 問（`where` は「このやり取りで」など・`judge_emotion` と `judge_outcome`）。

    快と不快の段はどれも 5 段（`_emotion_from` が 5 段で 0〜1 に直す）。
    """
    return {
        "p": score(f"{where}、{me}自身が感じた心地よさ（快）の大きさ", p_levels),
        "pn": score(f"{where}、{me}自身が感じた嫌さ・悲しさ・つらさ（不快）の大きさ", pn_levels),
        "dom": score(f"{where}、{me}自身が感じた、状況を掌握している度合い", _DOM_LEVELS),
    }


def _emotion_from(answer) -> "tuple[float, float, float] | None":
    """答えから (快, 不快, 掌握) を読む。失敗・3 つそろわなければ None（未測定・050）。"""
    if not getattr(answer, "ok", False):
        return None
    got = answer.answers
    p = _unit(got.get("p", {}), len(_AMOUNT_LEVELS))
    pn = _unit(got.get("pn", {}), len(_AMOUNT_LEVELS))
    dom = _unit(got.get("dom", {}), len(_DOM_LEVELS))
    if p is None or pn is None or dom is None:
        return None
    return p, pn, dom


def outcome_state(*, talk: str, outcome: str, me: "str | None" = None) -> str:
    """反応を Jev に見せる文（会話の終わりと、どの声にどんな反応だったか）。その場と夜（`judge_night_gap`）で同じ文を見せる。"""
    me = me or _fallback_me()
    # 声と言葉は 1 つ 120 字までに縮めてある（`reaction`）ので、反応（文の後ろ）は切れない。
    return f"[会話の終わり]\n{talk[-1200:]}\n\n[{me}の声への反応]\n{outcome}"


#: 夜の差の段（文ニ、ホ）。0.5 が思っていたとおり（`設計方針_自尊と期待` の決定 106・12 月 15 日に試した段）。
_GAP_LEVELS = [
    "思っていたよりずっと悪い",
    "思っていたより少し悪い",
    "思っていたとおり",
    "思っていたより少し良い",
    "思っていたよりずっと良い",
]
#: 夜の差の段（文ヘ）。
_WARM_LEVELS = [
    "ふだんよりずっと冷たい、または返事が無い",
    "ふだんより少し冷たい",
    "ふだんどおり",
    "ふだんより少し温かい",
    "ふだんよりずっと温かい",
]


def usual_line(*, num: float, den: int, me: "str | None" = None) -> str:
    """夜に見せるふだんの 1 行。試したのは分母 20 の形だけなので、割合を 20 回あたりに直して見せる（仮・第 1 段）。"""
    me = me or _fallback_me()
    n = int(round(20 * num / den)) if den else 0
    return f"[ふだん]\n（夜の振り返り）この 2 週間、{me}の声を家族が快く受け止めてくれたのは、20 回中 {n} 回。"


async def judge_night_gap(
    client, *, line: str, state: str, me: "str | None" = None
) -> "dict | None":
    """夜に反応を読み直し、思っていたより良かったか悪かったかを 3 つの文で 1 回に聞く（決定 106、109・第 1 段）。

    文ニ、ホ、ヘは 12 月 15 日に試したまま変えない。3 つとも残し、どれを使うかは本物の数字で決める。返りは
    {"ni", "ho", "he"} → 0〜1（0.5 が思っていたとおり）。Jev が答えたが 3 つそろわなければ空の dict、答えが無ければ（使えない、
    時間切れ、残高切れ）None。呼ぶ側は、空ならその行を閉じ、None なら聞き直す。測って残すだけで、ふるまいは変えない。
    """
    me = me or _fallback_me()
    questions = {
        "ni": score(
            f"[ふだん] は返事が来た割合で、返事の温かさは含まない。この声への反応の中身（喜び方、温かさ、そっけなさ）は、"
            f"{me}が思っていたより良かったか悪かったか。ふつうのお礼や相づち程度なら「思っていたとおり」。返事が無ければ、"
            "[ふだん] の割合から見て悪い",
            _GAP_LEVELS,
        ),
        "ho": score(
            "この声への反応で、家族はふだんのお礼や相づちより喜んでいたか。ふだんより喜んでいれば良い、ふだんどおりなら"
            "思っていたとおり、そっけなければ悪い。返事が無ければ、[ふだん] の割合から見て悪い",
            _GAP_LEVELS,
        ),
        "he": score(
            "この声への反応は、ふだんの家族の返事と比べて、どれくらい温かかったか", _WARM_LEVELS
        ),
    }
    answer = await _ask(client, f"{line}\n\n{state}", questions)
    if not getattr(answer, "ok", False):
        return None
    got = answer.answers or {}
    out = {}
    for k, levels in (("ni", _GAP_LEVELS), ("ho", _GAP_LEVELS), ("he", _WARM_LEVELS)):
        v = _unit(got.get(k, {}), len(levels))
        if v is None:
            return {}
        out[k] = v
    return out


#: 声と反応を覚えておく値打ち（記-al 段 2）。重みの ±1 は思い出した記憶の申告と同じ口（`OIF` の根づき）で動かす。
OUTCOME_KEEP_CRITERIA = {
    "important": "家族の反応がはっきりしていて、次に話すときに思い出して活かしたい",
    "ordinary": "ふつうのやりとりで、とくに覚えておくほどでも、忘れるほどでもない",
    "useless": "思い出す値打ちが無い（何気ない一言で、反応にも意味が無い）",
}


async def judge_outcome(
    client,
    *,
    talk: str,
    outcome: str,
    min_conf: float,
    me: "str | None" = None,
    ask_unsat: bool = False,
) -> "tuple[tuple[float, float, float] | None, str | None, float | None, float | None]":
    """パジュの声 1 つへの反応を見て、その声の記憶の感情と、覚えておく値打ちを 1 回で聞く（記-al 段 2・2026-12-13 本人の決定）。

    本人「その時話したことの感情評価を変えてほしい」「感情と同じく、重要さも変える」。渡すのは会話の終わり（`talk`）と、
    どの声にどんな反応だったか（`outcome`）。会話の終わりを見せるのは、「ありがとう」で自然に終わった会話まで沈ませないため。
    返りは ((快, 不快, 掌握) か None, 値打ち〔`OUTCOME_KEEP_CRITERIA` の鍵〕か None, 判定か None, Y か None)。高ぶりは聞かない
    （機械値のまま）。Jev が使えない・失敗なら全部 None。

    `ask_unsat`（家族の言葉への答えに返事があったとき）なら、同じ呼び出しで問い Y（`UNSATISFIED_QUESTION`・返事が答えに
    満足していないことを表す確率）も聞く（決定 151。12 月 17 日に、この呼び出しの形で作った返事 20 個の見分けが 1.00）。値打ちは確信度が低ければ None（間違った「大事」は根づきを誤って動かす）。

    判定は、反応がパジュの声を快く受け止めたものだった確率（`設計方針_自尊と期待` の決定 105・第 1 段）。問いの文は 12 月 15 日に
    試したまま変えない（足しても快・不快・掌握の答えは変わらなかった）。第 1 段は測って残すだけで、判定は声の記憶の感情にも
    気分の寄せにも渡さない。
    """
    me = me or _fallback_me()
    state = outcome_state(talk=talk, outcome=outcome, me=me)
    questions = {
        **_emotion_questions(me, "この声への反応で"),
        "keep": choice(
            f"この{me}の声と、それへの反応を、{me}はこれからも覚えておく値打ちがあるか",
            OUTCOME_KEEP_CRITERIA,
        ),
        "good": noul(f"この{me}の声への反応は、{me}の声を快く受け止めた反応か"),
    }
    if ask_unsat:
        questions["unsat"] = noul(UNSATISFIED_QUESTION.format(me=me))
    answer = await _ask(client, state, questions)
    ok = getattr(answer, "ok", False)
    keep = picked(answer, "keep", min_conf) if ok else None
    good = _noul_of(answer, "good") if ok else None
    unsat = _noul_of(answer, "unsat") if ok and ask_unsat else None
    return _emotion_from(answer), (keep if keep in OUTCOME_KEEP_CRITERIA else None), good, unsat


def _noul_of(answer, key: str) -> "float | None":
    try:
        return float((answer.answers.get(key) or {})["noul"])
    except (KeyError, TypeError, ValueError, AttributeError):
        return None


#: 問い Y（決定 151・12 月 17 日に試したまま変えない）。
UNSATISFIED_QUESTION = "家族の返事は、{me}の直前の答えに満足していないこと（聞き直し、訂正、不満、同じことをもう一度頼む）を表しているか"


async def judge_unsatisfied(
    client, *, state: str, me: "str | None" = None
) -> "tuple[bool, float | None]":
    """その場で見せた文（`outcome_state`）のまま、問い Y だけを聞く（過去の行に埋める道具が使う・決定 151、153）。

    返りは (Jev が答えたか, Y)。答えたが Y を読めない行と、答えなかった（外の障害）を分ける。
    """
    me = me or _fallback_me()
    answer = await _ask(client, state, {"unsat": noul(UNSATISFIED_QUESTION.format(me=me))})
    if not getattr(answer, "ok", False):
        return False, None
    return True, _noul_of(answer, "unsat")


#: 問い P（決定 151・12 月 17 日に試したまま変えない。ふだんの割合は見せない）。
PREDICTION_QUESTION = "この答えで、家族は聞きたかったことに満足しそうか"
#: P に見せる W の字数の上限（会話の終わりは `outcome_state` と同じ 1200 字）。
_PREDICTION_W_MAX = 1500


async def judge_answer_prediction(
    client, *, w: str, talk: str, me: "str | None" = None
) -> "float | None":
    """家族の言葉への答えが声になったとき、W と答えまでの会話の終わりを見せて、満足してもらえる見込み P を聞く（決定 151）。

    試し（12 月 17 日）は過去の声に W が残っていないので会話の終わりだけで見せた。本番は本人の決定どおり W も見せる。
    Jev が使えない・失敗なら None（期待は基準のまま）。
    """
    del me  # 問いの文に名前は入らない（試したまま）
    state = json.dumps(
        {
            "思い出したこと（W）": w[-_PREDICTION_W_MAX:],
            "会話の終わり（この答えまで）": talk[-1200:],
        },
        ensure_ascii=False,
    )
    return _noul_of(await _ask(client, state, {"P": noul(PREDICTION_QUESTION)}), "P")


#: 気分の見立ての選択肢（`observations` の読み手が使う 5 つ）。
COMPANION_MOODS = {
    "engaged": "乗り気・話に関わっている",
    "tired": "疲れている",
    "frustrated": "苛立っている・困っている",
    "absent": "関わっていない・上の空・分からない",
    "happy": "うれしい・楽しい",
}
#: Jev が使えないときの既定（見立てない・本人の決定 2026-09-27）。
MOOD_DEFAULT = "absent"


async def judge_companion_mood(client, *, text: str) -> str:
    """相手の言葉から相手の気分を見立てる（§2.2.3）。確信度では倒さない。使えないときは既定の `absent`。"""
    questions = {"mood": choice("この言葉を言った人の、いまの気分に最も近いもの", COMPANION_MOODS)}
    answer = await _ask(client, f"[家族の言葉]\n{text[:300]}", questions)
    pick = picked(answer, "mood", 0.0)
    return pick if pick in COMPANION_MOODS else MOOD_DEFAULT


async def judge_music_pick(
    client,
    *,
    candidates: "list[dict]",
    family_now: str,
    artists: str,
    previous: str,
    me: "str | None" = None,
) -> "dict[str, float] | None":
    """どのおすすめがいまの家族に合うか（知-aq・2026-10-22・本人の決定）。選択肢 `c1`… ごとの確率を返す。

    確信度で倒さない——確率は呼び手が `music_suggestion.pick` で使う（固まったら 2 番目以降から引く）。
    使えない・失敗・確率が無ければ None（倒し先：前日の候補を残す）。
    """
    me = me or _fallback_me()
    state = (
        f"[家族のいまの様子]\n{family_now or '（なし）'}\n\n"
        f"[プレイリストのアーティスト]\n{artists or '（なし）'}\n\n"
        f"[前日のおすすめ]\n{previous or '（なし）'}"
    )
    criteria = {
        f"c{n}": f"「{c['title']}」（{c['artist']}）。選んだ理由：{c['reason']}"
        for n, c in enumerate(candidates, 1)
    }
    questions = {
        "pick": choice(
            f"家のロボット（{me}）が家族に 1 曲すすめる。家族のいまの様子とプレイリストの好みに、いちばん合う曲はどれか",
            criteria,
        )
    }
    answer = await _ask(client, state, questions)
    if not getattr(answer, "ok", False):
        logger.info("Jev 判定 おすすめ：答えなかった")
        return None
    got = (getattr(answer, "answers", None) or {}).get("pick") or {}
    probs = {
        str(k): float(v) for k, v in dict(got.get("probabilities") or {}).items() if k in criteria
    }
    if not probs:
        logger.info("Jev 判定 おすすめ：確率が無かった")
        return None
    return probs


#: 季節の層で「どれも合わない」を表す選択肢（知-ac・2026-10-24）。
SEASON_NONE = "none"


def _season_picks(got: dict, keys: "dict[str, object]", most: int) -> list:
    """確率の高い順に `most` 本まで。1 位が「どれも合わない」なら読まない。2 位以降は「どれも合わない」より上だけ。"""
    probs = {str(k): float(v) for k, v in dict(got.get("probabilities") or {}).items()}
    if not probs:
        return []
    order = sorted(probs, key=lambda k: probs[k], reverse=True)
    if order[0] not in keys:
        return []
    none = probs.get(SEASON_NONE, 0.0)
    picks = [order[0]] + [k for k in order[1:] if k in keys and probs[k] > none]
    return [keys[k] for k in picks[:most]]


async def judge_season_reads(
    client, *, today, place: str, news: list, columns: list, me: "str | None" = None
) -> "tuple[list, list]":
    """季節の層で読む記事（知-ac・2026-10-24・本人の決定）。ウェザーニュースは 2 本まで、Yahoo!のコラムは 1 本まで。

    題名に「どれも合わない」を足して選ばせ、確率どうしを比べる（しきい値は置かない）。
    使えない・失敗・確率が無ければ何も選ばない（倒し先：節気のページだけ読む）。
    """
    me = me or _fallback_me()
    from .season_env import last_term

    news_keys = {f"n{i}": n for i, n in enumerate(news, 1)}
    column_keys = {f"c{i}": c for i, c in enumerate(columns, 1)}
    none = "どれも合わない"
    questions = {}
    if news_keys:
        questions["news"] = choice(
            f"家のロボット（{me}）が、季節の話のきっかけに天気のニュースを読む。住んでいる土地といまの時期に"
            "いちばん合う記事はどれか",
            {**{k: n.title for k, n in news_keys.items()}, SEASON_NONE: none},
        )
    if column_keys:
        questions["column"] = choice(
            f"家のロボット（{me}）が、季節の話のきっかけに歳時記や天気の読み物を読む。いまの時期にいちばん"
            "合う読み物はどれか（季節外れの行事は合わない）",
            {**{k: c.title for k, c in column_keys.items()}, SEASON_NONE: none},
        )
    if not questions:
        return [], []
    state = f"[今日]\n{today.isoformat()}（節気は{last_term(today)}）\n\n[住んでいる土地]\n{place or '（分からない）'}"
    answer = await _ask(client, state, questions)
    if not getattr(answer, "ok", False):
        logger.info("Jev 判定 季節の読み物：答えなかった")
        return [], []
    got = getattr(answer, "answers", None) or {}
    return (
        _season_picks(got.get("news") or {}, news_keys, 2),
        _season_picks(got.get("column") or {}, column_keys, 1),
    )


#: 記録の言葉が、ある人について話しているか（記-ae 段 2・2026-11-22）。呼びかけ・頼み（「パパ、ごはんできたよ」）は
#: 話していない。話しかけた相手（ロボット）を渡さないと、「パパ、最近忙しそう」を呼びかけと読む（0.32・jev-1.14.0）。
_ABOUT = noul(
    "この記録の言葉は、〈この人〉について話しているか（〈この人〉の様子・行い・予定・気持ち・持ち物などを、"
    "〈この人〉以外に向けて述べている）。〈この人〉に呼びかけている・頼んでいる・話しかけているだけなら、話していない"
)


#: 話しかけた相手の書き方（記-ae）。パジュに言った言葉と、窓の外で聞こえた家族どうしの話。
ABOUT_TO_ROBOT = "ロボット（パジュ）"
ABOUT_TO_FAMILY = "家族のだれか（ロボットではない）"


async def judge_about(
    client, *, text: str, speaker: str, person: str, min_p: float, to: str = ABOUT_TO_ROBOT
) -> "bool | None":
    """発話 `text` が `person` について話しているか（記-ae 段 2）。はいの確率が `min_p` 以上なら真。

    話しかけた相手は `to`（パジュに言った言葉はロボット、窓の外で聞こえた話は家族）。境目は呼ぶ側が決める（聞こえた話は
    `MemoryConfig.about_heard_min_p`・本物の聞こえた話では 0.7 に届かなかった・2026-12-05）。Jev が答えないときは None。本文と名前はログに出さない。
    """
    state = (
        f"[記録の言葉]\n{text}\n\n[話した人]\n{speaker}\n\n"
        f"[話しかけた相手]\n{to}\n\n[この人]\n{person}"
    )
    answer = await _ask(client, state, {"about": _ABOUT})
    got = (getattr(answer, "answers", None) or {}).get("about") or {}
    try:
        p = float(got["noul"]) if getattr(answer, "ok", False) else None
    except (KeyError, TypeError, ValueError):
        p = None
    if p is None:
        logger.debug("Jev 判定 誰についての話か：答えなし")
        return None
    logger.debug("Jev 判定 誰についての話か：はい %.2f（境目 %.2f）", p, min_p)
    return p >= min_p


#: 想起の型の問い（記-ak・2026-12-13。言い回しは本人が試しで確かめた案・jev-1.14.0 で作った言葉 19 件中 15 件が見立てどおり）。
#: 思い出し方は聞かない（答えを見てコードが決める）。言葉の種類だけを見分けてもらう。
_RECALL_KIND_QUESTION = {
    "kind": choice(
        "家族の言葉 `いまの言葉` が、どんな言葉かを選ぶ。`直前のやりとり` は、この言葉の前の数分の会話（無ければ空）。",
        {
            "会話中": "いまの会話の続きで、直前のやりとりの中身を指している（もう一度言って、さっきの、それで？、それはなぜ？、など）",
            "情報収集": "天気・試合の結果・ニュース・予定など、新しい情報を調べて答える問い",
            "ふだん": "それ以外（前に話したことや思い出を聞く、あいさつ、気持ちを話す、頼みごと、など）",
        },
    )
}


async def judge_recall_kind(client, *, text: str, recent: str) -> "str | None":
    """人の言葉が、想起のどの型の言葉か（記-ak・`core/recall_kind`）。答えが無い・知らない答えなら None（ふだん）。"""
    answer = await _ask(
        client, {"直前のやりとり": recent, "いまの言葉": text}, _RECALL_KIND_QUESTION
    )
    if answer is None or not answer.ok:
        return None
    got = (answer.answers.get("kind") or {}).get("choice")
    return got if got in recall_kind.KINDS else None


#: 記-an：家族の言葉が、パジュが前のことを覚えていないと指摘しているか（`設計方針_想起を測る評価` §5 の 2）。
FORGOT_MIN = 0.5
_FORGOT_QUESTION = (
    "`いまの言葉` は家族の言葉で、`直前のやりとり` はその前の家族とロボットの会話。`いまの言葉` は、ロボットが前のこと"
    "（前に話したこと・前にあったこと・家族のこと）を覚えていない、忘れている、違って覚えていると指摘しているか、"
    "または、ロボットが覚えているはずの前のことを思い出させようとしているか（今の会話の中のことを言い直すだけなら、いいえ）"
)
#: 記-an：正解とみる確率の下限と、1 つの問いに置く正解の上限（§5 の 5）。
GOLD_MIN = 0.7
GOLD_MAX = 3
#: 1 回で聞く候補の数（問いが多すぎると 1 回の大きさの上限に当たる）。
_GOLD_CHUNK = 25


async def judge_forgot(client, *, text: str, recent: str) -> "float | None":
    """家族の言葉が、ロボットが前のことを覚えていないと指摘しているか（記-an）。はいの確率。答えが無ければ None。"""
    from ..backends.jev import noul

    answer = await _ask(
        client, {"直前のやりとり": recent, "いまの言葉": text}, {"forgot": noul(_FORGOT_QUESTION)}
    )
    if answer is None or not getattr(answer, "ok", False):
        return None
    got = (answer.answers or {}).get("forgot") or {}
    return float(got["noul"]) if "noul" in got else None


#: cl への頼みが、メールを送る・転送する・返信することを頼んでいるか（環-bl・2026-12-19 本人「両方に置く」）。下書きは別。
_SENDS_MAIL_QUESTION = (
    "この頼みは、メールを送ること、転送すること、返信することを頼んでいるか"
    "（下書きを作るだけ、メールを読む・探す・まとめるだけ、返信が来ているかを見るだけ、"
    "前の答えを詳しく聞き直すだけなら、いいえ）"
)


async def judge_sends_mail(client, *, text: str) -> "float | None":
    """cl への頼みの文が、メールの送信・転送・返信を頼んでいるか。はいの確率。答えが無ければ None（環-bl）。"""
    from ..backends.jev import noul

    answer = await _ask(client, {"cl への頼み": text}, {"send": noul(_SENDS_MAIL_QUESTION)})
    if answer is None or not getattr(answer, "ok", False):
        return None
    return _noul_of(answer, "send")


async def judge_gold(client, *, text: str, recent: str, candidates: "list[str]") -> "list[int]":
    """候補のうち、家族がロボットに覚えていてほしかった前のことを書いた記録の番号（記-an）。

    `GOLD_MIN` 以上を確率の高い順に `GOLD_MAX` 件まで。聞けなかった候補は外す（正解にしない）。
    """
    from ..backends.jev import noul

    probs: "dict[int, float]" = {}
    for start in range(0, len(candidates), _GOLD_CHUNK):
        part = candidates[start : start + _GOLD_CHUNK]
        keys = {f"c{start + i}": start + i for i in range(len(part))}
        questions = {
            k: noul(
                f"`候補.{k}` は、`いまの言葉` で家族がロボットに覚えていてほしかった前のことを書いた記録か"
                "（同じ話題でも、覚えていてほしかった中身そのものでなければ、いいえ）"
            )
            for k in keys
        }
        state = {
            "直前のやりとり": recent,
            "いまの言葉": text,
            "候補": {k: candidates[i] for k, i in keys.items()},
        }
        answer = await _ask(client, state, questions)
        if answer is None or not getattr(answer, "ok", False):
            logger.warning("Jev 判定 記-an の正解：候補 %d 件を聞けなかった", len(part))
            continue
        for k, i in keys.items():
            got = (answer.answers or {}).get(k) or {}
            if "noul" in got:
                probs[i] = float(got["noul"])
    ranked = sorted((i for i, p in probs.items() if p >= GOLD_MIN), key=lambda i: -probs[i])
    return ranked[:GOLD_MAX]


#: 前に話しかけたのと同じ用件か（出-fg・2027-01-01 に試したまま）。線は、同じ話の最小 0.39 と、前置きだけが同じ別の話の最大
#: 0.02 のあいだ（jev-1.16.0・根拠台帳 §88）。
_SAME_TALK = noul(
    "ロボットが家族に自分から話しかけようとしている。[これから言う言葉] の用件は、[前にもう話しかけた言葉] のどれかの用件と"
    "同じか。言い方や順番が違っても、何について話したいのかが同じなら、はい。用件が書かれておらず、話してよいかを尋ねるだけなら、"
    "はい。『お話ししてもいいですか』のような前置きが同じだけで、話したい中身が別なら、いいえ"
)
SAME_TALK_MIN = 0.3


async def judge_same_talk(client, *, text: str, said: "list[str]") -> bool:
    """これから話しかける言葉が、前に話しかけたのと同じ用件か（出-fg）。聞けなければ、はい（急がないので黙る側へ倒す）。"""
    if not said:
        return False
    lines = "\n".join(f"- 「{line}」" for line in said)
    state = f"[前にもう話しかけた言葉]\n{lines}\n\n[これから言う言葉]\n「{text}」"
    p = _noul_of(await _ask(client, state, {"same": _SAME_TALK}), "same")
    logger.info("Jev 判定 前に話しかけたのと同じ用件か %s（境目 %.2f）", p, SAME_TALK_MIN)
    return p is None or p >= SAME_TALK_MIN
