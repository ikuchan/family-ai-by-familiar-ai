"""REST 内省・層 3「設定値を調整する」（記-a-に・2026-09-14・`設計方針_REST内省_設定値を調整する`）。

計測ログ（`rest_logs/measure.log`）を機械が集計し、**数字**にしてから、登録した規則で値を動かす。
1 晩に 1 値につき 1 刻み、範囲の端で止まる。機械で決まる規則は機械が、傾向の読みが要る値だけ
LLM が数字を見て提案する（生の行は渡さない）。動かしたら `内省` の記録と計測ログに残し、読み終えた
計測ログは改名する（回転するのは REST）。

- 窓 $n$（`recent_exchanges_*`）：続きの相手が窓の端か外に 20% 以上なら +1、続きがあるのに端も外も
  参照されなければ −1（`課題5` D 章）。
- 内部状態の境目：計測した分位へ 1 刻みずつ近づける（等頻度を保つ・`課題5` C2 節）。
- `diffuse_far_share`：参照された側へ 0.1 寄せる。
- `arbiter_timeout_sec`：件数・中央・p90・最大・時間切れの割合を LLM に渡し、提案を 1 刻み・範囲内に丸める。
- `DriveConfig.learn_bond`・`learn_esteem`：前の夜からの、自分から話しかけた声の返事の率が `TALK_REPLY_RATE` 以上なら
  1 刻み上げ、未満なら下げ、話しかけなかった夜は 1.0 へ 1 刻み戻す（記-al 段 3・決定 7）。数は前の手応え
  （`core/talk_feedback`）が持ち、数え終えたら 0 に戻す。
- `main_llm_cache`：直近 7 日（改名済みの計測ログもまたぐ）に、前の反復から 5 分以内に続いた割合が、料金の倍率から
  計算した境目以上なら使う、下回れば使わない（出-bs 段 2）。
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta

from ..io.oif import MI
from ..core.structured_ask import read_json_merged
from .. import config_overrides as co
from ..core import measure, settings

logger = logging.getLogger(__name__)

Change = tuple[str, float, float]  # (完全名, 前, 後)

# 規則ごとの最小の標本数〔仮・記-k・2026-09-15〕。足りなければその晩は動かさない。
# 実機で計測ログ 121 行のうち `気分`／`欲求` が 4 行だったのに、境目 9 件が動いた。
MIN_SAMPLES = {"内部状態": 50, "時間切れ": 20, "関連": 20, "主LLM": 20}

#: 話しかけたくなる欲求の学習倍率を上げる返事の率の境目〔仮・記-al 段 3・2026-12-13〕。
TALK_REPLY_RATE = 0.5
#: 最後に話しかけた日からこれだけ暦の日が過ぎたら、学習倍率を 1.0 へ 1 刻み戻す〔仮〕（決定 7「話しかけない日が続けば少しずつ
#: 1.0 へ」）。パジュが止まっていた日も数える。
TALK_QUIET_DAYS = 3
TALK_LEARN_FIELDS = ("DriveConfig.learn_bond", "DriveConfig.learn_esteem")

#: 主LLM のキャッシュの規則が見る長さ（出-bs 段 2・本人の決定）。ほかの規則は前の晩からの分だけを見る。
CACHE_WINDOW_DAYS = 7


def _current(field: str, default: float) -> float:
    v = co.load_overrides().get(field)
    try:
        return float(v) if v is not None else float(default)
    except (TypeError, ValueError):
        return float(default)


def _step_toward(field: str, current: float, target: float) -> "float | None":
    """登録の刻みで 1 段だけ目標へ近づける。刻み未満の差は動かさない。範囲の端で止まる。"""
    s = settings.get(field)
    if s is None:
        return None
    if abs(target - current) < s.step - 1e-9:
        return None
    nxt = current + s.step if target > current else current - s.step
    nxt = max(s.lo, min(s.hi, nxt))
    if abs(nxt - current) < 1e-9:
        return None
    return round(nxt, 6)


def _defaults() -> dict[str, float]:
    from ..config import InnerStateConfig, MemoryConfig

    m = MemoryConfig()
    inner = InnerStateConfig()
    out: dict[str, float] = {
        "MemoryConfig.recent_exchanges_main": m.recent_exchanges_main,
        "MemoryConfig.recent_exchanges_arbiter": m.recent_exchanges_arbiter,
        "MemoryConfig.diffuse_far_share": m.diffuse_far_share,
        "AgentConfig.arbiter_timeout_sec": 5.0,
    }
    for axis in ("p", "pn", "a", "dom"):
        bands = getattr(inner, f"mood_{axis}")
        for q, v in zip(("p10", "p30", "p70", "p90"), bands):
            out[f"InnerStateConfig.mood_{axis}_{q}"] = float(v)
    for axis in ("seeking", "rest", "bond", "safety", "esteem"):
        out[f"InnerStateConfig.drive_p70_{axis}"] = float(getattr(inner, f"drive_p70_{axis}"))
    return out


def adjust_inner_state(summary: dict) -> list[Change]:
    """気分（P・Pn・A・Dom の p10/p30/p70/p90）と欲求（5 軸の p70）の境目を、計測した分位へ 1 刻み近づける。"""
    defaults = _defaults()
    out: list[Change] = []
    axis_of = {"P": "p", "Pn": "pn", "A": "a", "Dom": "dom"}
    counts = summary.get("件数") or {}
    for col, qs in summary.items():
        if col == "件数":
            continue
        kind = "気分" if col in axis_of else "欲求"
        if int(counts.get(kind, 0) or 0) < MIN_SAMPLES["内部状態"]:
            continue
        if col in axis_of:
            for q in ("p10", "p30", "p70", "p90"):
                field = f"InnerStateConfig.mood_{axis_of[col]}_{q}"
                if q in qs:
                    cur = _current(field, defaults[field])
                    nxt = _step_toward(field, cur, float(qs[q]))
                    if nxt is not None:
                        out.append((field, cur, nxt))
        elif col.upper() in ("SEEKING", "REST", "BOND", "SAFETY", "ESTEEM") and "p70" in qs:
            field = f"InnerStateConfig.drive_p70_{col.lower()}"
            cur = _current(field, defaults[field])
            nxt = _step_toward(field, cur, float(qs["p70"]))
            if nxt is not None:
                out.append((field, cur, nxt))
    return out


def adjust_far_share(summary: dict) -> list[Change]:
    far, stale = int(summary.get("遠い", 0)), int(summary.get("掘り", 0))
    if far == stale or int(summary.get("件数", 0) or 0) < MIN_SAMPLES["関連"]:
        return []
    field = "MemoryConfig.diffuse_far_share"
    cur = _current(field, _defaults()[field])
    nxt = _step_toward(field, cur, 1.0 if far > stale else 0.0)
    return [(field, cur, nxt)] if nxt is not None else []


def cache_threshold(write: float, read: float) -> float:
    """キャッシュを使うほうが安くなる当たりの割合（出-bs 段 2・本人の決定イ）。

    外れると書き込みの割増し（write − 1）を払い、当たると（1 − read）を浮かす。固定部分の大きさは打ち消し合う。
    """
    return (write - 1.0) / (write - read)


def adjust_main_llm_cache(summary: dict, *, write: float, read: float) -> list[Change]:
    """直近 7 日の当たりの割合が境目以上なら使う、下回れば使わない（出-bs 段 2）。20 回に届かなければ動かさない。

    当たりは時刻で数える（`measure.summarize_main_llm`・本人の決定ア）。
    """
    if int(summary.get("件数", 0) or 0) < MIN_SAMPLES["主LLM"]:
        return []
    from ..config import MAIN_LLM_CACHE_DEFAULT, MAIN_LLM_CACHE_FIELD

    cur = _current(MAIN_LLM_CACHE_FIELD, MAIN_LLM_CACHE_DEFAULT)
    target = 1.0 if float(summary.get("割合", 0.0)) >= cache_threshold(write, read) else 0.0
    nxt = _step_toward(MAIN_LLM_CACHE_FIELD, cur, target)
    return [(MAIN_LLM_CACHE_FIELD, cur, nxt)] if nxt is not None else []


_TIMEOUT_PROMPT = """\
調停（軽量LLM）の時間切れの秒数を見直す。いまの値は {current} 秒（範囲 {lo}〜{hi}・一晩に {step} 秒まで）。
前回以降の実測（数字だけ）：件数 {n}・中央 {median} 秒・p90 {p90} 秒・最大 {max} 秒・時間切れ {timeouts} 回（{rate:.0%}）。
時間切れが多ければ伸ばし、p90 が十分小さければ縮める。変えないなら同じ値を返す。
出力は JSON だけ：{{"arbiter_timeout_sec": <数>, "reason": "<一文>"}}
"""


def _proposed(raw: str) -> "float | None":
    """返りから提案の秒数を読む。2 つに分けた・書き直した返りも読む（記-p）。読めなければ None。"""
    data = read_json_merged(raw)
    try:
        return float((data or {}).get("arbiter_timeout_sec"))  # type: ignore[arg-type]
    except (ValueError, TypeError):
        return None


async def adjust_timeout(agent, summary: dict) -> list[Change]:
    """`arbiter_timeout_sec` は LLM が数字を見て提案する。提案は 1 刻み・範囲内に丸める。"""
    field = "AgentConfig.arbiter_timeout_sec"
    s = settings.get(field)
    assert s is not None
    if int(summary.get("件数", 0) or 0) < MIN_SAMPLES["時間切れ"]:
        return []
    cur = _current(field, _defaults()[field])
    prompt = _TIMEOUT_PROMPT.format(
        current=cur,
        lo=s.lo,
        hi=s.hi,
        step=s.step,
        n=summary["件数"],
        median=summary["中央"],
        p90=summary["p90"],
        max=summary["最大"],
        timeouts=summary["時間切れ"],
        rate=float(summary["時間切れの割合"]),
    )
    try:
        raw = str(await agent.backend.complete(prompt, max_tokens=120) or "")
    except Exception as e:  # noqa: BLE001
        logger.warning("rest 設定値：時間切れの提案に失敗: %s", e)
        return []
    proposed = _proposed(raw)
    if proposed is None:
        return []
    nxt = _step_toward(field, cur, proposed)
    return [(field, cur, nxt)] if nxt is not None else []


def adjust_talk_learn(state: dict, *, current=None, today: str = "") -> list[Change]:
    """話しかけた声の返事の率で、bond・esteem の学習倍率を 1 刻み動かす（記-al 段 3・決定 7）。

    振り返りは欲求が募るたびに回り、1 日に何度も来る。動かすのは 1 日 1 回まで（その日もう動かしていれば動かさない）。
    """
    from ..core import talk_feedback as tf

    if today and state.get("learned_on") == today:
        return []
    asked, answered = tf.counts(state)
    if asked == 0:
        # 話しかけない日が続いたら、少しずつ 1.0 へ戻す（1 日で戻すと、まれな話しかけの学びが積み上がらない）。
        if not today or tf.quiet_days(state, today) < TALK_QUIET_DAYS:
            return []
        target = 1.0
    else:
        target = (
            2.0 if answered / asked >= TALK_REPLY_RATE else 0.0
        )  # 範囲の端の向き（1 刻みしか動かない）
    read = current or (lambda f: _current(f, 1.0))
    out: list[Change] = []
    for field in TALK_LEARN_FIELDS:
        cur = float(read(field))
        nxt = _step_toward(field, cur, target)
        if nxt is not None:
            out.append((field, cur, nxt))
    return out


def _talk_counts_done(asked: int, answered: int, today: str) -> bool:
    """数え終えたぶんを引き、その日に動かした印を残す（錠の中・読めないときは触らない・この呼び出しがその日を取れたかを返す）。読んでから引く
    までに結んだ窓のぶんは、次の日に残る。"""
    from ..core import talk_feedback as tf

    claimed = False

    def _change(state: dict) -> dict:
        nonlocal claimed
        if state.get("learned_on") == today:
            return state  # 重なった振り返りが先にその日を取った（錠の中で確かめ直す）
        claimed = True
        now_asked, now_answered = tf.counts(state)
        return {
            **state,
            "asked": max(0, now_asked - asked),
            "answered": max(0, now_answered - answered),
            "learned_on": today,
        }

    return tf.update(_change) and claimed


async def apply(agent, changes: list[Change]) -> int:
    """動かす：`config_overrides` に書き、`内省` の記録と計測ログに残す。書けた数を返す。"""
    done: list[str] = []
    for field, before, after in changes:
        if co.save_override(field, after):
            done.append(f"{field}：{before} → {after}")
            measure.record("設定値", 名前=field, 前=before, 後=after)
    co.clear_cache()
    if done:
        content = "設定値を見直した：" + "／".join(done)
        # 書く口は OIF（記-u 段 3）。向き「内省」は REST が回った印でもある（`fresh_since_last_rest`）。
        await agent._oif.write(
            MI(id="", content=content[:500], timestamp=None, direction="内省"),
            now=True,
            **agent._observation_perspective(),
        )
        logger.info("rest 設定値：%d 件を動かした", len(done))
    return len(done)


async def adjust_settings(agent) -> int:
    """層 3 の 1 段：読む → 集計 → 規則で動かす → 記録 → 計測ログを改名する。"""
    rows = measure.read_rows()
    changes: list[Change] = []
    # 直近の往復数（`recent_exchanges_*`）はいまの値で固定する（記-t 段 3・続きが 20 件に届かず一度も動かなかった）。
    changes += adjust_inner_state(measure.summarize_inner_state(rows))
    changes += adjust_far_share(measure.summarize_relation(rows))
    changes += await adjust_timeout(agent, measure.summarize_arbiter(rows))
    week = measure.read_rows_since(datetime.now() - timedelta(days=CACHE_WINDOW_DAYS))
    changes += adjust_main_llm_cache(
        measure.summarize_main_llm(week),
        write=float(agent.config.prompt_cache_write_ratio),
        read=float(agent.config.prompt_cache_read_ratio),
    )
    from ..core import talk_feedback as tf

    from ..core import music_suggestion as ms

    today = ms.today()
    ok, talk = await asyncio.to_thread(tf.load_checked)
    if ok and talk.get("learned_on") != today:
        # 先に、数を引いてその日に動かした印を書く。書けたときだけ倍率を動かす（同じ日に何度も動かさない・落ちても同じ数を
        # 二度使わない）。倍率を書けなかったときは、その日の数は使わずに終わる。
        if await asyncio.to_thread(_talk_counts_done, *tf.counts(talk), today):
            changes += adjust_talk_learn(talk, today=today)
        else:
            logger.warning("rest 設定値：前の手応えを書けなかったので、学習倍率は動かさない")
    n = await apply(agent, changes)
    rotated = measure.rotate()
    if rotated is not None:
        logger.info("rest 計測ログを改名した：%s", rotated.name)
    return n
