"""家族が興味を示さなかった話題（記-ap・2026-12-28 本人「ネガティブな評価も覚えておいてほしいし、調べないようになってほしい」）。

言葉で断られた話題と、パジュから出して `MISSES` 回続けて返事が無かった話題を DB（`agent_state` の `STATE_KEY`）に覚え、
自分から調べる・話しかける求めの材料に見せ（`frame`）、調べた結果を知らせる前に、その話題のことかを聞いて外す（`about`）。1 人が断れば
家族全員に出さない。家族のほうから聞かれたら忘れ、また話してよい。聞かれたことに答えるのは、いつも変わらない。

何の話題かと反応は、窓の会話が静かになったあと、軽量LLM が会話を読んで答える（`read`）。気分や情動は動かさず、起きた事実と
して見せるだけ。DB の読み書きは同期。裏の仕事ではスレッドで回す。話題はログに出さない。
"""

from __future__ import annotations

import asyncio
import logging
import threading
from datetime import datetime
from typing import TYPE_CHECKING

from . import state_json
from .aio import wait_within
from .structured_ask import ask_yes_no, read_json_merged

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .window_talk import Turn

logger = logging.getLogger(__name__)

STATE_KEY = "not_interested"
HEADING = "[家族が興味を示さなかった話題]"
#: 続けて返事が無かったら外す回数（本人「A」）。
MISSES = 3
#: 覚える数（外した話題と、まだ数えている話題のそれぞれ・仮）と、話題の字数。
KEEP = 30
TOPIC_MAX = 40
MAX_TOKENS = 800
TIMEOUT_SEC = 60.0
_LOCK = threading.Lock()

REFUSED, NO_REPLY, ASKED, OTHER = "断った", "返事なし", "聞いてきた", "ほか"

PROMPT = """家庭のロボット（{me}）と家族の会話が終わった。話題ごとに、家族の反応を読む。

[会話]
{talk}

[前から控えている話題]
{known}

"reaction" は次のどれか：
- "断った"：話題そのものに、家族が興味がない、その話はいらない、と言った。「いまは忙しい」「あとで」や、
  頼みごと・誘い・問いを一度断っただけなら "ほか"
- "返事なし"：{me}が自分から出した話題に、家族が何も返さなかった
- "聞いてきた"：家族のほうから、その話題を聞いたり話し始めたりした
- "ほか"：それ以外の返事をした

"topic" は、次に調べるときに同じ話題と分かる短い名詞にする（「きのうのフィギュアスケートの大会の結果」なら
「フィギュアスケート」。「スポーツ」のように広げない）。前から控えている話題と同じなら、その書き方を写す。
書くのは、{me}が自分から出した話題、前から控えている話題のうち会話に出たもの、家族がもう話さなくていいと言った話題だけ。無ければ空の並びにする。

出力は JSON だけにする（説明は書かない）：
{{"topics": [{{"topic": "話題", "reaction": "反応", "who": "反応した人（分からなければ空）"}}]}}
"""


def _rows(raw: object) -> "list[dict]":
    return (
        [x for x in raw if isinstance(x, dict) and x.get("topic")] if isinstance(raw, list) else []
    )


def load() -> "list[dict] | None":
    """控えている話題。無ければ空、読めなければ None（空として扱い、断られた話題を知らせない）。"""
    ok, raw = state_json.read_checked(STATE_KEY)
    return _rows(raw) if ok else None


def _out(x: dict) -> bool:
    return bool(x.get("refused")) or int(x.get("misses") or 0) >= MISSES


def topics(rows: "list[dict]") -> "list[str]":
    """自分からは調べず、知らせない話題。"""
    return [str(x["topic"]) for x in rows if _out(x)]


ABOUT = """家庭のロボットが、次の知らせを家族に伝えようとしている。

[知らせ]
{what}

[家族が興味を示さなかった話題]
{topics}

知らせの中に、この話題のどれかのことが入っているか。話題の言葉が出てこなくても、中身がそのことなら「はい」。
字が似ているだけの別のもの（「パン」と「パンダ」など）なら「いいえ」。「はい」か「いいえ」だけで答える。"""


async def about(backend, what: str, left_out: "list[str]") -> "bool | None":
    """知らせが、外した話題のことか。読めなければ None。

    知らせる値打ちの判定の文に話題を書くだけでは、ほかの話題と混ざった結果から外した話題を選んだ（2026-12-28）。
    """
    if not left_out:
        return False
    names = "\n".join(f"- {t}" for t in left_out)
    ask = ask_yes_no(backend, ABOUT.format(what=what, topics=names), max_tokens=20)
    try:
        return await wait_within(ask, TIMEOUT_SEC)
    except asyncio.TimeoutError:
        logger.warning("知らせが外した話題のことかを %.0f 秒で聞けなかった", TIMEOUT_SEC)
        return None


def frame(rows: "list[dict]", *, talking: bool = False) -> str:
    """調べる語（`talking` なら話しかける話）を選ぶ材料。無ければ空。"""
    got = topics(rows)
    if not got:
        return ""
    return (
        f"{HEADING}\n"
        + "\n".join(f"- {t}" for t in got)
        + f"\nこの話題は{'話さない' if talking else '調べない'}。ほかのことを選ぶ。"
    )


def change(rows: "list[dict]", read_: "list[dict]", now: datetime) -> "list[dict]":
    """1 つの会話から読んだ反応を足した、新しい並び（新しい順）。"""
    out = {str(x["topic"]): x for x in rows}
    seen: "dict[str, dict]" = {}  # 1 つの会話で数えるのは、話題ごとに 1 回（断った・聞いてきたを先に取り、あとの言葉が勝つ）
    strong = {REFUSED: 2, ASKED: 2, NO_REPLY: 1}
    for r in read_:
        topic = " ".join(str(r.get("topic") or "").split())[:TOPIC_MAX]
        was = seen.get(topic, {}).get("reaction")
        if topic and strong.get(str(r.get("reaction")), 0) >= strong.get(str(was), 0):
            seen[topic] = r
    for topic, r in seen.items():
        kind, old = r.get("reaction"), out.get(topic, {})
        if kind == ASKED:
            # 「将棋」を聞かれたら「将棋の名人戦」も「将棋の竜王戦」も戻す
            out = {t: x for t, x in out.items() if t not in topic and topic not in t}
        elif kind == REFUSED or kind == NO_REPLY:
            new: dict = {
                "topic": topic,
                "at": now.isoformat(),
                "misses": int(old.get("misses") or 0),
            }
            if kind == REFUSED or old.get("refused"):
                new |= {"refused": True, "who": str(r.get("who") or old.get("who") or "")[:20]}
            if kind == NO_REPLY:
                new["misses"] += 1
            out.pop(topic, None)
            out = {topic: new, **out}
        elif old and not old.get("refused"):
            out.pop(topic)  # 返事をした。続けて返事が無い、ではなくなった
    left = [x for x in out.values() if _out(x)][:KEEP]
    return left + [x for x in out.values() if not _out(x)][:KEEP]


def talk_text(turns: "Sequence[Turn]", me: str) -> str:
    """会話を 1 行ずつ。パジュの声は、自分から話したものと答えたものを分ける。"""
    lines = []
    for t in turns:
        who = f"{me}（{'自分から' if t.asks else '答え'}）" if t.paju else (t.who or "家族")
        lines.append(f"{who}：{' '.join(t.text.split())[:300]}")
    last = turns[-1] if turns else None
    if last is not None and last.paju and last.asks:
        lines.append("（このあと、だれも返事をしなかった）")
    return "\n".join(lines)


def prompt(rows: "list[dict]", turns: "Sequence[Turn]", me: str) -> str:
    known = "\n".join(f"- {x['topic']}" for x in rows) or "（無い）"
    return PROMPT.format(me=me, talk=talk_text(turns, me), known=known)


def parse(raw: object, turns: "Sequence[Turn]") -> "list[dict] | None":
    """返りの反応の並び。読めなければ None。

    パジュから話を出していない会話なら、話題を出したのは家族なので、「ほか」は「聞いてきた」とみる（18 回中 1 回「ほか」と読んだ）。
    """
    got = read_json_merged(str(raw or ""))
    found = got.get("topics") if isinstance(got, dict) else None
    if not isinstance(found, list):
        return None
    read = [dict(x) for x in found if isinstance(x, dict)]
    if not any(t.paju and t.asks for t in turns):
        for x in read:
            if x.get("reaction") == OTHER:
                x["reaction"] = ASKED
    return read


def note(read_: "list[dict]", now: datetime) -> bool:
    """読んだ反応を書く。外す話題が増えたら True。いまの並びを読めなければ書かない（空として上書きしない）。"""
    with _LOCK:
        ok, raw = state_json.read_checked(STATE_KEY)
        rows = _rows(raw)
        new = change(rows, read_, now) if ok else rows
        if new == rows or not state_json.write(STATE_KEY, new):
            return False
        logger.info(
            "興味を示さなかった話題：外すのは %d 件（控え %d 件）", len(topics(new)), len(new)
        )
        return bool(set(topics(new)) - set(topics(rows)))
