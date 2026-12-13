"""前の手応え（記-al 段 3・2026-12-13 本人の決定 8「話しかける内容を変えられたらベスト」）。

自分から話しかけた声（bond・esteem の発火の声・`Turn.talking`）の反応を、窓が閉じて結んだとき（`event_loop._settle_reactions`）に
新しい順に `KEEP` 件まで残し、次に自分から話しかける求めで、主LLM と軽量LLM の材料に「返事があった話」と「返事がなかった話」を
載せる。先回りの知らせと答えの続きは数えない。

DB（`agent_state` の鍵 `talk_feedback`）に持つのは、声の文（頭と終わりを残して縮めたもの・`reaction`）と反応の種類と、
前の夜の振り返りから数えた、話しかけた声の数（`asked`）と返事があった数（`answered`）。夜の振り返りの層 3 が、その率で
bond・esteem の学習倍率を動かし、数を 0 に戻す（決定 7・`rest_settings.adjust_talk_learn`）。途切れは返事があった数に入れない。
"""

from __future__ import annotations

import threading
from typing import Callable

from . import reaction as rx
from . import state_json

STATE_KEY = "talk_feedback"
HEADING = "[前の手応え]"
#: 残す声の数〔仮・2026-12-13〕。
KEEP = 6
#: 読んで足して書くあいだを 1 つずつにする錠（窓を結ぶ処理と夜の振り返りが、別々の糸から書く）。
_LOCK = threading.Lock()


def load() -> dict:
    raw = state_json.read(STATE_KEY)
    return raw if isinstance(raw, dict) else {}


def load_checked() -> "tuple[bool, dict]":
    """（読めたか, 状態）。書き足す呼び手は、読めなければ書かない（空として上書きしない）。"""
    ok, raw = state_json.read_checked(STATE_KEY)
    return ok, (raw if isinstance(raw, dict) else {})


def store(state: dict) -> bool:
    return state_json.write(STATE_KEY, state)


def update(change: "Callable[[dict], dict]") -> bool:
    """読んで変えて書く（同期・錠の中）。読めなければ書かない（空として上書きしない）。変わらなければ書かない。書けたかを返す。"""
    with _LOCK:
        ok, state = load_checked()
        if not ok:
            return False
        new = change(state)
        return new is state or store(new)


def note(state: dict, outcomes: "list[rx.Outcome]", turns: list, *, today: str = "") -> dict:
    """話しかけた声の反応を、新しい順の先頭に足した新しい状態を返す。話しかけた声が無ければ、受けた状態をそのまま返す。

    残すのは反応（`reaction.outcomes`）が付いた声だけ。パジュの声が続いた声（途中の声、返事が無いまま次の話しかけ）は
    反応が分からないので残さない（同じ求めの途中の声を返事なしと誤って残さないため・2026-12-13 の見直し）。
    """
    talking = {t.obs_id for t in turns if t.paju and getattr(t, "talking", False) and t.obs_id}
    new = [
        {"kind": o.kind, "text": rx.short(o.said_text)} for o in outcomes if o.said_id in talking
    ]
    if not new:
        return state
    old = [r for r in (state.get("recent") or []) if isinstance(r, dict)]
    if not today:
        from . import music_suggestion as ms

        today = ms.today()
    return {
        **state,
        "talked_on": today,
        "recent": (new[::-1] + old)[:KEEP],
        "asked": _count(state, "asked") + len(new),
        "answered": _count(state, "answered") + sum(r["kind"] == rx.REPLY for r in new),
    }


def _count(state: dict, key: str) -> int:
    try:
        return max(0, int(state.get(key) or 0))
    except (TypeError, ValueError):
        return 0


def quiet_days(state: dict, today: str) -> int:
    """最後に話しかけた日（`talked_on`）から今日までの暦の日数（決定 7「話しかけない日が続けば」）。話しかけたことが
    無ければ、大きな数（いつでも戻してよい）。"""
    from datetime import date

    try:
        return (date.fromisoformat(today) - date.fromisoformat(str(state.get("talked_on")))).days
    except (TypeError, ValueError):
        return 10**6


def counts(state: dict) -> "tuple[int, int]":
    """（話しかけた声の数, 返事があった数）。"""
    return _count(state, "asked"), _count(state, "answered")


def frame(state: dict) -> str:
    """自分から話しかける求めの材料。残した声が無ければ空。"""
    recent = [r for r in (state.get("recent") or []) if isinstance(r, dict) and r.get("text")]
    if not recent:
        return ""
    good = [r["text"] for r in recent if r.get("kind") == rx.REPLY]
    bad = [r["text"] for r in recent if r.get("kind") != rx.REPLY]
    lines = [HEADING]
    if good:
        lines.append("返事があった話：" + "".join(f"「{t}」" for t in good))
    if bad:
        lines.append("返事がなかった話：" + "".join(f"「{t}」" for t in bad))
    lines.append(
        "話しかけるなら、返事があった話に近いことを選び、返事がなかった話を同じ形で繰り返さない。"
    )
    return "\n".join(lines)
