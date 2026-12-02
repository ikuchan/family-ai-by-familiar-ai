"""前に自分から話しかけた時刻（出-ee・2026-12-02・本人の決定 A）。

bond の発火で、少し前に自分から話しかけていれば黙るを選べるように、Jev に「前に自分から話しかけたのは N 分前。」を渡す。
前の話しかけは、似ている順に引く記憶には載るとは限らない（11/30 までの bond の記録で、12 分以内の 8 件中 3 件）ので、
時刻を DB（`agent_state` の鍵 `self_talk`）に残す。持つのは最後に声にした時刻だけ（遊びの誘い `game_suggestion` と同じ形）。
"""

from __future__ import annotations

from datetime import datetime

from . import state_json

STATE_KEY = "self_talk"


def last_talked_at() -> "datetime | None":
    """最後に自分から話しかけた時刻（時差つき）。無い・読めなければ None。"""
    raw = state_json.read(STATE_KEY)
    if not isinstance(raw, dict):
        return None
    try:
        at = datetime.fromisoformat(str(raw.get("at") or ""))
    except ValueError:
        return None
    return at if at.tzinfo is not None else None


def store_talked_at(at: datetime) -> bool:
    return state_json.write(STATE_KEY, {"at": at.isoformat()})


def note(now: datetime, last: "datetime | None") -> str:
    """Jev の [いま湧いたこと] の頭に載せる 1 行。無ければ空。分・時間・日のどれか 1 つで言う（試した言い方のまま）。"""
    if last is None or last > now:
        return ""  # 時計が戻ったときに「1 分前」と言わない
    minutes = max(1, int((now - last).total_seconds() // 60))
    if minutes < 60:
        ago = f"{minutes} 分前"
    elif minutes < 1440:
        ago = f"{minutes // 60} 時間前"
    else:
        ago = f"{minutes // 1440} 日前"
    return f"前に自分から話しかけたのは {ago}。"
