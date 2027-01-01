"""前に自分から話しかけた時刻と言葉（出-ee・2026-12-02、出-fg・2027-01-01・どちらも本人の決定 A）。

bond の発火で、少し前に自分から話しかけていれば黙るを選べるように、Jev に「前に自分から話しかけたのは N 分前。」を渡す。
前の話しかけは、似ている順に引く記憶には載るとは限らない（11/30 までの bond の記録で、12 分以内の 8 件中 3 件）ので、
時刻を DB（`agent_state` の鍵 `self_talk`）に残す。

言った言葉も 1 日ぶん残し、同じ話でまた話しかけない（出-fg）。直近のやりとりは 5 分で外れるので、書き手は前に何と言ったかを知らず、
同じ材料から同じ文を作っていた。書き手に見せるだけでは、同じ話を言い換えて返すことがあった（同じ材料で 6 回中 6 回）ので、声にする
前に判定機にも聞く（`jev_judges.judge_same_talk`）。
"""

from __future__ import annotations

from datetime import datetime, timedelta

from . import state_json

STATE_KEY = "self_talk"
#: 言った言葉を覚えておく長さと数〔仮〕。
KEEP_FOR = timedelta(days=1)
KEEP_MAX = 5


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


def said_lately(now: datetime) -> "list[tuple[datetime, str]]":
    """この 1 日に自分から話しかけた言葉と時刻（新しい順）。無い・読めなければ空。"""
    raw = state_json.read(STATE_KEY)
    rows = raw.get("said") if isinstance(raw, dict) else None
    out: "list[tuple[datetime, str]]" = []
    for row in rows if isinstance(rows, list) else []:
        try:
            at, text = datetime.fromisoformat(row["at"]), str(row["text"])
            if timedelta(0) <= now - at <= KEEP_FOR:
                out.append((at, text))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def store_talked_at(at: datetime, text: str) -> bool:
    """自分から話しかけた時刻と言葉を残す。"""
    said = [(at, text), *said_lately(at)][:KEEP_MAX]
    return state_json.write(
        STATE_KEY,
        {"at": at.isoformat(), "said": [{"at": a.isoformat(), "text": t} for a, t in said]},
    )


def frame(said: "list[tuple[datetime, str]]") -> str:
    """話しかける文を書く材料に足す枠。無ければ空。"""
    if not said:
        return ""
    lines = "\n".join(f"- {at.astimezone():%H:%M}「{text}」" for at, text in said)
    return (
        f"[自分からもう話しかけた言葉（新しい順）]\n{lines}\n"
        "これらと同じ用件では、もう話しかけない。言い方を変えただけの同じ話も、「お話ししてもいいですか」だけの話しかけもしない。"
        "別の用件が無ければ、空にして黙る。"
    )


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
