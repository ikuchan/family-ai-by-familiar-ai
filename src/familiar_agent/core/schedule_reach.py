"""家族の予定を、聞かれた日まで届く日数で引く（知-ci・2027-01-01）。

予定の道具は「今日から N 日ぶん」で引く。N は軽量LLM が書くが、「明日＝2」と指示されていても「明日の予定は？」に 1 と書き、
今日の分だけが届いて明日の予定を答えられなかった（2027-01-01 13:49）。言葉にある日の語から、その日まで届く日数を機械で出し、
下限にする。
"""

from __future__ import annotations

import re
from datetime import date

#: 道具が引ける日数の上限（`mcp/calendar_mcp/server.py` と同じ）。
DAYS_MAX = 14
#: 日の語と、その日まで届く日数（今日＝1）。
_WORDS = (
    (re.compile(r"来週|今月|来月|連休"), DAYS_MAX),
    (re.compile(r"今週|週末|土日|[月火水木金土日]曜"), 7),
    (re.compile(r"しあさって|明々後日"), 4),
    (re.compile(r"あさって|明後日"), 3),
    (re.compile(r"明日|あした|あす(?!か)"), 2),
)
_DAYS_LATER = re.compile(r"([0-9]{1,2})\s*日後")
#: 「1月5日」「5日」。「2日間」「3日前」「3日ぶん」と、「明日1日」「今日1日」（まる一日）は日付ではない。
_DATE = re.compile(r"(?:([0-9]{1,2})\s*月\s*)?(?<![0-9])([0-9]{1,2})\s*日(?!後|間|ぶん|分|前)")
_WHOLE_DAY = re.compile(r"(今日|明日|あした|明後日|あさって|曜日?|まる|丸)\s*1\s*日")


def _ahead(month: "int | None", day: int, today: date) -> "int | None":
    """言われた日が今日から何日先か。月が無ければ、次に来るその日。過ぎた日・無い日は None。"""
    if month is None:
        turns = [(today.year, today.month), (today.year + today.month // 12, today.month % 12 + 1)]
    else:
        turns = [(today.year, month), (today.year + 1, month)]
    for i, (y, m) in enumerate(turns):
        try:
            n = (date(y, m, day) - today).days
        except ValueError:
            continue
        # 月を言った日を来年と読むのは、年をまたいですぐのときだけ（1/1 の「12月25日」は過ぎた日）。
        if n >= 0 and (i == 0 or month is None or n < DAYS_MAX):
            return n
    return None


def days_to(said: str, today: date) -> int:
    """聞かれた日まで届く日数（今日＝1）。日の語がいくつもあれば、いちばん先の日まで。無い・過ぎた日だけなら 1。"""
    said = _WHOLE_DAY.sub(r"\1", said)
    reach = [1]
    reach += [int(m[1]) + 1 for m in _DAYS_LATER.finditer(said)]
    for m in _DATE.finditer(said):
        n = _ahead(int(m[1]) if m[1] else None, int(m[2]), today)
        if n is not None:
            reach.append(n + 1)
    reach += [n for pat, n in _WORDS if pat.search(said)]
    return max(reach)


def schedule_days(said: str, written: str, today: date) -> str:
    """書き手の数と、聞かれた日まで届く日数の、大きいほう（`DAYS_MAX` まで）。"""
    m = re.search(r"\d+", written)
    return str(min(DAYS_MAX, max(int(m.group()) if m else 1, days_to(said, today))))
