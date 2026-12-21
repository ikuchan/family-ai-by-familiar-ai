"""繰り返しの予定の読み方の穴（出-es 第 12 段・見直しの指摘 76・77・79・80）。

- 終わり（UNTIL）が時刻つきなら、時刻まで比べる。日付だけで比べると、終わりの時刻より後の回が 1 つ多く出る。
- 古くから続く毎日の繰り返しも、いまの日の回を出す。1 日ずつ 10,000 回で数えるのをやめ、消えていた。
- 1 回だけ動かした回（RECURRENCE-ID）は、元の日には出さない。動かした日にだけ出す。取りやめた回（STATUS:CANCELLED）は出さない。
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mcp"))

from calendar_mcp.ics import events_between, parse_ics  # noqa: E402


def _cal(*vevents: str) -> str:
    body = "".join(f"BEGIN:VEVENT\n{v.strip()}\nEND:VEVENT\n" for v in vevents)
    return f"BEGIN:VCALENDAR\nVERSION:2.0\n{body}END:VCALENDAR\n"


def _days(text: str, first: date, days: int) -> "list[tuple[str, str]]":
    return [
        (e.start_local.strftime("%m/%d %H:%M"), e.summary)
        for e in events_between(parse_ics(text), first, days)
    ]


def test_until_with_a_time_stops_before_a_later_hour_that_day():
    # 毎日 18:00、終わりは 12/10 00:00 UTC（日本では 12/10 09:00）。12/10 18:00 の回は終わりより後。
    text = _cal(
        "UID:a\nDTSTART;TZID=Asia/Tokyo:20261207T180000\nRRULE:FREQ=DAILY;UNTIL=20261210T000000Z\nSUMMARY:練習"
    )
    assert _days(text, date(2026, 12, 7), 5) == [
        ("12/07 18:00", "練習"),
        ("12/08 18:00", "練習"),
        ("12/09 18:00", "練習"),
    ]


def test_until_as_a_date_keeps_that_day():
    text = _cal(
        "UID:b\nDTSTART;TZID=Asia/Tokyo:20261207T180000\nRRULE:FREQ=DAILY;UNTIL=20261209\nSUMMARY:練習"
    )
    assert [d for d, _ in _days(text, date(2026, 12, 7), 5)] == [
        "12/07 18:00",
        "12/08 18:00",
        "12/09 18:00",
    ]


def test_a_daily_repeat_from_long_ago_still_shows_today():
    text = _cal("UID:c\nDTSTART;TZID=Asia/Tokyo:19950101T070000\nRRULE:FREQ=DAILY\nSUMMARY:朝の薬")
    assert _days(text, date(2026, 12, 21), 2) == [
        ("12/21 07:00", "朝の薬"),
        ("12/22 07:00", "朝の薬"),
    ]


def test_a_monthday_daily_repeat_from_long_ago_still_shows():
    text = _cal(
        "UID:d\nDTSTART;VALUE=DATE:19950101\nRRULE:FREQ=DAILY;BYMONTHDAY=21\nSUMMARY:ごみの日"
    )
    assert _days(text, date(2026, 12, 20), 3) == [("12/21 00:00", "ごみの日")]


def test_a_moved_occurrence_shows_only_on_its_new_day():
    text = _cal(
        "UID:e\nDTSTART;TZID=Asia/Tokyo:20261207T190000\nRRULE:FREQ=WEEKLY;BYDAY=MO\nSUMMARY:教室",
        "UID:e\nRECURRENCE-ID;TZID=Asia/Tokyo:20261214T190000\nDTSTART;TZID=Asia/Tokyo:20261216T190000\nSUMMARY:教室",
    )
    assert _days(text, date(2026, 12, 13), 9) == [("12/16 19:00", "教室"), ("12/21 19:00", "教室")]


def test_a_cancelled_occurrence_does_not_show():
    text = _cal(
        "UID:f\nDTSTART;TZID=Asia/Tokyo:20261207T190000\nRRULE:FREQ=WEEKLY;BYDAY=MO\nSUMMARY:教室",
        "UID:f\nRECURRENCE-ID;TZID=Asia/Tokyo:20261214T190000\nDTSTART;TZID=Asia/Tokyo:20261214T190000\nSTATUS:CANCELLED\nSUMMARY:教室",
    )
    assert _days(text, date(2026, 12, 13), 9) == [("12/21 19:00", "教室")]


def test_a_moved_occurrence_of_another_series_does_not_hide_this_one():
    text = _cal(
        "UID:g\nDTSTART;TZID=Asia/Tokyo:20261207T190000\nRRULE:FREQ=WEEKLY;BYDAY=MO\nSUMMARY:教室",
        "UID:h\nRECURRENCE-ID;TZID=Asia/Tokyo:20261214T190000\nDTSTART;TZID=Asia/Tokyo:20261215T190000\nSUMMARY:別の教室",
    )
    assert _days(text, date(2026, 12, 14), 2) == [
        ("12/14 19:00", "教室"),
        ("12/15 19:00", "別の教室"),
    ]
