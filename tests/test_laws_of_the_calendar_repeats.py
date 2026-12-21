"""予定表の繰り返しの展開が、設計文書の約束を守るか（出-eo 第 24 段・`設計方針_守るべき振る舞いの検証` §4.27）。

law は `設計方針_家の予定との接続` §2 の 3（繰り返し（`RRULE`）は `DAILY|WEEKLY|MONTHLY|YEARLY`・`UNTIL`・`COUNT`・`BYDAY`・`INTERVAL`・
`EXDATE` を展開し、それ以外は黙って落とさず題名だけ出す）と、§3b（同じ日の予定は決まった順）から起こす。展開の中身は、予定表の規格
（RFC 5545。Google カレンダーが書き、家族が画面で見る日付の決まり）を、1 日ずつ当てはまるかを見る模型に書き、コードの歩み方とは別の道で数える。

- 週の初めは月曜（WKST の既定）。週ごとの繰り返しは、基準日の週から INTERVAL 週おきの週の、BYDAY の曜日（無ければ基準日の曜日）。
- 月ごと、年ごとは、基準日と同じ日。その日が無い月（31 日、2 月 29 日）は飛ばし、数にも入れない（RFC 5545 §3.3.10）。
- COUNT は EXDATE で外す前の数。UNTIL はその日を含む。

本物の展開（`calendar_mcp/ics.events_between`）に、生成した繰り返しと範囲を流す。

範囲の外：ICS の文の読み取り（`parse_ics`・`tests/test_calendar_ics.py`）、道具の返りの書き方。
"""

from __future__ import annotations

import sys
from datetime import date, datetime, time, timedelta
from pathlib import Path

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mcp"))

from calendar_mcp.ics import TZ, Calendar, RawEvent, events_between  # noqa: E402

LAWFUL = settings(
    max_examples=400,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)

DAYS = ["MO", "TU", "WE", "TH", "FR", "SA", "SU"]
BASE = st.one_of(
    st.dates(min_value=date(2024, 1, 1), max_value=date(2027, 12, 31)),
    st.sampled_from(
        [
            date(2026, 1, 31),
            date(2026, 3, 31),
            date(2024, 2, 29),
            date(2026, 1, 30),
            date(2026, 5, 31),
        ]
    ),
)


ORD = st.sampled_from(["", "1", "2", "3", "4", "-1", "-2", "5"])


@st.composite
def rules(draw):
    freq = draw(st.sampled_from(["DAILY", "WEEKLY", "MONTHLY", "YEARLY"]))
    rule = {"FREQ": freq}
    if draw(st.booleans()):
        rule["INTERVAL"] = str(draw(st.integers(1, 3)))
    if freq == "WEEKLY" and draw(st.booleans()):
        rule["WKST"] = draw(st.sampled_from(["MO", "SU", "SA"]))
    if freq in ("DAILY", "WEEKLY") and draw(st.booleans()):
        rule["BYDAY"] = ",".join(
            draw(st.lists(st.sampled_from(DAYS), min_size=1, max_size=3, unique=True))
        )
    if freq in ("MONTHLY", "YEARLY") and draw(st.booleans()):
        rule["BYDAY"] = ",".join(
            draw(ORD) + d
            for d in draw(st.lists(st.sampled_from(DAYS), min_size=1, max_size=2, unique=True))
        )
    if freq != "WEEKLY" and draw(st.integers(0, 2)) == 0:
        picks = draw(
            st.lists(st.sampled_from([1, 10, 15, 30, 31, -1]), min_size=1, max_size=2, unique=True)
        )
        rule["BYMONTHDAY"] = ",".join(str(x) for x in picks)
    if draw(st.integers(0, 2)) == 0 or (freq == "YEARLY" and "BYDAY" in rule):
        picks = draw(st.lists(st.integers(1, 12), min_size=1, max_size=3, unique=True))
        rule["BYMONTH"] = ",".join(str(x) for x in picks)
    end = draw(st.sampled_from(["none", "count", "until"]))
    if end == "count":
        rule["COUNT"] = str(draw(st.integers(1, 15)))
    return rule, end


def _end(d: date) -> int:
    nxt = date(d.year + d.month // 12, d.month % 12 + 1, 1)
    return (nxt - timedelta(days=1)).day


def _day_ok(rule: dict, base: date, d: date) -> bool:
    """月の中の日の決まり：BYMONTHDAY（負は末日から数える）と BYDAY（第 k は月の初めから、負は月の終わりから数える）の両方に
    当たる日。どちらも無ければ基準日と同じ日。"""
    end = _end(d)
    if "BYMONTHDAY" in rule:
        if not any(
            d.day == (int(v) if int(v) > 0 else end + 1 + int(v))
            for v in rule["BYMONTHDAY"].split(",")
        ):
            return False
    if "BYDAY" in rule:
        hit = False
        for x in rule["BYDAY"].split(","):
            k, w = x[:-2], DAYS.index(x[-2:])
            if d.weekday() != w:
                continue
            if not k:
                hit = True
            elif int(k) > 0 and (d.day - 1) // 7 + 1 == int(k):
                hit = True
            elif int(k) < 0 and (end - d.day) // 7 + 1 == -int(k):
                hit = True
        if not hit:
            return False
    if "BYMONTHDAY" not in rule and "BYDAY" not in rule:
        return d.day == base.day
    return True


def _matches(rule: dict, base: date, d: date) -> bool:
    """その日が繰り返しの日か（COUNT・UNTIL・EXDATE は見ない）。RFC 5545 の決まりを 1 日ずつ当てる。"""
    if d < base:
        return False
    k = int(rule.get("INTERVAL", "1"))
    freq = rule["FREQ"]
    months = [int(x) for x in rule["BYMONTH"].split(",")] if "BYMONTH" in rule else None
    if months is not None and d.month not in months:
        return False
    if freq == "DAILY":
        if "BYDAY" in rule and DAYS[d.weekday()] not in rule["BYDAY"].split(","):
            return False
        if "BYMONTHDAY" in rule and not _day_ok({"BYMONTHDAY": rule["BYMONTHDAY"]}, base, d):
            return False
        return (d - base).days % k == 0
    if freq == "WEEKLY":
        ws = DAYS.index(rule.get("WKST", "MO"))
        here = d - timedelta(days=(d.weekday() - ws) % 7)
        start = base - timedelta(days=(base.weekday() - ws) % 7)
        days = (
            [DAYS.index(x) for x in rule["BYDAY"].split(",")]
            if "BYDAY" in rule
            else [base.weekday()]
        )
        return ((here - start).days // 7) % k == 0 and d.weekday() in days
    if freq == "MONTHLY":
        apart = (d.year - base.year) * 12 + d.month - base.month
        return apart % k == 0 and _day_ok(rule, base, d)
    if (d.year - base.year) % k:
        return False
    if months is None and "BYMONTHDAY" not in rule and d.month != base.month:
        return False
    return _day_ok(rule, base, d)


def _model(
    rule: dict, base: date, exdates: set, until: "date | None", first: date, last: date
) -> list:
    out, n = [], 0
    d = base
    while d <= last:
        if until and d > until:
            break
        if _matches(rule, base, d):
            n += 1
            if "COUNT" in rule and n > int(rule["COUNT"]):
                break
            if d not in exdates and d >= first:
                out.append(d)
        d += timedelta(days=1)
    return out


@LAWFUL
@given(
    rules(),
    BASE,
    st.integers(-20, 400),
    st.integers(1, 40),
    st.integers(0, 120),
    st.lists(st.integers(0, 60), max_size=3),
)
def test_a_repeat_lands_on_the_days_the_calendar_shows(
    rule_end, base, offset, days, until_after, ex
):
    """繰り返しの日は、規格どおりの日だけ。その日が無い月は飛ばし、COUNT は外す前の数、UNTIL はその日を含む。当たる日の無い組み合わせは、
    基準日だけを添え書きつきで出す。"""
    rule, end = rule_end
    until = base + timedelta(days=until_after) if end == "until" else None
    if until:
        rule = {**rule, "UNTIL": until.strftime("%Y%m%d")}
    exdates = {base + timedelta(days=x) for x in ex}
    first = base + timedelta(days=offset)
    ev = RawEvent(
        "練習", datetime.combine(base, time(18, 0), tzinfo=TZ), None, rule, tuple(sorted(exdates))
    )
    got = [
        (e.start_local.date(), e.note) for e in events_between(Calendar("家", (ev,)), first, days)
    ]
    last = first + timedelta(days=days - 1)
    # 基準日から 8 年あまり（3000 日）のうちに当たる日が 1 つも無い形は、基準日だけを「展開できない形」と添えて出す
    lands = any(_matches(rule, base, base + timedelta(days=i)) for i in range(3001))
    if not lands:
        assert got == ([(base, "繰り返し（展開できない形）")] if first <= base <= last else [])
        return
    assert got == [(d, "") for d in _model(rule, base, exdates, until, first, last)]


def test_the_thirty_first_skips_the_short_months():
    """境目：毎月 31 日の予定は 4 月や 6 月には出ない（30 日に寄せない）。2 月 29 日の毎年の予定は、うるう年でない年には出ない。"""
    ev = RawEvent("集金", date(2026, 1, 31), None, {"FREQ": "MONTHLY"}, ())
    got = [
        e.start_local.date() for e in events_between(Calendar("家", (ev,)), date(2026, 1, 1), 181)
    ]
    assert got == [date(2026, 1, 31), date(2026, 3, 31), date(2026, 5, 31)]
    leap = RawEvent("記念日", date(2024, 2, 29), None, {"FREQ": "YEARLY"}, ())
    got = [
        e.start_local.date()
        for e in events_between(Calendar("家", (leap,)), date(2025, 1, 1), 365 * 4)
    ]
    assert got == [date(2028, 2, 29)]


EXTRA = st.sampled_from(
    [
        {"FREQ": "MONTHLY", "BYSETPOS": "-1", "BYDAY": "MO,TU,WE,TH,FR"},
        {"FREQ": "YEARLY", "BYDAY": "20MO"},
        {"FREQ": "YEARLY", "BYWEEKNO": "20"},
        {"FREQ": "WEEKLY", "BYDAY": "1MO"},
        {"FREQ": "DAILY", "BYHOUR": "9"},
        {"FREQ": "HOURLY"},
        {"FREQ": "MONTHLY", "BYDAY": "0MO"},
        {"FREQ": "MONTHLY", "BYDAY": "6TU"},
        {"FREQ": "MONTHLY", "BYMONTHDAY": "0"},
        {"FREQ": "MONTHLY", "BYMONTHDAY": "32"},
        {"FREQ": "MONTHLY", "BYMONTHDAY": "x"},
        {"FREQ": "MONTHLY", "BYMONTHDAY": ""},
        {"FREQ": "YEARLY", "BYMONTH": "13"},
        {"FREQ": "DAILY", "BYMONTH": "4,x"},
        {"FREQ": "MONTHLY", "BYMONTHDAY": "--5"},
        {"FREQ": "WEEKLY", "INTERVAL": "x"},
        {"FREQ": "WEEKLY", "COUNT": "x"},
        {"FREQ": "WEEKLY", "UNTIL": "あした"},
    ]
)


@LAWFUL
@given(EXTRA, BASE)
def test_a_form_it_cannot_expand_shows_only_the_first_day_with_a_note(rule, base):
    """§2 の 3：展開できない形（BYSETPOS・BYWEEKNO・BYHOUR、月を決めない毎年の第何曜、毎週の第何曜、ほかの FREQ、範囲の外や読めない値
    〔見直しの指摘・12/21〕）は、別の日に置き間違えず、
    黙って落とさず、基準日だけを「繰り返し（展開できない形）」と添えて出す。"""
    ev = RawEvent("当番", datetime.combine(base, time(9, 0), tzinfo=TZ), None, rule, ())
    got = events_between(Calendar("家", (ev,)), base - timedelta(days=3), 120)
    assert [(e.start_local.date(), e.note) for e in got] == [(base, "繰り返し（展開できない形）")]


def _days(rule: str, start: str, first: date, n: int) -> list:
    from calendar_mcp.ics import parse_ics

    ics = (
        "BEGIN:VCALENDAR\nBEGIN:VEVENT\n"
        f"DTSTART;VALUE=DATE:{start}\nSUMMARY:x\nRRULE:{rule}\nEND:VEVENT\nEND:VCALENDAR\n"
    )
    return [e.start_local.date() for e in events_between(parse_ics(ics), first, n)]


def test_the_common_forms_from_phones_keep_repeating_years_later():
    """見直しの指摘（12/21）：家族の電話が書く形は、何年たっても出る。日曜始まりの週（WKST=SU）、毎月第 2 火曜、月の最後の金曜、
    月と日で書いた毎年の予定、末尾に「;」の付いた形。"""
    assert _days("FREQ=WEEKLY;WKST=SU;BYDAY=MO", "20260406", date(2026, 12, 21), 1) == [
        date(2026, 12, 21)
    ]
    assert _days("FREQ=MONTHLY;BYDAY=2TU", "20260113", date(2026, 12, 1), 31) == [date(2026, 12, 8)]
    assert _days("FREQ=MONTHLY;BYDAY=-1FR", "20260130", date(2026, 12, 1), 31) == [
        date(2026, 12, 25)
    ]
    assert _days("FREQ=YEARLY;BYMONTH=4;BYMONTHDAY=10", "20200410", date(2026, 4, 1), 30) == [
        date(2026, 4, 10)
    ]
    assert _days("FREQ=WEEKLY;BYDAY=TU;", "20260106", date(2026, 12, 21), 7) == [date(2026, 12, 22)]


def test_the_week_start_and_the_last_day_of_the_month():
    """境目：2 週おきの週は WKST の曜日から数える（日曜始まりと月曜始まりで日が変わる）。BYMONTHDAY=-1 は月の末日。"""
    rule = "FREQ=WEEKLY;INTERVAL=2;BYDAY=SU,MO;COUNT=4"
    want_su = [date(2026, 1, 5), date(2026, 1, 18), date(2026, 1, 19), date(2026, 2, 1)]
    want_mo = [date(2026, 1, 5), date(2026, 1, 11), date(2026, 1, 19), date(2026, 1, 25)]
    assert _days(rule + ";WKST=SU", "20260105", date(2026, 1, 1), 60) == want_su
    assert _days(rule, "20260105", date(2026, 1, 1), 60) == want_mo
    got = _days("FREQ=MONTHLY;BYMONTHDAY=-1;COUNT=4", "20260131", date(2026, 1, 1), 150)
    assert got == [date(2026, 1, 31), date(2026, 2, 28), date(2026, 3, 31), date(2026, 4, 30)]


NEVER = st.sampled_from(
    [
        {"FREQ": "YEARLY", "BYMONTH": "2", "BYMONTHDAY": "30"},
        {"FREQ": "DAILY", "BYMONTH": "2", "BYMONTHDAY": "31"},
        {"FREQ": "MONTHLY", "BYDAY": "5MO", "BYMONTHDAY": "1,2,3"},
        {"FREQ": "MONTHLY", "BYMONTHDAY": "31", "BYMONTH": "2,4,6"},
    ]
)


@LAWFUL
@given(NEVER, BASE)
def test_a_form_that_never_lands_still_shows_its_first_day(rule, base):
    """見直しの指摘（12/21）：一つずつは正しくても、組み合わせると当たる日が無い形（2 月 30 日など）は、黙って消さず、基準日だけを
    「繰り返し（展開できない形）」と添えて出す。"""
    ev = RawEvent("当番", datetime.combine(base, time(9, 0), tzinfo=TZ), None, rule, ())
    got = events_between(Calendar("家", (ev,)), base - timedelta(days=3), 120)
    assert [(e.start_local.date(), e.note) for e in got] == [(base, "繰り返し（展開できない形）")]


def test_one_broken_repeat_does_not_hide_the_rest_of_the_day():
    """見直しの指摘（12/21）：読めない繰り返しが 1 つあっても、ほかの予定はそのまま出る（予定表の読み取り全体を落とさない）。"""
    day = datetime(2026, 12, 21, 9, 0, tzinfo=TZ)
    bad = RawEvent("壊れた", day, None, {"FREQ": "MONTHLY", "BYMONTHDAY": "--5"}, ())
    good = RawEvent("ふつう", day, None, None, ())
    got = events_between(Calendar("家", (bad, good)), date(2026, 12, 21), 1)
    assert sorted(e.summary for e in got) == ["ふつう", "壊れた"]
