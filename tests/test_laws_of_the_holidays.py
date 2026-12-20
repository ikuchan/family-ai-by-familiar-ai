"""祝日の計算が、設計文書の約束を守るか（出-eo 第 21 段・`設計方針_守るべき振る舞いの検証` §4.24）。

law は `設計方針_季節の層` の「暦の行には祝日も載せる」の段（いまの法律の決まり：毎年同じ日、第 N 月曜日、春分の日と秋分の日、振替休日、
祝日に挟まれた休日。2022〜2099 年）から起こす。振替休日と国民の休日は、法律の文（「国民の祝日が日曜日に当たるときは、その日後に
おいてその日に最も近い国民の祝日でない日を休日とする」「その前日及び翌日が国民の祝日である日（国民の祝日でない日に限る。）は、
休日とする」）を模型に書き、コードの順（先に挟まれた日、次に振替）とは別の道で確かめる。

本物の計算（`core/holidays.holidays`・`holiday_of`・`next_holiday`）に、2022〜2099 年と、その中の日付を流す。日付の正しさそのもの
（内閣府の一覧との照らし合わせ）は `tests/test_holidays_are_computed.py` が見る。

範囲の外：暦の行の言い方（`calendar_line`・同じ既存の試験）、春分と秋分の日付の正しさ（近似の式。範囲だけ確かめる）。
"""

from __future__ import annotations

from datetime import date, timedelta

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from familiar_agent.core import holidays as h

LAWFUL = settings(
    max_examples=200,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)

YEAR = st.integers(min_value=2022, max_value=2099)
DAY = st.dates(min_value=date(2022, 1, 1), max_value=date(2098, 12, 31))

#: 文書の決まり：毎年同じ日（法律の文から書いた）。
DOC_FIXED = {
    (1, 1): "元日",
    (2, 11): "建国記念の日",
    (2, 23): "天皇誕生日",
    (4, 29): "昭和の日",
    (5, 3): "憲法記念日",
    (5, 4): "みどりの日",
    (5, 5): "こどもの日",
    (8, 11): "山の日",
    (11, 3): "文化の日",
    (11, 23): "勤労感謝の日",
}
#: 第 N 月曜日（ハッピーマンデー）。
DOC_MONDAYS = {"成人の日": (1, 2), "海の日": (7, 3), "敬老の日": (9, 3), "スポーツの日": (10, 2)}
RESTS = {"振替休日", "国民の休日"}


def _proper(days: "dict[date, str]") -> "dict[date, str]":
    """国民の祝日だけ（振替休日と国民の休日を除く）。"""
    return {d: n for d, n in days.items() if n not in RESTS}


@LAWFUL
@given(YEAR)
def test_each_year_has_the_sixteen_holidays_on_their_rules(year):
    """毎年同じ日の 10 日、第 N 月曜日の 4 日、春分の日と秋分の日の、16 の国民の祝日が 1 つずつある。"""
    proper = _proper(h.holidays(year))
    assert len(proper) == 16
    assert sorted(proper.values()) == sorted(
        list(DOC_FIXED.values()) + list(DOC_MONDAYS) + ["春分の日", "秋分の日"]
    )
    for (m, d), name in DOC_FIXED.items():
        assert proper[date(year, m, d)] == name
    for name, (m, n) in DOC_MONDAYS.items():
        (day,) = [d for d, x in proper.items() if x == name]
        assert day.month == m and day.weekday() == 0 and (day.day - 1) // 7 + 1 == n
    (spring,) = [d for d, x in proper.items() if x == "春分の日"]
    (autumn,) = [d for d, x in proper.items() if x == "秋分の日"]
    assert spring.month == 3 and 19 <= spring.day <= 22
    assert autumn.month == 9 and 21 <= autumn.day <= 24


def _model_rests(proper: "dict[date, str]") -> "dict[date, str]":
    """法律の文から書いた振替休日と国民の休日。"""
    out: dict[date, str] = {}
    # 前日と翌日が国民の祝日である、国民の祝日でない日（日曜は日曜のまま休み）
    for d in proper:
        mid = d + timedelta(days=1)
        if mid not in proper and mid + timedelta(days=1) in proper and mid.weekday() != 6:
            out[mid] = "国民の休日"
    taken = set(proper) | set(out)
    # 日曜の国民の祝日のあと、その日に最も近い、休みでない日
    for d in sorted(proper):
        if d.weekday() == 6:
            sub = d + timedelta(days=1)
            while sub in taken:
                sub += timedelta(days=1)
            out[sub] = "振替休日"
            taken.add(sub)
    return out


@LAWFUL
@given(YEAR)
def test_substitute_and_sandwiched_days_follow_the_law(year):
    """振替休日は、日曜の国民の祝日のあとで最も近い休みでない日。国民の休日は、前日と翌日が国民の祝日の平日。どちらも
    国民の祝日とは呼ばず、それ以外の日は休みにしない。"""
    days = h.holidays(year)
    proper = _proper(days)
    rests = {d: n for d, n in days.items() if n in RESTS}
    want = {d: n for d, n in _model_rests(proper).items() if d.year == year}
    assert rests == want
    for d in rests:
        assert d.weekday() != 6  # 振替休日も国民の休日も日曜には来ない


@LAWFUL
@given(DAY)
def test_today_and_the_next_holiday_agree_with_the_year(day):
    """今日の名前はその年の表どおり。次の祝日は今日より後のいちばん近い国民の祝日で（年をまたぐ）、振替休日と国民の休日は
    祝日と呼ばないので選ばない（見直しの指摘・12/21）。"""
    year = h.holidays(day.year)
    assert h.holiday_of(day) == year.get(day, "")
    nxt, name = h.next_holiday(day)
    both = _proper({**year, **h.holidays(day.year + 1)})
    after = sorted(d for d in both if d > day)
    assert nxt == after[0] and name == both[nxt]
    assert name not in RESTS


def test_the_calendar_line_does_not_call_a_substitute_day_the_next_holiday():
    """言い方の約束：2026 年 5 月 5 日の暦の行は、振替休日（5 月 6 日）を「次の祝日」と言わず、海の日（7 月 20 日）を言う。"""
    from familiar_agent.core.season_env import calendar_line

    line = calendar_line(date(2026, 5, 5))
    assert "次の祝日は7/20（月）海の日" in line
    assert "振替休日" not in line


def test_the_golden_week_substitute_skips_the_following_holidays():
    """境目：5 月 3 日が日曜なら、4 日と 5 日は祝日なので、振替休日は 6 日（2026 年）。"""
    days = h.holidays(2026)
    assert date(2026, 5, 3).weekday() == 6
    assert days[date(2026, 5, 6)] == "振替休日"
    assert days[date(2026, 5, 4)] == "みどりの日"
