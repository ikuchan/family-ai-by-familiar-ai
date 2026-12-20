"""家族の年齢と学年が、設計文書の約束を守るか（出-eo 第 20 段・`設計方針_守るべき振る舞いの検証` §4.23）。

law は `設計方針_家族のいまの様子` §3（年齢と学年は毎回数える）から起こす。学年は、文書が引く日本の学校の区切り（満 6 歳に達した日の
翌日以後の最初の 4 月 1 日に小学 1 年に入る。満年齢は誕生日の前日に達する）を、そのまま模型に書く。コードの式（4 月 2 日で区切る）とは
別の道で数えるので、2 つが同じ答えになることを確かめる。

本物の数え方（`core/family_age.age_on`・`grade_on`・`parse_birthday`・`ages_lines`）に、生成した誕生日と今日の日付（うるう日を含む）を流す。

範囲の外：枠の置き場所（`build_context`）、`FAMILY.md` の読み取り（`core/parsing`）、いまの様子の書き直し（§4・`tests/test_rest_family_now.py`）。
"""

from __future__ import annotations

from datetime import date, timedelta

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from familiar_agent.core import family_age as fa

LAWFUL = settings(
    max_examples=300,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)

BORN = st.one_of(
    st.dates(min_value=date(1950, 1, 1), max_value=date(2026, 12, 31)),
    # 学年の境目（4 月 1 日・4 月 2 日）と、うるう日を多めに
    st.builds(
        date,
        st.integers(min_value=2000, max_value=2024),
        st.just(4),
        st.sampled_from([1, 2]),
    ),
    st.sampled_from([date(2008, 2, 29), date(2012, 2, 29), date(2016, 2, 29), date(2020, 2, 29)]),
)
TODAY = st.one_of(
    st.dates(min_value=date(2026, 1, 1), max_value=date(2040, 12, 31)),
    st.builds(
        date,
        st.integers(min_value=2026, max_value=2040),
        st.sampled_from([2, 3, 4]),
        st.sampled_from([1, 2, 28]),
    ),
)


def _anniversary(born: date, year: int) -> date:
    """その年の誕生日。2 月 29 日生まれは、うるう年でなければ 3 月 1 日に 1 つ上がる（誕生日に 1 つ上がる・その日が無い年）。"""
    try:
        return born.replace(year=year)
    except ValueError:
        return date(year, 3, 1)


def _age(born: date, today: date) -> int:
    """文書の満年齢：誕生日に 1 つ上がる。過ぎた誕生日の数を数える。"""
    return sum(1 for y in range(born.year + 1, today.year + 1) if _anniversary(born, y) <= today)


def _grade_number(born: date, today: date) -> int:
    """学校教育法の区切り：満 6 歳に達した日（6 回目の誕生日の前日）の翌日以後の、最初の学年の初め（4 月 1 日）に小学 1 年に入る。"""
    sixth = (
        born.replace(year=born.year + 6)
        if not (born.month == 2 and born.day == 29)
        else date(born.year + 6, 3, 1)
    )
    after = sixth  # 前日に達するので、その翌日は 6 回目の誕生日そのもの
    entry = date(after.year, 4, 1)
    if entry < after:
        entry = date(after.year + 1, 4, 1)
    school_year = today.year if today >= date(today.year, 4, 1) else today.year - 1
    return school_year - entry.year + 1


def _grade(born: date, today: date) -> "str | None":
    n = _grade_number(born, today)
    if 1 <= n <= 6:
        return f"小学 {n} 年"
    if 7 <= n <= 9:
        return f"中学 {n - 6} 年"
    if 10 <= n <= 12:
        return f"高校 {n - 9} 年"
    return None  # 未就学と高校の後は添えない


@LAWFUL
@given(BORN, TODAY)
def test_the_age_goes_up_on_the_birthday(born, today):
    """§3：満年齢で、誕生日に 1 つ上がる。"""
    if born > today:
        return
    assert fa.age_on(born, today) == _age(born, today)


@LAWFUL
@given(BORN, TODAY)
def test_the_grade_follows_the_japanese_school_year(born, today):
    """§3：4 月 2 日生まれから翌年 4 月 1 日生まれまでが同じ学年で、年度は 4 月 1 日に始まる。小学 1 年から高校 3 年だけを添える。"""
    if born > today:
        return
    assert fa.grade_on(born, today) == _grade(born, today)


def test_april_first_and_second_are_in_different_grades():
    """§3 の境目：4 月 1 日生まれは上の学年、4 月 2 日生まれは下の学年。年度の初めの 4 月 1 日に学年が上がる。"""
    assert fa.grade_on(date(2020, 4, 1), date(2026, 4, 1)) == "小学 1 年"
    assert fa.grade_on(date(2020, 4, 2), date(2026, 4, 1)) is None
    assert fa.grade_on(date(2020, 4, 2), date(2027, 4, 1)) == "小学 1 年"
    assert fa.grade_on(date(2020, 4, 1), date(2026, 3, 31)) is None


def test_a_leap_day_birthday_goes_up_on_march_first_in_other_years():
    """境目の扱い：2 月 29 日生まれは、うるう年でない年は 3 月 1 日に 1 つ上がる（2 月 28 日はまだ）。"""
    born = date(2016, 2, 29)
    assert fa.age_on(born, date(2027, 2, 28)) == 10
    assert fa.age_on(born, date(2027, 3, 1)) == 11
    assert fa.age_on(born, date(2028, 2, 29)) == 12


DAY = st.dates(min_value=date(1950, 1, 1), max_value=date(2026, 12, 31))


@LAWFUL
@given(DAY)
def test_both_ways_of_writing_a_birthday_are_read_and_templates_are_not(born):
    """§3：「1980 年 3 月 4 日」と「1980-03-04」を読む。雛形の括弧書きは読まない。"""
    assert fa.parse_birthday(f"{born.year} 年 {born.month} 月 {born.day} 日") == born
    assert fa.parse_birthday(f"{born.year}年{born.month}月{born.day}日") == born
    assert fa.parse_birthday(born.isoformat()) == born
    assert fa.parse_birthday(f"（{born.year} 年 {born.month} 月 {born.day} 日）") is None
    assert fa.parse_birthday("（誕生日を書く）") is None


def test_impossible_dates_and_future_birthdays_add_nothing():
    """§3：読めない誕生日（ありえない日）と、まだ来ていない誕生日の人には何も添えない。"""
    assert fa.parse_birthday("2019 年 2 月 30 日") is None
    family = "## たろう\n\n- **名前**：太郎\n- **呼び方**：たろう\n- **誕生日**：2030-01-01\n"
    assert fa.ages_lines(family, date(2026, 12, 21)) == []


def test_the_line_names_the_age_and_then_the_grade():
    """§3 の行の形：呼び方の先頭で「パパ：46 歳」「さぶろう：12 歳・小学 6 年」。"""
    today = date(2026, 12, 21)
    born = today - timedelta(days=365 * 12 + 3 + 30)
    family = f"## さぶろう\n\n- **名前**：三郎\n- **呼び方**：さぶろう\n- **誕生日**：{born.isoformat()}\n"
    (line,) = fa.ages_lines(family, today)
    assert line == f"さぶろう：{_age(born, today)} 歳・{_grade(born, today)}"
