"""天気の読み取りと返りが、設計文書の約束を守るか（出-eo 第 19 段・`設計方針_守るべき振る舞いの検証` §4.22）。

law は `設計方針_天気` の決定 (9)（明後日から先は週の予報も読む）と §3.1（ウェザーニュースの週の欄の日付の読み方）、§3.2（片方が
読めなければそう書き、2 つとも読めなければ失敗）から起こす。

本物のウェザーニュースの週の欄の読み（`core/weather_sources.wn_week`）に、生成した週の欄（日、曜日、絵の番号、気温、雨の確率、過ぎた日）
と今日の日付を流し、文書の文から書いた模型と比べる。返りの文（`summary`）と道具（`WeatherTool.call`）は、生成した日の並びと、読めた・
読めなかったの組み合わせで確かめる。天気の言葉は、文書が「予報のページから写した表」とする `JMA_SKY` を表のまま使う。ページは作り物である。

範囲の外：気象庁の地域の引き方と週の地域の選び方、ページの今日と明日の欄の読み取り（`tests/test_weather_is_read_from_two_sources.py`）、
家の外に居る人の地点（決定 (8)）、悪いほうで言う、40% の言い方（決定 (4)・(5)・スキルの md が主LLM に書く）。
"""

from __future__ import annotations

import asyncio
from datetime import date, timedelta

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from familiar_agent.core import weather_sources as ws
from familiar_agent.tools.weather import WeatherTool

LAWFUL = settings(
    max_examples=300,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)

WEEKDAYS = "月火水木金土日"
#: 表にある番号と、表に無い番号。
KNOWN = ["100", "200", "302", "315"]
UNKNOWN = ["999", "550"]


def _wk(day, dow, icon, high, low, rain, past=False) -> str:
    cls = "wxweek_content past" if past else "wxweek_content"
    return (
        f'<ul class="{cls}"> <li class="date "> <p class="day">{day}</p> <p class="dow">({dow})</p> </li> '
        f'<li class="weather"> <figure> <img src="//x.example/onebox/img/wxicon/{icon}.png" alt=""> </figure> </li> '
        f'<li class="high"> <p>{high}<span>℃</span></p> </li> <li class="low"> <p>{low}<span>℃</span></p> </li> '
        f'<li class="rain"> <p>{rain}<span>%</span></p> </li> </ul> '
    )


TODAY = st.dates(min_value=date(2026, 1, 1), max_value=date(2028, 12, 31))
BLOCK = st.fixed_dictionaries(
    {
        "offset": st.integers(min_value=-3, max_value=16),
        "dow": st.sampled_from(["正しい", "ずれた", "祝"]),
        "icon": st.sampled_from(KNOWN + UNKNOWN),
        "high": st.integers(min_value=-5, max_value=35),
        "low": st.integers(min_value=-10, max_value=25),
        "rain": st.sampled_from([0, 10, 40, 90]),
        "past": st.booleans(),
    }
)


def _page(today: date, blocks: list) -> str:
    out = []
    for b in blocks:
        real = today + timedelta(days=b["offset"])
        dow = {
            "正しい": WEEKDAYS[real.weekday()],
            "ずれた": WEEKDAYS[(real.weekday() + 1) % 7],
            "祝": "祝",
        }[b["dow"]]
        out.append(_wk(real.day, dow, b["icon"], b["high"], b["low"], b["rain"], past=b["past"]))
    return "<html>" + "".join(out) + "</html>"


def _model(today: date, blocks: list) -> "list[ws.Day]":
    """文書の文から書いた模型（§3.1・決定 (9)）。"""
    out = []
    for b in blocks:
        if b["past"]:
            continue  # 過ぎた日の欄は読まない
        real = today + timedelta(days=b["offset"])
        d = real.day
        # 日付は「日」しか無いので、今日の日より小さい日は来月とする
        y, m = today.year, today.month
        if d < today.day:
            y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        try:
            day = date(y, m, d)
        except ValueError:
            continue  # ありえない日は落とす
        shown = {
            "正しい": WEEKDAYS[real.weekday()],
            "ずれた": WEEKDAYS[(real.weekday() + 1) % 7],
        }.get(b["dow"])
        if shown is not None and WEEKDAYS[day.weekday()] != shown:
            continue  # 曜日が合わなければ取り違えと見て落とす（曜日でない欄は確かめない）
        ahead = (day - today).days
        if ahead < 2:
            continue  # 明後日より先だけ
        stamp = f"{day.month}月{day.day}日"
        youbi = WEEKDAYS[day.weekday()]
        label = f"明後日（{stamp}・{youbi}）" if ahead == 2 else f"{stamp}（{youbi}）"
        out.append(
            ws.Day(
                label,
                ws.JMA_SKY.get(b["icon"], ""),
                str(b["high"]),
                str(b["low"]),
                (("一日", str(b["rain"])),),
            )
        )
    return out


@LAWFUL
@given(TODAY, st.lists(BLOCK, max_size=10))
def test_the_week_column_keeps_only_days_after_tomorrow_with_matching_weekdays(today, blocks):
    """決定 (9)・§3.1：過ぎた日の欄は読まない。日は今日の日より小さければ来月。曜日が合わない日は落とし、曜日でない欄
    （祝日など）は確かめない。明後日より先の日だけを返す。表に無い絵の番号の日は、天気を空にして気温と雨の確率を残す。"""
    assert ws.wn_week(_page(today, blocks), today) == _model(today, blocks)


def test_the_week_crosses_the_year_end():
    """§3.1 の境目：12 月 30 日に読む「1 日（金）」は翌年 1 月 1 日で、明後日になる。"""
    today = date(2026, 12, 30)
    days = ws.wn_week(
        _page(
            today, [dict(offset=2, dow="正しい", icon="100", high=5, low=0, rain=10, past=False)]
        ),
        today,
    )
    assert [d.label for d in days] == ["明後日（1月1日・金）"]


# ---- §3.2：返りの文と、読めなかったとき ------------------------------------------------------------------------

DAY = st.builds(
    ws.Day,
    label=st.sampled_from(["今日", "明日", "明後日（12月9日・水）"]),
    sky=st.sampled_from(["", "晴", "くもり 時々 雨"]),
    high=st.sampled_from(["", "14"]),
    low=st.sampled_from(["", "-2"]),
    rain=st.lists(
        st.tuples(
            st.sampled_from(["0〜6時", "午後", "一日"]), st.sampled_from(["", "-", "--", "40", "0"])
        ),
        max_size=3,
    ).map(tuple),
)


@LAWFUL
@given(st.lists(DAY, max_size=4), st.lists(DAY, max_size=4))
def test_the_answer_names_each_source_and_says_which_could_not_be_read(jdays, wdays):
    """§3.2：返りは気象庁とウェザーニュースを並べ、日が 1 つも無い予報元は「読めなかった」と書く。日は 1 行ずつで、読めない
    雨の確率（空、-、--）は書かない。"""
    text = ws.summary(("11時", jdays), wdays)
    lines = text.split("\n")
    assert lines[0] == ("気象庁（11時発表）" if jdays else "気象庁：読めなかった")
    j = 1 + len(jdays)
    assert lines[j] == ("ウェザーニュース" if wdays else "ウェザーニュース：読めなかった")
    assert len(lines) == 2 + len(jdays) + len(wdays)
    for line, d in zip(lines[1:j] + lines[j + 1 :], jdays + wdays):
        assert line.startswith(f"  {d.label}：")
        for _t, p in d.rain:
            if p in ("", "-", "--"):
                assert f" {p}%" not in line
            else:
                assert f" {p}%" in line


def _tool(jma_ok: bool, wn_ok: bool) -> WeatherTool:
    tool = WeatherTool(
        me_md=lambda: (
            "## 住んでいるところ\n天気のページ：https://weather.yahoo.co.jp/weather/jp/9/9900/9901.html\n"
        )
    )

    async def area(city, away):  # 本物の気象庁を読みに行かせない
        return None

    async def jma(place, away=None):
        return ("11時", [ws.Day("今日", "晴")]) if jma_ok else ("", [])

    async def wn(city, away=None):
        return [ws.Day("今日", "晴れ")] if wn_ok else []

    async def long(term, name, place, away=None):
        return [f"  {name}：読めなかった"]

    tool._area = area  # type: ignore[method-assign]
    tool._long = long  # type: ignore[method-assign]
    tool._jma = jma  # type: ignore[method-assign]
    tool._wn = wn  # type: ignore[method-assign]
    return tool


def test_the_tool_fails_only_when_neither_source_could_be_read():
    """§3.2：片方が読めなければ、読めたほうを返す（失敗にしない）。2 つとも読めなければ失敗で、古い答えを作らない。"""
    for jma_ok in (True, False):
        for wn_ok in (True, False):
            text, ok = asyncio.run(_tool(jma_ok, wn_ok).call())
            assert ok is (jma_ok or wn_ok), (jma_ok, wn_ok)
            if not ok:
                assert "晴" not in text
