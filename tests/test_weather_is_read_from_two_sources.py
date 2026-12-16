"""天気を気象庁とウェザーニュースの 2 つから取る（知-bx・2026-12-07・本人の決定 A・`設計方針_天気`）。

12/07 07:24 に、人の問いを検索で調べ、古い抜粋をもとに雨の日を晴れと伝えた。天気は検索に任せず、2 つの予報元を機械が読んで並べる。
試験の予報は作り物で、地点も架空のコード（地名を書かない）。
"""

from __future__ import annotations

import asyncio
from datetime import date

from familiar_agent.core import weather_sources as ws
from familiar_agent.core.device_place import Town
from familiar_agent.tools.weather import WeatherTool

TODAY = date(2026, 12, 7)
ME = "## 住んでいるところ\n天気のページ：https://weather.yahoo.co.jp/weather/jp/9/9900/9901.html\n"
AREAS = {
    "class20s": {"0990100": {"parent": "099011"}},
    "class15s": {"099011": {"parent": "099010"}},
    "class10s": {"099010": {"parent": "099000"}},
}
FORECAST = [
    {
        "reportDatetime": "2026-12-07T11:00:00+09:00",
        "timeSeries": [
            {
                "timeDefines": ["2026-12-07T11:00:00+09:00", "2026-12-08T00:00:00+09:00"],
                "areas": [
                    {"area": {"code": "099020"}, "weathers": ["晴れ", "晴れ"]},
                    {"area": {"code": "099010"}, "weathers": ["くもり　時々　雨", "雨"]},
                ],
            },
            {
                "timeDefines": [
                    "2026-12-07T12:00:00+09:00",
                    "2026-12-07T18:00:00+09:00",
                    "2026-12-08T00:00:00+09:00",
                ],
                "areas": [
                    {"area": {"code": "099020"}, "pops": ["0", "0", "0"]},
                    {"area": {"code": "099010"}, "pops": ["40", "60", "80"]},
                ],
            },
            {
                "timeDefines": [
                    "2026-12-07T09:00:00+09:00",
                    "2026-12-07T00:00:00+09:00",
                    "2026-12-08T00:00:00+09:00",
                    "2026-12-08T09:00:00+09:00",
                ],
                "areas": [
                    {"area": {"code": "1"}, "temps": ["20", "20", "5", "21"]},
                    {"area": {"code": "2"}, "temps": ["14", "14", "11", "19"]},
                ],
            },
        ],
    }
]


def _card(day: str, sky: str, high: str, low: str, pops: "tuple[str, str]") -> str:
    return f"""<div class="card"><h3 class="">{day}の天気
      <span>12月7日 (月)</span></h3>
      <div class="wx1day_content"><div class="info"><p class="status pc">{sky}</p>
      <dl class="temp"><div class="high"><dt>最高</dt><dd>{high}℃<span>[-7]</span></dd></div>
      <div class="low"><dt>最低</dt><dd>{low}℃<span>[+2]</span></dd></div></dl></div></div>
      <table class="precipitation"><thead><tr><th><span>時間</span></th>
      <td><span>午前</span></td><td><span>午後</span></td></tr></thead>
      <tbody><tr><th><span class="pc">降水確率</span></th>
      <td><span>{pops[0]}<span class="unit">%</span></span></td>
      <td><span>{pops[1]}<span class="unit">%</span></span></td></tr></tbody></table></div>"""


PAST = '<div class="card past"><h3 class="sat"><span>12月5日 (土)</span></h3><p class="status pc">晴れ</p></div>'
PAGE = (
    PAST
    + _card("今日", "くもり時々雨", "13", "11", ("-", "80"))
    + _card("明日", "雨", "20", "10", ("90", "80"))
)


def test_the_city_comes_from_the_weather_page_in_me_md():
    assert ws.city_code_of(ME) == "09901"
    assert ws.city_code_of("天気のページは無い") == ""
    # **反証の側**：地域のページ（市区町村の欄が無い）は市区町村と読まない
    assert ws.city_code_of("天気のページ：https://weather.yahoo.co.jp/weather/jp/9/9900.html") == ""


def test_the_jma_area_is_found_from_the_city():
    assert ws.jma_area_of(AREAS, "09901") == ws.Area(office="099000", class10="099010")
    assert ws.jma_area_of(AREAS, "12345") is None  # **反証の側**：一覧に無い地点は引けない


def test_jma_today_and_tomorrow_for_the_area():
    issued, days = ws.jma_days(FORECAST, ws.Area("099000", "099010"), TODAY)
    assert issued == "11時"
    assert [d.label for d in days] == ["今日", "明日"]
    assert days[0].sky == "くもり 時々 雨"  # 全角の空白は半角 1 つにする（区切りを残す）
    assert (days[0].high, days[0].low) == ("14", "")  # 今日の最低は朝の発表のあと入らない
    assert (days[1].high, days[1].low) == ("19", "11")
    assert days[0].rain == (("12〜18時", "40"), ("18〜24時", "60"))


def test_weathernews_today_and_tomorrow_skip_past_days():
    days = ws.wn_days(PAGE)
    assert [(d.label, d.sky, d.high, d.low) for d in days] == [
        ("今日", "くもり時々雨", "13", "11"),
        ("明日", "雨", "20", "10"),
    ]
    assert days[1].rain == (("午前", "90"), ("午後", "80"))


def test_the_summary_names_both_sources_and_drops_unknown_rain():
    text = ws.summary(
        ("11時", ws.jma_days(FORECAST, ws.Area("099000", "099010"), TODAY)[1]), ws.wn_days(PAGE)
    )
    assert "気象庁（11時発表）" in text and "ウェザーニュース" in text
    assert "今日：くもり時々雨、最高13℃・最低11℃、雨の確率 午後 80%" in text
    assert "午前 -" not in text


def _tool(*, me=ME, areas=AREAS, forecast=FORECAST, page=PAGE, fail=()):
    async def fetch_json(url):
        if "jma" in fail:
            raise OSError("つながらない")
        return areas if url == ws.JMA_AREA_URL else forecast

    async def fetch_text(url):
        if "wn" in fail:
            raise OSError("つながらない")
        assert url == ws.WN_URL.format(city="09901")
        return page

    return WeatherTool(
        me_md=lambda: me, today=lambda: TODAY, fetch_json=fetch_json, fetch_text=fetch_text
    )


def test_the_tool_returns_both_sources():
    text, ok = asyncio.run(_tool().call())
    assert ok and "気象庁（11時発表）" in text and "ウェザーニュース\n" in text


def test_one_source_down_still_answers_and_says_so():
    text, ok = asyncio.run(_tool(fail=("wn",)).call())
    assert ok and "ウェザーニュース：読めなかった" in text and "気象庁（11時発表）" in text


def test_both_down_is_a_failure():
    """**反証の側**：2 つとも読めなければ失敗として返す（古い答えを作らない）。"""
    _text, ok = asyncio.run(_tool(fail=("wn", "jma")).call())
    assert not ok


def test_no_weather_page_in_me_md_is_a_failure_and_not_offered():
    text, ok = asyncio.run(_tool(me="").call())
    assert not ok and "ME.md" in text
    assert _tool(me="").get_tool_definitions() == []  # 必ず失敗する道具は載せない
    assert [d["name"] for d in _tool().get_tool_definitions()] == ["get_weather"]


def test_the_arbiter_offers_weather_when_research_is_meant():
    from familiar_agent.core import utterance_meaning as um

    assert "get_weather" in um.ACTIONS_BY_MEANING["research"]
    # ループが候補に載せたとき（器があるとき）だけ並ぶ
    offered = um.fanout_questions(music=False, camera=False, family=[], tools={"get_weather"})
    assert "get_weather" in offered["action_research"]["criteria"]
    hidden = um.fanout_questions(music=False, camera=False, family=[], tools=set())
    assert "get_weather" not in hidden["action_research"]["criteria"]
    assert "天気" not in um.ACTIONS["search_deferred"]  # 天気は検索に任せない


def test_the_main_llm_can_call_it_and_its_result_is_research():
    from familiar_agent.core.completion_kind import is_research
    from familiar_agent.loop import actions

    assert "get_weather" in actions._FULL_ACTIONS and "get_weather" in actions._LOOKUP_ACTIONS
    assert actions._query_label("get_weather", {}) == "天気予報を見る"
    assert is_research("get_weather")


def test_the_arbiter_runs_the_weather_tool_not_recall():
    """**見直しの指摘**：調停が `get_weather` を選んでも、許した動作の表に無く、思い出す（recall）に置き換えていた。"""
    from unittest.mock import AsyncMock, MagicMock

    from familiar_agent.backends.jev import JevAnswer
    from tests._arbiter_fakes import decide, writer_says

    jev = MagicMock()
    jev.available = True
    answers = {
        "meaning": {"choice": "research", "confidence": 0.9, "probabilities": {"research": 0.9}},
        "action_research": {
            "choice": "get_weather",
            "confidence": 1.0,
            "probabilities": {"get_weather": 1.0},
        },
    }
    jev.ask = AsyncMock(return_value=JevAnswer(ok=True, answers=answers))
    d = asyncio.run(
        decide(
            jev=jev,
            writer=writer_says({}),
            utterance="今日の天気は？",
            origin="発話",
            extra_actions=("get_weather",),
        )
    )
    assert (d.branch, d.action, d.query) == ("action", "get_weather", "天気予報を見る")


def test_the_loop_offers_the_weather_tool_to_the_arbiter():
    from familiar_agent.loop.event_loop import InformationProcessing
    from tests.test_event_loop import _agent

    ip = InformationProcessing(_agent(stream_returns=[]))
    ip._agent._weather_tool = _tool()
    assert "get_weather" in ip._extra_actions()
    ip._agent._weather_tool = None
    assert "get_weather" not in ip._extra_actions()
    ip._agent._weather_tool = _tool(me="")  # **反証の側**：地点が分からなければ載せない
    assert "get_weather" not in ip._extra_actions()  # **反証の側**：器が無ければ載せない


def _loop_runs(tool):
    from familiar_agent.loop.event_loop import InformationProcessing, Lookup
    from tests.test_event_loop import _agent

    ip = InformationProcessing(_agent(stream_returns=[]))
    ip._agent._weather_tool = tool

    async def go():
        ip._req.lookups.append(
            Lookup(index=1, action="get_weather", query="天気予報を見る", generation=0)
        )
        await ip._run_lookup_body("get_weather", {}, "天気予報を見る", None, 1)
        t = ip._triggers.get_nowait()
        await ip.close()
        return t

    return asyncio.run(go())


def test_the_loop_runs_the_tool_and_returns_a_completion():
    """**見直しの指摘（相談役）**：ループが道具を呼び、結果を完了として積む。"""
    t = _loop_runs(_tool())
    assert (t.kind, t.failed) == ("完了", False) and "気象庁（11時発表）" in t.result


def test_the_loop_reports_a_failure_when_both_sources_are_down():
    t = _loop_runs(_tool(fail=("wn", "jma")))
    assert (t.kind, t.failed) == ("完了", True)


# ── 端末から話しているときは、聞いている人がいま居る場所の天気（2026-12-13 本人「はい」）──────────────────

AWAY = "09901"  # 試験の地域の一覧にある地点を、端末の居場所として渡す（家の ME.md とは別の名前で確かめる）


def test_an_away_city_is_read_and_named_as_not_home():
    text, ok = asyncio.run(_tool(me="").call(town=Town(AWAY, "架空県架空市")))
    assert ok and "気象庁（11時発表）" in text
    # どこの天気かを頭に書く（道具の説明は「家のあたり」なので、書かなければ家の天気と読まれる）
    assert (
        text.splitlines()[0]
        == "【地点】聞いている人がいま居る「架空県架空市」のあたり（家ではない）"
    )


def test_home_weather_has_no_away_label():
    text, ok = asyncio.run(_tool().call())
    assert ok and "【地点】" not in text


def _spy():
    seen: list = []

    class Spy:
        async def call(self, **kw):
            seen.append(kw)
            return "晴れ", True

    return Spy(), seen


def test_the_loop_reads_the_weather_where_the_device_listener_is():
    from familiar_agent.core.device_place import where

    tool, seen = _spy()
    place = where(in_car=True, town=Town(AWAY, "架空県架空市"))

    from familiar_agent.loop.event_loop import InformationProcessing, Lookup
    from tests.test_event_loop import _agent

    def run(device: str):
        ip = InformationProcessing(_agent(stream_returns=[]))
        ip._agent._weather_tool = tool
        ip._req.device, ip._req.place = device, place

        async def go():
            ip._req.lookups.append(
                Lookup(index=1, action="get_weather", query="天気予報を見る", generation=0)
            )
            await ip._run_lookup_body("get_weather", {}, "天気予報を見る", None, 1)
            await ip.close()

        asyncio.run(go())

    run("tablet-1")
    run("")  # 家の求めは、居場所が残っていても家の天気
    assert seen == [{"town": Town(AWAY, "架空県架空市")}, {}]


def test_a_ward_or_split_town_finds_its_jma_area():
    """国土地理院のコードは政令市の区まで細かいが、気象庁の一覧は市（北部・南部など）で持つ（見直しの指摘・2026-12-13）。"""
    areas = {
        "class20s": {
            "9910011": {"name": "架空市北部", "parent": "099011"},
            "9920001": {"name": "架空町東", "parent": "099011"},
        },
        "class15s": {"099011": {"parent": "099010"}},
        "class10s": {"099010": {"parent": "099000"}},
    }
    want = ws.Area(office="099000", class10="099010")
    assert (
        ws.jma_area_of(areas, "99104", "99100") == want
    )  # 政令市の区は親の市のコードで（北部の行の頭）
    assert ws.jma_area_of(areas, "99200") == want  # 分かれた町はコードの頭で
    assert ws.jma_area_of(areas, "99104") is None  # 親が無ければ引かない（名前では突き合わせない）
    assert ws.jma_area_of(areas, "99300", "99400") is None


def test_the_home_city_from_a_device_is_home_weather():
    """端末の人が家に居れば、家の天気として返す（「家ではない」と書かない・見直しの指摘）。"""
    text, ok = asyncio.run(_tool().call(town=Town("09901", "架空県架空市")))
    assert ok and "【地点】" not in text
    # 家が政令市（市のコード）で、端末の人がその区に居るときも家（国土地理院は区のコードを返す）
    text, ok = asyncio.run(_tool().call(town=Town("09904", "架空県架空市中区", "09901")))
    assert ok and "【地点】" not in text


def test_an_away_failure_does_not_log_where_it_was(caplog):
    import logging

    async def broken(url):
        raise OSError(f"つながらない {url}")  # 外の口の誤りの文は、送った URL（地点のコード）を含む

    caplog.set_level(logging.WARNING)
    tool = WeatherTool(me_md=lambda: "", today=lambda: TODAY, fetch_json=broken, fetch_text=broken)
    _text, ok = asyncio.run(tool.call(town=Town("09901", "架空県架空市")))
    assert not ok and "09901" not in caplog.text and "OSError" in caplog.text


def test_a_city_split_across_two_areas_is_not_guessed():
    """コードの頭が同じ行が、別の一次細分区域にまたがるなら、最初の行で決めない（東部と西部を取り違える・見直しの指摘）。"""
    areas = {
        "class20s": {
            "9910001": {"name": "架空市東部", "parent": "099011"},
            "9910002": {"name": "架空市西部", "parent": "099021"},
        },
        "class15s": {"099011": {"parent": "099010"}, "099021": {"parent": "099020"}},
        "class10s": {"099010": {"parent": "099000"}, "099020": {"parent": "099000"}},
    }
    assert ws.jma_area_of(areas, "99104", "99100") is None


# ── 知-cb（2026-12-16）：週末を聞かれて答えられなかった。気象庁の週の予報（明後日から 1 週間先まで）も読む ──

WEEK = {
    "reportDatetime": "2026-12-07T11:00:00+09:00",
    "timeSeries": [
        {
            "timeDefines": [f"2026-12-{d:02d}T00:00:00+09:00" for d in (8, 9, 10, 11)],
            "areas": [
                {
                    "area": {"code": "099010"},
                    "weatherCodes": ["203", "100", "207", "999"],
                    "pops": ["", "10", "60", "30"],
                }
            ],
        },
        {
            "timeDefines": [f"2026-12-{d:02d}T00:00:00+09:00" for d in (8, 9, 10, 11)],
            "areas": [
                {
                    "area": {"code": "1"},
                    "tempsMin": ["", "4", "2", "1"],
                    "tempsMax": ["", "16", "7", "8"],
                }
            ],
        },
    ],
}
FORECAST_WEEK = FORECAST + [WEEK]


def test_jma_week_reads_the_days_after_tomorrow():
    days = ws.jma_week(FORECAST_WEEK, ws.Area("099000", "099010"), TODAY)
    # 明日（12/8）は細かい予報にあるので週の予報からは読まない。天気は気象庁のコードを短い言葉にする
    assert [(d.label, d.sky, d.high, d.low, d.rain) for d in days] == [
        ("明後日（12月9日・水）", "晴", "16", "4", (("一日", "10"),)),
        ("12月10日（木）", "曇時々雨か雪", "7", "2", (("一日", "60"),)),
    ]
    # **反証の側**：知らないコードの日（12/11）は、天気を作らずに落とす


def test_jma_week_is_empty_without_the_week_part():
    assert ws.jma_week(FORECAST, ws.Area("099000", "099010"), TODAY) == []


def test_jma_week_does_not_guess_among_several_week_areas():
    two = {
        **WEEK,
        "timeSeries": [
            {
                **WEEK["timeSeries"][0],
                "areas": [
                    {**WEEK["timeSeries"][0]["areas"][0], "area": {"code": "099050"}},
                    {**WEEK["timeSeries"][0]["areas"][0], "area": {"code": "099060"}},
                ],
            },
            WEEK["timeSeries"][1],
        ],
    }
    # 週の地域が 2 つ以上あって、家の一次細分区域と同じコードが無ければ、どちらとも決めない
    assert ws.jma_week(FORECAST + [two], ws.Area("099000", "099010"), TODAY) == []


def test_the_tool_returns_the_week_after_tomorrow():
    text, ok = asyncio.run(_tool(forecast=FORECAST_WEEK).call())
    assert ok
    assert "明後日（12月9日・水）：晴、最高16℃・最低4℃" in text
    assert "12月10日（木）：曇時々雨か雪、最高7℃・最低2℃、雨の確率 一日 60%" in text


def test_jma_week_reads_a_grouped_week_area_when_it_is_the_only_one():
    # 鹿児島の形：週の地域が、まとめた地域（区域のどれでもないコード）と、ほかの区域と同じコードの 2 つ
    grouped = {
        **WEEK,
        "timeSeries": [
            {
                **WEEK["timeSeries"][0],
                "areas": [
                    {**WEEK["timeSeries"][0]["areas"][0], "area": {"code": "099100"}},
                    {
                        **WEEK["timeSeries"][0]["areas"][0],
                        "area": {"code": "099020"},
                        "weatherCodes": ["300"] * 4,
                    },
                ],
            },
            {**WEEK["timeSeries"][1], "areas": [WEEK["timeSeries"][1]["areas"][0]] * 2},
        ],
    }
    days = ws.jma_week(FORECAST + [grouped], ws.Area("099000", "099010"), TODAY)
    assert [d.sky for d in days] == [
        "晴",
        "曇時々雨か雪",
    ]  # まとめた地域を読み、099020（別の区域）の雨を読まない


def test_an_unknown_week_code_is_dropped_and_logged(caplog):
    with caplog.at_level("WARNING"):
        days = ws.jma_week(FORECAST_WEEK, ws.Area("099000", "099010"), TODAY)
    assert "12月11日" not in " ".join(d.label for d in days)
    assert "コード 999" in caplog.text


# ウェザーニュースの週の欄（2026-12-16 本人「明後日より先が気象庁だけは困る。一つだけならウェザーニュース」）。
# 天気は絵の番号だけで、番号は気象庁の天気のコードと同じ言葉（今日と明日の欄の言葉と、くもり 200・雨時々止む 302 で一致を確かめた）。


def _wk(day, dow, icon, high, low, rain, past=False):
    cls = "wxweek_content past" if past else "wxweek_content"
    return (
        f'<ul id="wx__week{day}" class="{cls}"> <li class="date "> <p class="day">{day}</p> '
        f'<p class="dow">({dow})</p> </li> <li class="weather"> <figure> '
        f'<img class="wx__icon" src="//gvs.example/onebox/img/wxicon/{icon}.png" width="152" '
        f'height="112" alt=""> </figure> </li> <li class="high"> <p>{high}<span>℃</span></p> </li> '
        f'<li class="low"> <p>{low}<span>℃</span></p> </li> <li class="rain"> <p>{rain}<span>%</span></p> '
        "</li> </ul> "
    )


WN_WEEK = (
    _wk(6, "日", "203", "14", "8", "60", past=True)
    + _wk(7, "月", "200", "13", "11", "40")
    + _wk(8, "火", "302", "20", "10", "80")
    + _wk(9, "水", "100", "17", "7", "20")
    + _wk(10, "木", "315", "5", "1", "90")
    + _wk(11, "金", "999", "6", "0", "60")
)


def test_wn_week_reads_the_days_after_tomorrow():
    days = ws.wn_week(PAGE + WN_WEEK, TODAY)
    assert [d.label for d in days] == ["明後日（12月9日・水）", "12月10日（木）", "12月11日（金）"]
    assert days[0] == ws.Day("明後日（12月9日・水）", "晴", "17", "7", (("一日", "20"),))
    assert days[1].sky == "雨後雪"


def test_wn_week_crosses_the_month_and_drops_a_wrong_weekday():
    page = (
        _wk(30, "水", "200", "8", "1", "10")
        + _wk(1, "金", "100", "9", "0", "10")
        + _wk(2, "月", "100", "9", "0", "10")
    )
    days = ws.wn_week(page, date(2026, 12, 28))
    # 1 月 1 日は金曜。2 日は土曜なのに月曜と書いてあるので、日を取り違えていると見て落とす
    assert [d.label for d in days] == ["明後日（12月30日・水）", "1月1日（金）"]


def test_wn_week_keeps_the_temperatures_of_an_unknown_icon_and_logs_it(caplog):
    with caplog.at_level("WARNING"):
        days = ws.wn_week(PAGE + WN_WEEK, TODAY)
    assert days[-1] == ws.Day("12月11日（金）", "", "6", "0", (("一日", "60"),))
    assert ws._line(days[-1]) == "12月11日（金）：最高6℃・最低0℃、雨の確率 一日 60%"
    assert "天気の絵の番号を言葉にできなかった" in caplog.text


def test_wn_week_reads_a_weekend_with_a_marked_class_and_logs_an_unreadable_day(caplog):
    sat = _wk(12, "土", "100", "9", "1", "10").replace('class="dow"', 'class="dow sat"')
    holiday = _wk(14, "祝", "200", "9", "1", "10")
    broken = _wk(15, "火", "200", "9", "1", "10").replace('class="day"', 'class="d"')
    with caplog.at_level("WARNING"):
        days = ws.wn_week(sat + holiday + broken, TODAY)
    assert [d.label for d in days] == ["12月12日（土）", "12月14日（月）"]
    assert "日付を読めず" in caplog.text


def test_the_tool_returns_the_weathernews_week_too():
    text, ok = asyncio.run(_tool(forecast=FORECAST_WEEK, page=PAGE + WN_WEEK).call())
    assert ok
    wn = text.split("ウェザーニュース", 1)[1]
    assert "明後日（12月9日・水）：晴、最高17℃・最低7℃、雨の確率 一日 20%" in wn
    assert "12月10日（木）：雨後雪、最高5℃・最低1℃、雨の確率 一日 90%" in wn
