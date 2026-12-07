"""天気を気象庁とウェザーニュースの 2 つから取る（知-bx・2026-12-07・本人の決定 A・`設計方針_天気`）。

12/07 07:24 に、人の問いを検索で調べ、古い抜粋をもとに雨の日を晴れと伝えた。天気は検索に任せず、2 つの予報元を機械が読んで並べる。
試験の予報は作り物で、地点も架空のコード（地名を書かない）。
"""

from __future__ import annotations

import asyncio
from datetime import date

from familiar_agent.core import weather_sources as ws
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
