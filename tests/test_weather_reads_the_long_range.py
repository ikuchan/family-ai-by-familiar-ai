"""天気の道具が、気象庁の 1 か月予報と 3 か月予報も読む（知-cc・2026-12-27 本人「長期予報を見に行ってほしい」・`設計方針_天気` (11)）。

2 週間より先を聞かれても答えられなかった。予報は作り物で、地方も架空のコード（地名を書かない）。
"""

from __future__ import annotations

import asyncio

from tests.test_weather_is_read_from_two_sources import AREAS, FORECAST, ME, PAGE, TODAY

from familiar_agent.core import weather_sources as ws
from familiar_agent.core.device_place import Town
from familiar_agent.tools import weather
from familiar_agent.tools.weather import WeatherTool

CENTER = "090000"
AREAS_LONG = {**AREAS, "offices": {"099000": {"parent": CENTER}}}
FEATURE = "出現の可能性が最も大きい天候と、特徴のある気温、降水量等の確率"
ODDS = {
    "type": "地域・期間平均平年偏差各階級の確率",
    "areaCode": CENTER,
    "kind": "気温",
    "below": "10",
}
MONTH = {
    "reportDatetime": "2026-12-03T14:30:00+09:00",
    "targetDatetime": "2026-12-05T00:00:00+09:00",
    "timeDefines": ["2026-12-05T00:00:00+09:00", "2026-12-12T00:00:00+09:00"],
    "metInfos": [
        {
            "items": [
                {
                    "type": FEATURE,
                    "areaCode": "080000",
                    "feature": {"situation": "ほかの地方は雪。"},
                },
                {
                    "type": FEATURE,
                    "areaCode": CENTER,
                    "feature": {
                        "situation": "　平年に比べ晴れの日が多いでしょう。",
                        "elements": [{"kind": "気温", "text": "平均気温は、高い確率５０％です。"}],
                    },
                },
                ODDS,
            ]
        }
    ],
    "timeInfos": [
        {
            "type": FEATURE,
            "areaCode": CENTER,
            "feature": {
                "elements": [
                    {
                        "kind": "気温",
                        "texts": [
                            {"text": "１週目は、低い確率６０％です。", "refId": "1"},
                            {"text": "２週目は、平年並の確率５０％です。", "refId": "2"},
                        ],
                    }
                ]
            },
        },
        {**ODDS, "probabilities": [{"kind": "気温", "refId": "1", "below": "60"}]},
    ],
}
SEASON = {
    "reportDatetime": "2026-11-24T14:00:00+09:00",
    "targetDatetime": "2026-12-01T00:00:00+09:00",
    "timeDefines": ["2026-12-01T00:00:00+09:00", "2027-01-01T00:00:00+09:00"],
    "metInfos": [{"items": []}],
    "timeInfos": [
        {
            "type": FEATURE,
            "areaCode": CENTER,
            "feature": {
                "situations": [
                    {"text": "　晴れの日が多いでしょう。", "refId": "1"},
                    {"text": "　曇りの日が多いでしょう。", "refId": "2"},
                ],
                "elements": [
                    {
                        "kind": "降水量",
                        "texts": [{"text": "降水量は、多い確率５０％です。", "refId": "2"}],
                    }
                ],
            },
        }
    ],
}


def _tool(*, areas=AREAS_LONG, forecast=FORECAST, broken=()):
    asked: "list[str]" = []

    async def fetch_json(url):
        asked.append(url)
        if any(b in url for b in broken):
            raise OSError(f"つながらない {url}")
        if url == ws.JMA_AREA_URL:
            return areas
        if url == ws.JMA_LONG_URL.format(term="P1M", center=CENTER):
            return MONTH
        if url == ws.JMA_LONG_URL.format(term="P3M", center=CENTER):
            return SEASON
        return forecast

    async def fetch_text(url):
        return PAGE

    tool = WeatherTool(
        me_md=lambda: ME, today=lambda: TODAY, fetch_json=fetch_json, fetch_text=fetch_text
    )
    return tool, asked


def test_the_tool_tells_the_month_and_the_three_months_of_the_region():
    tool, _ = _tool()
    text, ok = asyncio.run(tool.call())
    assert ok and "今日：" in text
    long = text.split("長期予報", 1)[1]
    assert "1か月（12月3日発表・12月5日から）" in long
    assert "平年に比べ晴れの日が多いでしょう。平均気温は、高い確率50%です。" in long
    assert "12月5日から：気温：1週目は、低い確率60%です。" in long
    assert "12月12日から：気温：2週目は、平年並の確率50%です。" in long
    assert "3か月（11月24日発表・12月1日から）" in long
    assert "1月1日から：曇りの日が多いでしょう。降水量は、多い確率50%です。" in long
    assert "ほかの地方" not in long  # **反証の側**：ほかの地方の予報は混ぜない


def test_a_broken_long_range_does_not_break_the_weather():
    tool, _ = _tool(broken=("/season/",))
    text, ok = asyncio.run(tool.call())
    assert ok and "今日：" in text
    assert "1か月：読めなかった" in text and "3か月：読めなかった" in text


def test_one_broken_term_leaves_the_other_and_is_named():
    """3 か月だけ読めないとき、そう書く（1 か月の傾向を先の月まで延ばして話さないように・見直しの指摘）。"""
    tool, _ = _tool(broken=("P3M",))
    text, ok = asyncio.run(tool.call())
    assert ok and "1か月（" in text and "3か月：読めなかった" in text


def test_an_odd_page_is_read_as_broken_not_as_a_crash():
    tool, _ = _tool(areas=AREAS)  # 地方が一覧に無ければ引かない
    text, ok = asyncio.run(tool.call())
    assert ok and "1か月：読めなかった" in text
    assert ws.jma_long("1か月", {}, CENTER) == []


def test_a_slow_long_range_does_not_hold_the_weather(monkeypatch):
    """長期予報が返らなくても、近い日の天気を長く待たせない（見直しの指摘）。"""
    monkeypatch.setattr(weather, "LONG_TIMEOUT_SEC", 0.05)
    tool, _ = _tool()
    quick = tool._fetch_json

    async def fetch_json(url):
        if "/season/" in url:
            await asyncio.sleep(30)
        return await quick(url)

    tool._fetch_json = fetch_json
    text, ok = asyncio.run(asyncio.wait_for(tool.call(), 5))
    assert ok and "今日：" in text and "1か月：読めなかった" in text


def test_a_hanging_area_list_is_waited_for_once(monkeypatch):
    """地域の一覧が返らないとき、読む口が 1 つずつ順に待ち直さない（10 秒が 30 秒になる・見直しの指摘）。"""
    monkeypatch.setattr(weather, "LONG_TIMEOUT_SEC", 0.05)
    tool, asked = _tool()

    async def fetch_json(url):
        asked.append(url)
        await asyncio.sleep(0.3)
        raise TimeoutError

    tool._fetch_json = fetch_json
    _text, ok = asyncio.run(tool.call())
    assert ok and asked.count(ws.JMA_AREA_URL) == 1  # ウェザーニュースだけで答える


def test_a_slow_area_list_does_not_lose_the_long_range(monkeypatch):
    """起動の直後は地域の一覧から読む。一覧が遅くても、読めたなら長期予報も読む（短い上限は長期予報を読む分だけ・見直しの指摘）。"""
    monkeypatch.setattr(weather, "LONG_TIMEOUT_SEC", 0.1)
    tool, _ = _tool()
    quick = tool._fetch_json

    async def fetch_json(url):
        if url == ws.JMA_AREA_URL:
            await asyncio.sleep(0.3)
        return await quick(url)

    tool._fetch_json = fetch_json
    text, ok = asyncio.run(tool.call())
    assert ok and "1か月（" in text and "3か月（" in text


def test_the_self_started_check_does_not_see_the_long_range():
    """自分から見た天気を知らせるかの判定には、長期予報を渡さない（頭の 2000 字から試合の結果を押し出す・見直しの指摘）。"""
    tool, _ = _tool()
    text, _ok = asyncio.run(tool.call())
    near = ws.without_long(text)
    assert "今日：" in near and "ウェザーニュース" in near
    assert "長期予報" not in near and "1か月" not in near
    assert ws.without_long("天気でない文") == "天気でない文"


def test_the_area_list_is_read_once():
    tool, asked = _tool()
    asyncio.run(tool.call())
    assert asked.count(ws.JMA_AREA_URL) == 1


def test_the_long_range_alone_is_not_an_answer():
    """**反証の側**：今日と明日が両方とも読めなければ、長期予報だけでは答えない（いままでどおり失敗）。"""
    tool, _ = _tool(forecast=[])
    tool._fetch_text = None
    _text, ok = asyncio.run(tool.call())
    assert not ok


def test_an_away_failure_does_not_log_where_it_was(caplog):
    """家の外の地点では、地方の番号が入る URL もログに出さない（(8) と同じ）。"""
    tool, _ = _tool(broken=("/season/",))
    away = Town("09902", "架空県となり市")
    tool._areas = {
        **AREAS_LONG,
        "class20s": {**AREAS["class20s"], "0990200": {"parent": "099011"}},
    }
    text, ok = asyncio.run(tool.call(town=away))
    assert ok and "【地点】" in text and CENTER not in caplog.text
