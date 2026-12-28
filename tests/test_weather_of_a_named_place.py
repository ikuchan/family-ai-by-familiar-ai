"""場所を言って天気を聞かれたら、その場所の市区町村の予報を取る（知-ce・2026-12-28 本人「A」）。

前は場所を渡せず、家か端末の居る町の予報だけが返った。それをよその天気として答えかけ、発話前の検査に止まって答えられなかった。
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from familiar_agent.core import device_place
from familiar_agent.core import weather_sources as ws
from familiar_agent.core.device_place import Town
from familiar_agent.loop import arbiter
from familiar_agent.tools.weather import WeatherTool
from tests._arbiter_fakes import decide, writer_says
from tests.test_arbiter_utterance_by_meaning import _a, _jev
from tests.test_event_loop import _agent
from tests.test_weather_is_read_from_two_sources import AREAS, FORECAST, ME, PAGE, TODAY

MUNI = """
GSI.MUNI_ARRAY["98100"] = '98,れい県,98100,ためし市';
GSI.MUNI_ARRAY["98101"] = '98,れい県,98101,ためし市　北区';
GSI.MUNI_ARRAY["97101"] = '97,ほか県,97101,べつ市　北区';
GSI.MUNI_ARRAY["98201"] = '98,れい県,98201,たつケ崎市';
GSI.MUNI_ARRAY["98423"] = '98,れい県,98423,ふた市';
GSI.MUNI_ARRAY["98202"] = '98,れい県,98202,ふた市';
GSI.MUNI_ARRAY["97301"] = '97,ほか県,97301,やま町';
GSI.MUNI_ARRAY["97203"] = '97,ほか県,97203,こおり郡山市';
GSI.MUNI_ARRAY["9901"] = '9,いえ県,9901,いえ市';
"""
TOWNS = device_place.municipalities(MUNI)


@pytest.mark.parametrize(
    ("said", "code"),
    [
        ("れい県ためし市", "98100"),
        ("ためし市", "98100"),  # 県が無くても、1 つに決まれば引く
        ("れい県ためし市北区", "98101"),
        ("れい県 ためし市　北区", "98101"),
        ("北区", ""),  # 2 つあるので決めない
        ("れい県北区", "98101"),
        ("ほか県なに郡やま町", "97301"),  # 郡は一覧に無い
        ("ほか県こおり郡山市", "97203"),
        ("れい県たつヶ崎市", "98201"),  # ヶ と ケ の書き分け
        ("れい県ふた市", "98202"),  # 一覧に同じ名前が 2 行ある（本物では富谷市と泊村）
        ("し市", ""),  # 名前の一部では引かない
        ("れい県", ""),
        ("どこか", ""),
        ("", ""),
    ],
)
def test_a_town_is_found_only_when_it_is_the_only_one(said, code):
    got = device_place.town_called(TOWNS, said)
    assert (got.city if got else "") == code


def _tool(*, muni=MUNI):
    seen: list = []

    async def fetch_json(url):
        seen.append(url)
        return AREAS if "area.json" in url else FORECAST

    async def fetch_text(url):
        seen.append(url)
        if "muni" in url:
            if muni is None:
                raise OSError("つながらない")
            return muni
        return PAGE

    tool = WeatherTool(
        me_md=lambda: ME, today=lambda: TODAY, fetch_json=fetch_json, fetch_text=fetch_text
    )
    return tool, seen


def _call(tool, *args, **kw):
    return asyncio.run(tool.call(*args, **kw))


def test_the_forecast_of_the_named_place_says_where_it_is_for():
    tool, seen = _tool()
    out, ok = _call(tool, {"place": "れい県ためし市", "called": "ためし浜"})
    assert ok and any("98100" in u for u in seen)
    head = out.split("\n")[0]
    assert head.startswith("【地点】") and "れい県ためし市" in head and "ためし浜" in head


def test_the_named_place_wins_over_where_the_device_is():
    tool, seen = _tool()
    _call(tool, {"place": "れい県ためし市"}, town=Town("97101", "ほか県べつ市北区"))
    assert any("98100" in u for u in seen) and not any("97101" in u for u in seen)


def test_without_a_place_nothing_changes():
    """**反証の側**：場所を言わなければ、いままでどおり家の予報で、市区町村の一覧も読まない。"""
    tool, seen = _tool()
    out, ok = _call(tool, {"place": ""})
    assert ok and "【地点】" not in out and not any("muni" in u for u in seen)


@pytest.mark.parametrize(
    "called",
    [
        "",
        "不明",
        "家",
        "家のあたり",
        "うちの近く",
        "ここ",
        "外",
        "この辺り",
        "おうち",
        "近所",
        "今いるところ",
    ],
)
def test_unknown_without_a_name_is_no_place(called):
    """試しで、場所を言わない「明日の天気は？」にも書き手が「不明」と書いた。言われた名前が無ければ家の予報を返す。"""
    tool, seen = _tool()
    out, ok = _call(tool, {"place": "不明", "called": called})
    assert ok and "聞き返す" not in out and not any("muni" in u for u in seen)


def test_an_unknown_place_is_asked_back_and_no_forecast_is_given():
    """どこか決まらなければ、家の予報を返さない（よその天気として言わないように）。"""
    tool, seen = _tool()
    out, ok = _call(tool, {"place": "北区", "called": "北区"})
    assert ok and "聞き返す" in out and "最高" not in out
    assert not any("area.json" in u for u in seen)


def test_an_unreadable_list_is_a_failure():
    tool, _ = _tool(muni=None)
    out, ok = _call(tool, {"place": "れい県ためし市"})
    assert not ok and "最高" not in out


def _decided(writer, origin="発話"):
    jev = _jev({"meaning": _a("research", 0.9), "action_research": _a("get_weather", 0.9)})
    return asyncio.run(
        decide(
            jev=jev,
            writer=writer,
            utterance="ためし浜の天気は？",
            origin=origin,
            extra_actions=("get_weather",),
        )
    )


def test_the_arbiter_writes_the_place_into_the_tool_input():
    d = _decided(writer_says({"tool_input": {"place": "れい県ためし市", "called": "ためし浜"}}))
    assert d.action == "get_weather" and d.tool_input["place"] == "れい県ためし市"
    d = _decided(writer_says({"tool_input": {}}))
    assert d.action == "get_weather" and not (d.tool_input or {}).get("place")


def test_unknown_alone_from_the_writer_is_no_place():
    """書き手は、場所を言わない質問に「不明」とだけ書くことがある（70 回中 8 回）。県を聞き返さない。"""
    d = _decided(writer_says({"tool_input": {"place": "不明"}}))
    assert d.action == "get_weather" and not (d.tool_input or {}).get("place")
    d = _decided(writer_says({"tool_input": {"place": "不明", "called": "緑町"}}))
    assert d.tool_input["called"] == "緑町"  # **反証の側**：名前があれば残す


def test_only_a_persons_question_asks_for_the_place():
    """自分から見る天気（情動）は、いままでどおり家の予報だけ。軽量LLM を呼ばない。"""
    data = {"branch": "action", "action": "get_weather"}
    assert arbiter._writer_needs(SimpleNamespace(origin="発話"), data) == ["tool_input"]
    assert arbiter._writer_needs(SimpleNamespace(origin="情動"), data) == []


@pytest.mark.parametrize(
    "called", ["", "不明", "今日", "今日の天気", "明日", "家", "ここ", "週末の天気"]
)
def test_a_town_made_up_without_a_name_is_dropped(called):
    """試しで、場所を言わない質問 70 回のうち 11 回、書き手が名前の無い市区町村を作った。家の予報を返す。"""
    tool, seen = _tool()
    out, ok = _call(tool, {"place": "れい県ためし市", "called": called})
    assert ok and "【地点】" not in out and not any("98100" in u for u in seen)


def test_tokyo_alone_is_the_ward_of_its_office():
    towns = {"13104": Town("13104", "東京都新宿区"), "13103": Town("13103", "東京都港区")}
    for said in ("東京", "東京都"):
        assert (device_place.town_called(towns, said) or Town("", "")).city == "13104"


def test_the_place_is_not_in_the_logs(caplog):
    """見出しに場所が入るので、info より上のログに名前が出ないことを確かめる（家族の言葉を出さない）。"""
    from familiar_agent.loop.event_loop import InformationProcessing

    a = _agent(stream_returns=[])
    a._weather_tool, _ = _tool()
    ip = InformationProcessing(a)
    said = {"place": "れい県ためし市", "called": "ためし浜"}

    async def go():
        ip._dispatch_lookup("get_weather", said, "天気予報を見る「れい県ためし市」", None)
        got = await asyncio.wait_for(ip._triggers.get(), 5)
        await ip.close()
        return got

    with caplog.at_level("INFO"):
        got = asyncio.run(go())
    assert "れい県ためし市" in got.result
    assert "ためし" not in caplog.text


def test_a_name_starting_with_home_is_still_a_place():
    out, _ = _call(_tool()[0], {"place": "不明", "called": "外山"})
    assert "聞き返す" in out


@pytest.mark.parametrize("said", [{"place": "家"}, {"place": "家", "called": "家のあたり"}])
def test_home_written_as_the_place_is_home(said):
    out, ok = _call(_tool()[0], said)
    assert ok and "聞き返す" not in out


@pytest.mark.parametrize("said", [{"called": "ためし浜"}, {"place": "", "called": "ためし浜"}])
def test_a_name_without_its_town_is_asked_back(said):
    """名前だけ書いて市区町村を書かなかったら、黙って家の予報を返さない。"""
    out, _ = _call(_tool()[0], said)
    assert "聞き返す" in out and "ためし浜" in out


def test_unknown_without_called_is_asked_back():
    """主LLM が `called` を書かずに「不明」とだけ書いたら、場所は言われているので家の予報を返さない。"""
    out, ok = _call(_tool()[0], {"place": "不明"})
    assert ok and "聞き返す" in out and "「不明」" not in out


def test_the_home_town_asked_by_name_is_named_too():
    """よそに居る人が家の町を名前で聞いたとき、どこの予報かを書く（居る所の天気と取り違えない）。"""
    out, _ = _call(_tool()[0], {"place": "いえ県いえ市"}, town=Town("97101", "ほか県べつ市北区"))
    head = out.split("\n")[0]
    assert "いえ県いえ市" in head and "家ではない" not in head


def test_a_split_city_still_has_its_region():
    """市の中が 2 つの区域に分かれていても、長期予報の地方は 1 つに決まる（本物では仙台市や神戸市）。"""
    areas = {
        "class20s": {"9910001": {"parent": "099011"}, "9910002": {"parent": "099021"}},
        "class15s": {"099011": {"parent": "099010"}, "099021": {"parent": "099020"}},
        "class10s": {"099010": {"parent": "099000"}, "099020": {"parent": "099000"}},
        "offices": {"099000": {"parent": "010900"}},
    }
    got = ws.jma_area_of(areas, "99100")
    assert got is not None and (got.class10, got.center) == ("", "010900")
    assert ws.jma_days(FORECAST, got, TODAY) == ("", [])  # 近い日はどちらの区域か決めない


def test_a_place_written_without_the_wrapper_is_kept():
    d = _decided(writer_says({"place": "れい県ためし市", "called": "ためし浜"}))
    assert (d.tool_input or {}).get("place") == "れい県ためし市"


def test_two_places_in_one_request_have_their_own_labels():
    """見出しが同じだと、同じ求めで 2 つ目の場所が「すでに調べた語」として止まる。"""
    from familiar_agent.loop.actions import _query_label

    a = _query_label("get_weather", {"place": "れい県ためし市"})
    b = _query_label("get_weather", {"place": "ほか県べつ市北区"})
    home = _query_label("get_weather", {})
    assert len({a, b, home}) == 3 and home == "天気予報を見る"
    unknown = [
        _query_label("get_weather", {"place": "不明", "called": c}) for c in ("緑町", "中町")
    ]
    assert unknown[0] != unknown[1]


@pytest.mark.parametrize("said", [{"place": "れい県ためし市"}, {"called": "ためし浜"}])
def test_the_loop_passes_the_place_to_the_tool(said):
    from familiar_agent.loop.event_loop import InformationProcessing

    a = _agent(stream_returns=[])
    a._weather_tool = MagicMock()
    a._weather_tool.call = AsyncMock(return_value=("晴れ", True))
    ip = InformationProcessing(a)

    async def go():
        await ip._run_lookup_body("get_weather", said, "天気", None, 1)
        await ip.close()

    asyncio.run(go())
    assert a._weather_tool.call.await_args.args == (said,)
