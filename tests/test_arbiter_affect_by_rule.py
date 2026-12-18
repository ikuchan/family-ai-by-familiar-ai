"""情動は発火した軸で決め、要るときだけ Jev に 2 回目を聞く（出-ay 段 4-3・2026-10-09・`設計方針_判定の段` §2.2.5）。

seeking は調べに行くだけ（Jev に聞かない）。天気や試合の道具が繋がっていれば、それを見るも並べて Jev に聞き、Jev が答えなければ
調べに行く（知-bx）。safety は見るか調べるか、bond は軽く／考えて話しかけるか黙るか（黙るは出-ee）、esteem は話しかける 2 つに
調べるを足して Jev に聞く。確信度は使わない（本人）。結果が届いた反復は完了の道（段 4-2）を通る。
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

from familiar_agent.backends.jev import JevAnswer
from tests._arbiter_fakes import decide, jev_says, writer_says


def _jev_picks(choice: str, confidence: float = 0.1) -> MagicMock:
    jev = MagicMock()
    jev.available = True
    jev.ask = AsyncMock(
        return_value=JevAnswer(
            ok=True, answers={"action": {"choice": choice, "confidence": confidence}}
        )
    )
    return jev


def _run(axis, *, jev=None, writer=None, returned=()):
    jev = jev or jev_says("full")
    writer = writer or writer_says(
        {
            "text": "パパ、おかえり",
            "query": "架空市 今週末 イベント",
            "tool_input": {"direction": "右"},
        }
    )
    d = asyncio.run(
        decide(
            jev=jev,
            writer=writer,
            utterance=f"[内的な促し:{axis}] したい",
            origin="情動",
            fired_axis=axis,
            can_see=True,
            talking=axis in ("bond", "esteem"),
            returned=returned,
        )
    )
    return d, jev


def test_seeking_goes_to_search_without_asking_jev():
    """天気の道具が繋がっていないとき（`extra_actions` が空）。"""
    d, jev = _run("seeking")
    jev.ask.assert_not_awaited()
    assert (d.branch, d.action, d.query) == ("action", "search_deferred", "架空市 今週末 イベント")


def test_safety_asks_look_or_search_and_ignores_confidence():
    d, jev = _run("safety", jev=_jev_picks("look"))
    (_state, questions), _ = jev.ask.await_args
    assert set(questions) == {"action"}
    assert set(questions["action"]["criteria"]) == {"look", "search_deferred"}
    assert (d.branch, d.action) == ("action", "look")


def test_bond_talks_lightly_or_thinks():
    d, jev = _run("bond", jev=_jev_picks("talk_light"))
    # 黙るは出-ee（2026-12-02）で足した（`test_a_bond_firing_may_stay_quiet_after_talking`）。
    assert set(jev.ask.await_args.args[1]["action"]["criteria"]) == {
        "talk_light",
        "talk_full",
        "silent",
    }
    assert (d.branch, d.text) == ("light", "パパ、おかえり")
    d, _ = _run("bond", jev=_jev_picks("talk_full"))
    assert d.branch == "full"


def test_esteem_may_also_search():
    d, jev = _run("esteem", jev=_jev_picks("search_deferred"))
    assert set(jev.ask.await_args.args[1]["action"]["criteria"]) == {
        "talk_light",
        "talk_full",
        "search_deferred",
    }
    assert (d.branch, d.action) == ("action", "search_deferred")


def test_a_result_inside_an_affect_request_is_the_completion_road():
    d, jev = _run(
        "seeking", jev=_jev_picks("silent"), returned=(("look", False, "部屋に誰もいない"),)
    )
    criteria = set(jev.ask.await_args.args[1]["action"]["criteria"])
    assert criteria == {"look", "talk_light", "silent"}  # 自分から見に行った結果（完了の表）


def test_an_axis_not_in_the_table_goes_to_the_main_llm_without_asking():
    """表に無い軸は、Jev に聞かずに主LLM に任せる（出-ay 段 5e）。rest は段 5a から調停に来ない。"""
    d, jev = _run("rest")
    jev.ask.assert_not_awaited()
    assert d.branch == "full"


def test_seeking_may_also_look_at_the_weather():
    """探す気持ちでも、天気の道具がつながっていれば天気予報を見られる（知-bx・2026-12-07 本人「使えるようにする」）。

    検索に天気を任せると、古い話で知らせてしまう。道具が無いときは、いまのとおり Jev に聞かずに調べに行く。
    """
    d, jev = asyncio.run(_seeking_with_weather(_jev_picks("get_weather")))
    assert set(jev.ask.await_args.args[1]["action"]["criteria"]) == {
        "search_deferred",
        "get_weather",
    }
    assert (d.branch, d.action) == ("action", "get_weather")
    assert jev.ask.await_args.args[1]["action"]["criteria"]["get_weather"] == (
        "天気予報（気象庁とウェザーニュース）を見る"
    )


async def _seeking_with_weather(jev):
    d = await decide(
        jev=jev,
        writer=writer_says({"query": "架空市 今週末 イベント"}),
        utterance="[内的な促し:seeking] したい",
        origin="情動",
        fired_axis="seeking",
        can_see=True,
        extra_actions=("get_weather",),
    )
    return d, jev


def test_seeking_still_searches_when_jev_does_not_answer():
    """**見直しの指摘（2 回目）**：天気を並べて Jev に聞いても、答えが無ければ主LLM に回さず、いままでどおり調べに行く。"""
    jev = MagicMock()
    jev.available = True
    jev.ask = AsyncMock(return_value=JevAnswer(ok=False, answers={}))
    d, _ = asyncio.run(_seeking_with_weather(jev))
    assert (d.branch, d.action) == ("action", "search_deferred")


def test_seeking_may_also_look_at_the_football():
    """探す気持ちでも、試合の道具がつながっていれば試合を見る（知-by 候補 1・2026-12-10 本人「候補１も２もやりましょう」）。

    12/07〜12/09 に自分から試合を検索した回が 23 回あり、日付の無い抜粋で古い結果を拾いうる。道具が無ければ並べない。
    """

    async def go(extra):
        return await decide(
            jev=(jev := _jev_picks("get_football")),
            writer=writer_says({"tool_input": {"kind": "結果"}}),
            utterance="[内的な促し:seeking] したい",
            origin="情動",
            fired_axis="seeking",
            can_see=True,
            extra_actions=extra,
        ), jev

    d, jev = asyncio.run(go(("get_weather", "get_football")))
    assert set(jev.ask.await_args.args[1]["action"]["criteria"]) == {
        "search_deferred",
        "get_weather",
        "get_football",
    }
    assert (d.branch, d.action, d.tool_input) == ("action", "get_football", {"kind": "結果"})
    _d, jev = asyncio.run(go(("get_weather",)))  # **反証の側**：道具が無ければ並べない
    assert "get_football" not in jev.ask.await_args.args[1]["action"]["criteria"]


def test_seeking_may_also_look_at_the_news_headlines():
    """探す気持ちで、ネットのニュースの見出しも見に行ける（知-ca 段 2・2026-12-18 本人「Google ニュースのトピックを読む」）。

    **反証の側**：道具が無ければ並べない。
    """

    async def go(extra):
        return await decide(
            jev=(jev := _jev_picks("get_news")),
            writer=writer_says({"tool_input": {"topic": "スポーツ"}}),
            utterance="[内的な促し:seeking] したい",
            origin="情動",
            fired_axis="seeking",
            can_see=True,
            extra_actions=extra,
        ), jev

    d, jev = asyncio.run(go(("get_weather", "get_news")))
    assert "get_news" in jev.ask.await_args.args[1]["action"]["criteria"]
    assert (d.branch, d.action, d.tool_input) == ("action", "get_news", {"topic": "スポーツ"})
    _d, jev = asyncio.run(go(("get_weather",)))
    assert "get_news" not in jev.ask.await_args.args[1]["action"]["criteria"]
