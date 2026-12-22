"""情動は発火した軸で決め、要るときだけ Jev に 2 回目を聞く（出-ay 段 4-3・2026-10-09・`設計方針_判定の段` §2.2.5）。

seeking と safety は同じ見回りの先から選ぶ（記-al 決定 162・`tests/test_safety_and_seeking_share_the_same_choices.py`）。seeking は
Jev が答えなければ調べに行く（知-bx）。bond は軽く／考えて話しかけるか黙るか（黙るは出-ee）、esteem は話しかける 2 つに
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


def _run(axis, *, jev=None, writer=None, returned=(), can_see=True):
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
            can_see=can_see,
            talking=axis in ("bond", "esteem"),
            returned=returned,
        )
    )
    return d, jev


def test_seeking_goes_to_search_without_asking_jev():
    """並べる先が調べものしか無いとき（カメラが無く、`extra_actions` が空）。"""
    d, jev = _run("seeking", can_see=False)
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
        "look",
        "search_deferred",
        "get_weather",
    }
    assert (d.branch, d.action) == ("action", "get_weather")
    assert jev.ask.await_args.args[1]["action"]["criteria"]["get_weather"].startswith(
        "天気予報（気象庁とウェザーニュース）は家族の外出や洗濯の役に立つので、いつも気にかけている。"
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
        "look",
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


# ── 前回と同じ先を避ける（知-ca・2026-12-20 本人「前回と同じ先を避ける」） ─────────────


def _seek(monkeypatch, *, last, probs, pick="get_football"):
    """探索の発火で、Jev が `pick` をいちばん高く付けたとき。前回の探索の先は `last`（読めなければ例外を渡す）。"""
    from familiar_agent.store import arbiter_records

    def last_final(**_kw):
        if isinstance(last, Exception):
            raise last
        return last() if callable(last) else last

    monkeypatch.setattr(arbiter_records, "last_final", last_final)
    jev = MagicMock()
    jev.available = True
    jev.ask = AsyncMock(
        return_value=JevAnswer(
            ok=True, answers={"action": {"choice": pick, "confidence": 0.1, "probabilities": probs}}
        )
    )
    return asyncio.run(
        decide(
            jev=jev,
            writer=writer_says({"tool_input": {"topic": "スポーツ"}, "query": "架空市 イベント"}),
            utterance="[内的な促し:seeking] したい",
            origin="情動",
            fired_axis="seeking",
            can_see=True,
            extra_actions=("get_weather", "get_football", "get_news"),
        )
    )


_PROBS = {"get_football": 0.42, "get_news": 0.31, "search_deferred": 0.21, "get_weather": 0.06}


def test_seeking_avoids_the_same_place_as_last_time(monkeypatch):
    """12/20 の午後の探索 11 回は、Jev の確率が試合 0.35〜0.72・ニュース 0.15〜0.42 に分かれても、試合が少し上回るだけで
    10 回試合になった。前回と同じ道具なら、確率で 2 番目を選ぶ。"""
    d = _seek(monkeypatch, last="get_football", probs=_PROBS)
    assert d.action == "get_news"


def test_seeking_keeps_the_top_when_last_time_was_elsewhere(monkeypatch):
    """**反証の側**：前回が別の先なら、いちばん高いものをそのまま選ぶ。"""
    assert _seek(monkeypatch, last="get_news", probs=_PROBS).action == "get_football"
    assert _seek(monkeypatch, last="", probs=_PROBS).action == "get_football"


def test_seeking_keeps_the_top_when_last_time_cannot_be_read(monkeypatch):
    """前回の先が読めなければ（DB に届かないなど）、いちばん高いものを選ぶ（調停は止めない）。"""
    d = _seek(monkeypatch, last=RuntimeError("DB"), probs=_PROBS)
    assert d.action == "get_football"


def test_only_seeking_avoids_the_last_place(monkeypatch):
    """**反証の側**：避けるのは探索だけ。安心したさ（safety）の見回りは、続けて同じでもよい。"""
    from familiar_agent.store import arbiter_records

    monkeypatch.setattr(arbiter_records, "last_final", lambda **_kw: "look")
    d, _ = _run("safety", jev=_jev_picks("look"))
    assert d.action == "look"


def test_seeking_keeps_the_top_without_probabilities(monkeypatch):
    """Jev の確率が無い・読めないなら、並びの順で選ばず、いちばん高いものをそのまま選ぶ（見直しの指摘）。"""
    assert _seek(monkeypatch, last="get_football", probs={}).action == "get_football"
    assert _seek(monkeypatch, last="get_football", probs=["x"]).action == "get_football"
    assert (
        _seek(monkeypatch, last="get_football", probs={"get_news": "なし"}).action == "get_football"
    )


def test_seeking_does_not_wait_forever_for_the_last_place(monkeypatch, caplog):
    """前回の先を読む DB の待ちには上限がある（見直しの指摘）。上限で見切り、いちばん高いものを選ぶ。

    （`asyncio.run` は閉じるときに眠ったままの読み手を待つので、かかった秒ではなく、見切ったログで確かめる。）"""
    import logging
    import time

    from familiar_agent.loop import arbiter as arbiter_mod

    monkeypatch.setattr(arbiter_mod, "_timeout_of", lambda _a: 0.2)
    with caplog.at_level(logging.WARNING, logger="familiar_agent.loop.arbiter"):
        d = _seek(monkeypatch, last=lambda: time.sleep(1) or "get_news", probs=_PROBS)
    assert d.action == "get_football"
    assert any("前回の探索の先を読めなかった" in r.getMessage() for r in caplog.records)


# ── 前に天気を見てからの時間（知-ca・2026-12-20 本人「前に天気を見てからの時間を Jev に渡す」） ─────────────


def _weather_text(monkeypatch, last):
    """探索の発火で Jev に渡る天気の選択肢の文。前に天気を見た時刻は `last`（読めなければ例外を渡す）。"""
    from datetime import datetime, timedelta, timezone

    from familiar_agent.store import intents

    def last_seen(actions):
        if isinstance(last, Exception):
            raise last
        at = None if last is None else datetime.now(timezone.utc) - timedelta(hours=last)
        return dict.fromkeys(actions, at)

    monkeypatch.setattr(intents, "last_seen", last_seen)
    _d, jev = asyncio.run(_seeking_with_weather(_jev_picks("get_weather")))
    return jev.ask.await_args.args[1]["action"]["criteria"]["get_weather"]


def test_the_weather_choice_says_how_long_ago_it_was_looked_at(monkeypatch):
    """12/20 の探索 20 回で、天気は毎回並んでいたのに Jev の確率は 0.00〜0.08 で、一度も選ばれなかった。使い道と前に見てからの
    時間を書くと、13 時間前なら 40 回中 15 回、3 日前なら 5 回選び、1 時間前なら 0 回だった（jev-1.16.0）。"""
    assert _weather_text(monkeypatch, 13.4) == (
        "天気予報（気象庁とウェザーニュース）は家族の外出や洗濯の役に立つので、いつも気にかけている。"
        "前に見たのは 13 時間前（予報は半日ほどで新しくなる）"
    )
    assert "前に見たのは 75 時間前" in _weather_text(
        monkeypatch, 75.2
    )  # 本人の文のまま、日に直さない
    assert "前に見たのは 1 時間以内" in _weather_text(monkeypatch, 0.5)
    assert "前に見た記録は無い" in _weather_text(monkeypatch, None)


def test_the_weather_choice_stays_as_before_when_the_last_time_cannot_be_read(monkeypatch):
    """**反証の側**：前に見た時刻が読めないときは、使い道も時間も書かない（時間の無い使い道だけでは、見たばかりでも選びうる）。"""
    assert (
        _weather_text(monkeypatch, RuntimeError("DB"))
        == "天気予報（気象庁とウェザーニュース）を見る"
    )
