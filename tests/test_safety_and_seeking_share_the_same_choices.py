"""SAFETY と SEEKING は同じ 5 つの先から選ぶ（`設計方針_自尊と期待` 決定 162・164・165、2026-12-22 本人）。

違うのは内なる声の文で、SAFETY は前に見てから時間がたったものを確かめ、SEEKING はまだ知らないことを見に行く。先ごとに前に見て
からの時間を書き、気分とほかの情動の行（主LLM が見るものと同じ）も Jev に渡す。
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from familiar_agent.backends.jev import JevAnswer
from familiar_agent.loop.iteration import max_chain_now
from familiar_agent.mood_register import MoodPAD
from familiar_agent.store import arbiter_records, intents
from tests._arbiter_fakes import decide, writer_says

NET = ("get_weather", "get_football", "get_news")
ALL = {"look", "search_deferred", *NET}


def _fire(axis, *, pick="look", can_see=True, extra=NET, **kw):
    jev = MagicMock()
    jev.available = True
    jev.ask = AsyncMock(
        return_value=JevAnswer(ok=True, answers={"action": {"choice": pick, "confidence": 0.5}})
    )
    d = asyncio.run(
        decide(
            jev=jev,
            writer=writer_says(
                {"query": "架空市 イベント", "tool_input": {"topic": "スポーツ", "direction": "右"}}
            ),
            utterance=f"[内的な促し:{axis}] したい",
            origin="情動",
            fired_axis=axis,
            can_see=can_see,
            extra_actions=extra,
            **kw,
        )
    )
    state, questions = jev.ask.await_args.args
    return d, state, questions["action"]["criteria"]


@pytest.fixture(autouse=True)
def _no_records(monkeypatch):
    monkeypatch.setattr(intents, "last_seen", lambda actions: dict.fromkeys(actions))
    monkeypatch.setattr(arbiter_records, "last_final", lambda **_k: "")


@pytest.mark.parametrize("axis", ["safety", "seeking"])
@pytest.mark.parametrize("pick", sorted(ALL))
def test_both_drives_can_go_to_any_of_the_five(axis, pick):
    d, _state, criteria = _fire(axis, pick=pick)
    assert set(criteria) == ALL
    assert (d.branch, d.action) == ("action", pick)


@pytest.mark.parametrize("axis", ["safety", "seeking"])
def test_only_what_can_be_done_is_offered(axis):
    """**反証の側**：カメラが無ければ部屋を、道具が無ければその先を並べない。"""
    _d, _s, criteria = _fire(axis, pick="get_news", can_see=False, extra=("get_news",))
    assert set(criteria) == {"get_news", "search_deferred"}


def test_each_choice_says_how_long_ago_it_was_looked_at(monkeypatch):
    hours = {"look": 0.5, "get_news": 14.2, "get_weather": 5.0, "get_football": 30.0}

    now = datetime.now(timezone.utc)
    monkeypatch.setattr(
        intents,
        "last_seen",
        lambda actions: {
            a: now - timedelta(hours=hours[a]) if a in hours else None for a in actions
        },
    )
    _d, _s, c = _fire("safety")
    assert "前に見たのは 1 時間以内" in c["look"] and "部屋" in c["look"]
    assert "前に見たのは 14 時間前" in c["get_news"]
    assert "前に見たのは 5 時間前（予報は半日ほどで新しくなる）" in c["get_weather"]
    assert "前に見たのは 30 時間前" in c["get_football"]
    assert "前に見た記録は無い" in c["search_deferred"]


def test_no_choice_has_a_time_when_the_records_cannot_be_read(monkeypatch):
    """**反証の側**：読めないときは、どの先にも時間を書かない。"""

    def last_seen(_actions):
        raise RuntimeError("DB")

    monkeypatch.setattr(intents, "last_seen", last_seen)
    _d, _s, c = _fire("seeking")
    assert set(c) == ALL and not any("前に見た" in t for t in c.values())


def test_the_arbiter_sees_the_mood_line_on_a_firing():
    pi = "[内部状態(PI)] 気分：快 0.10 / 発火：SAFETY（安心したい）"
    _d, state, _c = _fire("safety", pi_ctx=pi)
    assert f"[いまの作業状態]\n{pi}\n" in state
    _d, state, _c = _fire("safety")
    assert "内部状態" not in state  # **反証の側**：読めなければ何も足さない


def test_the_two_voices_differ_by_what_they_look_for(monkeypatch):
    from familiar_agent.config import DriveConfig

    monkeypatch.delenv("VOICE_SAFETY", raising=False)
    monkeypatch.delenv("VOICE_SEEKING", raising=False)
    cfg = DriveConfig()
    assert "前に見てから時間がたって、いまどうなっているか分からない" in cfg.voice_safety
    assert "まだ知らないこと" in cfg.voice_seeking
    for voice in (cfg.voice_safety, cfg.voice_seeking):  # 気分で行き先を決める文は書かない
        assert "沈" not in voice and "嬉し" not in voice


# ---- 首を振り続けない（環-bo・情-r を、SEEKING が部屋を見たときにも） ----------------------------


def _limit(axis, returned):
    req = SimpleNamespace(trigger_kind="情動", fired_axis=axis)
    settled = MoodPAD(p=0.3, pn=0.01, a=0.3, dom=0.9)
    with patch("familiar_agent.db.read_if_free", return_value=(True, settled)):
        return max_chain_now(req, 5, frozenset(returned))


def test_seeking_that_looks_around_ends_by_the_mood_too():
    assert _limit("seeking", {"look"}) == _limit("safety", {"look"}) == 2
    # **反証の側**：調べものの帰りは、これまでどおり安全弁の上限まで続けられる。
    assert _limit("seeking", {"search_deferred"}) == 5
    assert _limit("seeking", ()) == 5


@pytest.mark.parametrize(
    ("axis", "returned", "quiet"),
    [
        ("safety", {"look"}, True),
        ("safety", {"get_news"}, True),
        ("seeking", {"look"}, True),
        ("seeking", {"search_deferred"}, False),
        ("bond", {"look"}, False),
    ],
)
def test_a_look_around_at_the_cap_closes_without_the_main_llm(axis, returned, quiet):
    from familiar_agent.loop.event_loop import InformationProcessing

    ip = InformationProcessing.__new__(InformationProcessing)
    ip._req = SimpleNamespace(trigger_kind="情動", fired_axis=axis)
    ip._returned_now = frozenset(returned)
    assert ip._quiet_at_cap() is quiet


def test_what_safety_found_on_the_net_may_be_told_later(monkeypatch):
    """SAFETY が見たニュースや天気も、SEEKING と同じく知らせる値打ちを判定する（記-ag 段 2）。"""
    from familiar_agent.loop import prefetch
    from tests.test_prefetched_notices import _loop

    seen: list = []

    async def keep(_agent, results, *, now):
        seen.append(results)
        return True

    monkeypatch.setattr(prefetch, "keep", keep)

    async def run():
        for axis in ("safety", "bond"):
            ip = _loop(trigger_kind="情動", axis=axis, results=f"- {axis}")
            ip._keep_prefetched()
            await asyncio.gather(*ip._verdict_tasks)

    asyncio.run(run())
    assert seen == ["- safety"]


def test_the_line_for_the_arbiter_does_not_add_to_the_measure_log(monkeypatch):
    """計測ログの気分は、REST がふだんの幅を測り直す材料なので、調停のぶんを二重に書かない。"""
    from familiar_agent.core import measure
    from familiar_agent.drive_register import AiDrivers
    from familiar_agent.loop.generator import _pi_ctx
    from familiar_agent.mood_register import REST_PAD, load_current_usual_range  # noqa: F401
    from tests.test_inner_state_words import _USUAL

    monkeypatch.setattr("familiar_agent.mood_register.load_current_mood", lambda: REST_PAD)
    monkeypatch.setattr("familiar_agent.mood_register.load_current_usual_range", lambda: _USUAL)
    monkeypatch.setattr("familiar_agent.drive_register.load_current_drives", lambda: AiDrivers())
    wrote: list = []
    monkeypatch.setattr(measure, "record", lambda name, **_k: wrote.append(name))
    req = SimpleNamespace(fired_axis="safety")
    assert "発火：SAFETY" in _pi_ctx(req, record=False) and wrote == []
    _pi_ctx(req)
    assert wrote == ["気分", "欲求"]


def test_the_mood_is_read_without_stopping_the_loop(monkeypatch):
    """DB の錠がふさがっていて気分を読むのに時間がかかっても、耳や合図のループは回り続ける（見直しの指摘・環-be）。"""
    import time

    from familiar_agent.loop import event_loop

    monkeypatch.setattr(event_loop, "_pi_ctx", lambda _req, **_k: time.sleep(0.3) or "行")
    ip = event_loop.InformationProcessing.__new__(event_loop.InformationProcessing)
    ip._req = SimpleNamespace(trigger_kind="情動", fired_axis="safety")

    async def run():
        ticks = 0
        task = asyncio.ensure_future(ip._pi_for_arbiter(()))
        while not task.done():
            await asyncio.sleep(0.02)
            ticks += 1
        return task.result(), ticks

    line, ticks = asyncio.run(run())
    assert line == "行" and ticks >= 5
    monkeypatch.setattr(event_loop, "_PI_READ_SEC", 0.05)
    assert asyncio.run(ip._pi_for_arbiter(())) == ""  # 読めなければ何も足さずに進む
    assert asyncio.run(ip._pi_for_arbiter((("look", False, "部屋"),))) == ""  # 帰りには足さない
    ip._req.trigger_kind = "発話"
    assert asyncio.run(ip._pi_for_arbiter(())) == ""
