"""記-al 段 3 前半：自分から話しかけた声の手応えを残し、次に話しかけるときの材料にする（決定 8）。"""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

from familiar_agent.core import reaction as rx
from familiar_agent.core import talk_feedback as tf
from familiar_agent.core.window_talk import Turn


def _out(kind: str, said: str, text: str) -> rx.Outcome:
    return rx.Outcome(kind, said, text, reply_id="f" if kind == rx.REPLY else "")


def test_only_talking_voices_are_kept_newest_first():
    turns = [
        Turn(True, "s1", "雨が降りそうだね", asks=True, talking=True),
        Turn(False, "f1", "そうだね"),
        Turn(True, "s2", "傘はある？"),  # 答えの続き（話しかけた声ではない）
    ]
    got = tf.note({"recent": [{"kind": rx.NO_REPLY, "text": "前の話"}]}, rx.outcomes(turns), turns)
    assert [r["text"] for r in got["recent"]] == ["雨が降りそうだね", "前の話"]
    assert got["recent"][0]["kind"] == rx.REPLY


def test_the_list_is_capped_and_long_voices_are_shortened():
    turns = [Turn(True, "s1", "あ" * 300, asks=True, talking=True)]
    state: dict = {}
    for _ in range(tf.KEEP + 3):
        state = tf.note(state, rx.outcomes(turns), turns)
    assert len(state["recent"]) == tf.KEEP
    assert len(state["recent"][0]["text"]) <= rx.TEXT_MAX + 1
    assert state["recent"][0]["kind"] == rx.NO_REPLY


def test_a_talking_voice_followed_by_another_voice_is_not_kept():
    turns = [
        Turn(True, "s1", "お昼は何食べた？", asks=True, talking=True),
        Turn(True, "s2", "今日は寒いね", asks=True, talking=True),
        Turn(False, "f1", "寒いね"),
    ]
    got = tf.note({}, rx.outcomes(turns), turns)
    # 途中の声と見分けられないので、反応の分からない声は残さない。
    assert [(r["kind"], r["text"]) for r in got["recent"]] == [(rx.REPLY, "今日は寒いね")]


def test_an_unreadable_history_is_not_overwritten(monkeypatch):
    from tests.test_reactions_after_paju_speaks import _settle

    saved: list = []
    monkeypatch.setattr(tf, "load_checked", lambda: (False, {}))
    monkeypatch.setattr(tf, "store", lambda s: saved.append(s) or True)  # 錠の中の update が呼ぶ
    _settle(monkeypatch, [Turn(True, "s1", "雨だね", asks=True, talking=True)], feedback=True)
    assert saved == []


def test_prefetched_notices_are_not_kept():
    turns = [Turn(True, "s1", "雨が降りそうです", asks=True)]
    assert tf.note({}, rx.outcomes(turns), turns) == {}


def test_the_frame_shows_both_sides():
    state = {
        "recent": [
            {"kind": rx.REPLY, "text": "雨が降りそうだね"},
            {"kind": rx.NO_REPLY, "text": "お昼は何食べた？"},
            {"kind": rx.FADED, "text": "今日は寒いね"},
        ]
    }
    text = tf.frame(state)
    assert text.startswith(tf.HEADING)
    assert "返事があった話：「雨が降りそうだね」" in text
    assert "返事がなかった話：「お昼は何食べた？」「今日は寒いね」" in text


def test_no_frame_without_history():
    assert tf.frame({}) == ""
    assert tf.frame({"recent": []}) == ""


def test_settling_records_talking_voices(monkeypatch):
    """結んだら、話しかけた声の手応えを残す（読んで足して書く）。"""
    from tests.test_reactions_after_paju_speaks import _settle

    saved: list = []
    monkeypatch.setattr(tf, "load_checked", lambda: (True, {}))
    monkeypatch.setattr(tf, "store", lambda s: saved.append(s) or True)
    turns = [Turn(True, "s1", "雨が降りそうだね", asks=True, talking=True)]
    _settle(monkeypatch, turns, feedback=True)
    assert saved and saved[0]["recent"][0]["kind"] == rx.NO_REPLY


def test_the_talking_request_carries_the_frame(monkeypatch):
    from familiar_agent.loop.event_loop import InformationProcessing

    ip = InformationProcessing.__new__(InformationProcessing)
    ip._talking = MagicMock(return_value=True)  # type: ignore[method-assign]
    monkeypatch.setattr(tf, "load", lambda: {"recent": [{"kind": rx.REPLY, "text": "雨の話"}]})
    assert "返事があった話：「雨の話」" in ip._feedback_frame()
    ip._talking = MagicMock(return_value=False)  # type: ignore[method-assign]
    assert ip._feedback_frame() == ""


def test_a_quick_reply_does_not_drop_the_talking_mark(monkeypatch):
    """書くあいだに返事が次の求めを始めても、話しかけた声の印を落とさない（見直しの指摘）。"""
    from unittest.mock import AsyncMock

    from tests.test_a_named_request_reopens_the_window import _closed_ip

    ip = _closed_ip(monkeypatch, named=False, kind="情動")
    ip._req.fired_axis = "bond"
    got: list = []
    ip._talk_line = lambda *a, turn=None, **k: got.append(turn)  # type: ignore[method-assign]
    ip._note_record = MagicMock()  # type: ignore[method-assign]

    async def _write(*a, **k):
        ip._req.trigger_kind = "発話"  # 書くあいだに家族の返事が次の求めを始めた
        ip._req.fired_axis = ""
        return "s1"

    ip._write_said = AsyncMock(side_effect=_write)  # type: ignore[method-assign]
    asyncio.run(ip._record_said("雨が降りそうだね"))
    assert got and got[0].talking and got[0].asks


def test_a_reply_during_the_write_stays_after_the_voice(monkeypatch):
    """書くあいだに家族の返事が届いても、声のあとに並び、声には書けた id が埋まる（見直しの指摘）。"""
    from unittest.mock import AsyncMock

    from tests.test_a_named_request_reopens_the_window import _closed_ip

    ip = _closed_ip(monkeypatch, named=False, kind="情動")
    ip._req.fired_axis = "bond"
    ip._in_window = lambda: True  # type: ignore[method-assign]
    talk = ip._window_talk()

    async def _write(*a, **k):
        ip._talk_line("家族", "降りそうだね", "f1", turn=Turn(False, "f1", "降りそうだね"))
        return "s1"

    ip._write_said = AsyncMock(side_effect=_write)  # type: ignore[method-assign]
    ip._arm_settle = lambda: None  # type: ignore[method-assign]
    asyncio.run(ip._record_said("雨が降りそうだね"))
    assert [(t.paju, t.obs_id) for t in talk.turns[-2:]] == [(True, "s1"), (False, "f1")]
    assert rx.outcomes(talk.turns[-2:])[0].kind == rx.REPLY
