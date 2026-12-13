"""記-al 段 3 後半：話しかけた声の返事の率で、夜に bond・esteem の学習倍率を少しずつ動かす（決定 7）。"""

from __future__ import annotations

from familiar_agent.config import DriveConfig
from familiar_agent.core import drive_dynamics as dd
from familiar_agent.drive_register import AiDrivers
from familiar_agent.mood_register import REST_PAD
from familiar_agent.core import reaction as rx
from familiar_agent.core import settings
from familiar_agent.core import talk_feedback as tf
from familiar_agent.core.window_talk import Turn
from familiar_agent.loop import rest_settings as rs


def test_counts_are_added_when_noted():
    turns = [Turn(True, "s1", "雨だね", asks=True, talking=True), Turn(False, "f1", "うん")]
    state = tf.note({"asked": 2, "answered": 0}, rx.outcomes(turns), turns)
    assert (state["asked"], state["answered"]) == (3, 1)
    lone = [Turn(True, "s2", "寒いね", asks=True, talking=True)]
    state = tf.note(state, rx.outcomes(lone), lone)
    assert (state["asked"], state["answered"]) == (4, 1)


def test_the_learning_fields_are_registered():
    for f in ("DriveConfig.learn_bond", "DriveConfig.learn_esteem"):
        s = settings.get(f)
        assert s is not None and s.lo < 1.0 < s.hi


def _changes(asked, answered, cur=1.0):
    return rs.adjust_talk_learn({"asked": asked, "answered": answered}, current=lambda f: cur)


def test_answered_talk_raises_the_rate():
    got = _changes(2, 1)
    assert {f for f, _, _ in got} == {"DriveConfig.learn_bond", "DriveConfig.learn_esteem"}
    assert all(after > before for _, before, after in got)


def test_unanswered_talk_lowers_the_rate():
    assert all(after < before for _, before, after in _changes(3, 1))


def _quiet(talked_on: str, cur: float, today: str = "2026-12-14"):
    state = {"asked": 0, "answered": 0, "talked_on": talked_on}
    return rs.adjust_talk_learn(state, current=lambda f: cur, today=today)


def test_a_few_quiet_days_keep_the_rate():
    """話しかけない日が少ないうちは戻さない（まれな話しかけの学びを積み上げる・決定 7「続けば」）。"""
    assert _quiet("2026-12-13", 1.1) == []
    assert _quiet("2026-12-12", 1.1) == []


def test_quiet_calendar_days_drift_back_to_one():
    """最後に話しかけた日から 3 日過ぎたら戻す。止まっていた日も数える（暦の日）。"""
    assert all(after < before for _, before, after in _quiet("2026-12-11", 1.3))
    assert all(after > before for _, before, after in _quiet("2026-12-01", 0.7))
    assert _quiet("2026-12-11", 1.0) == []


def test_talking_marks_the_day():
    turns = [Turn(True, "s1", "雨だね", asks=True, talking=True)]
    state = tf.note({}, rx.outcomes(turns), turns, today="2026-12-14")
    assert state["talked_on"] == "2026-12-14"


def test_the_rate_stops_at_the_bounds():
    hi = settings.get("DriveConfig.learn_bond").hi
    assert _changes(2, 2, cur=hi) == []


def test_bond_grows_faster_with_a_higher_learning_rate():
    drives = AiDrivers(seeking=0, rest=0, bond=0, safety=0, esteem=0)
    base = DriveConfig(learn_bond=1.0, learn_esteem=1.0)
    fast = DriveConfig(learn_bond=1.5, learn_esteem=1.0)
    a = dd.accumulate(drives, REST_PAD, dt=10.0, cfg=base, occupied=True)
    b = dd.accumulate(drives, REST_PAD, dt=10.0, cfg=fast, occupied=True)
    assert b.bond > a.bond
    assert b.esteem == a.esteem and b.seeking == a.seeking


def test_counted_talk_is_subtracted_after_the_night(monkeypatch):
    """数え終えたぶんだけ引く。読んでから結んだ窓のぶんは次の夜に残る。"""
    stored: list = []
    monkeypatch.setattr(
        tf, "load_checked", lambda: (True, {"asked": 5, "answered": 3, "recent": []})
    )
    monkeypatch.setattr(tf, "store", lambda s: stored.append(s) or True)
    rs._talk_counts_done(4, 2, "2026-12-13")
    assert (stored[0]["asked"], stored[0]["answered"]) == (1, 1)
    assert stored[0]["learned_on"] == "2026-12-13"


def test_an_unreadable_state_is_left_alone(monkeypatch):
    stored: list = []
    monkeypatch.setattr(tf, "load_checked", lambda: (False, {}))
    monkeypatch.setattr(tf, "store", lambda s: stored.append(s) or True)
    rs._talk_counts_done(4, 2, "2026-12-13")
    assert stored == []


def test_the_rate_moves_once_a_day():
    """振り返りは 1 日に何度も来るので、その日もう動かしていれば動かさない。"""
    state = {"asked": 2, "answered": 2, "learned_on": "2026-12-13"}
    assert rs.adjust_talk_learn(state, current=lambda f: 1.3, today="2026-12-13") == []
    assert rs.adjust_talk_learn(state, current=lambda f: 1.3, today="2026-12-14")


def _night(monkeypatch, *, saves: bool = True, claims: bool = True):
    """振り返りの層 3 を、計測ログと保存を偽にして回す。"""
    import asyncio
    from unittest.mock import AsyncMock, MagicMock

    from familiar_agent import config_overrides as co
    from familiar_agent.core import measure
    from familiar_agent.core import music_suggestion as ms

    store: dict = {}
    done: list = []
    monkeypatch.setattr(measure, "read_rows", lambda: [])
    monkeypatch.setattr(measure, "read_rows_since", lambda since: [])
    monkeypatch.setattr(measure, "rotate", lambda: None)
    monkeypatch.setattr(measure, "record", lambda *a, **k: None)
    monkeypatch.setattr(rs, "adjust_timeout", AsyncMock(return_value=[]))
    monkeypatch.setattr(rs, "adjust_main_llm_cache", lambda *a, **k: [])
    monkeypatch.setattr(ms, "today", lambda: "2026-12-14")
    monkeypatch.setattr(co, "load_overrides", lambda: dict(store))
    monkeypatch.setattr(co, "clear_cache", lambda: None)
    monkeypatch.setattr(
        co, "save_override", lambda f, v: saves and (store.__setitem__(f, v) or True)
    )
    monkeypatch.setattr(tf, "load_checked", lambda: (True, {"asked": 2, "answered": 2}))
    monkeypatch.setattr(rs, "_talk_counts_done", lambda *a: done.append(a) or claims)
    agent = MagicMock()
    agent._oif.write = AsyncMock()
    asyncio.run(rs.adjust_settings(agent))
    return store, done


def test_the_rate_is_left_when_the_day_cannot_be_claimed(monkeypatch):
    """その日に動かした印を書けなければ、倍率は動かさない（同じ日に何度も動かさない）。"""
    store, done = _night(monkeypatch, claims=False)
    assert store == {} and done == [(2, 2, "2026-12-14")]


def test_the_day_is_claimed_before_the_rate_moves(monkeypatch):
    store, done = _night(monkeypatch)
    assert store == {"DriveConfig.learn_bond": 1.1, "DriveConfig.learn_esteem": 1.1}
    assert done == [(2, 2, "2026-12-14")]


def test_a_day_already_claimed_is_not_claimed_again(monkeypatch):
    """重なった振り返りが先にその日を取っていれば、取れなかったと返す（倍率を二度動かさない）。"""
    stored: list = []
    monkeypatch.setattr(
        tf, "load_checked", lambda: (True, {"asked": 0, "learned_on": "2026-12-13"})
    )
    monkeypatch.setattr(tf, "store", lambda s: stored.append(s) or True)
    assert rs._talk_counts_done(2, 1, "2026-12-13") is False
    assert stored == []


def test_a_saved_rate_reaches_the_drive_config():
    """夜の振り返りが DB に書いた倍率が、次に作る `DriveConfig` に届く（テスト DB で通す）。"""
    from familiar_agent import config_overrides as co

    co._delete_all()
    try:
        assert co.save_override("DriveConfig.learn_bond", 1.2)
        co.clear_cache()
        cfg = DriveConfig()
        assert cfg.learn_bond == 1.2 and cfg.learn_for("bond") == 1.2
        assert cfg.learn_esteem == 1.0
    finally:
        co._delete_all()
        co.clear_cache()
