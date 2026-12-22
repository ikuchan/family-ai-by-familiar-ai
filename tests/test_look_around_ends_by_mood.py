"""環-bo：自分から見回る求め（safety の軸の情動）の反復の上限を、そのときの気分で決める（2026-12-18 本人）。

12/01〜18 の見回りでは、look の帰りに調停が 726 回中 723 回「もう一度見る」を選び、126 回が安全弁の上限（5 回）まで
首を動かし続けた。上限を気分から決め、沈んでいれば早く終える（向きは記-al 決定 163・2026-12-22 本人）。
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

from familiar_agent.loop.iteration import max_chain_now
from familiar_agent.mood_register import MoodPAD, REST_PAD

LOW = MoodPAD(p=0.08, pn=0.18, a=0.50, dom=0.36)


def _it(trigger_kind: str, fired_axis: str) -> SimpleNamespace:
    return SimpleNamespace(trigger_kind=trigger_kind, fired_axis=fired_axis)


def _limit(req: SimpleNamespace, mood: MoodPAD) -> int:
    with patch("familiar_agent.db.read_if_free", return_value=(True, mood)):
        return max_chain_now(req, 5)


def test_a_low_look_around_ends_early():
    assert _limit(_it("情動", "safety"), LOW) == 2
    assert _limit(_it("情動", "safety"), REST_PAD) == 3


def test_other_requests_keep_the_safety_valve():
    """**反証の側**：会話の求めと、ほかの軸の情動は、これまでどおり安全弁の上限を使う。"""
    assert _limit(_it("発話", ""), LOW) == 5
    assert _limit(_it("情動", "seeking"), LOW) == 5


def test_an_unreadable_mood_keeps_the_safety_valve():
    """気分を読めない（DB の錠がふさがっている・落ちた）ときは、待たずに平静の気分で決める（見直しの指摘）。

    安全弁の上限に戻すと、錠がふさがった回から見回りがまた長くなる（2 回目の見直しの指摘）。
    """
    req = _it("情動", "safety")
    with patch("familiar_agent.db.read_if_free", return_value=(False, None)):
        assert max_chain_now(req, 5) == 3
    with patch("familiar_agent.db.read_if_free", side_effect=RuntimeError("DB が落ちた")):
        assert max_chain_now(req, 5) == 3
