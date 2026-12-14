"""話しかけやすさは感情で変わり、直接の値では動かさない（記-al の見直し・2026-12-14 本人）。

本人「話しかけやすさは、感情で制御して。直接的なパラメーターは禁止」。決定 7（話しかけた声の返事の率で、夜に bond・esteem の
学習倍率を動かす）は取り下げ、学習倍率は撤去した。話しかけた声の数と返事の数も、もう数えない。
"""

from __future__ import annotations

import dataclasses

from familiar_agent.config import DriveConfig
from familiar_agent.core import reaction as rx
from familiar_agent.core import settings
from familiar_agent.core import talk_feedback as tf
from familiar_agent.core.window_talk import Turn
from familiar_agent.loop import rest_settings as rs


def test_drive_config_has_no_per_axis_learning():
    names = {f.name for f in dataclasses.fields(DriveConfig)}
    assert not {"learn_bond", "learn_esteem"} & names
    assert not hasattr(DriveConfig, "learn_for")


def test_no_setting_moves_the_learning():
    assert not [s.field for s in settings.REGISTRY if s.field.startswith("DriveConfig.learn")]


def test_the_night_does_not_adjust_talk_learning():
    assert not hasattr(rs, "adjust_talk_learn")


def test_talks_are_not_counted():
    turns = [Turn(True, "s1", "雨だね", asks=True, talking=True), Turn(False, "f1", "うん")]
    state = tf.note(
        {"asked": 2, "answered": 1, "talked_on": "2026-12-13"}, rx.outcomes(turns), turns
    )
    assert state["recent"]  # 手応えの文は残す（[前の手応え] は別に扱う）
    assert not {"asked", "answered", "talked_on"} & set(state)
