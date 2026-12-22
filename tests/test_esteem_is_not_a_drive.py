"""ESTEEM は溜まって発火する情動ではない（`設計方針_自尊と期待` 決定 1・2・19・20・161、2026-12-22 本人）。

自尊は裏側で動く値（`agent_state` の `self_esteem`。休むが期待との差から動かし、感情の振れと、低いときの控え方に効く）で、
そこから直接、話しかける求めを起こさない。認めてもらいたい気持ちは BOND の内なる声が持つ。
"""

from __future__ import annotations

from dataclasses import fields

from familiar_agent.config import DriveConfig, InnerStateConfig
from familiar_agent.core import drive_autonomy, settings
from familiar_agent.core.drive_dynamics import DriveFiring
from familiar_agent.core.inner_state import DRIVE_AXES, DriveP70
from familiar_agent.drive_register import AiDrivers
from familiar_agent.loop import arbiter

FOUR = {"seeking", "rest", "bond", "safety"}


def test_only_four_drives_accumulate_and_fire():
    assert {f.name for f in fields(AiDrivers)} == FOUR
    assert {f.name for f in fields(DriveFiring)} == FOUR
    assert {f.name for f in fields(DriveP70)} == FOUR
    assert {axis for axis, _l, _v in DRIVE_AXES} == FOUR
    # 残ってよいのは、自尊（`self_esteem`）が BOND の速さに効く設定だけ（決定 159）。ESTEEM の軸の設定ではない。
    bond_speed = {"c_bond_esteem", "esteem_calm", "esteem_floor"}
    for cfg in (DriveConfig, InnerStateConfig):
        assert not {f.name for f in fields(cfg) if "esteem" in f.name} - bond_speed
    assert not [s.field for s in settings.REGISTRY if "esteem" in s.field]


def test_only_bond_talks_to_the_family():
    assert drive_autonomy.TALKING_AXES == {"bond"}
    assert "esteem" not in arbiter._AFFECT_ACTIONS


def test_a_saved_row_from_before_is_still_read():
    """本番の `drive5` には `esteem` の値が残っている。読み飛ばして、ほかの軸はそのまま使う。"""
    got = AiDrivers.from_json_dict({"seeking": 0.3, "bond": 0.2, "safety": 0.6, "esteem": 0.4})
    assert got == AiDrivers(seeking=0.3, bond=0.2, safety=0.6)
    assert "esteem" not in got.to_json_dict()


def test_bond_carries_the_wish_to_be_acknowledged(monkeypatch):
    monkeypatch.delenv("VOICE_BOND", raising=False)
    voice = DriveConfig().voice_bond
    assert "認めてもらいたい気持ち" in voice and "まず話してよいかを尋ねる" in voice


def test_self_esteem_itself_stays():
    """**反証の側**：自尊の値と、低いときの控え方は残る。"""
    from familiar_agent.core import expectation
    from familiar_agent.mood_register import load_current_esteem

    assert callable(load_current_esteem) and expectation.ESTEEM_KEY == "self_esteem"
    assert arbiter._ESTEEM_LOW_NOTE
