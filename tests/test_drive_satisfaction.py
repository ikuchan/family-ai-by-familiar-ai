"""充足放電ルート（案Y）：ターン完了時に軽量LLMが満たされた drive を発火時と同じ全放電。

ゲートは drive 値でなく W/MI・E（PAD 距離）・行動から作る（機構的循環を避ける）。
純関数（ゲート判定・PAD 距離・出力パース・放電適用）をここで検証する。
"""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from familiar_agent.config import DriveConfig
from familiar_agent.core.drive_satisfaction import (
    apply_satisfaction,
    pad_distance,
    satisfaction_gate,
)
from familiar_agent.drive_register import AiDrivers
from familiar_agent.mood_register import MoodPAD


# ── Config：フラグと PAD 距離しきい値 ────────────────────────────────────────


def test_satisfy_flag_default_on():
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("DRIVE5_SATISFY_LLM", None)
        assert DriveConfig().satisfy_llm is True  # 新機能を前提＝既定 on


def test_satisfy_flag_env_off():
    with patch.dict(os.environ, {"DRIVE5_SATISFY_LLM": "0"}, clear=False):
        assert DriveConfig().satisfy_llm is False


def test_satisfy_gate_pad_dist_default():
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("DRIVE5_SATISFY_PAD_DIST", None)
        assert DriveConfig().satisfy_gate_pad_dist == 0.2


# ── PAD 距離（L2・上下両方向を拾う） ─────────────────────────────────────────


def test_pad_distance_zero_for_same():
    assert pad_distance(MoodPAD(), MoodPAD()) == pytest.approx(0.0)


def test_pad_distance_captures_downward_move():
    # arousal が下がる（鎮まる・REST 充足方向）も距離として拾う
    d = pad_distance(MoodPAD(a=0.5), MoodPAD(a=0.2))
    assert d == pytest.approx(0.3, abs=1e-9)


# ── ゲート（drive 非依存 OR） ────────────────────────────────────────────────


def test_gate_true_when_memories_nonempty():
    cfg = DriveConfig()
    assert (
        satisfaction_gate(memories_nonempty=True, pad_move=0.0, action_used=False, cfg=cfg) is True
    )


def test_gate_true_when_pad_move_over_threshold():
    cfg = DriveConfig()
    assert (
        satisfaction_gate(memories_nonempty=False, pad_move=0.25, action_used=False, cfg=cfg)
        is True
    )


def test_gate_true_when_action_used():
    cfg = DriveConfig()
    assert (
        satisfaction_gate(memories_nonempty=False, pad_move=0.0, action_used=True, cfg=cfg) is True
    )


def test_gate_false_when_flat_turn():
    cfg = DriveConfig()
    assert (
        satisfaction_gate(memories_nonempty=False, pad_move=0.1, action_used=False, cfg=cfg)
        is False
    )


# ── 出力パース（満たされた軸の部分集合） ─────────────────────────────────────


# ── 放電適用（発火時と同じ全放電・他軸不変） ─────────────────────────────────


def test_apply_satisfaction_discharges_named_axes():
    out = apply_satisfaction(AiDrivers(bond=0.9, seeking=0.7), frozenset({"bond"}))
    assert out.bond == pytest.approx(0.0, abs=1e-2)  # 全放電
    assert out.seeking == pytest.approx(0.7)  # 他軸は不変


def test_apply_satisfaction_empty_noop():
    src = AiDrivers(bond=0.9)
    out = apply_satisfaction(src, frozenset())
    assert out.bond == pytest.approx(0.9)


# ── agent 結線：フラグ／ゲートで軽量LLM の起動可否（DB 非依存） ──────────────

import asyncio  # noqa: E402
from unittest.mock import AsyncMock, MagicMock  # noqa: E402

from familiar_agent.agent import EmbodiedAgent  # noqa: E402


def _mock_agent(satisfy_llm: bool, complete_ret: str = "none"):
    cfg = DriveConfig()
    cfg.satisfy_llm = satisfy_llm
    s = MagicMock()
    s._drive_config = lambda: cfg
    s._utility_backend = MagicMock()
    s._utility_backend.complete = AsyncMock(return_value=complete_ret)
    return s


def _run(s, **kw):
    asyncio.run(EmbodiedAgent._maybe_discharge_satisfied_drives(s, **kw))


def test_wiring_flag_off_skips_llm():
    s = _mock_agent(satisfy_llm=False)
    _run(
        s,
        user_input="hi",
        final_text="ok",
        emotion_pad=MoodPAD(p=0.9, a=0.9),
        memories=[{"x": 1}],
        camera_used=True,
    )
    s._utility_backend.complete.assert_not_called()


def test_wiring_gate_fail_skips_llm():
    # フラグ on でも、W空・E中立・行動なし＝ゲート不成立で LLM を呼ばない
    s = _mock_agent(satisfy_llm=True)
    _run(
        s, user_input="hi", final_text="ok", emotion_pad=MoodPAD(), memories=None, camera_used=False
    )
    s._utility_backend.complete.assert_not_called()


def test_wiring_gate_pass_calls_llm():
    # W 非空でゲート成立 → LLM 起動（none 応答なので DB へは行かない）
    s = _mock_agent(satisfy_llm=True, complete_ret="none")
    _run(
        s,
        user_input="hi",
        final_text="ok",
        emotion_pad=MoodPAD(),
        memories=[{"x": 1}],
        camera_used=False,
    )
    s._utility_backend.complete.assert_awaited_once()


# ── rest は会話で満たされない（2026-10-07 実機）──────────────────────────────
#
# 実機 2026-10-07 00:53、誰も居ない夜のひとりのターンが「静かに待ってよっと。」で黙って終わり、軽量LLM が
# rest を「満たされた」と答えて全放電した。0 から溜め直すと静穏時間のうちに発火へ届かず、蒸留（REST 内省）が
# 回らなかった。rest が 0 に戻るのは、rest 自身の発火（内省か自発の求め）のときだけにする（本人の決定ア）。


def test_rest_is_not_a_satisfiable_axis():
    from familiar_agent.core.drive_satisfaction import SATISFIABLE_AXES

    assert "rest" not in SATISFIABLE_AXES
    assert set(SATISFIABLE_AXES) == {"seeking", "bond", "safety"}


def test_apply_satisfaction_leaves_rest_alone():
    out = apply_satisfaction(AiDrivers(rest=0.3, seeking=0.7), frozenset({"rest", "seeking"}))
    assert out.rest == pytest.approx(0.3)  # rest は触らない
    assert out.seeking == pytest.approx(0.0, abs=1e-2)  # ほかはいまどおり


def test_the_judge_is_not_offered_rest(monkeypatch):
    seen: dict = {}

    async def fake_ask_subset(backend, prompt, *, choices, **kw):
        seen["prompt"], seen["choices"] = prompt, choices
        return None

    monkeypatch.setattr("familiar_agent.core.structured_ask.ask_subset", fake_ask_subset)
    s = _mock_agent(satisfy_llm=True)
    _run(
        s,
        user_input="",
        final_text="んー、まだ誰も居ないみたいだね。静かに待ってよっと。",
        emotion_pad=MoodPAD(),
        memories=[{"x": 1}],
        camera_used=False,
    )
    assert "rest" not in seen["choices"]
    assert "rest" not in seen["prompt"]
    assert "seeking" in seen["prompt"] and "safety" in seen["prompt"]
    assert "認めてもらう" in seen["prompt"]  # 承認は bond が満たされる（記-al 決定 1）


def test_a_rest_answer_touches_nothing(monkeypatch):
    """00:53 の形：判定が rest と答えても、DB へ行かない。"""
    get_db = MagicMock(side_effect=AssertionError("DB に触れた"))
    monkeypatch.setattr("familiar_agent.db.get_db", get_db)
    s = _mock_agent(satisfy_llm=True, complete_ret="rest")
    _run(
        s,
        user_input="",
        final_text="静かに待ってよっと。",
        emotion_pad=MoodPAD(),
        memories=[{"x": 1}],
        camera_used=False,
    )
    get_db.assert_not_called()
