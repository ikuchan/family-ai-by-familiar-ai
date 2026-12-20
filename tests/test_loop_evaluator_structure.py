"""evaluator の切り出し（loop/evaluator.py）の構造確認。

agent.py から評価器（軽量LLM を使う感情・要約・相手気分・発話前の検査）を
独立モジュールへ分離したことを、振る舞いではなく構造で確かめる少数のテスト。
"""

from __future__ import annotations

import inspect

import pytest


def test_evaluator_class_exists_with_injected_backends() -> None:
    """Evaluator は utility_backend と backend を受け取って構築される。"""
    from familiar_agent.loop.evaluator import Evaluator

    ev = Evaluator(utility_backend="U", backend="B")
    assert ev._utility_backend == "U"
    assert ev.backend == "B"


def test_evaluator_exposes_public_methods() -> None:
    """3つの評価メソッドを公開シグネチャで持つ（発話前の検査は出-au 段 5-3 で Jev へ移した）。"""
    from familiar_agent.loop.evaluator import Evaluator

    for name in (
        "emotion_for_turn",
        "summarize_exchange",
        "infer_companion_mood",
    ):
        assert callable(getattr(Evaluator, name)), name


def test_module_helpers_moved_out_of_agent() -> None:
    """A_GATE は evaluator 側にある。感情と気分の判定は `core/jev_judges`（出-au 段 5-6）。"""
    from familiar_agent.core import jev_judges
    from familiar_agent.loop import evaluator as ev

    assert hasattr(ev, "A_GATE")
    assert hasattr(jev_judges, "judge_emotion") and hasattr(jev_judges, "judge_companion_mood")


def test_agent_does_not_redefine_evaluator_bodies() -> None:
    """agent.py に評価器の本体（プロンプト定義・PAD 評価関数）が残っていない。"""
    import familiar_agent.agent as agent_mod

    src = inspect.getsource(agent_mod)
    assert "_EMOTION_PAD_PROMPT = " not in src, "PAD プロンプトが agent.py に残存"
    assert "_COMPANION_MOOD_PROMPT = " not in src, "相手気分プロンプトが agent.py に残存"
    assert "async def _evaluate_emotion_pad" not in src, "PAD 評価関数が agent.py に残存"


@pytest.mark.asyncio
async def test_emotion_for_turn_returns_pad_arousal_and_label() -> None:
    """emotion_for_turn は (PAD, A, ラベル) を返す。**測れなければ PAD は None**（050）。

    A_gate 未満では評価器を呼ばないので PAD は未測定になる。A は機械値なので返り、
    ラベルは `neutral`（`observations.emotion` は NOT NULL の粗い分類で、正は PAD）。
    """
    from familiar_agent.loop.evaluator import Evaluator

    ev = Evaluator(utility_backend=object(), backend=object())
    pad, arousal, label = await ev.emotion_for_turn("淡々とした文", arousal=0.0)
    assert pad is None
    assert arousal == 0.0
    assert label == "neutral"


@pytest.mark.asyncio
async def test_emotion_for_turn_passes_what_the_family_said(monkeypatch) -> None:
    """家族の言葉も見立てに渡す（情-t・2026-12-19）。"""
    from familiar_agent.core import jev_judges
    from familiar_agent.loop.evaluator import Evaluator

    seen = {}

    async def fake(client, **kw):
        seen.update(kw)
        return None, kw["arousal"]

    monkeypatch.setattr(jev_judges, "judge_emotion", fake)
    ev = Evaluator(utility_backend=object(), backend=object())
    await ev.emotion_for_turn("おめでとう", arousal=0.6, heard="勝ったよ")
    assert seen["heard"] == "勝ったよ" and seen["text"] == "おめでとう"
