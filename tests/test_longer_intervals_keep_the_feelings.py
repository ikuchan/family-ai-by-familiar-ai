"""SEEKING と SAFETY の間隔を延ばしても、感情の出方は前と同じにする（`設計方針_自尊と期待` 決定 163・166）。

本人「合わせてください」（2026-12-22）。感情の見立ては欲求の高さを読むので、前の間隔（5 分、20 分）のころの目盛りに読み替える。
"""

from __future__ import annotations

import pytest

from familiar_agent.config import TurnEmotionConfig
from familiar_agent.core.turn_emotion import PersonView, Scene, turn_emotion
from familiar_agent.drive_register import AiDrivers
from familiar_agent.mood_register import MoodPAD

K = TurnEmotionConfig()
CALM = MoodPAD()


def _feel(*, seeking: float = 0.0, safety: float = 0.0, w=None, closeness: float = 0.2):
    return turn_emotion(
        talked=True,
        text=CALM,
        w=w,
        person=PersonView(pad=CALM, n=300, closeness=closeness, usual=0.5, spread=0.1),
        scene=Scene(),
        drives=AiDrivers(seeking=seeking, safety=safety),
        esteem=0.5,
        arousal=0.5,
        k=K,
    )


def test_unusual_words_please_a_paju_that_waited_two_and_a_half_minutes_as_before():
    """平静で 2.5 分溜まった高さ（境）で、珍しい話の快は、満ちたときの半分（5 分間隔のころの 0.5 と同じ）。

    **反証の側**：探しに行った直後（0）は快が増えず、読み替えないと境での快はほぼ 0 になる。
    """
    zero, line, full = (_feel(seeking=s).p for s in (0.0, K.seek_line, 1.0))
    assert line - zero == pytest.approx((full - zero) / 2, rel=0.01)
    assert line - zero > 0.05


def test_a_sad_memory_colours_the_reply_as_much_as_before():
    """2 時間のころの平均の高さ 0.55 で、悲しい記憶の不快は、20 分のころの平均 0.31 と同じだけ出る。

    合わせるのは平均だけで、発火の直後は 20 分のころより弱い（決定 163）。
    """
    sad = MoodPAD(p=0.1, pn=0.5, a=0.5, dom=0.4)
    usual = 0.5  # いつもどおりの近さ（距離の項を 0 にする）
    now = _feel(safety=0.55, w=sad, closeness=usual).pn
    zero = _feel(safety=0.0, w=sad, closeness=usual).pn
    # 話し手の記憶（300 件・平静）が 1/4 混ざるので、記憶の側の不快は sad と平静の 3:1
    mem = sad.pn * 0.75 + CALM.pn * 0.25
    assert now - zero == pytest.approx(0.31 * (mem - CALM.pn), abs=0.01)
