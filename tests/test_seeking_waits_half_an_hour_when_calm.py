"""SEEKING は平静で 30 分（`設計方針_自尊と期待` 決定 166、2026-12-22 本人「はい。伸ばして」）。前は 5 分だった。"""

from __future__ import annotations

import pytest

from familiar_agent.config import DriveConfig
from familiar_agent.core.drive_dynamics import accumulate, g_d
from familiar_agent.drive_register import AiDrivers
from familiar_agent.mood_register import REST_PAD, MoodPAD

CFG = DriveConfig()


@pytest.mark.parametrize(
    ("mood", "minutes"),
    [
        (REST_PAD, 30),
        (MoodPAD(p=0.08, pn=0.18, a=0.50, dom=0.36), 52),  # 返事がなかった直後
        (MoodPAD(p=0.06, pn=0.35, a=0.50, dom=0.30), 91),  # つらい
        (MoodPAD(p=0.50, pn=0.05, a=0.55, dom=0.62), 14),  # とても嬉しい
    ],
)
def test_the_times_shown_to_the_family(mood, minutes):
    got = CFG.theta_fire / (CFG.rate * CFG.learn * g_d(mood, CFG).seeking) / 60
    assert got == pytest.approx(minutes, abs=1)


def test_it_does_not_fire_before_the_time_and_does_after():
    def after(minutes: int) -> float:
        d = AiDrivers()
        for _ in range(minutes):
            d = accumulate(d, REST_PAD, dt=60.0, cfg=CFG)
        return d.seeking

    assert after(28) < CFG.theta_fire <= after(32)


def test_a_question_soon_after_a_search_is_not_unpleasant_for_longer_than_before():
    """間隔を延ばしても、満たされた直後に質問で不快になる時間は、前と同じ約 2.5 分のまま（感情の見立て 決定 (5) の境）。"""
    from familiar_agent.config import TurnEmotionConfig

    per_minute = CFG.rate * CFG.learn * CFG.bias_seeking * 60
    assert TurnEmotionConfig().seek_line / per_minute == pytest.approx(2.5, abs=0.1)
