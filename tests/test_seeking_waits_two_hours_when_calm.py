"""SEEKING は平静で 2 時間（`設計方針_自尊と期待` 決定 166、2026-12-22 本人「普通の時に２時間くらい」）。

前は 5 分、同じ日に 30 分を経て 2 時間にした。
"""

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
        (REST_PAD, 120),
        (MoodPAD(p=0.08, pn=0.18, a=0.50, dom=0.36), 212),  # 返事がなかった直後
        (MoodPAD(p=0.06, pn=0.35, a=0.50, dom=0.30), 368),  # つらい
        (MoodPAD(p=0.50, pn=0.05, a=0.55, dom=0.62), 56),  # とても嬉しい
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

    assert after(118) < CFG.theta_fire <= after(122)


def test_a_question_soon_after_a_search_is_not_unpleasant_for_longer_than_before():
    """間隔を延ばしても、満たされた直後に質問で不快になる時間は、前と同じ約 2.5 分のまま（感情の見立て 決定 (5) の境）。"""
    from familiar_agent.config import TurnEmotionConfig

    per_minute = CFG.rate * CFG.learn * CFG.bias_seeking * 60
    assert TurnEmotionConfig().seek_line / per_minute == pytest.approx(2.5, abs=0.1)


@pytest.mark.parametrize("axis", ["seeking", "safety"])
def test_a_calm_night_passes_without_a_firing(axis):
    """深夜（23〜7 時の 8 時間）は、平静なら 1 回も動かない（本人「深夜はこの２つ減ってほしい」）。

    **反証の側**：同じ 8 時間でも、昼の速さなら動く。
    """

    def after_8_hours(mult: float) -> float:
        return 8 * 3600 * CFG.rate * CFG.learn * mult * getattr(g_d(REST_PAD, CFG), axis)

    assert after_8_hours(CFG.mult_quiet) < CFG.theta_fire / 2
    assert after_8_hours(CFG.mult) >= CFG.theta_fire
