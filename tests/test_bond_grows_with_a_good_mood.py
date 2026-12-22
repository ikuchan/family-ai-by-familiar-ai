"""BOND は、快が高いほど速く、不快が高いほど遅く溜まる（`設計方針_自尊と期待` 決定 8・113・160、2026-12-22 本人）。

本人「強いでいいですが、平均的な時間をもっと伸ばしておきたいです。」「6 時間」。時間は、誰かが映っている時間で数える。
"""

from __future__ import annotations

import pytest

from familiar_agent.config import DriveConfig
from familiar_agent.core.drive_dynamics import accumulate, g_d
from familiar_agent.drive_register import AiDrivers
from familiar_agent.mood_register import REST_PAD, MoodPAD

CFG = DriveConfig()


def _hours(mood: MoodPAD) -> float:
    return CFG.theta_fire / (CFG.rate * CFG.learn * g_d(mood, CFG).bond) / 3600


def test_a_calm_paju_wants_to_talk_after_six_hours():
    assert _hours(REST_PAD) == pytest.approx(6.0, abs=0.1)


@pytest.mark.parametrize(
    ("mood", "hours"),
    [
        (MoodPAD(p=0.22, pn=0.10, a=0.55, dom=0.52), 2.3),  # 少し嬉しい
        (MoodPAD(p=0.50, pn=0.08, a=0.60, dom=0.55), 0.6),  # とても嬉しい
        (MoodPAD(p=0.08, pn=0.18, a=0.50, dom=0.36), 12.3),  # 返事がなかった直後
    ],
)
def test_the_times_shown_to_the_family(mood, hours):
    assert _hours(mood) == pytest.approx(hours, abs=0.15)


def test_displeasure_alone_slows_it():
    sad = MoodPAD(p=REST_PAD.p, pn=0.4, a=REST_PAD.a, dom=REST_PAD.dom)
    assert g_d(sad, CFG).bond < g_d(REST_PAD, CFG).bond


def test_it_does_not_fire_before_the_time_and_does_after():
    """係数でなく溜まり方で見る：誰かが映っている 5.5 時間では届かず、6.5 時間では届く。"""

    def after(hours: float) -> float:
        d = AiDrivers()
        for _ in range(int(hours * 60)):
            d = accumulate(d, REST_PAD, dt=60.0, cfg=CFG, occupied=True)
        return d.bond

    assert after(5.5) < CFG.theta_fire <= after(6.5)
