"""SAFETY は平静で 2 時間、沈むと遅くなり、嬉しいと速くなる（`設計方針_自尊と期待` 決定 75・163、2026-12-22 本人）。

本人「セーフティ多すぎませんか？」→「おすすめで」。前は平静で 20 分、沈むほど速かった。家では会話の多い日に
1 日 32 回、1 時間に 6 回まで動いていた。同じ日に 1 時間を経て、「普通の時に２時間くらい」で 2 時間にした。
"""

from __future__ import annotations

import pytest

from familiar_agent.config import DriveConfig
from familiar_agent.core.drive_dynamics import accumulate, g_d, look_around_limit
from familiar_agent.drive_register import AiDrivers
from familiar_agent.mood_register import REST_PAD, MoodPAD

CFG = DriveConfig()
NO_REPLY = MoodPAD(p=0.08, pn=0.18, a=0.50, dom=0.36)
HARD = MoodPAD(p=0.06, pn=0.35, a=0.50, dom=0.30)
HAPPY = MoodPAD(p=0.50, pn=0.05, a=0.55, dom=0.62)


@pytest.mark.parametrize(
    ("mood", "minutes"), [(REST_PAD, 120), (NO_REPLY, 206), (HARD, 329), (HAPPY, 71)]
)
def test_the_times_shown_to_the_family(mood, minutes):
    got = CFG.theta_fire / (CFG.rate * CFG.learn * g_d(mood, CFG).safety) / 60
    assert got == pytest.approx(minutes, abs=5)


def test_it_does_not_fire_before_two_hours_and_does_after():
    def after(minutes: int) -> float:
        d = AiDrivers()
        for _ in range(minutes):
            d = accumulate(d, REST_PAD, dt=60.0, cfg=CFG)
        return d.safety

    assert after(115) < CFG.theta_fire <= after(125)


def test_a_low_paju_looks_at_fewer_places():
    """見る数（上限−1）：平静 2、沈むと 1、とても嬉しいと 3。

    **反証の側**：少し明るいだけなら平静と同じ 2。どれだけ自信があっても 3 まで（首を振り続けない・環-bo）。
    """
    assert [look_around_limit(m, 5) - 1 for m in (REST_PAD, NO_REPLY, HARD, HAPPY)] == [2, 1, 1, 3]
    assert look_around_limit(MoodPAD(p=0.17, pn=0.06, a=0.50, dom=0.58), 5) - 1 == 2
    assert look_around_limit(MoodPAD(p=0.50, pn=0.01, a=0.50, dom=0.90), 5) - 1 == 3
