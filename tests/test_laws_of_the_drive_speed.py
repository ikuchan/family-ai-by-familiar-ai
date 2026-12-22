"""欲求の溜まる速さが、設計文書の約束を守るか（出-eo 第 26 段・`設計方針_守るべき振る舞いの検証` §4.29）。

law は `設計方針_自尊と期待` の決定 (159)・(160)・(163)・(166)・(170) と、`設計詳細_発火_mood機構` の §2.4・§2-b・§2-c から
起こす。期待は向き（速い、遅い、変わらない）と文書の時間で書き、式の値をコードの関数で出さない。

範囲の外：居るかどうか、静穏時間、ひとりの倍率そのもの（第 15 段・`tests/test_laws_of_the_speaking_rules.py`）、REST の気分の
向き、DB への保存（`loop/tonic.step_drives`）。
"""

from __future__ import annotations

from dataclasses import replace

from hypothesis import given, settings
from hypothesis import strategies as st

from familiar_agent.config import DriveConfig
from familiar_agent.core import drive_dynamics as dd
from familiar_agent.core.solitude import Solitude
from familiar_agent.drive_register import AiDrivers
from familiar_agent.mood_register import MoodPAD

LAWFUL = settings(max_examples=300, deadline=None, derandomize=True, database=None)
CFG = DriveConfig()
HOUR = 3600.0
AXES = ("seeking", "rest", "bond", "safety")
#: 文書の平静の間隔（時間）。
DOC_CALM_HOURS = {"seeking": 2.0, "safety": 2.0, "bond": 6.0}
#: 文書の気分の向き。1 は上がると速い、-1 は上がると遅い、0 は変わらない。
DOC_MOOD = {
    "seeking": {"p": 0, "pn": -1, "a": 1, "dom": 1},
    "safety": {"p": 0, "pn": -1, "a": 0, "dom": 1},
    "bond": {"p": 1, "pn": -1, "a": 0, "dom": 1},
}

U = st.floats(min_value=0.02, max_value=0.98)
MOOD = st.builds(MoodPAD, p=U, pn=U, a=U, dom=U)
ESTEEM = st.one_of(st.none(), st.floats(min_value=0.0, max_value=1.0))
LEVEL = st.floats(min_value=0.0, max_value=1.0)
DRIVES = st.builds(AiDrivers, seeking=LEVEL, rest=LEVEL, bond=LEVEL, safety=LEVEL)


def _speed(mood: MoodPAD, esteem: float | None = None) -> AiDrivers:
    """0 から 0.5 秒で溜まる量。上の端で切られない短さ。"""
    return dd.accumulate(AiDrivers(), mood, dt=0.5, cfg=CFG, esteem=esteem)


def test_calm_intervals_are_the_documented_hours():
    """平静では、SEEKING と SAFETY は 2 時間、BOND は 6 時間で溜まりきる（決定 (160)・(163)・(166)）。"""
    for axis, hours in DOC_CALM_HOURS.items():
        for share, full in ((0.97, False), (1.03, True)):
            d = dd.accumulate(AiDrivers(), MoodPAD(), dt=hours * share * HOUR, cfg=CFG)
            assert getattr(dd.fired(d, CFG), axis) is full, (axis, share)


@LAWFUL
@given(mood=MOOD, other=U, field=st.sampled_from(["p", "pn", "a", "dom"]), esteem=ESTEEM)
def test_mood_moves_each_drive_in_the_documented_direction(mood, other, field, esteem):
    lo, hi = sorted((getattr(mood, field), other))
    if hi - lo < 1e-3:
        return
    slow = _speed(replace(mood, **{field: lo}), esteem)
    fast = _speed(replace(mood, **{field: hi}), esteem)
    for axis, signs in DOC_MOOD.items():
        a, b = getattr(slow, axis), getattr(fast, axis)
        want = signs[field]
        assert (b > a) if want > 0 else (b < a) if want < 0 else (a == b), (axis, field, a, b)


@LAWFUL
@given(mood=MOOD, one=st.floats(0.0, 1.0), two=st.floats(0.0, 1.0))
def test_low_esteem_speeds_up_bond_only(mood, one, two):
    """自尊が低いほど BOND が速い。0.2 より下では、それ以上速くしない。ほかの軸は変わらない（決定 (159)・(167)）。"""
    lo, hi = sorted((one, two))
    low, high = _speed(mood, lo), _speed(mood, hi)
    for axis in ("seeking", "rest", "safety"):
        assert getattr(low, axis) == getattr(high, axis), axis
    if hi <= 0.2:
        assert low.bond == high.bond
    elif hi - max(lo, 0.2) > 1e-3:
        assert low.bond > high.bond
    else:
        assert low.bond >= high.bond


@LAWFUL
@given(drives=DRIVES, mood=MOOD, esteem=ESTEEM, dt=st.floats(0.5, 7200.0), cut=st.floats(0.1, 0.9))
def test_splitting_the_time_gives_the_same_height(drives, mood, esteem, dt, cut):
    """蓄積は線形で、時間を 2 つに分けても同じ高さになる。0〜1 を出ず、減らない（§2.3）。"""
    whole = dd.accumulate(drives, mood, dt=dt, cfg=CFG, esteem=esteem)
    half = dd.accumulate(drives, mood, dt=dt * cut, cfg=CFG, esteem=esteem)
    both = dd.accumulate(half, mood, dt=dt * (1 - cut), cfg=CFG, esteem=esteem)
    for axis in AXES:
        w = getattr(whole, axis)
        assert abs(w - getattr(both, axis)) < 1e-9, axis
        assert getattr(drives, axis) <= w <= 1.0, axis


@LAWFUL
@given(axis=st.sampled_from(sorted(DOC_CALM_HOURS)), alone=st.integers(1, 5))
def test_the_interval_doubles_until_someone_talks(axis, alone):
    """話した直後は平静の間隔で、話さないあいだは 1 回ごとに倍になり、話すと元の間隔に戻る（決定 (170)・§2-b）。"""

    def hours_to_fire(lonely: Solitude) -> float:
        d, step, spent = AiDrivers(), 60.0, 0.0
        while not getattr(dd.fired(d, CFG), axis):
            d = dd.accumulate(d, MoodPAD(), dt=step, cfg=CFG, solitude=lonely)
            spent += step
        return spent / HOUR

    calm = DOC_CALM_HOURS[axis]
    lonely = Solitude().reset(at=1.0)
    for n in range(alone):
        assert abs(hours_to_fire(lonely) / (calm * 2**n) - 1) < 0.03, (axis, n)
        lonely = lonely.fired(axis)
    assert abs(hours_to_fire(lonely.reset(at=2.0)) / calm - 1) < 0.03


@LAWFUL
@given(axis=st.sampled_from(sorted(DOC_CALM_HOURS)), n=st.integers(0, 40))
def test_a_firing_counts_only_its_own_axis_and_stops_at_twenty(axis, n):
    lonely = Solitude()
    for _ in range(n):
        lonely = lonely.fired(axis)
    assert {a: getattr(lonely, a) for a in DOC_CALM_HOURS} == {
        a: min(20, n) if a == axis else 0 for a in DOC_CALM_HOURS
    }
    assert lonely.fired("rest") == lonely  # REST は数えない


@LAWFUL
@given(
    drives=st.builds(
        AiDrivers, **{a: st.one_of(LEVEL, st.sampled_from([0.998, 0.999, 1.0])) for a in AXES}
    )
)
def test_only_a_full_drive_fires_and_only_it_is_emptied(drives):
    """満杯（1−0.001）で発火し、発火した軸だけがほぼ 0 に戻る（§2.4）。"""
    firing = dd.fired(drives, CFG)
    after = dd.discharge(drives, firing, CFG)
    for axis in AXES:
        v = getattr(drives, axis)
        assert getattr(firing, axis) is (v >= 0.999), axis
        assert (0.0 <= getattr(after, axis) <= 0.0011) if v >= 0.999 else getattr(after, axis) == v


@LAWFUL
@given(drives=DRIVES, axis=st.sampled_from(AXES), amount=st.floats(0.0, 2.0))
def test_a_nudge_lifts_one_axis_up_to_the_threshold(drives, axis, amount):
    """出来事の押し上げは 1 軸だけで、発火の境目を超えない（§2-c）。"""
    after = dd.nudge(drives, axis, amount, CFG)
    for a in AXES:
        before, now = getattr(drives, a), getattr(after, a)
        assert now == (min(0.999, before + amount) if a == axis else before), a


@LAWFUL
@given(mood=MOOD, limit=st.integers(2, 60))
def test_paju_looks_at_one_to_three_places(mood, limit):
    """部屋を見る数は 1〜3 か所。沈めば平静の 2 か所を超えず、つらいと 1 か所、とても嬉しいと 3 か所（決定 (163)）。"""

    def looks(m: MoodPAD) -> int:
        return dd.look_around_limit(m, limit, CFG) - 1  # 最後の反復は見ずに終える

    assert 1 <= looks(mood) <= min(3, limit - 1)
    calm = MoodPAD()
    sunk = replace(mood, pn=max(mood.pn, calm.pn), dom=min(mood.dom, calm.dom))
    assert looks(sunk) <= looks(calm) == min(2, limit - 1)
    assert looks(replace(calm, pn=0.6, dom=0.3)) == 1
    assert looks(replace(calm, p=0.8, pn=0.03, dom=0.8)) == min(3, limit - 1)
