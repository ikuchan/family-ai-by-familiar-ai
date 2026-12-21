"""設定値を動かす規則が、設計文書の約束を守るか（出-eo 第 25 段・`設計方針_守るべき振る舞いの検証` §4.28）。

law は `設計方針_REST内省_設定値を調整する` §2（登録が無い値は動かせない）、§4（1 晩に 1 値につき 1 刻み。範囲の端で止まる）と、
§2 の登録候補の規則（欲求の境目は分位へ寄せる、`diffuse_far_share` は参照された側へ、`main_llm_cache` は当たりの割合が境目以上なら使う、
標本が足りない晩は動かさない）から起こす。

本物の規則（`loop/rest_settings._step_toward`・`adjust_inner_state`・`adjust_far_share`・`adjust_main_llm_cache`・`cache_threshold`）に、
生成したいまの値（DB の上書きとして差し込む）、目標、集計を流す。

範囲の外：LLM が提案する規則（`adjust_timeout`・`tests/test_settings_adjust.py`）、DB への書き込み（`apply`）、計測ログの集計。
"""

from __future__ import annotations

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from familiar_agent import config_overrides as co
from familiar_agent.core import settings as reg
from familiar_agent.loop import rest_settings as rs

LAWFUL = settings(
    max_examples=300,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)

FIELDS = [s.field for s in reg.REGISTRY]


def _with(monkeypatch, values: dict) -> None:
    """いまの値（DB の上書き）を差し込む。"""
    monkeypatch.setattr(co, "load_overrides", lambda: dict(values))


@LAWFUL
@given(st.sampled_from(FIELDS), st.floats(0, 1), st.floats(-0.5, 1.5))
def test_one_step_at_most_toward_the_target_and_never_past_the_ends(field, at, toward):
    """§4：1 晩に 1 刻みだけ目標へ近づける。目標を越えず、範囲の外へ出ない。刻みに満たない差は動かさない。"""
    s = reg.get(field)
    cur = s.lo + (s.hi - s.lo) * at  # 範囲の中のいまの値
    target = s.lo + (s.hi - s.lo) * toward
    nxt = rs._step_toward(field, cur, target)
    if abs(target - cur) < s.step - 1e-9:
        assert nxt is None
        return
    if nxt is None:  # 端に居て、外へ向かうときだけ動かない
        assert (target > cur and cur >= s.hi - 1e-9) or (target < cur and cur <= s.lo + 1e-9)
        return
    assert s.lo - 1e-9 <= nxt <= s.hi + 1e-9
    assert (nxt - cur) * (target - cur) > 0  # 目標の向き
    assert abs(nxt - cur) <= s.step + 1e-6  # 1 刻みまで
    assert abs(target - nxt) < abs(target - cur)  # 目標を越えない


def test_an_unregistered_value_never_moves():
    """§2：登録が無い値は動かせない。"""
    assert rs._step_toward("MemoryConfig.no_such_value", 0.0, 1.0) is None


AXES = ("SEEKING", "REST", "BOND", "SAFETY", "ESTEEM")


@LAWFUL
@given(
    st.integers(0, 120),
    st.dictionaries(st.sampled_from(AXES), st.floats(0, 1), max_size=5),
    st.dictionaries(st.sampled_from(AXES), st.floats(0, 1), max_size=5),
)
def test_drive_boundaries_move_one_step_each_only_with_enough_samples(monkeypatch, n, p70, now):
    """§2：欲求の境目は、いまの値（DB の上書き、無ければ既定）から、計測した p70 へ 1 刻みずつ寄せる。欲求の行が 50 に満たない晩は
    動かさない。1 晩に 1 値につき 1 回。"""
    over = {}
    for axis, at in now.items():
        field = f"InnerStateConfig.drive_p70_{axis.lower()}"
        r = reg.get(field)
        over[field] = round(r.lo + (r.hi - r.lo) * at, 6)
    _with(monkeypatch, over)
    summary = {"件数": {"欲求": n}, **{a: {"p70": v} for a, v in p70.items()}}
    changes = rs.adjust_inner_state(summary)
    if n < 50:
        assert changes == []
        return
    fields = [c[0] for c in changes]
    assert len(fields) == len(set(fields))
    for field, before, after in changes:
        axis = field.rsplit("_", 1)[1].upper()
        step = reg.get(field).step
        assert axis in p70  # 測った軸だけ
        assert before == over.get(field, rs._defaults()[field])  # いまの値から動かす
        assert (after - before) * (p70[axis] - before) > 0  # p70 の向き
        assert abs(after - before) <= step + 1e-6  # 1 刻みまで
    for axis, v in p70.items():  # 刻み以上離れた軸は、端でなければ必ず動く
        field = f"InnerStateConfig.drive_p70_{axis.lower()}"
        s = reg.get(field)
        before = over.get(field, rs._defaults()[field])
        far = abs(v - before) >= s.step + 1e-6
        inside = s.lo + 1e-9 < before < s.hi - 1e-9
        if far and inside:
            assert field in fields


@LAWFUL
@given(st.integers(0, 40), st.integers(0, 40), st.integers(0, 60), st.floats(0, 1))
def test_far_share_moves_toward_the_side_that_was_referred(monkeypatch, far, stale, n, at):
    """§2：`diffuse_far_share` は参照された側（遠い順・思い出していない順）へ 1 刻み寄せる。同じ数か、件数が 20 に満たない晩は動かさない。"""
    field = "MemoryConfig.diffuse_far_share"
    s = reg.get(field)
    cur = round(s.lo + (s.hi - s.lo) * at, 6)
    _with(monkeypatch, {field: cur})
    changes = rs.adjust_far_share({"遠い": far, "掘り": stale, "件数": n})
    if far == stale or n < 20:
        assert changes == []
        return
    room = (s.hi - cur) if far > stale else (cur - s.lo)  # 向かう端までの残り
    assert len(changes) == (
        0 if room < s.step - 1e-9 else 1
    )  # 残りが 1 刻み以上なら必ず 1 つ動く（刻み未満は動かさない）
    for f, before, after in changes:
        assert f == field and before == cur
        assert (after > before) == (far > stale)
        assert abs(after - before) <= s.step + 1e-6


@LAWFUL
@given(
    st.integers(0, 40),
    st.floats(0, 1),
    st.sampled_from([0.0, 1.0]),
    st.sampled_from([(1.25, 0.1), (2.0, 0.1), (1.25, 0.5)]),
)
def test_the_cache_is_used_exactly_when_hits_reach_the_break_even(monkeypatch, n, rate, cur, price):
    """§2：主LLM のキャッシュは、当たりの割合が境目（書き込み−1）÷（書き込み−読み込み）以上なら使い、下回れば使わない。20 回に届かなければ動かさない。"""
    from familiar_agent.config import MAIN_LLM_CACHE_FIELD

    write, read = price
    _with(monkeypatch, {MAIN_LLM_CACHE_FIELD: cur})
    changes = rs.adjust_main_llm_cache({"件数": n, "割合": rate}, write=write, read=read)
    if n < 20:
        assert changes == []
        return
    use = (
        rate >= (write - 1) / (write - read) - 1e-9
    )  # ちょうどは使う側（割り算の道の違いの誤差は許す）
    want = 1.0 if use else 0.0
    assert changes == ([] if cur == want else [(MAIN_LLM_CACHE_FIELD, cur, want)])


def test_the_break_even_of_the_default_prices():
    """境目：倍率 1.25・0.1 では 0.25 ÷ 1.15 ≈ 0.217。ちょうどの割合は使う側。"""
    t = rs.cache_threshold(1.25, 0.1)
    assert abs(t - 0.25 / 1.15) < 1e-12


@pytest.mark.parametrize("price", [(1.25, 0.1), (2.0, 0.1), (1.25, 0.5)])
def test_a_rate_exactly_at_the_break_even_turns_the_cache_on(monkeypatch, price):
    """境目（見直しの指摘・12/21）：当たりの割合が境目ちょうどなら使う側。"""
    from familiar_agent.config import MAIN_LLM_CACHE_FIELD

    write, read = price
    _with(monkeypatch, {MAIN_LLM_CACHE_FIELD: 0.0})
    rate = rs.cache_threshold(write, read)
    got = rs.adjust_main_llm_cache({"件数": 20, "割合": rate}, write=write, read=read)
    assert got == [(MAIN_LLM_CACHE_FIELD, 0.0, 1.0)]


def test_a_boundary_moves_from_its_current_value_not_from_the_default(monkeypatch):
    """§4：境目は、DB にあるいまの値から 1 刻み動かす（毎晩既定から数え直さない）。"""
    field = "InnerStateConfig.drive_p70_safety"
    step = reg.get(field).step
    _with(monkeypatch, {field: 0.5})
    changes = rs.adjust_inner_state({"件数": {"欲求": 50}, "SAFETY": {"p70": 0.1}})
    assert changes == [(field, 0.5, round(0.5 - step, 6))]


def test_a_real_count_exactly_at_the_break_even_turns_the_cache_on(monkeypatch):
    """境目（見直しの指摘・12/21）：家の数え方（当たり÷件数）で境目ちょうどの週、5÷23 は、倍率 1.25・0.1 の境目 0.25÷1.15 と同じ値
    なので使う。浮動小数の割り算の道が違っても、ちょうどを外さない。"""
    from familiar_agent.config import MAIN_LLM_CACHE_FIELD

    _with(monkeypatch, {MAIN_LLM_CACHE_FIELD: 0.0})
    got = rs.adjust_main_llm_cache({"件数": 23, "割合": 5 / 23}, write=1.25, read=0.1)
    assert got == [(MAIN_LLM_CACHE_FIELD, 0.0, 1.0)]


@pytest.mark.parametrize("price", [(1.25, 0.1), (2.0, 0.1), (1.25, 0.5)])
def test_a_rate_just_below_the_break_even_keeps_the_cache_off(monkeypatch, price):
    """境目のすぐ下（0.005 下）は使わない。誤差を許すのは割り算の末尾の桁の分だけで、それより広く許さない。"""
    from familiar_agent.config import MAIN_LLM_CACHE_FIELD

    write, read = price
    _with(monkeypatch, {MAIN_LLM_CACHE_FIELD: 1.0})
    rate = rs.cache_threshold(write, read) - 0.005
    got = rs.adjust_main_llm_cache({"件数": 20, "割合": rate}, write=write, read=read)
    assert got == [(MAIN_LLM_CACHE_FIELD, 1.0, 0.0)]
