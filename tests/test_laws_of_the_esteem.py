"""自尊と期待の law（出-eo 第 33 段・`設計方針_自尊と期待` の決定 143〜154）。

自尊は反応ごとに 1 回だけ、期待との差のぶん動く。期待は、その声の日より前の記録だけで作る。
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

from hypothesis import given, settings
from hypothesis import strategies as st

from familiar_agent.core import expectation as ex
from familiar_agent.loop import rest_gaps
from familiar_agent.store.expectation_gaps import GapRow, day_start

LAW = settings(max_examples=200, deadline=None, derandomize=True, database=None)

NOON = datetime(2026, 12, 20, 3, 0, tzinfo=timezone.utc)
KINDS = ["返事", "満足", "返事なし", "途切れ"]
ratio = st.floats(0, 1, allow_nan=False)
rnd = st.randoms(use_true_random=False)


def _fact(r, *, days: int = 20) -> ex.Fact:
    """`NOON` までの `days` 日のどこかの反応 1 つ。Y と P は境目の値も混ぜる。"""
    return ex.Fact(
        said_id=str(r.getrandbits(64)),
        at=NOON - timedelta(minutes=r.randrange(days * 24 * 60)),
        kind=r.choice(KINDS),
        origin=r.choice([ex.ANSWER, ex.ANSWER, ex.TALK, ex.PREFETCH, None]),
        question=r.random() < 0.5,
        person=r.choice(["人A", "人A", "人B", None]),
        predicted=r.choice([None, 0.0, 1.0, r.random(), r.random()]),
        unsatisfied=r.choice([None, -1.0, 0.5, r.random(), r.random()]),
    )


#: 件数の境目（10 件、20 件、30 回）の両側に届くよう、数を先に決めてから作る。
fact = rnd.map(_fact)
facts = st.tuples(st.integers(0, 120), rnd).map(lambda t: [_fact(t[1]) for _ in range(t[0])])


def _good(f: ex.Fact) -> float:
    """決定 150・151(c)：返事と満足はうまくいった。答えへの返事だけ、Jev が満足でないと読めば 0。"""
    if f.kind not in ("返事", "満足"):
        return 0.0
    bad = f.kind == "返事" and f.origin == ex.ANSWER and (f.unsatisfied or 0) >= 0.5
    return 0.0 if bad else 1.0


def _before(f: ex.Fact, fs: list, days: int = 14) -> list:
    end = day_start(f.at)
    return [x for x in fs if end - timedelta(days=days) <= x.at < end]


# --- 自尊の動き（決定 153） ---


@LAW
@given(st.sampled_from([0.0, 0.005, 0.845, 0.85]) | st.floats(0, 0.85), ratio, ratio)
def test_esteem_moves_by_the_gap_and_never_leaves_its_range(now, actual, expected):
    got = ex.esteem_step(now, actual=actual, expected=expected)
    assert 0.0 <= got <= 0.85
    assert abs(got - min(0.85, max(0.0, now + 0.015 * (actual - expected)))) < 1e-12


@LAW
@given(fact)
def test_only_an_unsatisfied_reply_to_an_answer_is_a_miss_among_replies(f):
    assert ex.achieved(f) == _good(f)


# --- 期待の作り方（決定 143〜152、154） ---


@LAW
@given(fact, facts, facts, ratio)
def test_the_expectation_does_not_know_that_day_or_later(f, past, later, fallback):
    """その日とそのあとの反応は、その声の期待を変えない。"""
    end = day_start(f.at)
    past = [x for x in past if x.at < end]
    later = [replace(x, at=max(x.at, end)) for x in later]
    a = ex.terms(f, past, fallback=fallback)
    b = ex.terms(f, past + later + [f], fallback=fallback)
    assert a == b
    assert ex.esteem_expectation(f, past, base=a[0]) == ex.esteem_expectation(
        f, past + later + [f], base=a[0]
    )


@LAW
@given(fact, facts, st.none() | ratio)
def test_the_base_is_the_rate_of_the_same_kind_of_voice(f, fs, fallback):
    """答え（問いで終わっても）と、相手の分からない声と、問いかけでない声は、声の種類の率。10 件に満たなければ全体の率。"""
    if f.question and f.person and f.origin != ex.ANSWER:
        f = replace(f, question=False)
    same = [x for x in _before(f, fs) if f.origin is not None and x.origin == f.origin]
    got = ex.terms(f, fs, fallback=fallback)
    if len(same) >= 10:
        want = sum(map(_good, same)) / len(same)
    elif fallback is None:
        assert got is None
        return
    else:
        want = fallback
    assert abs(got[0] - want) < 1e-9 and got[1] == _good(f)


@LAW
@given(fact, facts)
def test_a_question_is_measured_against_that_persons_own_questions(f, fs):
    """話しかけの問いは、その人への問いかけだけで作った区切りの、返事の有無の割合と比べる。"""
    f = replace(f, question=True, person="人A", origin=ex.TALK, at=NOON)
    fs = [replace(x, at=x.at - timedelta(days=1)) for x in fs]
    others = [x for x in fs if x.person != "人A" or not x.question]
    mine = [x for x in fs if x.person == "人A" and x.question and x.at < day_start(f.at)]
    got = ex.terms(f, fs, fallback=0.5)
    if not mine:
        assert got[2] != ex.BAND
        return
    if got[2] == ex.BAND:
        assert got == ex.terms(f, [x for x in fs if x not in others], fallback=0.5)
        assert got[1] == (1.0 if f.kind in ("返事", "満足") else 0.0)


@LAW
@given(fact, facts, ratio)
def test_the_prediction_only_shifts_the_base_by_its_difference(f, fs, base):
    """見込みはふだんとの差だけ足し、0〜1 に収める。見込みが無いか、ふだんが 20 件に満たなければ基準のまま。"""
    f = replace(f, at=NOON)
    usual = [x.predicted for x in _before(f, fs) if x.predicted is not None]
    got = ex.esteem_expectation(f, fs, base=base)
    if f.predicted is None or len(usual) < 20:
        assert got == base
    else:
        want = min(1.0, max(0.0, base + f.predicted - sum(usual) / len(usual)))
        assert abs(got - want) < 1e-9


# --- 問いかけの区切り（決定 147、148） ---


@LAW
@given(facts)
def test_the_bands_cover_the_day_and_count_the_last_30(fs):
    points = list({f.at: (f.at, f.question) for f in fs}.values())
    bands = ex.ask_bands(points)
    recent = sorted(points)[-30:]
    assert sum(b.n for b in bands) == len(recent)
    assert sum(b.m for b in bands) == sum(r for _, r in recent)
    if not points:
        assert bands == []
        return
    assert bands[0].start == 5 * 60 and bands[-1].end == 29 * 60
    assert all(a.end == b.start and a.start < a.end for a, b in zip(bands, bands[1:]))
    for at, _ in recent:
        assert ex.band_at(bands, at).n > 0
    assert ex.bands_from_json(ex.bands_to_json(bands)) == bands


@LAW
@given(
    st.lists(
        st.tuples(st.integers(0, 24 * 60 - 1), st.booleans()),
        min_size=6,
        max_size=30,
        unique_by=lambda p: p[0],
    )
)
def test_distinct_times_are_split_evenly_into_six(points):
    """時刻が重ならなければ、6 つの区切りの回数の差は 1 まで。"""
    bands = ex.ask_bands([(NOON + timedelta(minutes=m), r) for m, r in points])
    assert len(bands) == 6 and max(b.n for b in bands) - min(b.n for b in bands) <= 1


# --- 休むで 1 回だけ動かす（決定 153） ---


class _Gaps:
    """行を閉じるのと自尊を残すのが 1 つの確定になる保存層の代わり。`die_at` 回目の閉じる書き込みで止まる。"""

    def __init__(self, rows, facts, die_at, usual):
        self.open, self._facts, self.die_at = list(rows), facts, die_at
        self._usual = usual
        self.asked = []
        self.esteem, self.closes = 0.5, 0

    def unmeasured(self, *, only=None, limit=200):
        return self.open[:limit]

    def facts(self):
        return self._facts

    def expectation(self, at, *, days):
        self.asked.append(at)
        return ex.Expectation(reactions=20, replies=10)

    def usual(self, at, *, days):
        self.asked.append(at)
        return 1.0, self._usual

    def set_short(self, said_id, *, num, den, state=None):
        self.closes += 1
        if self.closes == self.die_at:
            raise RuntimeError("DB")
        self.open = [r for r in self.open if r.said_id != said_id]
        if state is not None:
            self.esteem = state[1]["value"]

    def set_night(self, said_id, *, num, den, night, state=None):
        self.set_short(said_id, num=num, den=den, state=state)


@LAW
@given(
    st.lists(st.sampled_from(KINDS), max_size=8),
    st.integers(0, 9),
    st.sampled_from([(3, None), (100, {}), (100, {"ni": 0.4, "ho": 0.5, "he": 0.5})]),
)
def test_each_reaction_moves_esteem_once_even_if_the_rest_stops_midway(kinds, die_at, night):
    """途中で止まって次の休むがやり直しても、止まらなかったときと同じ自尊になる。1 行が足りずに閉じる、答えが
    そろわずに閉じる、夜の値を測って閉じる、のどの道でも同じ。"""
    fs = [ex.Fact(str(i), NOON, k, ex.TALK, False, None) for i, k in enumerate(kinds)]
    store = _Gaps(
        [GapRow(f.said_id, f.kind, "文", None, NOON + timedelta(days=1)) for f in fs],
        fs,
        die_at,
        night[0],
    )
    agent = MagicMock()
    agent._jev.available = True
    agent._me_name.return_value = "パジュ"
    keep = {
        "night_client": lambda jev: jev,
        "_keep_todays_baseline": AsyncMock(),
        "_load_esteem_since": lambda: (store.esteem, NOON - timedelta(days=30)),
        "_put_state": lambda key, value: setattr(store, "esteem", value["value"]),
    }
    was = {k: getattr(rest_gaps, k) for k in keep}
    judge = patch.object(rest_gaps.jev_judges, "judge_night_gap", AsyncMock(return_value=night[1]))
    try:
        for k, v in keep.items():
            setattr(rest_gaps, k, v)
        with judge:
            for _ in range(2):
                asyncio.run(rest_gaps.measure_gaps(agent, store=store))
    finally:
        for k, v in was.items():
            setattr(rest_gaps, k, v)
    want = 0.5
    for k in kinds:
        want = min(0.85, max(0.0, want + 0.015 * ((k in ("返事", "満足")) - 0.5)))
    assert store.open == [] and abs(store.esteem - want) < 1e-3
    assert (
        keep["_keep_todays_baseline"].await_count == 2
    )  # 閉じられない行があっても、今日の基準値は残す
    # 行は会話が閉じてから（日をまたいで）書くが、全体の率も Jev に見せる 1 行も声の日で切る
    assert all(at == NOON for at in store.asked)
