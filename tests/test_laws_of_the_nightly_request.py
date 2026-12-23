"""夜のまとめの依頼と検査の law（出-eo 第 36 段・`設計方針_REST内省_出来事を畳む` §3b の 1、2、4）。

新しい記録は 1 件残らず自分の日の依頼に載り、繰り返しは自分の日か次に書く日の依頼に付いて畳まれる。範囲の外：LLM の文、DB の読み書き。
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta

from hypothesis import given, settings
from hypothesis import strategies as st

from familiar_agent.io.oif import MI
from familiar_agent.loop import rest_fold as rf
from familiar_agent.store import clock

LAW = settings(max_examples=300, deadline=None, derandomize=True, database=None)
FLOOR = 0.47
START = datetime(2026, 9, 10, 0, 0, tzinfo=clock.local_tz())


@st.composite
def nights(draw):
    """4 日ぶんの記録。日ごとに、件数と、新しい記録の割合を先に決める（繰り返しだけの日も出る）。"""
    rows = []
    for d in range(4):
        fresh = draw(st.sampled_from([0, 0, 3, 10]))
        for k in range(draw(st.integers(0, 14))):
            a0 = draw(st.sampled_from([FLOOR, 0.9])) if draw(st.integers(0, 9)) < fresh else 0.46
            at = START + timedelta(days=d, minutes=draw(st.integers(0, 1439)))
            mi = MI(id=f"{d}-{k}", content="x", timestamp=at, direction="観察", groundedness_g0=a0)
            mi.obs_id = mi.id
            rows.append(mi)
    return draw(st.permutations(rows)), draw(st.integers(1, 6))


@LAW
@given(nights())
def test_every_record_is_folded_once_and_repeats_never_wait_for_their_own_day(night):
    rows, most = night
    batches = rf.split_batches(rows, max_items=most, min_a0=FLOOR)
    day_of = {r.obs_id: clock.ts_to_date(r.timestamp) for r in rows}
    fresh = {r.obs_id for r in rows if r.groundedness_g0 >= FLOOR}
    assert Counter(r.obs_id for b in batches for r in b.rows) == Counter(fresh)
    for b in batches:
        assert 1 <= len(b.rows) <= most and {day_of[r.obs_id] for r in b.rows} == {b.day}
    asked = [r.timestamp for b in batches for r in b.rows]
    assert asked == sorted(asked)  # 日の順、時間の順

    # 繰り返しは依頼に載せず、自分の日か、無ければその後でいちばん近い日の、1 本目の束に付く。後の日が無ければ待つ。
    first = {}
    for n, b in enumerate(batches):
        first.setdefault(b.day, n)
    want = Counter()
    for i in set(day_of) - fresh:
        later = [d for d in sorted(first) if d >= day_of[i]]
        if later:
            want[(first[later[0]], i)] += 1
    assert Counter((n, r.obs_id) for n, b in enumerate(batches) for r in b.dropped) == want


names = st.sampled_from(["パパ", "ママ", "ももこ", "よその人"])


@LAW
@given(
    st.sampled_from([0, 1, 499, 500, 501, 700]),
    st.dictionaries(names, st.sampled_from([0, 1, 299, 300, 301]), max_size=3),
)
def test_only_a_summary_within_the_rules_passes(episode, persons):
    family = ("パパ", "ママ", "ももこ")
    s = rf.Summaries(episode="あ" * episode, persons={k: "い" * n for k, n in persons.items()})
    fine = 1 <= episode <= 500 and all(k in family and n <= 300 for k, n in persons.items())
    assert (rf.check(s, family_names=family) is None) is fine


@LAW
@given(st.text(alphabet="AB「」（）\n", min_size=1, max_size=8))
def test_a_name_in_the_reason_does_not_reach_the_log(name):
    """検査の理由は頼み直しに使うので、LLM の返した名前を持つ。ログへは印で出す。"""
    from familiar_agent.core.redact import tag_quoted
    from familiar_agent.loop import rest_core

    s = rf.Summaries(episode="あ", persons={name: "い"})
    first = str(rf.check(s, family_names=("パパ",)))
    assert name in first
    core = [
        rest_core.check("あ", [name], [], bundle_ids={"x"}, family=()),
        rest_core.check("あ", ["x"], [name], bundle_ids={"x"}, family=()),
    ]
    for reason in (first, f"{first} → 頼み直しても {first}", *core):
        shown = tag_quoted(reason)
        assert reason and shown.count("「") == 1 and not set("AB\n") & set(shown)
