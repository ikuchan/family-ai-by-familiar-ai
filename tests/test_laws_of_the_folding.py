"""出来事を畳む機械の側が、設計文書の約束を守るか（出-eo 第 28 段・`設計方針_守るべき振る舞いの検証` §4.31）。

law は `設計方針_REST内省_出来事を畳む` の §3c（同一の群、覆い、束ね）と §3e（経験繋がりの 3 件の選び方と、同じつながりを
2 つ作らないこと）から起こす。本物の `core/bundling` と `core/experience_links` に、作った点と塊を流す。

範囲の外：①の依頼と検査、③の暦のまとめ、日ごとの塊の作り方（`day_clusters`）、LLM の文、DB の読み書き。
"""

from __future__ import annotations

import itertools
from datetime import datetime, timedelta
import math

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from familiar_agent.core import bundling as bd
from familiar_agent.core import experience_links as xl
from familiar_agent.store import clock

LAWFUL = settings(max_examples=300, deadline=None, derandomize=True, database=None)
DIM = 6
GATE, MIN_CLUSTER = 0.6, 5  # §3e：近い対が 0.6 以下なら書く、5 件未満は何もしない


@st.composite
def points(draw, *, zeros: bool = True, most: int = 24) -> np.ndarray:
    """丘（軸）のまわりに散った点。`zeros` なら、埋め込みに失敗した 0 の点も混ざる。"""
    rng = np.random.default_rng(draw(st.integers(0, 10_000)))
    spread = draw(st.sampled_from([0.0, 0.05, 0.3, 1.0]))
    axes = draw(st.lists(st.integers(-1 if zeros else 0, DIM - 1), min_size=1, max_size=most))
    rows = [np.zeros(DIM) if a < 0 else np.eye(DIM)[a] + rng.normal(0, spread, DIM) for a in axes]
    return np.array(rows, dtype=np.float32)


def _cos(V: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(V, axis=1, keepdims=True)
    U = np.divide(V, n, out=np.zeros_like(V), where=n > 0)
    return U @ U.T


@LAWFUL
@given(
    V=points(), tau=st.sampled_from([0.4, 0.5, 0.7]), k_max=st.integers(2, 12), m=st.integers(1, 4)
)
def test_every_record_is_bundled_isolated_or_left_exactly_once(V, tau, k_max, m):
    """束ねは必ず終わる。束は m 件以上、容量 ⌈N/K_τ⌉（k_max で切る）以下。同じ記録を 2 度使わない。0 の点は束に入れない。"""
    got = bd.bundle(V, tau=tau, k_max=k_max, min_size=m)
    used = [i for b in got.bundles for i in b] + got.isolated
    assert len(used) == len(set(used)) and len(used) + got.dropped == len(V)
    alive = [i for i, v in enumerate(V) if v.any()]
    assert (got.cover == 0) if not alive else (1 <= got.cover <= len(alive))
    assert got.k == (max(1, min(k_max, math.ceil(len(alive) / got.cover))) if alive else 0)
    assert all(m <= len(b) <= got.k for b in got.bundles)
    empty = {i for i, v in enumerate(V) if not v.any()}
    assert empty <= set(got.isolated)
    if alive:  # 0 の点が何件あっても、ほかの記録の束ね方は変わらない
        alone = bd.bundle(V[alive], tau=tau, k_max=k_max, min_size=m)
        assert got.bundles == [[alive[i] for i in b] for b in alone.bundles]
    again = bd.bundle(V, tau=tau, k_max=k_max, min_size=m)
    assert again.bundles == got.bundles and again.isolated == got.isolated  # 何度回しても同じ


@LAWFUL
@given(sizes=st.lists(st.integers(1, 9), min_size=1, max_size=DIM), k_max=st.integers(3, 12))
def test_a_bundle_never_crosses_two_topics(sizes, k_max):
    """離れた話題の記録を 1 つの束に混ぜない。満ちた群からあふれても、ほかの群へ流れ込まない（§3c の 4）。"""
    topic = [a for a, n in enumerate(sizes) for _ in range(n)]
    rng = np.random.default_rng(len(topic))
    V = np.eye(DIM)[topic] + rng.normal(0, 0.02, (len(topic), DIM))
    got = bd.bundle(V, tau=0.5, k_max=k_max, min_size=1)
    assert got.cover == len(sizes) and got.isolated == []
    assert all(len({topic[i] for i in b}) == 1 for b in got.bundles)


@LAWFUL
@given(V=points(), tau=st.sampled_from([0.9, 0.98]))
def test_identical_records_are_grouped_through_their_neighbours(V, tau):
    """同一は、近さが境目以上でつながる群で、個数の上限が無い（§3c の 2）。"""
    C = _cos(V)
    left, want = set(range(len(V))), []
    while left:
        group, stack = set(), [min(left)]
        while stack:
            i = stack.pop()
            if i in group:
                continue
            group.add(i)
            stack += [j for j in left - group if j != i and C[min(i, j), max(i, j)] >= tau]
        left -= group
        if len(group) > 1:
            want.append(sorted(group))
    assert sorted(bd.duplicate_groups(V, tau)) == sorted(want)


def _vecs(V: np.ndarray) -> dict:
    return {f"m{i:02d}": v for i, v in enumerate(V)}


@LAWFUL
@given(V=points(most=12))
def test_the_three_are_the_farthest_apart(V):
    """いちばん近い対がいちばん遠い 3 件を選ぶ。0 の点は選ばない。3 件に満たなければ選ばない（§3e）。"""
    vecs, C = _vecs(V), _cos(V.astype(np.float64))
    good = [i for i, v in enumerate(V) if v.any()]
    got = xl.pick(vecs, vecs, exact_max=100)
    if len(good) < 3:
        assert got is None
        return
    closest = [
        max(C[a, b] for a, b in itertools.combinations(t, 2))
        for t in itertools.combinations(good, 3)
    ]
    ids, sim = got
    assert abs(sim - min(closest)) < 1e-9 and len(set(ids)) == 3
    assert abs(xl.closest_pair(ids, vecs) - sim) < 1e-9
    assert all(vecs[i].any() for i in ids)
    near, near_sim = xl.pick(vecs, vecs, exact_max=2)  # 近似の道でも、選んだ 3 件の近さを正しく返す
    assert len(set(near)) == 3 and abs(xl.closest_pair(near, vecs) - near_sim) < 1e-9
    assert near_sim >= sim - 1e-9


@st.composite
def linked_days(draw):
    """2 日ぶんの塊と、前からある経験繋がり（窓の外の日のものを含む）。同じ日の塊は重ならない。

    丘の数を 1 から選ぶので、似た記録ばかりで門を越えない塊も、よく飛ぶ塊も出る。
    """
    rng = np.random.default_rng(draw(st.integers(0, 100_000)))
    n, hills = draw(st.integers(3, 18)), draw(st.integers(1, DIM))
    spread = draw(st.sampled_from([0.05, 0.3]))
    V = np.eye(DIM)[rng.integers(0, hills, n)] + rng.normal(0, spread, (n, DIM))
    if draw(st.booleans()):
        V[0] = 0.0  # 埋め込みに失敗した記録
    vecs = _vecs(V)
    ids = sorted(vecs)
    days: dict = {}
    where = rng.choice([0, 1, 1, 1, 2], n)
    for day in ("2026-12-01", "2026-12-02"):
        groups = [frozenset(i for i, w in zip(ids, where) if w == g) for g in (1, 2)]
        days[day] = [g for g in groups if g]
        if draw(st.booleans()):  # 半分は、同じ古い記録が 2 日の塊に入る
            where = rng.choice([0, 1, 1, 1, 2], n)
    links: dict = {}
    for day in draw(st.lists(st.sampled_from(["2026-11-01", *days]), max_size=4)):
        inside = (
            days[day][0] if days.get(day) else frozenset(ids)
        )  # 塊の中の 3 件が多く、外の 3 件もある
        pool = sorted(inside) if len(inside) >= 3 and draw(st.booleans()) else ids
        three = tuple(str(i) for i in rng.choice(pool, 3, replace=False))
        best = xl.pick(inside, vecs, exact_max=100)
        if best and draw(st.booleans()):  # いちばんよい 3 件を、もう持っていることもある
            three = best[0]
        links[len(links)] = xl.Link(day, frozenset(three))
    return days, links, vecs


def _apply(links: dict, actions: list) -> dict:
    out, new = dict(links), 100 + len(links)
    for a in actions:
        if a.op == "add":
            out[new] = xl.Link(a.day, frozenset(a.ids))
            new += 1
        elif a.op == "replace":
            out[a.relation_id] = xl.Link(out[a.relation_id].day, frozenset(a.ids))
        else:
            del out[a.relation_id]
    return out


def _plan(days, links, vecs) -> list:
    return xl.plan(days, links, vecs, gate=GATE, min_size=MIN_CLUSTER, exact_max=100)


@LAWFUL
@given(case=linked_days())
def test_one_cluster_keeps_one_link_and_the_next_pass_changes_nothing(case):
    """1 つの塊に 1 本。書くのは 0.6 以下の飛びだけ。窓の外の日のものには触らない。もう 1 度回しても何も変わらない（§3e）。"""
    days, links, vecs = case
    actions = _plan(days, links, vecs)
    after = _apply(links, actions)
    for rid, lk in links.items():
        if lk.day not in days:
            assert after[rid] == lk
    for a in actions:
        if a.op != "remove":
            assert xl.closest_pair(a.ids, vecs) <= GATE + 1e-9
            day = a.day or links[a.relation_id].day
            earlier = [c for d in days if d < day for c in days[d] if len(c) >= MIN_CLUSTER]
            assert not any(set(a.ids) <= c for c in earlier)  # 先の日の塊に入る 3 件は書かない
        if a.op == "replace":
            assert xl.closest_pair(a.ids, vecs) < xl.closest_pair(links[a.relation_id].ids, vecs)
    for day, clusters in days.items():
        for cl in clusters:
            mine = [lk for lk in after.values() if lk.day == day and lk.ids <= cl]
            before = [lk for lk in links.values() if lk.day == day and lk.ids <= cl]
            if len(cl) < MIN_CLUSTER:
                assert mine == before
            elif sum(bool(vecs[i].any()) for i in cl) >= 3:
                assert len(mine) <= 1
                if before:  # 残るのは、いちばんよいもの以上
                    best = min(xl.closest_pair(lk.ids, vecs) for lk in before)
                    assert mine and xl.closest_pair(mine[0].ids, vecs) <= best
    assert _plan(days, after, vecs) == []


def test_the_same_three_are_not_written_twice():
    """同じ 3 件の経験繋がりが別の日（窓の外）にあれば、2 本目を書かない（§3e・同じつながりを 2 つ作らない）。"""
    vecs = _vecs(np.vstack([np.eye(DIM)[:3], np.eye(DIM)[[0, 0, 0]]]))
    days = {"2026-12-02": [frozenset(vecs)]}
    [add] = _plan(days, {}, vecs)
    held = {1: xl.Link("2026-11-01", frozenset(add.ids))}
    assert _plan(days, held, vecs) == []


#: 日ごとの塊の材料。辺の種類は設計の言葉のまま書く（コードの定数を写さない）。
TZ = clock.local_tz()
NAMES = [f"m{i:02d}" for i in range(12)]
TRAVERSED = ("共起", "継起")


def _day(d: int) -> str:
    return f"2026-12-{d:02d}"


@st.composite
def written_edges(draw):
    """3 日ぶんの辺。ほどく種類、起点を示すやりとり、たどらない種類を混ぜる。"""
    out = []
    kinds = [*sorted(TRAVERSED)] * 3 + [xl.KIND_EXCHANGE] * 2 + ["改訂"]
    for _ in range(draw(st.integers(0, 14))):
        kind = draw(st.sampled_from(kinds))
        ids = draw(st.lists(st.sampled_from(NAMES), min_size=2, max_size=4, unique=True))
        at = datetime(2026, 12, 1, tzinfo=TZ) + timedelta(
            days=draw(st.integers(0, 2)), minutes=draw(st.integers(0, 1439))
        )
        roles = [xl.ROLE_ORIGIN] + ["返り"] * 3 if kind == xl.KIND_EXCHANGE else ["項"] * 4
        out.append(xl.Edge(kind, at, tuple(zip(ids, roles))))
    parents = draw(st.dictionaries(st.sampled_from(NAMES), st.sampled_from(NAMES), max_size=3))
    # 親は起点で、起点は最終版でないので、親がさらに親を持つことは無い（本番でも 0 件・2026-12-23）
    return out, {c: p for c, p in parents.items() if p not in parents}


@LAWFUL
@given(written_edges())
def test_a_cluster_is_everything_joined_that_day_to_an_origin_of_that_day(made):
    es, parents = made
    got = xl.day_clusters(es, parents, TZ)
    for d in (1, 2, 3):
        today = [e for e in es if e.created_at.astimezone(TZ).date().isoformat() == _day(d)]
        origins = {
            i
            for e in today
            if e.kind == xl.KIND_EXCHANGE
            for i, r in e.members
            if r == xl.ROLE_ORIGIN
        }
        groups = [{i for i, _ in e.members} for e in today if e.kind in TRAVERSED]
        net = set().union(*groups) if groups else set()
        groups += [{c, p} for c, p in parents.items() if c in net]
        # 重なる組を、重ならなくなるまで合わせる
        while True:
            pair = next(((a, b) for a, b in itertools.combinations(groups, 2) if a & b), None)
            if pair is None:
                break
            groups = [g for g in groups if g is not pair[0] and g is not pair[1]]
            groups.append(pair[0] | pair[1])
        want = {frozenset(g) for g in groups if g & origins}
        assert set(got.get(_day(d), [])) == want and len(got.get(_day(d), [])) == len(want)
