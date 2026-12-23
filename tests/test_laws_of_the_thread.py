"""会話のつながりを読む口の law（出-eo 第 35 段・`設計方針_MI間の関係` 段 4 と段 4 改訂）。

継起の木、やりとり、改訂を任意の形で実 DB に書き、`thread`・`succession_neighbors`・`recent_exchanges`・`latest_origins` を、
設計の文をそのまま写した素朴な数え方と比べる。範囲の外：どれの続きかの判定（Jev）、W の文の組み立て。
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from familiar_agent.store.context import StoreContext
from familiar_agent.store.relations import (
    KIND_EXCHANGE,
    KIND_REVISION,
    KIND_SUCCESSION,
    RelationStore,
)
from tests.test_rest_fold_materials import _conn, _plant

LAW = settings(max_examples=60, deadline=None, derandomize=True, database=None)
N = 8
SPOKEN = ("起点", "添え", "つなぎ", "答え")
INNER = ("版", "見た", "要約")


@pytest.fixture(scope="module")
def store():
    from familiar_agent.db import get_db

    db = get_db()
    return RelationStore(StoreContext(db=db, lock=db.lock, person_id="試し", embedder=None))


@pytest.fixture(autouse=True)
def _close_the_read(store):
    """読む口は取引を閉じずに返る。閉じておかないと、試験の後片づけの `TRUNCATE` が待ち続ける。"""
    yield
    store._ctx.conn().commit()


def _records(times: "list[datetime]") -> list[str]:
    conn = _conn()
    try:
        with conn.cursor() as cur:
            ids = [str(_plant(cur, f"つながりの試し {uuid.uuid4()}", t)) for t in times]
        conn.commit()
        return ids
    finally:
        conn.close()


@st.composite
def trees(draw):
    """どの記録も、自分より前の 1 件の続きか、始まり。`prev[i]` は前の番号（始まりは None）。"""
    prev = [None] + [
        draw(st.one_of(st.none(), st.integers(0, i - 1), st.just(i - 1))) for i in range(1, N)
    ]
    return prev, draw(st.sets(st.integers(0, N - 1), max_size=3))


def _back(prev, i):
    out = []
    while prev[i] is not None:
        i = prev[i]
        out.append(i)
    return out


def _ahead(prev, i):
    """後ろへ何歩で着くか。"""
    return {j: _back(prev, j).index(i) + 1 for j in range(N) if i in _back(prev, j)}


@LAW
@given(trees(), st.integers(0, N - 1), st.integers(0, 4), st.integers(0, 4))
def test_the_thread_and_the_neighbours_follow_the_succession_and_skip_the_hidden(
    store, tree, at, before, after
):
    prev, gone = tree
    now = datetime.now(timezone.utc)
    ids = _records([now + timedelta(seconds=i) for i in range(N + 1)])
    # 種類の違うつながり（やりとり）も同じ役割の名で混ぜる。たどるのは継起だけ。
    store.add(KIND_EXCHANGE, [(ids[at], "前", 0), (ids[N], "後", 1)])
    store.add(KIND_EXCHANGE, [(ids[N], "前", 0), (ids[at], "後", 1)])
    for i, p in enumerate(prev):
        if p is not None:
            store.add(KIND_SUCCESSION, [(ids[p], "前", 0), (ids[i], "後", 1)])
    for g in gone:
        assert store.hide(ids[g], ids[N], KIND_REVISION)

    want = {at: 0}
    want |= {j: -(k + 1) for k, j in enumerate(_back(prev, at)) if k < before}
    want |= {j: d for j, d in _ahead(prev, at).items() if d <= after}
    want = {ids[j]: d for j, d in want.items() if j not in gone}
    got = store.thread(ids[at], before=before, after=after)
    assert {r["id"]: r["offset"] for r in got} == want and len(got) == len(want)
    assert [r["offset"] for r in got] == sorted(want.values())

    asked = {at, (at + 3) % N}
    near = {j for j in range(N) for i in asked if prev[j] == i or prev[i] == j}
    got_near = store.succession_neighbors([ids[i] for i in asked])
    assert sorted(got_near) == sorted(ids[j] for j in near - asked - gone)


@LAW
@given(
    trees(),
    st.integers(0, N - 1),
    st.lists(
        st.lists(st.sampled_from(SPOKEN[1:] + INNER), max_size=3, unique=True),
        min_size=N,
        max_size=N,
    ),
)
def test_the_exchanges_go_back_to_the_root_with_only_what_was_said(store, tree, at, roles):
    prev, _ = tree
    now = datetime.now(timezone.utc)
    flat = [(i, r) for i in range(N) for r in ("起点", *roles[i])]
    ids = _records([now + timedelta(seconds=k) for k in range(len(flat))])
    by = {(i, r): ids[k] for k, (i, r) in enumerate(flat)}
    for i in range(N):
        store.add(KIND_EXCHANGE, [(by[i, r], r, k) for k, r in enumerate(("起点", *roles[i]))])
        if prev[i] is not None:
            store.add(KIND_SUCCESSION, [(by[prev[i], "起点"], "前", 0), (by[i, "起点"], "後", 1)])
    chain = [*reversed(_back(prev, at)), at]
    want = [by[i, r] for i in chain for r in ("起点", *roles[i]) if r in SPOKEN]
    got = store.recent_exchanges(by[at, "起点"])
    assert [str(r["obs_id"]) for r in got] == want
    assert [r["depth"] for r in got] == sorted((r["depth"] for r in got), reverse=True)


@LAW
@given(
    st.lists(st.integers(1, 50), min_size=N, max_size=N, unique=True),
    st.integers(1, N),
    st.integers(0, 51),
)
def test_the_latest_origins_come_by_time_and_never_past_the_cut(store, offsets, n, cut):
    """書いた順でなく、起点の時刻の新しい順。区切りの時刻より前だけ。"""
    base = datetime.now(timezone.utc) + timedelta(days=3650, seconds=100 * next(_clock))
    ids = _records([base + timedelta(seconds=s) for s in offsets])
    for i in ids:
        store.add(KIND_EXCHANGE, [(i, "起点", 0)])
    want = [i for s, i in sorted(zip(offsets, ids), reverse=True) if s < cut][:n]
    got = store.latest_origins(n, before=base + timedelta(seconds=cut))
    assert got[: len(want)] == want and not set(got[len(want) :]) & set(ids)


_clock = iter(range(10**6))
