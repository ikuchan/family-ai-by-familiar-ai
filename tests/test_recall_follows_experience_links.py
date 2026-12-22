"""連想の候補に、経験繋がりの残りの項を混ぜる（出-bq の旧 (6)・2026-12-22 本人「A」）。

経験繋がりは、1 日の会話の流れで生まれた、意味の似ていない 3 件の関係（REST が書く）。1 件を思い出したら、残りの 2 件も
関連想起の候補にする。畳まれた項は、まとめ先の記録に読み替える。足す上限（`diffuse_max_add`）は増やさず、ほかの出どころと取り合う。
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

from familiar_agent.store.relations import (
    KIND_EXPERIENCE,
    KIND_FOLD,
    KIND_REVISION,
    KIND_SUCCESSION,
    ROLE_TERM,
)


@pytest.fixture
def store():
    from familiar_agent.db import get_db
    from familiar_agent.person_memory_manager import DEFAULT_PERSON_ID
    from familiar_agent.store.context import StoreContext
    from familiar_agent.store.relations import RelationStore

    db = get_db()
    return RelationStore(
        StoreContext(db=db, lock=db.lock, person_id=DEFAULT_PERSON_ID, embedder=None)
    )


def _put(store, n: int, direction: str = "最終版") -> "list[str]":
    ids = [str(uuid.uuid4()) for _ in range(n)]
    with store._ctx.lock:
        conn = store._ctx.conn()
        with conn.cursor() as cur:
            for i in ids:
                cur.execute(
                    "INSERT INTO observations (id, content, timestamp, direction) "
                    "VALUES (%s, '〔記録〕', %s, %s)",
                    (i, datetime(1991, 1, 1, tzinfo=timezone.utc), direction),
                )
        conn.commit()
    return ids


def test_one_term_brings_the_other_two(store):
    a, b, c, other = _put(store, 4)
    store.add(KIND_EXPERIENCE, [(i, ROLE_TERM, p) for p, i in enumerate((a, b, c))])
    store.add(KIND_SUCCESSION, [(a, "前", 0), (other, "後", 1)])
    assert sorted(_neighbors(store, [a])) == sorted([b, c])
    # 種類を取り違えない：継起は継起だけを、経験繋がりは経験繋がりだけを返す
    assert store.succession_neighbors([a]) == [other]
    assert _neighbors(store, [other]) == []


def _link(store, *ids: str) -> None:
    store.add(KIND_EXPERIENCE, [(i, ROLE_TERM, p) for p, i in enumerate(ids)])


def _neighbors(store, ids: "list[str]", limit: int = 4) -> "list[str]":
    with store._ctx.lock:
        return store.experience_neighbors(ids, limit=limit, conn=store._ctx.conn())


def _fold(store, kind: str, olds: "list[str]", new: str) -> None:
    store.add(kind, [(o, "旧", p) for p, o in enumerate(olds)] + [(new, "新", len(olds))])


def test_known_terms_are_left_out(store):
    a, b, c = _put(store, 3)
    _link(store, a, b, c)
    assert _neighbors(store, [a, b]) == [c]
    assert _neighbors(store, [a, b, c]) == []
    assert _neighbors(store, []) == []


def test_a_folded_term_is_followed_to_what_replaced_it(store):
    """REST は発話を毎日 1 つの記憶に畳む。家の 25 本のうち、項が 2 件以上生きていたのは 2 本だけだった。"""
    a, b, c, day, later = _put(store, 5)
    _link(store, a, b, c)
    _fold(store, KIND_FOLD, [a, b], day)
    _fold(store, KIND_REVISION, [day], later)  # 畳んだ先がさらに改訂された
    assert _neighbors(store, [c]) == [later]  # 2 項が同じ先なら 1 件
    assert _neighbors(store, [later]) == [c]  # 畳んだ先を思い出したときも、逆へたどれる


def test_terms_folded_into_one_record_lead_nowhere(store):
    a, b, c, day = _put(store, 4)
    _link(store, a, b, c)
    _fold(store, KIND_FOLD, [a, b, c], day)
    assert _neighbors(store, [day]) == []


def test_a_record_in_many_links_brings_only_the_newest(store):
    """まとめの記憶には多くのつながりが集まる。上限が無いと、連想の枠をそれだけで埋める。"""
    hub, *rest = _put(store, 7)
    for i in range(0, 6, 2):
        _link(store, hub, rest[i], rest[i + 1])
    assert set(_neighbors(store, [hub], limit=2)) == set(rest[4:])
    assert set(_neighbors(store, [hub], limit=4)) == set(rest[2:])


def test_introspection_is_left_out(store):
    """自分の内省は、共起と同じく連想では引かない。"""
    a, b = _put(store, 2)
    (me,) = _put(store, 1, direction="内省")
    _link(store, a, b, me)
    assert _neighbors(store, [a]) == [b]


def _extend(monkeypatch, experience: "list[str]", succession: "list[str]", cap: int = 4):
    from familiar_agent import diffuse_store
    from familiar_agent.store import relations
    from familiar_agent.tools.memory import ObservationMemory

    rs = relations.RelationStore
    monkeypatch.setattr(rs, "cooccurring", lambda self, *a, **k: [])
    monkeypatch.setattr(rs, "succession_neighbors", lambda self, ids, conn=None: succession)
    monkeypatch.setattr(rs, "experience_neighbors", lambda self, ids, limit, conn: experience)
    monkeypatch.setattr(diffuse_store, "fetch_relation_persons", lambda conn, ids: [])
    monkeypatch.setattr(diffuse_store, "shared_memory_ids", lambda conn, ids, limit: [])
    monkeypatch.setattr(diffuse_store, "order_ids_by_stalest", lambda conn, ids, pid: list(ids))
    monkeypatch.setattr(
        diffuse_store, "fetch_diffuse_rows", lambda conn, ids: [{"memory_id": i} for i in ids]
    )
    mem = ObservationMemory.__new__(ObservationMemory)
    mem._person_id = "someone"
    mem._db = MagicMock()
    mem._db_lock = MagicMock()
    mem._ctx = MagicMock()
    cfg = MagicMock(diffuse_max_add=cap, diffuse_max_depth=1, diffuse_far_share=0.5)
    return [r["memory_id"] for r in mem._diffuse_extend([{"memory_id": "seed"}], cfg)]


def test_the_terms_are_candidates_of_diffuse_recall(monkeypatch):
    assert set(_extend(monkeypatch, ["x", "y"], ["prev"])) == {"x", "y", "prev"}


def test_the_cap_does_not_grow(monkeypatch):
    got = _extend(monkeypatch, ["x", "y"], ["p1", "p2", "p3", "p4"])
    assert len(got) == 4
