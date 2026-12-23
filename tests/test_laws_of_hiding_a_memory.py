"""記録を隠す口の law（出-eo 第 34 段・`設計方針_OIF` の `supersede`、`設計方針_MI間の関係`）。

隠した記録からは、新しい側をたどると必ず生きている記録に着く。先着が勝つ。実 DB に、どんな順の置き換えも流す。
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from psycopg2.extensions import TRANSACTION_STATUS_IDLE

from familiar_agent.store.context import StoreContext
from familiar_agent.store.relations import KIND_REVISION, RelationStore
from tests.test_rest_fold_materials import _agent_for_fold, _conn, _plant

LAW = settings(max_examples=60, deadline=None, derandomize=True, database=None)
N = 6
#: 0〜5 はある記録、6 は無い記録、7 は書けなかったときの空の id。
steps = st.lists(st.tuples(st.integers(0, 5), st.integers(0, 7)), min_size=1, max_size=14)


@pytest.fixture(scope="module")
def relations():
    from familiar_agent.db import get_db

    db = get_db()
    return RelationStore(StoreContext(db=db, lock=db.lock, person_id="試し", embedder=None))


def _records(n: int) -> list[str]:
    conn = _conn()
    try:
        with conn.cursor() as cur:
            ids = [
                _plant(cur, f"隠す試し {uuid.uuid4()}", datetime.now(timezone.utc))
                for _ in range(n)
            ]
        conn.commit()
        return [str(i) for i in ids]
    finally:
        conn.close()


@LAW
@given(steps)
def test_a_hidden_memory_always_leads_to_a_live_one(relations, moves):
    ids = _records(N) + [str(uuid.uuid4()), ""]
    to: dict[int, int] = {}
    for old, new in moves:
        cur, seen = new, []
        while cur in to:
            seen.append(cur)
            cur = to[cur]
        ok = old not in to and new < N and cur != old
        assert relations.hide(ids[old], ids[new], KIND_REVISION) is ok
        # 断ったときも取引を閉じる（開いたままだと、共有の接続の錠がほかの処理を待たせる）
        assert relations._ctx.conn().get_transaction_status() == TRANSACTION_STATUS_IDLE
        if ok:
            to[old] = new
    conn = _conn()
    try:
        with conn.cursor() as cur_:
            cur_.execute(
                "SELECT o.obs_id AS old, n.obs_id AS new FROM relation_members o LEFT JOIN relation_members n "
                "ON n.relation_id = o.relation_id AND n.role = '新' "
                "WHERE o.role = '旧' AND o.obs_id = ANY(%s)",
                (ids[:N],),
            )
            got = {tuple(r) if isinstance(r, tuple) else tuple(r.values()) for r in cur_.fetchall()}
    finally:
        conn.close()
    assert got == {(ids[a], ids[b]) for a, b in to.items()}


def _pending() -> int:
    conn = _conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT count(*) AS n FROM memory_jobs WHERE status = 'pending'")
            r = cur.fetchone()
            return int(r[0] if isinstance(r, tuple) else r["n"])
    finally:
        conn.close()


def test_a_day_is_not_hidden_when_its_summary_could_not_be_written():
    """要約を保存できなかった晩は、その日の記録を畳まず、次の晩に畳む。"""
    from familiar_agent.loop import rest_fold

    now = datetime.now(timezone.utc)
    conn = _conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO persons (id, name, display_name, created_at, updated_at) "
                "VALUES ('pid-momoko', 'ももこ', 'ももこ', now()::text, now()::text) ON CONFLICT DO NOTHING"
            )
            mine = [
                str(
                    _plant(cur, f"ももこ：サッカーしたよ {i}", now - timedelta(hours=5, minutes=-i))
                )
                for i in range(2)
            ]
        conn.commit()
    finally:
        conn.close()
    agent = _agent_for_fold('{"episode": "今日はももことサッカーの話をした。", "persons": {}}')

    def hidden() -> int:
        c = _conn()
        try:
            with c.cursor() as cur:
                cur.execute(
                    "SELECT count(*) AS n FROM relation_members WHERE role = '旧' AND obs_id = ANY(%s)",
                    (mine,),
                )
                r = cur.fetchone()
                return int(r[0] if isinstance(r, tuple) else r["n"])
        finally:
            c.close()

    with patch("familiar_agent.loop.rest_fold.family_names_of", return_value=("パパ", "ももこ")):
        # 保存の本体が 1 度落ちる。仕事の列に残ると、背景のやり直しが後でまとめを書き、次の晩のまとめと 2 つになる。
        before = _pending()
        with patch.object(
            type(agent._memory._observations), "materialize_save_event", side_effect=RuntimeError
        ):
            r = asyncio.run(rest_fold.fold_since_last_rest(agent))
        assert _pending() == before
        assert (r.written, r.folded, r.records) == (0, 0, ()) and r.skipped >= 1
        assert hidden() == 0
        asyncio.run(rest_fold.fold_since_last_rest(agent))
        assert hidden() == 2


@pytest.mark.parametrize("later", [True, False])
def test_a_failed_write_is_queued_only_when_nobody_else_will_write_it_again(later):
    """会話の記録などは背景が書き直す。次の晩に自分で書き直すまとめは、列に残さない。"""
    from familiar_agent.io.oif import MI

    agent = _agent_for_fold("{}")
    before = _pending()
    with patch.object(
        type(agent._memory._observations), "materialize_save_event", side_effect=RuntimeError
    ):
        mi = MI(id="", content=f"列の試し {uuid.uuid4()}", timestamp=None, direction="発話")
        got = asyncio.run(agent._oif.write(mi, writer_id="__self__", retry_later=later))
    assert got == "" and _pending() - before == int(later)


@pytest.mark.parametrize("name", ["rest_fold", "rest_core", "rest_calendar"])
def test_summaries_that_are_redone_next_night_are_not_queued(name):
    import importlib
    import inspect

    mod = importlib.import_module(f"familiar_agent.loop.{name}")
    writer = {
        "rest_fold": "_write_episode",
        "rest_core": "_write_summary",
        "rest_calendar": "_write_one",
    }
    assert "retry_later=False" in inspect.getsource(getattr(mod, writer[name]))
