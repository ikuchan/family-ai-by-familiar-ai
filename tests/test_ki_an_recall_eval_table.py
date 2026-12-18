"""記-an：想起を測る評価の、試験用データの表（086・2026-12-18 本人の承認・`設計方針_想起を測る評価` §3）。

表の名前で、試験用のデータであることと、課題 記-an に紐づくことが分かるようにする（本人）。発話の本文は持たず、
記録の番号だけを持つ。
"""

from __future__ import annotations

import psycopg2
import pytest

from familiar_agent.db import get_db

TABLE = "testdata_ki_an_recall_eval"


def test_the_table_holds_only_record_numbers():
    db = get_db()
    with db.lock, db.conn().cursor() as cur:
        cur.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_name = %s "
            "ORDER BY ordinal_position",
            (TABLE,),
        )
        cols = [r["column_name"] if isinstance(r, dict) else r[0] for r in cur.fetchall()]
        cur.execute("SELECT obj_description(%s::regclass, 'pg_class') AS c", (TABLE,))
        row = cur.fetchone()
    assert cols == ["id", "query_id", "gold_id", "viewpoint", "source", "created_at", "verdict"]
    comment = row["c"] if isinstance(row, dict) else row[0]
    assert "記-an" in comment and "試験用" in comment


def test_the_same_pair_is_kept_once():
    """同じ問いと正解の組は 1 行だけ。**反証の側**：正解が違えば別の行になる。"""
    db = get_db()
    with db.lock, db.conn().cursor() as cur:
        for gold in ("g1", "g1", "g2"):
            cur.execute(
                f"INSERT INTO {TABLE} (query_id, gold_id, viewpoint, source) "
                "VALUES ('q1', %s, 'p1', '自動') ON CONFLICT DO NOTHING",
                (gold,),
            )
        cur.execute(f"SELECT count(*) AS n FROM {TABLE}")
        row = cur.fetchone()
        db.conn().rollback()
    assert (row["n"] if isinstance(row, dict) else row[0]) == 2


@pytest.mark.parametrize(
    ("gold", "verdict"),
    [(None, "正解"), ("g1", "記録に無い"), (None, "わからない")],
)
def test_a_row_has_a_gold_only_when_its_verdict_is_a_gold(gold, verdict):
    """判定「正解」の行にだけ正解の番号がある（087）。**反証の側**：正しい組み合わせは入る（下の試験）。"""
    db = get_db()
    with db.lock, db.conn().cursor() as cur:
        with pytest.raises(psycopg2.errors.CheckViolation):
            cur.execute(
                f"INSERT INTO {TABLE} (query_id, gold_id, viewpoint, source, verdict) VALUES ('q1', %s, 'p1', '本人', %s)",
                (gold, verdict),
            )
        db.conn().rollback()


def test_a_verdict_row_without_a_gold_is_kept():
    db = get_db()
    with db.lock, db.conn().cursor() as cur:
        cur.execute(
            f"INSERT INTO {TABLE} (query_id, gold_id, viewpoint, source, verdict) "
            "VALUES ('q1', NULL, 'p1', '本人', '指摘ではない')"
        )
        cur.execute(f"SELECT count(*) AS n FROM {TABLE}")
        row = cur.fetchone()
        db.conn().rollback()
    assert (row["n"] if isinstance(row, dict) else row[0]) == 1
