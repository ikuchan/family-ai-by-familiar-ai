"""記-an：想起を測る評価の、試験用データの表（086・2026-12-18 本人の承認・`設計方針_想起を測る評価` §3）。

表の名前で、試験用のデータであることと、課題 記-an に紐づくことが分かるようにする（本人）。発話の本文は持たず、
記録の番号だけを持つ。
"""

from __future__ import annotations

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
    assert cols == ["id", "query_id", "gold_id", "viewpoint", "source", "created_at"]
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
