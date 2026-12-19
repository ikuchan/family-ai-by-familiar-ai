"""環-bk：読むだけの役割 `familiar_reader` は、表を読めて書けない（2026-12-19 本人「置いてよい」・`設計方針_データベースの守り`）。

開発の側が本番 DB を調べるときは、この役割でつなぐ。以前は「`BEGIN READ ONLY` で読む」という指示だけで守っていて、書き込みを
止める仕組みが DB の側に無かった。試験は試験 DB（5433）で、パジュの役割から `SET ROLE` して確かめる。
"""

from __future__ import annotations

import psycopg2
import pytest

from familiar_agent.db import get_db

ROLE = "familiar_reader"


@pytest.fixture
def cur():
    db = get_db()
    with db.lock:
        conn = db.conn()
        c = conn.cursor()
        try:
            yield c
        finally:
            conn.rollback()
            c.close()


def _one(cur):
    row = cur.fetchone()
    return list(row.values())[0] if isinstance(row, dict) else row[0]


def test_the_reader_role_exists_without_power_or_password(cur):
    """役割はあり、スーパーユーザーでも、役割を作れる役割でもなく、パスワードを持たない（コンテナの中からしかつなげない）。"""
    cur.execute(
        "SELECT rolsuper, rolcreaterole, rolcreatedb, rolcanlogin, rolpassword IS NULL AS nopass "
        "FROM pg_authid WHERE rolname = %s",
        (ROLE,),
    )
    row = cur.fetchone()
    assert row is not None
    got = (
        dict(row)
        if isinstance(row, dict)
        else dict(zip(("rolsuper", "rolcreaterole", "rolcreatedb", "rolcanlogin", "nopass"), row))
    )
    assert got == {
        "rolsuper": False,
        "rolcreaterole": False,
        "rolcreatedb": False,
        "rolcanlogin": True,
        "nopass": True,
    }


def test_the_reader_reads_but_cannot_write(cur):
    """読める。**反証の側**：足す・直す・消す・表を作るは、DB の側で止まる。"""
    cur.execute(f"SET ROLE {ROLE}")
    cur.execute("SELECT count(*) FROM observations")
    assert _one(cur) >= 0
    for sql in (
        "INSERT INTO testdata_de_eh_wake_labels (recording, at, called, fate) VALUES ('r', now(), '呼んだ', 'f')",
        "UPDATE observations SET content = content",
        "DELETE FROM observations",
        "CREATE TABLE reader_should_not_create (id int)",
    ):
        cur.execute("SAVEPOINT s")
        with pytest.raises(psycopg2.errors.InsufficientPrivilege):
            cur.execute(sql)
        cur.execute("ROLLBACK TO SAVEPOINT s")


def test_a_table_added_later_is_readable_too(cur):
    """これから足す表にも読む権限が付く（マイグレーションが表を足すたびに付け直さなくてよい）。"""
    cur.execute("CREATE TABLE reader_later_table (id int)")
    cur.execute(f"SET ROLE {ROLE}")
    cur.execute("SELECT count(*) FROM reader_later_table")
    assert _one(cur) == 0
