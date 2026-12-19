"""課題 環-bk：本番 DB を読むだけの役割 `familiar_reader` を作る（2026-12-19 本人「置いてよい」・`設計方針_データベースの守り`）。

開発の側が本番 DB を調べるときは、この役割でつなぐ（`docker exec … psql -U familiar_reader`）。以前は「`BEGIN READ ONLY` で
読む」という指示だけで守っていて、書き込みを止める仕組みが DB の側に無かった。パジュは今の役割のまま動く。

- 表を読む権限（SELECT）だけを持つ。スーパーユーザーでも、役割や DB を作れる役割でもない。
- パスワードを持たない。コンテナの中からのつなぎ（local trust）だけで入れ、外からの TCP（scram）では入れない。
- これから足す表にも読む権限が付く（`ALTER DEFAULT PRIVILEGES`・表を足すのはこのマイグレーションを当てる役割）。
- この役割の取引は既定で読むだけにする（`default_transaction_read_only`）。役割が自分で外せるので守りではなく、うっかりの書き込みを先に止めるため。

冪等（あれば作らない・権限の付け直しは何度でもよい）。src を import せず自前完結させる。
"""

from __future__ import annotations


#: 役割は DB をまたいで 1 つ（クラスタ全体）。試験の worker の DB が同時にこのマイグレーションを当てると、どれも「まだ無い」と見て
#: 作り合い、1 つ以外が一意の違反で落ちる（見直しの指摘）。取引の終わりまで持つ鍵で、作ると設定を 1 つずつにする。
_LOCK_KEY = 2026121989


def upgrade(conn) -> None:
    with conn.cursor() as cur:
        cur.execute("SELECT pg_advisory_xact_lock(%s)", (_LOCK_KEY,))
        cur.execute(
            """
            DO $$
            BEGIN
                IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'familiar_reader') THEN
                    BEGIN
                        CREATE ROLE familiar_reader LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT;
                    EXCEPTION WHEN duplicate_object OR unique_violation THEN
                        NULL;  -- 鍵の外で別の当て手が先に作った
                    END;
                END IF;
                EXECUTE format('GRANT CONNECT ON DATABASE %I TO familiar_reader', current_database());
            END
            $$
            """
        )
        cur.execute("ALTER ROLE familiar_reader SET default_transaction_read_only = on")
        cur.execute("GRANT USAGE ON SCHEMA public TO familiar_reader")
        cur.execute("GRANT SELECT ON ALL TABLES IN SCHEMA public TO familiar_reader")
        cur.execute(
            "ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO familiar_reader"
        )
