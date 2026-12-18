"""課題 記-an の想起の評価に使う、試験用データの表 `testdata_ki_an_recall_eval` を足す（`設計方針_想起を測る評価` §3・
2026-12-18 本人「置くのはいいのですが、名前からしてテストのためのデータで、特定課題に紐づくことがわかるようにして」）。

パジュの動きはこの表を読まない。問いを足すのは `scripts/` の道具だけで、評価の道具は読み取りだけで開く。
発話の本文は写さず、記録の番号だけを持つ。

- `query_id`：問い。家族の発話の記録（`observations.id`）。
- `gold_id`：正解。その問いで思い出すべきだった記録（`observations.id`）。1 つの問いに正解が複数あってよい。
- `viewpoint`：面。どの人の面（`situated_memories.person_id`）から引くか。
- `source`：出どころ。自動（機械が拾い Jev が選んだ）か本人（本人が直した）か。

冪等（`IF NOT EXISTS`）。src を import せず自前完結させる。
"""

from __future__ import annotations


def upgrade(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS testdata_ki_an_recall_eval (
                id         bigserial PRIMARY KEY,
                query_id   text NOT NULL,
                gold_id    text NOT NULL,
                viewpoint  text NOT NULL,
                source     text NOT NULL,
                created_at timestamptz NOT NULL DEFAULT now(),
                UNIQUE (query_id, gold_id)
            )
            """
        )
        cur.execute(
            "COMMENT ON TABLE testdata_ki_an_recall_eval IS "
            "'課題 記-an の想起の評価に使う試験用データ。パジュの動きは読まない（設計方針_想起を測る評価）'"
        )
