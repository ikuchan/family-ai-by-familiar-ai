"""記-an の試験用データの表 `testdata_ki_an_recall_eval` に、本人の判定を残せるようにする（`設計方針_想起を測る評価` §7・
2026-12-18 本人「足して」）。

正解の無い問いにも、本人が見た結果を残す。

- `verdict`：判定。`正解`（正解の記録がある）、`記録に無い`（思い出すべき記録が保存されていない）、`指摘ではない`
  （覚えていないという指摘ではなかった）。既存の行は `正解` になる。
- `gold_id`：`正解` の行にだけ入れる。ほかの判定の行は空。

定数の既定値を持つ列の追加なので、表は書き直されない。冪等。src を import せず自前完結させる。
"""

from __future__ import annotations


def upgrade(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(
            "ALTER TABLE testdata_ki_an_recall_eval ADD COLUMN IF NOT EXISTS verdict text NOT NULL DEFAULT '正解'"
        )
        cur.execute("ALTER TABLE testdata_ki_an_recall_eval ALTER COLUMN gold_id DROP NOT NULL")
        cur.execute(
            "SELECT 1 FROM pg_constraint WHERE conname = 'testdata_ki_an_recall_eval_verdict_check'"
        )
        if cur.fetchone() is None:
            cur.execute(
                "ALTER TABLE testdata_ki_an_recall_eval ADD CONSTRAINT testdata_ki_an_recall_eval_verdict_check "
                "CHECK (verdict IN ('正解', '記録に無い', '指摘ではない') "
                "AND (verdict = '正解') = (gold_id IS NOT NULL))"
            )
