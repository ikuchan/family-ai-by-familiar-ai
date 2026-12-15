"""パジュの声への反応ごとに、期待との差を測って残す表 `expectation_gaps` を足す（`設計方針_自尊と期待` の決定 111・
2026-12-15 本人「足してよい」）。

第 1 段はパジュのふるまいを変えず、測って残すだけ（`改造方針_自尊と期待_第1段`）。

- `said_id`：パジュの声の記録（`observations.id`）。主キー。1 つの声に反応は 1 つ。
- `kind`：反応の種類（返事、返事なし、途切れ）。
- `state`：その場で Jev に見せた文（会話の終わりと反応）。夜に同じ文を見せる。DB の中だけに置く。
- `judged`：その場の判定（反応が声を快く受け止めたものだった確率）。Jev が答えなければ空。
- `created_at`：その場で書いた時刻。夜の 1 行は、この日の前の日までを数える。
- `usual_num`・`usual_den`：夜に見せた 1 行の分子（判定の確率の和）と分母（件数）。
- `night`：夜の問い（文ニ、ホ、ヘ）の答え。`night_at`：夜に測った（または測らずに閉じた）時刻。空なら、まだ測っていない。
  `night_at` があって `night` が空なら、1 行が足りないか Jev の答えがそろわず閉じた行。

索引は、まだ測っていない行を引く部分索引と、日で数える `created_at`。冪等（`IF NOT EXISTS`）。src を import せず自前完結させる。
"""

from __future__ import annotations


def upgrade(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS expectation_gaps (
                said_id    text PRIMARY KEY,
                kind       text NOT NULL,
                state      text NOT NULL,
                judged     real,
                created_at timestamptz NOT NULL DEFAULT now(),
                usual_num  real,
                usual_den  integer,
                night      jsonb,
                night_at   timestamptz
            )
            """
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_expectation_gaps_created "
            "ON expectation_gaps (created_at)"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_expectation_gaps_unmeasured "
            "ON expectation_gaps (created_at) WHERE night_at IS NULL"
        )
