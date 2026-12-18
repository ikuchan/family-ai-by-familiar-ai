"""課題 出-eh（呼んでも起きない）で、起きなかった声の録音に本人が付けた「呼んだ／呼んでいない」を残す、試験用データの表
`testdata_de_eh_wake_labels` を足す（`設計方針_話していいかの決まり` §2.3b・2026-12-19 本人「置いてよい」）。

パジュの動きはこの表を読まない。書くのは `scripts/label_wake.py` だけ。家族の言葉と録音の中身は写さない。

- `recording`：録音の名前（`stt_audio/a3` のファイルの名前から拡張子を除いたもの）。1 つの録音に 1 行。
- `at`：録音の時刻。
- `called`：本人の判定。`呼んだ`、`呼んでいない`、`分からない`。
- `fate`：パジュがその声をどう扱ったか（捨てた門の文、ログと結べなければ `扱い不明`）。

冪等（`IF NOT EXISTS`）。src を import せず自前完結させる。
"""

from __future__ import annotations


def upgrade(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS testdata_de_eh_wake_labels (
                id         bigserial PRIMARY KEY,
                recording  text NOT NULL UNIQUE,
                at         timestamptz NOT NULL,
                called     text NOT NULL CHECK (called IN ('呼んだ', '呼んでいない', '分からない')),
                fate       text NOT NULL,
                created_at timestamptz NOT NULL DEFAULT now()
            )
            """
        )
        cur.execute(
            "COMMENT ON TABLE testdata_de_eh_wake_labels IS "
            "'課題 出-eh の、起きなかった声に本人が付けた呼んだかの試験用データ。パジュの動きは読まない（設計方針_話していいかの決まり）'"
        )
