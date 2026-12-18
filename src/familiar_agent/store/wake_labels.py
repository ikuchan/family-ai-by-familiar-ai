"""出-eh（呼んでも起きない）：起きなかった声の録音に、本人が付けた「呼んだ／呼んでいない」の保存の口（088・
`設計方針_話していいかの決まり` §2.3b）。

パジュの動きは読まない。書くのは本人のページ（`scripts/label_wake.py`）だけ。録音の名前と時刻と判定だけを持ち、家族の言葉は
写さない。
"""

from __future__ import annotations

from datetime import datetime

from ..db import under_db_lock

TABLE = "testdata_de_eh_wake_labels"
CALLED = ("呼んだ", "呼んでいない", "分からない")


@under_db_lock
class WakeLabelStore:
    def __init__(self, conn) -> None:
        self._conn = conn

    def put(self, recording: str, *, at: datetime, called: str, fate: str) -> None:
        """1 つの録音の判定を書く。付け直したら上書きする。"""
        if called not in CALLED:
            raise ValueError(f"知らない判定：{called}")
        with self._conn.cursor() as cur:
            cur.execute(
                f"INSERT INTO {TABLE} (recording, at, called, fate) VALUES (%s, %s, %s, %s) "
                "ON CONFLICT (recording) DO UPDATE SET called = EXCLUDED.called, fate = EXCLUDED.fate, "
                "created_at = now()",
                (recording, at, called, fate),
            )
        self._conn.commit()

    def labels(self) -> "dict[str, str]":
        """録音の名前 → 判定。"""
        with self._conn.cursor() as cur:
            cur.execute(f"SELECT recording, called FROM {TABLE}")
            rows = cur.fetchall()
        self._conn.rollback()
        return {
            (r["recording"] if isinstance(r, dict) else r[0]): (
                r["called"] if isinstance(r, dict) else r[1]
            )
            for r in rows
        }
