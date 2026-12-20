"""調停ごとの記録の器（出-ay 段 3・2026-10-08・本人の決定）。表 `arbiter_records`（074）。

調停で Jev に聞いたたびに、渡したそのままの文（`state`・W を含む）・問い・答え・結末を残す。段 5d（075）から、道
（発話・完了・情動）・発話の意味・最終の動作も残す。Jev に聞かなかった回は残さない（本人の決定イ）。正解（`JEV_正解.md`）の時刻から
`near` で引き、前提を足して投げ直すのに使う。記-o（W に何が載っていたか）もこれで見る。

発話前の検査で Jev に聞いた回も、道（`path`）「発話前の検査」で残す（知-bn・2026-10-24・本人の決定ア-1）。差し戻した返事が
どこにも残らず、検査が正しいのか厳しすぎるのかを比べられなかったため。通った回も残す。

- **書くのは別スレッド**（`record`）。調停を待たせない。失敗しても調停は止めず、警告を 1 行出すだけ（中身は出さない）。
- 会話の中身はログに出さない。DB の中だけに置く。
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timedelta
from typing import Any

logger = logging.getLogger(__name__)

_pending: "set[asyncio.Task[None]]" = set()


def _insert(
    *,
    origin: str,
    utterance: str,
    state: str,
    questions: Any,
    answer: Any,
    outcome: str,
    path: str = "",
    meaning: str = "",
    final: str = "",
) -> None:
    from ..db import get_db

    db = get_db()
    with db.lock:
        conn = db.conn()
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO arbiter_records "
                "(origin, utterance, state, questions, answer, outcome, path, meaning, final) "
                "VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s, %s)",
                (
                    origin,
                    utterance,
                    state,
                    json.dumps(questions, ensure_ascii=False, default=str),
                    json.dumps(answer, ensure_ascii=False, default=str),
                    outcome,
                    path,
                    meaning,
                    final,
                ),
            )
        conn.commit()


def record(**fields: Any) -> None:
    """1 回の調停を残す（別スレッドで書く）。走っているループが無ければ、その場で書く。"""

    def _write() -> None:
        try:
            _insert(**fields)
        except Exception as e:  # noqa: BLE001
            logger.warning("調停の記録を残せなかった：%s", type(e).__name__)

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        _write()
        return
    task = loop.create_task(asyncio.to_thread(_write))
    _pending.add(task)
    task.add_done_callback(_pending.discard)


async def flush() -> None:
    """書きかけを待つ（試験と、閉じる前）。"""
    if _pending:
        await asyncio.gather(*list(_pending), return_exceptions=True)


def near(at: datetime, *, seconds: float) -> "list[dict]":
    """`at` から `seconds` 秒のあいだの記録を、古い順に引く（正解の時刻から、そのときの調停を探す）。"""
    import psycopg2.extras

    from ..db import get_db

    db = get_db()
    with db.lock:
        conn = db.conn()
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(
                "SELECT id, at, origin, utterance, state, questions, answer, outcome, path, meaning, final "
                "FROM arbiter_records WHERE at >= %s AND at < %s ORDER BY at",
                (at, at + timedelta(seconds=seconds)),
            )
            rows = [dict(r) for r in cur.fetchall()]
        conn.commit()
    return rows


def last_at(*, final: str) -> datetime | None:
    """道を問わず、最終の動作が `final` だったいちばん新しい記録の時刻。無ければ None（知-ca・前に天気を見た時刻）。"""
    from ..db import get_db

    db = get_db()
    with db.lock:
        conn = db.conn()
        with conn.cursor() as cur:
            # 記録は数千行で、索引は主キーだけ。全部をなめても軽い（12/20 に 5,281 行）。
            cur.execute("SELECT max(at) FROM arbiter_records WHERE final = %s", (final,))
            row = cur.fetchone()
        conn.commit()
    return row[0] if row and row[0] else None


def last_final(*, path: str, outcome: str) -> str:
    """同じ道・同じ理由（情動なら発火した軸）のいちばん新しい記録の最終の動作。無ければ空（知-ca・前回の探索の先）。"""
    from ..db import get_db

    db = get_db()
    with db.lock:
        conn = db.conn()
        with conn.cursor() as cur:
            # 索引は主キーだけなので、id を新しい順にたどる（探索の記録は数分おきにあるので、すぐ見つかる）。
            cur.execute(
                "SELECT final FROM arbiter_records WHERE path = %s AND outcome = %s ORDER BY id DESC LIMIT 1",
                (path, outcome),
            )
            row = cur.fetchone()
        conn.commit()
    return str(row[0]) if row and row[0] else ""
