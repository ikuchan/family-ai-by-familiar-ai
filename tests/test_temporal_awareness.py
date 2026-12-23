"""記憶の広がり（いちばん古い日付）の試験。同じ月日で引く口は、呼び手が無く外した（出-eo）。"""

from __future__ import annotations

import asyncio

import uuid
from datetime import date, datetime, timedelta
from unittest.mock import patch

import pytest

from familiar_agent.tools.memory import ObservationMemory, _EmbeddingModel


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _memory_with_rows(rows: list[dict]) -> ObservationMemory:
    """ObservationMemory backed by the PostgreSQL test DB, seeded with rows.

    Each call uses a unique person_id so rows from different calls are isolated.
    """
    person_id = str(uuid.uuid4())
    with (
        patch.object(_EmbeddingModel, "pre_warm"),
        patch.object(_EmbeddingModel, "encode_document", return_value=[[1.0, 0.0, 0.0]]),
        patch.object(_EmbeddingModel, "encode_query", return_value=[[1.0, 0.0, 0.0]]),
    ):
        mem = ObservationMemory(person_id=person_id)

    now_str = datetime.now().isoformat()
    with mem._db_lock:
        conn = mem._ensure_connected()
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO persons (id,name,display_name,created_at,updated_at) "
                "VALUES (%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                (person_id, f"test-{person_id[:8]}", "Test Person", now_str, now_str),
            )
        for row in rows:
            obs_ts = datetime.strptime(row["date"], "%Y-%m-%d").replace(hour=12, minute=0)
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO observations "
                    "(id,content,timestamp,direction,emotion) "
                    "VALUES (%s,%s,%s,%s,%s)",
                    (
                        str(uuid.uuid4()),
                        row["content"],
                        obs_ts,
                        "unknown",
                        row.get("emotion", "neutral"),
                    ),
                )
        conn.commit()

    return mem


def _weeks_ago(n: int) -> str:
    return (date.today() - timedelta(weeks=n)).strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# Tests: get_earliest_date / get_earliest_date_async
# ---------------------------------------------------------------------------


def test_get_earliest_date_returns_min_date() -> None:
    mem = _memory_with_rows(
        [
            {"content": "新しい記憶", "date": _weeks_ago(1)},
            {"content": "古い記憶", "date": _weeks_ago(10)},
        ]
    )
    result = asyncio.run(mem.get_earliest_date_async())
    assert result == _weeks_ago(10)


def test_get_earliest_date_empty_db_returns_none() -> None:
    mem = _memory_with_rows([])
    result = asyncio.run(mem.get_earliest_date_async())
    assert result is None


@pytest.mark.asyncio
async def test_get_earliest_date_async_works() -> None:
    mem = _memory_with_rows(
        [
            {"content": "古い記憶", "date": _weeks_ago(5)},
        ]
    )
    result = await mem.get_earliest_date_async()
    assert result == _weeks_ago(5)


# 起動からの節目を system 文へ添える `_anniversary_context` は、旧 `run()` の残りとして環-ab で外した。
