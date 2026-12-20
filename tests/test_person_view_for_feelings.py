"""話している相手の記憶全体から見た、いま届いた言葉（情-t・`設計方針_感情の見立て` の決定 (2)、(3)）。

その人の面の記憶から、件数、意味の平均、ふだんの近さ（平均とのコサインの平均と散らばり）、感情の平均を作る。
届いた言葉は想起と同じ式で situated 化して、平均とのコサインを測る。
"""

from __future__ import annotations

import asyncio

import os
import uuid
from unittest.mock import patch

import numpy as np
import psycopg2
import pytest

_DIM = 1024


def _vec(i: int) -> np.ndarray:
    v = np.zeros(_DIM, dtype=np.float32)
    v[i] = 1.0
    return v


def _sql(v: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.1f}" for x in v) + "]"


def _plant(pid: str, v: np.ndarray, *, p=None, pn=None, a=None, dom=None, direction="発話") -> None:
    obs_id = str(uuid.uuid4())
    conn = psycopg2.connect(os.environ["DATABASE_URL"])
    try:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO observations (id, content, timestamp, direction, emotion, emotion_p, "
                "emotion_pn, emotion_a, emotion_dom) VALUES (%s,%s,now(),%s,%s,%s,%s,%s,%s)",
                (
                    obs_id,
                    "x",
                    direction,
                    "neutral",
                    p,
                    pn,
                    a if a is not None else 0.4,  # 高ぶりは測らない回も入る（NOT NULL）
                    dom if dom is not None else (0.5 if p is not None else None),
                ),
            )
            cur.execute(
                "INSERT INTO situated_memories (id, obs_id, person_id, vector, relation_key, content) "
                "VALUES (%s,%s,%s,%s::vector,%s,%s)",
                (str(uuid.uuid4()), obs_id, pid, _sql(v), "actor", "x"),
            )
        conn.commit()
    finally:
        conn.close()


def _person() -> str:
    pid = str(uuid.uuid4())
    conn = psycopg2.connect(os.environ["DATABASE_URL"])
    try:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO persons (id, name, display_name, created_at, updated_at) "
                "VALUES (%s,%s,%s,%s,%s)",
                (pid, pid, "", "2026-01-01T00:00:00", "2026-01-01T00:00:00"),
            )
        conn.commit()
    finally:
        conn.close()
    return pid


def _memory():
    from familiar_agent.tools.memory import ObservationMemory, _EmbeddingModel

    with patch.object(_EmbeddingModel, "pre_warm"):
        return ObservationMemory()


def test_the_profile_sums_up_the_persons_memories():
    pid = _person()
    _plant(pid, _vec(0), p=0.6, pn=0.2)
    _plant(pid, _vec(0), p=0.2, pn=0.2)
    _plant(pid, _vec(1))  # 感情を測っていない記憶は感情の平均に入らない
    _plant(pid, _vec(2), direction="内省")  # 自己認識の記録は母集合に入らない
    _plant(
        pid, _vec(1), p=0.1, pn=0.1, a=0.5, dom=0.5
    )  # 測っていない回の既定値は感情の平均に入れない
    mem = _memory()
    with mem._db_lock:
        prof = mem._observations.person_profile(pid, mem._ctx.conn())
    assert prof["n"] == 4
    assert prof["pad"].p == pytest.approx(0.4) and prof["pad"].pn == pytest.approx(0.2)
    c = prof["centroid"]
    assert c[0] == pytest.approx(1 / 2, abs=1e-3) and c[1] == pytest.approx(1 / 2, abs=1e-3)
    # 平均 (1/2, 1/2) とのコサインは、どの行も 1/√2
    want = [2**-0.5] * 4
    assert prof["usual"] == pytest.approx(np.mean(want), abs=1e-3)
    assert prof["spread"] == pytest.approx(np.std(want), abs=1e-3)


def test_a_person_with_too_few_memories_has_no_profile():
    pid = _person()
    _plant(pid, _vec(0))
    mem = _memory()
    with mem._db_lock:
        assert mem._observations.person_profile(pid, mem._ctx.conn()) is None
    assert asyncio.run(mem.person_view_async("こんにちは", pid)) is None


def test_the_word_is_measured_against_the_persons_mean():
    pid = _person()
    _plant(pid, _vec(0))
    _plant(pid, _vec(0))
    mem = _memory()
    with (
        patch.object(mem._embedder, "encode_document", return_value=[_vec(0)]),
        patch.object(mem._observations._situated, "situate", side_effect=lambda v, _c: v),
    ):
        near = asyncio.run(mem.person_view_async("いつもの話", pid))
    with (
        patch.object(mem._embedder, "encode_document", return_value=[_vec(3)]),
        patch.object(mem._observations._situated, "situate", side_effect=lambda v, _c: v),
    ):
        far = asyncio.run(mem.person_view_async("違う話", pid))
    assert near.closeness == pytest.approx(1.0) and far.closeness == pytest.approx(0.0)
    assert near.n == 2 and far.surprise() >= near.surprise()
