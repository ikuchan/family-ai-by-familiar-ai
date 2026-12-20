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


def _plant(
    pid: str,
    v: np.ndarray,
    *,
    p=None,
    pn=None,
    a=None,
    dom=None,
    direction="発話",
    relation="actor",
    hidden=False,
) -> None:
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
                (str(uuid.uuid4()), obs_id, pid, _sql(v), relation, "x"),
            )
            if hidden:  # 会話の要約に畳まれた言葉（役割「つなぎ」で隠れる）
                cur.execute(
                    "INSERT INTO relations (kind, created_at) VALUES ('畳み', now()) RETURNING id"
                )
                rid = cur.fetchone()[0]
                cur.execute(
                    "INSERT INTO relation_members (relation_id, obs_id, role) VALUES (%s,%s,'つなぎ')",
                    (rid, obs_id),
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
    assert prof["spread"] == 0.0  # 話した言葉が 10 件に満たない


def test_a_person_with_too_few_memories_has_no_profile():
    pid = _person()
    _plant(pid, _vec(0))
    mem = _memory()
    with mem._db_lock:
        assert mem._observations.person_profile(pid, mem._ctx.conn()) is None
    assert asyncio.run(mem.person_view_async("こんにちは", pid)) is None


def _far_word(mem, pid, v):
    with (
        patch.object(mem._embedder, "encode_document", return_value=[v]),
        patch.object(mem._observations._situated, "situate", side_effect=lambda v, _c: v),
    ):
        return asyncio.run(mem.person_view_async("言葉", pid))


def test_the_word_is_measured_against_the_persons_mean():
    pid = _person()
    for i in range(10):  # ふだんの近さを測れるだけ話した人（言葉どうしの近さが少し散らばる）
        _plant(pid, _vec(0) + (0.5 * _vec(1) if i % 2 else 0 * _vec(1)))
    mem = _memory()
    near = _far_word(mem, pid, _vec(0))
    far = _far_word(mem, pid, _vec(3))
    assert far.closeness == pytest.approx(0.0) and near.closeness > 0.9
    assert near.n == 10 and far.surprise() > near.surprise()
    assert far.surprise() == pytest.approx(1.0)


def test_the_usual_closeness_comes_from_what_the_person_said():
    """ふだんの近さと散らばりは、その人がこれまで話した言葉（発話の actor の面）と平均との近さで測る（情-t・2026-12-20）。

    記憶の面ぜんぶ（要約が多い）で測ると、ふだんの近さが 0.44〜0.49 になり、届いた短い言葉の近さ（中央 0.12〜0.24）と
    比べて、家族 3 人とも、その人自身の言葉の 5〜7 割の遠さが上限の 1.00 になった。平均は記憶ぜんぶのまま（決定 (2)）。
    言葉は会話の要約に畳まれて隠れるので、隠れた言葉も物差しに数える。
    """
    pid = _person()
    summaries = [_vec(0)] * 5  # 要約：平均を作るが、物差しには入らない
    said = [_vec(0) + (_vec(1) if i < 6 else 2 * _vec(2)) for i in range(12)]
    hidden = [i % 2 == 0 for i in range(12)]  # 半分は畳まれて隠れている（平均には入らない）
    for v in summaries:
        _plant(pid, v, direction="会話", relation="about")
    for v, h in zip(said, hidden):
        _plant(pid, v, hidden=h)
    mem = _memory()
    with mem._db_lock:
        prof = mem._observations.person_profile(pid, mem._ctx.conn())
    c = np.mean(summaries + [v for v, h in zip(said, hidden) if not h], axis=0)
    cos = [float(v @ c / (np.linalg.norm(v) * np.linalg.norm(c))) for v in said]
    assert prof["n"] == 11
    assert prof["usual"] == pytest.approx(np.mean(cos), abs=1e-3)
    assert prof["spread"] == pytest.approx(np.std(cos), abs=1e-3)
    assert prof["spread"] > 0.01  # 二通りの言葉の近さが違う


def test_a_person_who_has_said_little_brings_no_distance():
    """話した言葉が 10 件に満たない人は、ふだんの近さを測らない。遠さは 0（期待との差を足さない）。"""
    pid = _person()
    for _ in range(20):
        _plant(pid, _vec(0), direction="会話", relation="about")  # 要約は多いが、話した言葉が無い
    for _ in range(9):
        _plant(pid, _vec(0) + _vec(1))
    mem = _memory()
    far = _far_word(mem, pid, _vec(3))
    assert far is not None and far.spread == 0.0 and far.surprise() == 0.0


def test_the_mean_is_taken_without_splitting_the_work():
    """その人の記憶の平均は、DB に並列で分けさせずに取る（情-t・2026-12-20）。

    pgvector 0.8.6 のベクトルの平均は、並列に分けると「vector must have at least 1 dimension」で落ちることがある。家でいちばん
    記憶の多い家族の集計は 8 回中 3 回落ち、並列を切ると 8 回とも通った（テストの DB では、並列に分けて 1 行も当たらないと必ず
    落ちる。ただ、テストの小さな表では、その人の集計を DB が並列に分けないので、落ちる形をそのまま作れない）。平均の文の前に、
    その取引の中だけ並列を切ることを、送った文の順で確かめる。
    """
    pid = _person()
    for i in range(3):
        _plant(pid, _vec(0) + _vec(1 + i))
    mem = _memory()
    sent: list[str] = []
    with mem._db_lock:
        conn = mem._ctx.conn()
        real = conn.cursor

        def spying_cursor(*a, **k):
            cur = real(*a, **k)
            execute = cur.execute

            def spy(sql, *args, **kw):
                sent.append(" ".join(str(sql).split()))
                return execute(sql, *args, **kw)

            cur.execute = spy
            return cur

        conn.cursor = spying_cursor
        try:
            prof = mem._observations.person_profile(pid, conn)
        finally:
            conn.cursor = real
            conn.rollback()
    assert prof is not None and prof["n"] == 3
    mean = next(i for i, q in enumerate(sent) if "avg(s.vector)" in q)
    off = [
        i
        for i, q in enumerate(sent)
        if q.startswith("SET LOCAL max_parallel_workers_per_gather = 0")
    ]
    assert off and off[0] < mean  # **反証の側**：切らずに送れば、この組が無い
