"""BUG-1: Tests for utterance duplicate suppression (A) and purge migration (B)."""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from unittest.mock import patch

import psycopg2
import psycopg2.extras

from familiar_agent.tools.memory import ObservationMemory, _EmbeddingModel
from tests.hidden_helper import LIVE, hidden_by


_DB_URL = os.environ["DATABASE_URL"]


def _pg_conn():
    conn = psycopg2.connect(_DB_URL, cursor_factory=psycopg2.extras.RealDictCursor)
    conn.autocommit = False
    return conn


def _make_memory() -> ObservationMemory:
    with patch.object(_EmbeddingModel, "pre_warm"):
        return ObservationMemory()


def _obs_count(conn, person_id: str, content: str, direction: str) -> int:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT COUNT(*) AS n FROM observations o "
            "WHERE content=%s AND direction=%s AND " + LIVE.format(alias="o"),
            (content, direction),
        )
        return cur.fetchone()["n"]


def _insert_obs_at(conn, person_id: str, content: str, direction: str, ts: datetime) -> str:
    """Direct INSERT bypassing dedup logic — used to plant fixtures."""
    obs_id = str(uuid.uuid4())
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO observations "
            "(id,content,timestamp,direction,emotion) "
            "VALUES (%s,%s,%s,%s,%s)",
            (obs_id, content, ts, direction, "neutral"),
        )
    conn.commit()
    return obs_id


# ── A: 書き込み側 dedup ──────────────────────────────────────


#: 窓の内かどうかを機械の速さに任せない。途中で埋め込みのモデルを読み込むと 30 秒を超える回があり、既定の窓では落ちた。
WINDOW = "600"


def test_dedup_skips_same_content_direction_within_window() -> None:
    """同じ書き手・内容・向きが窓の内に来たら 1 行だけ書く（記-u 段 2：種類でなく向きで見る）。"""

    mem = _make_memory()
    pid = mem._person_id
    content = f"重複テスト_{uuid.uuid4()}"

    # 窓の値は呼び出し時に MemoryConfig から読む（層は設定を持たない）。
    original_window = os.environ.get("MEMORY_DEDUP_WINDOW_SECS")
    os.environ["MEMORY_DEDUP_WINDOW_SECS"] = WINDOW
    try:
        ok1, _ = mem.save_with_id(content, direction="発話", writer_id=pid, subject_id=pid)
        ok2, _ = mem.save_with_id(content, direction="発話", writer_id=pid, subject_id=pid)
        ok3, _ = mem.save_with_id(content, direction="発話", writer_id=pid, subject_id=pid)
    finally:
        if original_window is None:
            os.environ.pop("MEMORY_DEDUP_WINDOW_SECS", None)
        else:
            os.environ["MEMORY_DEDUP_WINDOW_SECS"] = original_window

    conn = _pg_conn()
    n = _obs_count(conn, pid, content, "発話")
    conn.close()
    assert n == 1, f"Expected 1 row after dedup, got {n}"


def test_dedup_returns_existing_row_id() -> None:
    """重複スキップ時は、既にある行の id を返す（書かれていない id を返さない）。

    返した id が実在しないと、それを宛先にした supersede が「どこも指さない」壊れた記録に
    なる（イベントループの意図 O が同じ文面を短時間に2回書いて踏んだ）。
    """
    mem = _make_memory()
    pid = mem._person_id
    content = f"重複id テスト_{uuid.uuid4()}"

    original_window = os.environ.get("MEMORY_DEDUP_WINDOW_SECS")
    os.environ["MEMORY_DEDUP_WINDOW_SECS"] = WINDOW
    try:
        id1, ok1 = mem.save_with_id(content, direction="発話", writer_id=pid, subject_id=pid)
        id2, ok2 = mem.save_with_id(content, direction="発話", writer_id=pid, subject_id=pid)
    finally:
        if original_window is None:
            os.environ.pop("MEMORY_DEDUP_WINDOW_SECS", None)
        else:
            os.environ["MEMORY_DEDUP_WINDOW_SECS"] = original_window

    assert ok1 and ok2
    assert id2 == id1, "重複スキップ時は既存行の id を返す"
    conn = _pg_conn()
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) AS n FROM observations WHERE id=%s", (id2,))
        exists = cur.fetchone()["n"]
    conn.close()
    assert exists == 1, "返した id は実在する行を指す"


def test_mark_superseded_does_not_overwrite() -> None:
    """解決は先着が勝つ。既に supersede 済みの行は上書きしない。

    重複スキップで既存 id を受け取った側が、飛行中の完了に解決された後で再び解決しようと
    すると、「どの完了がこの意図を解決したか」のつながりが張り替わってしまう。
    """
    mem = _make_memory()
    pid = mem._person_id
    conn = _pg_conn()
    now = datetime.now(timezone.utc)
    old = _insert_obs_at(conn, pid, f"解決される_{uuid.uuid4()}", "発話", now)
    first = _insert_obs_at(conn, pid, f"先の解決_{uuid.uuid4()}", "発話", now)
    second = _insert_obs_at(conn, pid, f"後の解決_{uuid.uuid4()}", "発話", now)

    mem.mark_superseded(old, first)
    mem.mark_superseded(old, second)  # 後から来ても張り替えない

    with conn.cursor() as cur:
        got = hidden_by(cur, old)
    conn.close()
    assert got == first


def test_dedup_allows_different_content() -> None:
    """Different content with same direction must both be inserted."""

    mem = _make_memory()
    pid = mem._person_id
    suffix = uuid.uuid4()
    c1 = f"内容A_{suffix}"
    c2 = f"内容B_{suffix}"

    # 窓の値は呼び出し時に MemoryConfig から読む（層は設定を持たない）。
    original_window = os.environ.get("MEMORY_DEDUP_WINDOW_SECS")
    os.environ["MEMORY_DEDUP_WINDOW_SECS"] = WINDOW
    try:
        mem.save_with_id(c1, direction="発話", writer_id=pid, subject_id=pid)
        mem.save_with_id(c2, direction="発話", writer_id=pid, subject_id=pid)
    finally:
        if original_window is None:
            os.environ.pop("MEMORY_DEDUP_WINDOW_SECS", None)
        else:
            os.environ["MEMORY_DEDUP_WINDOW_SECS"] = original_window

    conn = _pg_conn()
    n1 = _obs_count(conn, pid, c1, "発話")
    n2 = _obs_count(conn, pid, c2, "発話")
    conn.close()
    assert n1 == 1 and n2 == 1, f"Expected 1+1, got {n1}+{n2}"


def test_dedup_allows_different_direction() -> None:
    """**反証の側**：同じ内容でも向きが違えば 2 件とも書く（記-u 段 2）。"""

    mem = _make_memory()
    pid = mem._person_id
    content = f"向きテスト_{uuid.uuid4()}"

    # 窓の値は呼び出し時に MemoryConfig から読む（層は設定を持たない）。
    original_window = os.environ.get("MEMORY_DEDUP_WINDOW_SECS")
    os.environ["MEMORY_DEDUP_WINDOW_SECS"] = WINDOW
    try:
        mem.save_with_id(content, direction="発話", writer_id=pid, subject_id=pid)
        mem.save_with_id(content, direction="会話", writer_id=pid, subject_id=pid)
    finally:
        if original_window is None:
            os.environ.pop("MEMORY_DEDUP_WINDOW_SECS", None)
        else:
            os.environ["MEMORY_DEDUP_WINDOW_SECS"] = original_window

    conn = _pg_conn()
    n_u = _obs_count(conn, pid, content, "発話")
    n_c = _obs_count(conn, pid, content, "会話")
    conn.close()
    assert n_u == 1 and n_c == 1, f"発話={n_u} 会話={n_c}"


def test_dedup_disabled_when_window_zero() -> None:
    """MEMORY_DEDUP_WINDOW_SECS=0 must allow duplicate inserts."""

    mem = _make_memory()
    pid = mem._person_id
    content = f"dedup無効テスト_{uuid.uuid4()}"

    # 窓の値は呼び出し時に MemoryConfig から読む（層は設定を持たない）。
    original_window = os.environ.get("MEMORY_DEDUP_WINDOW_SECS")
    os.environ["MEMORY_DEDUP_WINDOW_SECS"] = "0"
    try:
        mem.save_with_id(content, direction="発話", writer_id=pid, subject_id=pid)
        mem.save_with_id(content, direction="発話", writer_id=pid, subject_id=pid)
    finally:
        if original_window is None:
            os.environ.pop("MEMORY_DEDUP_WINDOW_SECS", None)
        else:
            os.environ["MEMORY_DEDUP_WINDOW_SECS"] = original_window

    conn = _pg_conn()
    n = _obs_count(conn, pid, content, "発話")
    conn.close()
    assert n == 2, f"Expected 2 rows with dedup disabled, got {n}"


# ── B: purge マイグレーション ─────────────────────────────────


# `test_purge_migration_removes_duplicate_embeddings` は 044 で落とした。019 は重複が
# あるときだけ `situated_embeddings` を DELETE するので、実際に purge する経路だけが
# 改名後に流せなくなった。purge は一度きりの掃除で、これから重複を作らせないのは
# 書き込み側の時間窓（`test_dedup_skips_same_content_direction_within_window`）である。
