"""事実の鍵の置き換え候補を探す読みは、落ちても共有の接続に取引を残さない（出-es 第 8 段・2026-12-11）。

共有の接続は、次に借りるとき `Database.conn()` が失敗した取引を戻す。ただ、タイマーやアラームの保存は錠の外で
借りて使うので、借りたあとに失敗した取引が残っていると、その文が落ちる。小分けの読みは前から `finally` で戻していた。
最初の、新しい鍵の一覧の読みは戻していなかった。
"""

from __future__ import annotations

import threading
from datetime import datetime, timezone

import pytest

from familiar_agent.store import fact_keys


class _Cursor:
    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def execute(self, *_a, **_kw):
        raise RuntimeError("canceling statement due to statement timeout")


class _Conn:
    def __init__(self) -> None:
        self.rollbacks = 0

    def cursor(self):
        return _Cursor()

    def rollback(self) -> None:
        self.rollbacks += 1


class _Ctx:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.c = _Conn()

    def conn(self):
        return self.c


def test_a_failed_read_of_the_new_keys_rolls_back() -> None:
    ctx = _Ctx()
    with pytest.raises(RuntimeError):
        fact_keys.replace_candidates(
            ctx, datetime(2026, 12, 1, tzinfo=timezone.utc), per_key=3, min_cos=0.9
        )
    assert ctx.c.rollbacks == 1


def test_a_failed_read_of_the_pending_sources_rolls_back() -> None:
    """抜き待ちの本文の読み（pending）も、落ちたら取引を戻す（出-es 第 10 段の 2・2026-12-13）。"""
    ctx = _Ctx()
    with pytest.raises(RuntimeError):
        fact_keys.pending(ctx, 5)
    assert ctx.c.rollbacks == 1
