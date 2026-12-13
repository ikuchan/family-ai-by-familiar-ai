"""Tests for Issue A2: observations timestamp normalization.

After migration 016:
- observations.timestamp is TIMESTAMPTZ (not TEXT)
- date and time columns are dropped
- memory.py derives date/time strings from timestamp in Python

All public API return types are unchanged (date/time remain as YYYY-MM-DD / HH:MM strings).
"""

from __future__ import annotations

import asyncio

from datetime import datetime
from unittest.mock import patch

import pytest

from familiar_agent.tools.memory import ObservationMemory, _EmbeddingModel


@pytest.fixture()
def memory():
    with (
        patch.object(_EmbeddingModel, "pre_warm"),
        patch.object(_EmbeddingModel, "encode_document", return_value=[[1.0, 0.0, 0.0]]),
        patch.object(_EmbeddingModel, "encode_query", return_value=[[1.0, 0.0, 0.0]]),
    ):
        yield ObservationMemory()


@pytest.fixture()
def memory_with_data(memory):
    memory.save_with_id("テスト記憶の内容", direction="観察", emotion="curious")
    return memory


def test_recall_returns_date_time_derived_from_timestamp(memory_with_data):
    """date/time カラム廃止後も返り値に date と time が含まれること。"""
    results = memory_with_data.recall("テスト", n=5)
    for r in results:
        assert "date" in r, f"date key missing: {r.keys()}"
        assert "time" in r, f"time key missing: {r.keys()}"
        # date は YYYY-MM-DD 形式の文字列であること
        datetime.strptime(r["date"], "%Y-%m-%d")
        # time は HH:MM 形式の文字列であること
        assert len(r["time"]) == 5 and r["time"][2] == ":", f"time format wrong: {r['time']!r}"


def test_save_and_recall_roundtrip(memory):
    """date/time カラムなしで保存 → 想起が一貫すること。"""
    memory.save_with_id("正規化テスト記憶", emotion="neutral", direction="会話")
    results = memory.recall("正規化テスト", n=3)
    assert any("正規化テスト" in r.get("summary", "") for r in results)


def test_get_earliest_date_returns_string_or_none(memory_with_data):
    """get_earliest_date() が YYYY-MM-DD 文字列または None を返すこと。"""
    result = asyncio.run(memory_with_data.get_earliest_date_async())
    assert result is None or (isinstance(result, str) and len(result) == 10)
