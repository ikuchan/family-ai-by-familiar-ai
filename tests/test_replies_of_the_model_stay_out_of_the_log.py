"""LLM の返した文と家族の名前を、info 以上のログに出さない（出-dm の続き・出-eo 第 37 段の見直し）。

番人（`test_logs_do_not_carry_family_words`）は書式だけを見るので、変数で渡る言葉は捕まえない。漏れていた 4 か所をここで見る。
"""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from familiar_agent import scene
from familiar_agent.backends.anthropic import AnthropicBackend
from familiar_agent.loop import rest_calendar, rest_season

SECRET = "ひみつの言葉"


def _lines(caplog) -> str:
    return "\n".join(r.getMessage() for r in caplog.records if r.levelno >= logging.INFO)


def test_a_skipped_month_does_not_name_the_person(caplog):
    caplog.set_level(logging.INFO)
    a = MagicMock()
    a._oif.tree_children = MagicMock(return_value=[{"content": "x"}])
    a.backend.complete = AsyncMock(return_value="")
    task = rest_calendar.Task("月", "2026-01", SECRET, "p1")
    assert asyncio.run(rest_calendar._write_one(a, task)) is None
    assert "見送った" in _lines(caplog) and SECRET not in _lines(caplog)


def test_a_wrong_source_of_the_season_is_not_shown(caplog):
    caplog.set_level(logging.INFO)
    rest_season._skip(f"家の話題の出典「{SECRET}」が今夜の出来事に無い")
    assert "書かなかった" in _lines(caplog) and SECRET not in _lines(caplog)


def test_an_unusable_scene_reply_is_counted_not_shown(caplog):
    caplog.set_level(logging.INFO)
    scene._log_unusable(SECRET, "JSON として読めない")
    assert "6 字" in _lines(caplog) and SECRET not in _lines(caplog)


def test_an_empty_completion_shows_only_the_kinds_of_blocks(caplog):
    caplog.set_level(logging.INFO)
    b = AnthropicBackend.__new__(AnthropicBackend)
    b.model = "m"
    block = SimpleNamespace(type="thinking", thinking=SECRET)
    b.client = MagicMock()
    resp = SimpleNamespace(content=[block], stop_reason="end_turn", usage=None)
    b.client.messages.create = AsyncMock(return_value=resp)
    b.client.beta.messages.create = AsyncMock(return_value=resp)
    asyncio.run(b.complete("x", max_tokens=10))
    assert "thinking" in _lines(caplog) and SECRET not in _lines(caplog)
