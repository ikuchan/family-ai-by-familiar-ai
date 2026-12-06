"""やりとりを記憶に残す一言の要約を、書き手の上限で途中で切らない。

2026-11-30〜12-06 の要約（向き `会話`）122 件のうち 30 件が句点で終わらず、上限 80 トークンで切れていた
（ログの「利用の呼び出しが上限で止まった（claude-haiku-5-5・上限 80）」が 4 日で 32 回）。日本語の一文は
80 トークンに収まらないことがある。切れた要約はそのまま記憶になり、夜のまとめの材料にもなる。
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

from familiar_agent.loop import evaluator
from familiar_agent.loop.evaluator import Evaluator


def _asked_cap() -> int:
    be = MagicMock()
    be.complete = AsyncMock(return_value="一緒に話せてうれしかった。")
    asyncio.run(Evaluator(be, MagicMock()).summarize_exchange("やあ", "こんにちは"))
    return be.complete.call_args.kwargs["max_tokens"]


def test_the_summary_has_room_for_one_japanese_sentence():
    """**反証の側**：上限が 80 のままなら落ちる（実物で 4 件に 1 件が切れた値）。"""
    assert _asked_cap() == evaluator.SUMMARY_MAX_TOKENS
    assert evaluator.SUMMARY_MAX_TOKENS >= 200
