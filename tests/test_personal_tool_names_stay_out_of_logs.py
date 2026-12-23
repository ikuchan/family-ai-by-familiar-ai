"""出-es：個人の道具の名前（持ち主の英字つき）を INFO 以上のログに出さない（見直しの指摘・2026-12-09 に前からあった）。

個人ティアの道具は `ask_vault_<英字>`・`get_journal_<英字>` の形で、英字は家族の名前である。ログには動作名
（`vault`・`journal`）を出す（`_action_family`）。コード規約「家族の言葉と名前を出さない」。
"""

from __future__ import annotations

import ast
import asyncio
import logging
import pathlib
from unittest.mock import AsyncMock, MagicMock

from familiar_agent.loop.event_loop import InformationProcessing

_SRC = pathlib.Path(__file__).resolve().parents[1] / "src" / "familiar_agent"
_LEVELS = {"info", "warning", "error", "exception", "critical"}


def _ip():
    from tests.test_event_loop import _agent

    ip = InformationProcessing(_agent(stream_returns=[]))
    ip._dif = MagicMock(camera=lambda: None, sensor=lambda: None)
    ip._dif.call_tool = AsyncMock(return_value=("答え", True))
    ip._req.failed_actions = set()
    return ip


def test_a_personal_lookup_logs_the_action_not_the_owner(caplog):
    ip = _ip()
    # 持ち主が聞いて話している（投げる直前にも話者ゲートを通る・出-eo 第 32 段）
    ip._agent._family_md = "## 人\n- **名前**：人\n- **英字**：Aaa B\n"
    ip._current_speaker_name = lambda: "人"  # type: ignore[method-assign]
    ip._req.asker = "人"
    ip._dif.tool_defs_with_prefix = lambda prefix: [{"name": "ask_vault_aaa"}]

    async def scenario():
        await ip._run_lookup("ask_vault_aaa", {"question": "q"}, "記録に聞く", None, 1)
        await ip.close()

    with caplog.at_level(logging.INFO):
        asyncio.run(scenario())
    assert ip._dif.call_tool.await_args.args[0] == "ask_vault_aaa"  # 道具は本当に呼ばれた
    assert "調べもの vault" in caplog.text
    assert "aaa" not in caplog.text


def test_a_personal_lookup_that_breaks_logs_the_action_not_the_owner(caplog):
    ip = _ip()
    ip._run_lookup_body = AsyncMock(side_effect=RuntimeError("壊れた"))  # type: ignore[method-assign]

    async def scenario():
        await ip._run_lookup("get_journal_aaa", {}, "日次記録を見る", None, 1)
        await ip.close()

    with caplog.at_level(logging.INFO):
        asyncio.run(scenario())
    assert "実行に失敗" in caplog.text
    assert "aaa" not in caplog.text


def _raw_tool_names_in_logs() -> list[str]:
    """INFO 以上のログの引数で、道具の呼び出しの `.name` と `tool_name` を動作名に包まずに出している所。"""
    out = []
    for p in sorted(_SRC.rglob("*.py")):
        rel = p.relative_to(_SRC).as_posix()
        for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)):
                continue
            if n.func.attr not in _LEVELS or not (
                isinstance(n.func.value, ast.Name) and n.func.value.id == "logger"
            ):
                continue
            # `_action_family` で包んだものと、内包の条件（ログには出ない）は除く
            wrapped = {
                id(x)
                for c in ast.walk(n)
                if isinstance(c, ast.Call)
                and isinstance(c.func, ast.Name)
                and c.func.id in ("_action_family", "shown_tool")
                for x in ast.walk(c)
            } | {
                id(x)
                for c in ast.walk(n)
                if isinstance(c, ast.comprehension)
                for cond in c.ifs
                for x in ast.walk(cond)
            }
            for a in n.args[1:]:
                for x in ast.walk(a):
                    raw_call = (
                        isinstance(x, ast.Attribute)
                        and x.attr == "name"
                        and isinstance(x.value, ast.Name)
                        and x.value.id.endswith("tc")
                    )
                    raw_tool = isinstance(x, ast.Name) and x.id == "tool_name"
                    if (raw_call or raw_tool) and id(x) not in wrapped:
                        out.append(f"{rel}:{n.lineno}")
    return out


def test_no_log_prints_a_raw_tool_call_name():
    assert _raw_tool_names_in_logs() == []


def test_the_shown_tool_name_drops_only_the_owner():
    from familiar_agent.core.tool_gate import shown_tool

    assert shown_tool("ask_vault_aaa") == "vault"
    assert shown_tool("get_journal_aaa") == "journal"
    assert shown_tool("get_journal") == "get_journal"
    assert shown_tool("tavily_search") == "tavily_search"
