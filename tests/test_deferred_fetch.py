"""Tests for DeferredFetchTool background URL fetch."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest

from familiar_agent.mcp_client import CallResult

from familiar_agent.tools.deferred_fetch import DeferredFetchTool


def _make_tool(result: str = "page content") -> tuple[DeferredFetchTool, AsyncMock]:
    fn = AsyncMock(return_value=CallResult(result, None, True))
    return DeferredFetchTool(fn), fn


@pytest.mark.asyncio
async def test_call_returns_immediately_without_waiting():
    tool, fn = _make_tool()
    result, _ = await tool.call("fetch_deferred", {"url": "https://example.com"})
    assert "https://example.com" in result
    assert "バックグラウンド" in result


@pytest.mark.asyncio
async def test_pending_context_empty_before_completion():
    tool, _ = _make_tool()
    await tool.call("fetch_deferred", {"url": "https://example.com"})
    assert tool.pending_context() == ""


@pytest.mark.asyncio
async def test_pending_context_contains_result_after_completion():
    tool, _ = _make_tool("東京は日本の首都です。")
    await tool.call("fetch_deferred", {"url": "https://example.com/tokyo"})
    await asyncio.sleep(0)
    ctx = tool.pending_context()
    # URL label is intentionally excluded from context (injected via inner_voice instead).
    assert "東京は日本の首都です。" in ctx


@pytest.mark.asyncio
async def test_pending_summary_returns_urls_without_clearing():
    tool, _ = _make_tool("result")
    await tool.call("fetch_deferred", {"url": "https://example.com/a"})
    await asyncio.sleep(0)
    summary = tool.pending_summary()
    assert "https://example.com/a" in summary
    assert tool.has_pending  # pending list was not cleared


@pytest.mark.asyncio
async def test_pending_context_cleared_after_read():
    tool, _ = _make_tool("result")
    await tool.call("fetch_deferred", {"url": "https://example.com"})
    await asyncio.sleep(0)
    tool.pending_context()  # consume
    assert tool.pending_context() == ""


@pytest.mark.asyncio
async def test_calls_fetch_mcp_tool():
    tool, fn = _make_tool()
    await tool.call("fetch_deferred", {"url": "https://example.com"})
    await asyncio.sleep(0)
    fn.assert_called_once()
    assert fn.call_args[0][0] == "fetch"
    # 全文で読み、URL を消してから切る（知-br・知-bp と同じ）
    assert fn.call_args[0][1] == {"url": "https://example.com", "max_length": 999_999}


async def _delivered(page: str, *, ok: bool = True) -> str:
    """完了の渡し先へ届いた文（ループの道・2026-11-02 知-br）。"""
    fn = AsyncMock(return_value=CallResult(page, None, ok))
    tool = DeferredFetchTool(fn)
    got: list[str] = []
    tool.set_completion_sink(lambda url, result, *, failed=False: got.append(result))
    await tool.call("fetch_deferred", {"url": "https://example.com"})
    await asyncio.sleep(0)
    return got[0].split("\n（このページはほとんど読めなかった", 1)[
        0
    ]  # 短い偽のページに付く文（知-ck）


@pytest.mark.asyncio
async def test_links_reach_the_main_llm_as_what_is_seen():
    """読んだリンクから次を読んだ回は 60 日で 0 回だった（13 件）ので、URL は消す。"""
    got = await _delivered(
        '記事は[ここ](https://a.example/x_(y) "題")に。![写真](https://i.example/a.png)'
    )
    assert got == "記事はここに。写真"


@pytest.mark.asyncio
async def test_the_page_is_cut_at_8000_seen_chars():
    """12:54 のページは全文 8,785 字（見える字 7,534）を 5,000 字で切り、後ろの 43% を読めなかった。"""
    got = await _delivered("あ" * 20_000)
    assert (
        got == "あ" * 8000 + "\n（ページはここまで：全 20,000 字のうち 8,000 字）"
    )  # 切ったと分かる


@pytest.mark.asyncio
async def test_the_mark_counts_what_is_seen():
    """印の N は、URL を消したあとの字数（fetch が返した字数ではない）。"""
    got = await _delivered(("[あ](https://x.example/" + "%E3" * 10 + ")") * 9000)
    assert got.endswith("\n（ページはここまで：全 9,000 字のうち 8,000 字）")


@pytest.mark.asyncio
async def test_exactly_8000_is_not_marked():
    """**反証の側**：ちょうど 8,000 字は切っていない。"""
    assert await _delivered("う" * 8000) == "う" * 8000


@pytest.mark.asyncio
async def test_a_short_page_is_not_cut():
    """**反証の側**：見える文字が 8,000 字までなら、そのまま全部届く。"""
    page = "い" * 7534  # 12:54 のページの見える文字
    assert await _delivered(page) == page


@pytest.mark.asyncio
async def test_empty_url_returns_error():
    tool, fn = _make_tool()
    result, _ = await tool.call("fetch_deferred", {"url": ""})
    assert "空" in result
    fn.assert_not_called()


@pytest.mark.asyncio
async def test_unknown_tool_name_returns_error():
    tool, _ = _make_tool()
    result, _ = await tool.call("unknown", {})
    assert "Unknown" in result


@pytest.mark.asyncio
async def test_get_tool_definitions_valid():
    tool, _ = _make_tool()
    defs = tool.get_tool_definitions()
    assert len(defs) == 1
    assert defs[0]["name"] == "fetch_deferred"
    assert "input_schema" in defs[0]
    assert "url" in defs[0]["input_schema"]["properties"]
    assert defs[0]["input_schema"]["required"] == ["url"]


@pytest.mark.asyncio
async def test_blocks_when_at_max_concurrent():
    from familiar_agent.tools.deferred_fetch import _MAX_CONCURRENT

    tool, _ = _make_tool()
    tool._running = _MAX_CONCURRENT  # simulate max in-flight fetches
    result, _ = await tool.call("fetch_deferred", {"url": "https://example.com"})
    assert "同時に" in result


@pytest.mark.asyncio
async def test_does_not_block_when_below_max_concurrent():
    from familiar_agent.tools.deferred_fetch import _MAX_CONCURRENT

    tool, _ = _make_tool()
    tool._running = _MAX_CONCURRENT - 1
    result, _ = await tool.call("fetch_deferred", {"url": "https://example.com"})
    assert "バックグラウンド" in result


@pytest.mark.asyncio
async def test_does_not_block_when_pending_result_exists():
    tool, fn = _make_tool()
    tool._pending = [{"url": "https://prev.com", "result": "r"}]
    result, _ = await tool.call("fetch_deferred", {"url": "https://example.com"})
    assert "バックグラウンド" in result
    await asyncio.sleep(0)
    fn.assert_called_once()


@pytest.mark.asyncio
async def test_fetch_error_stored_as_pending_result():
    fn = AsyncMock(side_effect=RuntimeError("connection error"))
    tool = DeferredFetchTool(fn)
    await tool.call("fetch_deferred", {"url": "https://example.com"})
    await asyncio.sleep(0)
    ctx = tool.pending_context()
    assert "エラー" in ctx


@pytest.mark.asyncio
async def test_is_running_true_while_task_in_flight():
    import asyncio as _asyncio

    barrier = _asyncio.Event()

    async def slow_fetch(tool_name: str, tool_input: dict):
        await barrier.wait()
        return "done", None

    tool = DeferredFetchTool(slow_fetch)
    await tool.call("fetch_deferred", {"url": "https://example.com"})
    await _asyncio.sleep(0)
    assert tool.is_running is True
    barrier.set()
    await _asyncio.sleep(0)
    assert tool.is_running is False


@pytest.mark.asyncio
async def test_has_pending_false_while_running():
    import asyncio as _asyncio

    barrier = _asyncio.Event()

    async def slow_fetch(tool_name: str, tool_input: dict):
        await barrier.wait()
        return "done", None

    tool = DeferredFetchTool(slow_fetch)
    await tool.call("fetch_deferred", {"url": "https://example.com"})
    await _asyncio.sleep(0)
    assert tool.has_pending is False
    barrier.set()
    await _asyncio.sleep(0)
    assert tool.has_pending is True


@pytest.mark.asyncio
async def test_result_truncated_to_3000_chars():
    long_content = "x" * 5000
    tool, _ = _make_tool(long_content)
    await tool.call("fetch_deferred", {"url": "https://example.com"})
    await asyncio.sleep(0)
    ctx = tool.pending_context()
    assert len(ctx) < 4000  # header + truncated content


# ---------------------------------------------------------------------------
# user_initiated flag
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_has_user_initiated_pending_false_by_default():
    tool, _ = _make_tool()
    await tool.call("fetch_deferred", {"url": "https://example.com"})
    await asyncio.sleep(0)
    assert tool.has_user_initiated_pending is False


@pytest.mark.asyncio
async def test_has_user_initiated_pending_true_when_user_turn():
    tool, _ = _make_tool()
    tool.set_user_turn(True)
    await tool.call("fetch_deferred", {"url": "https://example.com"})
    await asyncio.sleep(0)
    assert tool.has_user_initiated_pending is True


@pytest.mark.asyncio
async def test_has_user_initiated_pending_false_when_desire_turn():
    tool, _ = _make_tool()
    tool.set_user_turn(False)
    await tool.call("fetch_deferred", {"url": "https://example.com"})
    await asyncio.sleep(0)
    assert tool.has_user_initiated_pending is False


@pytest.mark.asyncio
async def test_has_user_initiated_pending_cleared_after_read():
    tool, _ = _make_tool()
    tool.set_user_turn(True)
    await tool.call("fetch_deferred", {"url": "https://example.com"})
    await asyncio.sleep(0)
    tool.pending_context()  # consume
    assert tool.has_user_initiated_pending is False


# ── ページを取りに行く判断を書く（知-am 段 2・2026-10-07）──────────────────────────


def test_the_description_says_to_fetch_when_the_snippet_lacks_facts() -> None:
    from familiar_agent.tools.deferred_fetch import DeferredFetchTool

    desc = DeferredFetchTool(fetch_fn=None).get_tool_definitions()[0]["description"]  # type: ignore[arg-type]
    assert "抜粋" in desc and "数字" in desc
    # 使えない道具（反復のループでは渡していない `fetch`）の案内は無い
    assert "fetch を使う" not in desc


# ── 意図の uuid を完了まで運ぶ（出-cc・2026-10-13）───────────────────────────────


def test_the_intent_id_rides_to_the_fetched_completion():
    import asyncio as _asyncio
    from unittest.mock import AsyncMock as _AsyncMock

    from familiar_agent.mcp_client import CallResult
    from familiar_agent.tools.deferred_fetch import DeferredFetchTool

    fn = _AsyncMock(return_value=CallResult("本文", None, True))
    tool = DeferredFetchTool(fn)
    delivered: list = []
    tool.set_completion_sink(lambda u, r, **kw: delivered.append((u, r, kw)))

    async def go():
        await tool.dispatch({"url": "https://example.com", "_intent_id": "id-2"})
        for _ in range(50):
            if delivered:
                break
            await _asyncio.sleep(0.005)

    _asyncio.run(go())
    assert delivered[0][2].get("intent_id") == "id-2"
    assert all("_intent_id" not in c.args[1] for c in fn.call_args_list)
