"""自分が出した想起は、いまの生きている版と、調べ始めの版の両方を除く（出-es 第 13 段・見直しの指摘 42）。

除く印は 2 つある：いまの求めの生きている版（`live_version_id`）と、調べ始めに書いた版（`_recall_exclude_id`）。
片方しか渡していなかったので、生きている版が別にあると、語を丸ごと含む調べ始めの版を想起が拾った。
"""

from __future__ import annotations

import asyncio

from familiar_agent.loop.event_loop import InformationProcessing
from tests.test_event_loop import _agent


def _excluded(
    live: "str | None",
    started: "str | None",
    written: "str | None" = None,
    *,
    queued_by: "str | None" = "req-1",
) -> "list[str] | None":
    a = _agent(stream_returns=[])
    seen: dict = {}

    async def _recall(name, tool_input, **kw):
        seen["exclude_ids"] = kw.get("exclude_ids")
        return "（何も無い）", None

    a._memory_tool.call = _recall
    ip = InformationProcessing(a)
    ip._req.request_id = "req-1"
    ip._req.live_version_id = live
    ip._recall_exclude_id = started

    async def go():
        if written is not None:
            done: asyncio.Future = asyncio.get_running_loop().create_future()
            done.set_result(written)
            ip._version_tail = done
            ip._version_tail_owner = (queued_by, ip.__dict__.get("_request_generation", 0))
        await ip._run_lookup_body("recall", {"query": "語"}, "語", None)
        await ip.close()

    asyncio.run(go())
    return seen.get("exclude_ids")


def test_both_versions_are_excluded():
    assert sorted(_excluded("ver-いま", "ver-調べ始め") or []) == ["ver-いま", "ver-調べ始め"]


def test_one_version_is_excluded_once():
    assert _excluded("ver-いま", None) == ["ver-いま"]
    assert _excluded(None, "ver-調べ始め") == ["ver-調べ始め"]
    assert _excluded("ver-同じ", "ver-同じ") == ["ver-同じ"]
    assert _excluded(None, None) is None


def test_the_version_just_written_is_excluded_before_its_mark_is_set():
    """印を置く仕事より先に想起が再開しても、待った版（調べ始めの版）を除く（見直しの指摘）。

    調べ始めの版を書く仕事と想起は、同じ版の書き込みを待つ。書き終えると想起が先に再開しうるので、印
    （`_recall_exclude_id`）はまだ空のことがある。待った版の結果から id を取る。
    """
    assert _excluded(None, None, written="ver-調べ始め") == ["ver-調べ始め"]
    assert sorted(_excluded("ver-いま", None, written="ver-調べ始め") or []) == [
        "ver-いま",
        "ver-調べ始め",
    ]


def test_a_version_queued_by_an_earlier_request_is_not_excluded():
    """前の求めのために並べた版は、次の求めの想起から除かない（見直しの指摘）。次の求めにとっては、ふつうの記憶である。"""
    assert _excluded(None, None, written="ver-前の求め", queued_by="req-0") is None


def test_a_request_that_changes_while_waiting_still_excludes_its_own_version():
    """待つあいだに求めが打ち切られて次の求めに変わっても、この想起を始めた求めの版は除く（見直しの指摘）。"""
    a = _agent(stream_returns=[])
    seen: dict = {}

    async def _recall(name, tool_input, **kw):
        seen["exclude_ids"] = kw.get("exclude_ids")
        return "（何も無い）", None

    a._memory_tool.call = _recall
    ip = InformationProcessing(a)
    ip._req.request_id = "req-1"

    async def go():
        tail: asyncio.Future = asyncio.get_running_loop().create_future()
        ip._version_tail = tail
        ip._version_tail_owner = ("req-1", ip.__dict__.get("_request_generation", 0))

        def _next_request() -> None:
            ip._req.request_id = "req-2"  # 待つあいだに次の求めへ
            tail.set_result("ver-調べ始め")

        asyncio.get_running_loop().call_soon(_next_request)
        await ip._run_lookup_body("recall", {"query": "語"}, "語", None)
        await ip.close()

    asyncio.run(go())
    assert seen["exclude_ids"] == ["ver-調べ始め"]
