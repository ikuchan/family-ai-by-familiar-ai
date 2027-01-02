"""ほとんど読めなかったページは、読めたことにせず、ほかにも答えが無ければ人に頼むよう伝える（知-ck・2027-01-02・本人）。"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest

from familiar_agent.core.completion_kind import kind_of
from familiar_agent.mcp_client import CallResult
from familiar_agent.tools.deferred_fetch import DeferredFetchTool
from familiar_agent.tools.deferred_search import DeferredSearchTool
from familiar_agent.tools.page_text import unread_note

URL = "https://example.com/shop"
WALL = "Just a moment... Enable JavaScript and cookies to continue"
LONG = "営業時間は10時から19時まで。" * 40


async def _by_fetch(page: str) -> str:
    tool = DeferredFetchTool(AsyncMock(return_value=CallResult(page, None, True)))
    await tool.call("fetch_deferred", {"url": URL})
    await asyncio.sleep(0)
    return tool.pending_context()


async def _by_search(page: str) -> str:
    return await DeferredSearchTool(
        AsyncMock(return_value=CallResult(page, None, True))
    )._read_page(URL)


@pytest.mark.parametrize("read", [_by_fetch, _by_search])
def test_a_page_with_almost_nothing_says_so_and_names_the_helper(read):
    got = asyncio.run(read(WALL))
    assert "ほとんど読めなかった" in got and "ask_cl" in got
    assert URL in got  # 頼むときに、どのページかを書ける
    assert WALL in got  # 短いだけで答えのあるページもあるので、取れた字は消さない


@pytest.mark.parametrize("read", [_by_fetch, _by_search])
def test_a_page_that_was_read_is_left_as_it_is(read):
    got = asyncio.run(read(LONG))
    assert LONG in got and "ask_cl" not in got


def test_links_do_not_count_as_read_text():
    """見える字で数える。アドレスばかり長いページも、読めていない。"""
    got = asyncio.run(_by_fetch("[次へ](https://example.com/" + "a" * 900 + ")"))
    assert "ほとんど読めなかった" in got


def test_the_address_does_not_make_an_empty_page_look_read():
    """fetch は頭に「Contents of アドレス:」を付けて返す。長いアドレスのぶんは、読めた字に数えない。"""
    url = "https://example.com/" + "a" * 380
    assert "ask_cl" in unread_note(url, len(f"Contents of {url}:\n{WALL}"))


def test_the_question_comes_before_the_address():
    """頼みは頭の 40 字で見分け、遅れた答えの見出しにもなる。アドレスが先だと、別の頼みが同じに見える。"""
    note = unread_note(URL, 10)
    assert note.index("知りたいこと") < note.index(URL)


@pytest.mark.parametrize("error", [None, RuntimeError("x")])
def test_a_refused_page_is_handed_over_too(error):
    """サイトが 403 などで断ると、道具は失敗で返る。検索でも、ページの道具でも、同じ文を添える。"""
    fn = AsyncMock(return_value=CallResult("403", None, False), side_effect=error)

    async def scene():
        got = []
        tool = DeferredFetchTool(fn)
        tool.set_completion_sink(lambda _u, text, *, failed=False: got.append((text, failed)))
        await tool.call("fetch_deferred", {"url": URL})
        await asyncio.sleep(0)
        return got[0], await DeferredSearchTool(fn)._read_page(URL)

    (by_fetch, failed), by_search = asyncio.run(scene())
    assert failed and "ask_cl" in by_fetch and URL in by_fetch
    assert "ask_cl" in by_search and URL in by_search


@pytest.mark.parametrize("action", ["fetch_deferred", "ask_cl"])
def test_the_main_llm_answers_when_it_could_not_be_opened_or_asked(action):
    """軽い返事にすると、ほかの結果から答えることも、人に頼むこともできない。自分から調べたときは、いままでどおり。"""
    asked = kind_of(action, failed=True, result="だめ", origin="発話")
    alone = kind_of(action, failed=True, result="だめ", origin="情動")
    assert asked is not None and asked[1] == ("reply_full",)
    assert alone is not None and alone[1] == ("tell_light",)
