"""ネットを見回る：Google ニュースのトピックの見出しを読む道具（知-ca 段 2・2026-12-18 本人「Google ニュースのトピックを読む」・
`設計方針_ネットを見回る`）。

検索 RSS は `robots.txt` が禁じているので、許されているトピックのページを読む。試験のページは作り物で、見出しも出どころも架空。
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

from familiar_agent.tools import news

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)


def _item(title: str, at: str, site: str = "example.jp", rid: str = "AAA") -> str:
    return (
        f'<div><img srcset="https://encrypted-tbn0.gstatic.com/faviconV2?url=https://{site}&amp;client=NEWS_360 1x">'
        f'<a class="WwrzSb" href="./read/{rid}?hl=ja" aria-hidden="true"></a>'
        f'<a class="JtKRv" href="./read/{rid}?hl=ja">{title}</a>'
        f'<div><time class="hvbAAd" datetime="{at}">1 時間前</time></div></div>'
    )


PAGE = (
    "<html><body>"
    + "".join(
        [
            _item("架空の町で冬祭りが始まった", "2026-12-18T10:00:00Z", "news.example.jp", "A1"),
            _item("架空の町で冬祭りが始まった", "2026-12-18T09:00:00Z", "other.example.jp", "A2"),
            _item(
                "架空の研究所が新しい星を見つけた", "2026-12-17T23:30:00Z", "sci.example.jp", "A3"
            ),
            _item("三日前の古い見出しの話です", "2026-12-15T09:00:00Z", "old.example.jp", "A4"),
        ]
    )
    + "</body></html>"
)


def _tool(page: str = PAGE, urls: "list[str] | None" = None, fail: bool = False) -> news.NewsTool:
    async def fetch(url: str) -> str:
        if urls is not None:
            urls.append(url)
        if fail:
            raise TimeoutError("時間切れ")
        return page

    return news.NewsTool(fetch_text=fetch, now=lambda: NOW)


def test_headlines_come_with_their_site_and_time_in_japan_time():
    """見出し、出どころ、日本時間の時刻を返す。同じ見出しと 48 時間より古い見出しは外す。"""
    out, ok = asyncio.run(_tool().call({"topic": "日本"}))
    assert ok
    assert "架空の町で冬祭りが始まった" in out and "news.example.jp" in out and "12/18 19:00" in out
    assert out.count("冬祭り") == 1  # 同じ見出しは 1 つ
    assert "新しい星" in out and "12/18 08:30" in out
    assert "古い見出し" not in out  # 48 時間より古い
    assert "日本" in out.splitlines()[0]


def test_the_topic_page_is_read_by_its_number_and_top_news_is_the_default():
    """指定が無ければトップニュース。読むのは robots.txt が許す /topics/ のページ。"""
    urls: list[str] = []
    asyncio.run(_tool(urls=urls).call({}))
    assert urls == [
        f"https://news.google.com/topics/{news.TOPICS['トップニュース']}?hl=ja&gl=JP&ceid=JP:ja"
    ]
    assert all(u.startswith("https://news.google.com/topics/") for u in urls)


def test_an_unknown_topic_reads_top_news_and_says_so():
    """知らないトピックは、トップニュースを読み、そのトピックが無いことと見られるトピックを添える。失敗にすると、その求めの
    あいだ道具ごと使えなくなる（見直しの指摘）。"""
    urls: list[str] = []
    out, ok = asyncio.run(_tool(urls=urls).call({"topic": "天気"}))
    assert ok and urls == [
        f"https://news.google.com/topics/{news.TOPICS['トップニュース']}?hl=ja&gl=JP&ceid=JP:ja"
    ]
    assert "「天気」というトピックは無い" in out and "スポーツ" in out


def test_headlines_are_newest_first_even_when_the_page_is_not():
    """ページの並びが時刻順でなくても、新しいものから並べて 10 件に切る（古い目玉の記事で新しい記事を落とさない）。"""
    page = _item("三十時間前の目玉の記事の見出し", "2026-12-17T06:00:00Z", rid="C0") + "".join(
        _item(
            f"架空の見出しの番号 {i:02d} です", f"2026-12-18T{i % 10:02d}:00:00Z", rid=f"C{i + 1}"
        )
        for i in range(10)
    )
    out, ok = asyncio.run(_tool(page=page).call({"topic": "日本"}))
    assert ok and "目玉の記事" not in out
    lines = out.splitlines()[1:]
    assert "番号 09" in lines[0] or "番号 19" in lines[0]


def test_the_same_topic_is_not_read_again_for_a_while():
    """同じトピックは 30 分のあいだ読み直さない（Google を何度も読みに行かない・見直しの指摘）。別のトピックは読む。"""
    urls: list[str] = []
    t = _tool(urls=urls)
    asyncio.run(t.call({"topic": "日本"}))
    asyncio.run(t.call({"topic": "日本"}))
    assert len(urls) == 1
    asyncio.run(t.call({"topic": "世界"}))
    assert len(urls) == 2


def test_a_page_without_headlines_or_a_failed_read_is_a_failure():
    """作りが変わって見出しが 1 つも取れない、読めない、どちらも失敗として返る。"""
    out, ok = asyncio.run(
        _tool(page="<html><body>なにもない</body></html>").call({"topic": "世界"})
    )
    assert not ok
    out, ok = asyncio.run(_tool(fail=True).call({"topic": "世界"}))
    assert not ok


def test_at_most_ten_headlines_are_returned():
    page = "".join(
        _item(f"架空の見出しの番号 {i:02d} です", "2026-12-18T11:00:00Z", rid=f"B{i}")
        for i in range(15)
    )
    out, ok = asyncio.run(_tool(page=page).call({"topic": "スポーツ"}))
    assert ok and out.count("架空の見出しの番号") == news.MAX_ITEMS == 10


def test_the_tool_is_defined_with_the_topics():
    [d] = _tool().get_tool_definitions()
    assert d["name"] == "get_news"
    assert set(d["input_schema"]["properties"]["topic"]["enum"]) == set(news.TOPICS)
