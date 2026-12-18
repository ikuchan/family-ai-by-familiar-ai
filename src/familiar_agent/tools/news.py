"""ネットを見回る：Google ニュースのトピックの見出しを読む道具（知-ca 段 2・2026-12-18・`設計方針_ネットを見回る`）。

Google ニュースの日本版のトピックのページを 1 回読み、見出し、出どころ（記事のサイト）、時刻（日本時間）を返す。検索の RSS
は Google ニュースの `robots.txt` が禁じているので使わず、`robots.txt` が許すトピックのページ（`/topics/`）だけを読む（本人
「Google ニュースのトピックを読む」）。語は送らないので、家族の名前は外へ出ない。記事の本文は読まない。

天気とサッカーの試合と同じ形の道具で、調停の候補（探索の発火）と主LLM の道具の両方に載る。結果はその場で返り、何を言うかは
次の反復が決める。見出しはログに出さない（ローカルのトピックには家の近くの地名が入る）。
"""

from __future__ import annotations

import html
import logging
import re
import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any

import aiohttp

logger = logging.getLogger(__name__)

#: トピックの名前 → Google ニュースのトピックの番号（2026-12-18 に日本版のトップのページから読んだ固定の値）。
#: 番号が変わると読めなくなり、失敗として返る。
TOPICS: "dict[str, str]" = {
    "トップニュース": "CAAqJggKIiBDQkFTRWdvSUwyMHZNRFZxYUdjU0FtcGhHZ0pLVUNnQVAB",
    "日本": "CAAqIQgKIhtDQkFTRGdvSUwyMHZNRE5mTTJRU0FtcGhLQUFQAQ",
    "世界": "CAAqJggKIiBDQkFTRWdvSUwyMHZNRGx1YlY4U0FtcGhHZ0pLVUNnQVAB",
    "ビジネス": "CAAqJggKIiBDQkFTRWdvSUwyMHZNRGx6TVdZU0FtcGhHZ0pLVUNnQVAB",
    "科学＆テクノロジー": "CAAqKAgKIiJDQkFTRXdvSkwyMHZNR1ptZHpWbUVnSnFZUm9DU2xBb0FBUAE",
    "エンタメ": "CAAqJggKIiBDQkFTRWdvSUwyMHZNREpxYW5RU0FtcGhHZ0pLVUNnQVAB",
    "スポーツ": "CAAqJggKIiBDQkFTRWdvSUwyMHZNRFp1ZEdvU0FtcGhHZ0pLVUNnQVAB",
    "ローカル": "CAAqHAgKIhZDQklTQ2pvSWJHOWpZV3hmZGpJb0FBUAE",
}
DEFAULT_TOPIC = "トップニュース"
#: 返す見出しの数と、外す古さ（どちらも仮・決定 (7)）。
MAX_ITEMS = 10
MAX_AGE = timedelta(hours=48)
#: 同じトピックを読み直さない間（秒・仮）。探索の発火のたびに Google を読みに行かない（見直しの指摘）。
CACHE_SEC = 30 * 60
#: 1 回読む時間の上限（秒・天気と同じ）。
FETCH_TIMEOUT_SEC = 10.0
#: 名乗らない一般の名前（外のサイトへ、作り手の名前を毎回送らない・天気と同じ）。
_HEADERS = {"User-Agent": "Mozilla/5.0"}
_JST = timezone(timedelta(hours=9))

#: 記事へのリンクの文が見出し。題の無いリンク（絵のリンク）は 6 字に満たないので拾わない。
_HEADLINE = re.compile(r'<a[^>]*href="\./read/[^"]*"[^>]*>([^<]{6,200})</a>')
_TIME = re.compile(r'<time[^>]*datetime="([^"]+)"')
_SITE = re.compile(r"faviconV2\?url=https?://([^&\"/ ]+)")

TOOL_DEFINITIONS: "list[dict[str, Any]]" = [
    {
        "name": "get_news",
        "description": (
            "Google ニュースの日本版の、いまのニュースの見出しを、トピックごとに見る（見出し・出どころ・時刻。本文は無い）。"
            "世の中で新しく起きていることを知りたいときに使う。決まった物事を詳しく知りたいときは、検索で調べる。"
            "ローカルは家のあたりのニュース。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "topic": {
                    "type": "string",
                    "enum": list(TOPICS),
                    "description": f"見るトピック。書かなければ{DEFAULT_TOPIC}",
                }
            },
        },
    },
]


class NewsTool:
    def __init__(
        self,
        *,
        fetch_text: "Callable[[str], Any] | None" = None,
        now: "Callable[[], datetime] | None" = None,
    ) -> None:
        self._fetch_text = fetch_text or _get_text
        self._now = now or (lambda: datetime.now(timezone.utc))
        #: トピック → （読んだ時刻、返りの文）。読めたものだけ置く。
        self._cache: "dict[str, tuple[float, str]]" = {}

    def get_tool_definitions(self) -> "list[dict[str, Any]]":
        return TOOL_DEFINITIONS

    async def call(self, tool_input: "dict[str, Any] | None" = None) -> "tuple[str, bool]":
        """（返りの文, 読めたか）。読めない、見出しが 1 つも取れないときは偽。"""
        asked = str((tool_input or {}).get("topic") or DEFAULT_TOPIC).strip()
        # 知らないトピックは、トップニュースを読んで添える（失敗にすると、その求めのあいだ道具ごと使えなくなる）。
        topic = asked if asked in TOPICS else DEFAULT_TOPIC
        note = (
            ""
            if asked == topic
            else f"「{asked}」というトピックは無い（見られるのは：{'、'.join(TOPICS)}）。\n"
        )
        kept = self._cache.get(topic)
        if kept is not None and time.monotonic() - kept[0] < CACHE_SEC:
            logger.info(
                "ニュース：%s は %d 分以内に読んだので、読み直さない", topic, CACHE_SEC // 60
            )
            return note + kept[1], True
        url = f"https://news.google.com/topics/{TOPICS[topic]}?hl=ja&gl=JP&ceid=JP:ja"
        started = time.monotonic()
        try:
            page = await self._fetch_text(url)
        except Exception:  # noqa: BLE001
            logger.warning("ニュース：%s を読めなかった", topic, exc_info=True)
            return f"ニュースの見出し（{topic}）を読めなかった", False
        items = headlines(page, now=self._now())
        logger.info(
            "ニュース：%s を読んだ（見出し %d 件・%.1f 秒）",
            topic,
            len(items),
            time.monotonic() - started,
        )
        if not items:
            return f"ニュースの見出し（{topic}）が見つからなかった", False
        lines = [f"・{t}（{site}、{at.astimezone(_JST):%m/%d %H:%M}）" for t, site, at in items]
        body = f"Google ニュースの見出し（{topic}・新しいものから {len(items)} 件）\n" + "\n".join(
            lines
        )
        self._cache[topic] = (time.monotonic(), body)
        return note + body, True


def headlines(page: str, *, now: datetime) -> "list[tuple[str, str, datetime]]":
    """ページから（見出し, 出どころ, 時刻）を、時刻の新しいものから `MAX_ITEMS` 件まで（ページは時刻順とは限らない）。

    時刻は見出しのあと次の見出しまでの `<time>`、出どころは前の見出しから見出しまでのサイトのアイコンから取る。時刻の無い
    見出し、`MAX_AGE` より古い見出し、同じ見出しは外す。
    """
    found = list(_HEADLINE.finditer(page))
    out: "list[tuple[str, str, datetime]]" = []
    seen: set[str] = set()
    for i, m in enumerate(found):
        title = html.unescape(m.group(1)).strip()
        if not title or title in seen:
            continue
        tail = page[m.end() : found[i + 1].start() if i + 1 < len(found) else len(page)]
        t = _TIME.search(tail)
        if t is None:
            continue
        try:
            at = datetime.fromisoformat(t.group(1).replace("Z", "+00:00"))
        except ValueError:
            continue
        if at.tzinfo is None or now - at > MAX_AGE:
            continue
        head = page[found[i - 1].end() if i else 0 : m.start()]
        sites = _SITE.findall(head)
        seen.add(title)
        out.append((title, sites[-1] if sites else "出どころ不明", at))
    out.sort(key=lambda x: x[2], reverse=True)
    return out[:MAX_ITEMS]


async def _get_text(url: str) -> str:
    timeout = aiohttp.ClientTimeout(total=FETCH_TIMEOUT_SEC)
    async with aiohttp.ClientSession(timeout=timeout, headers=_HEADERS) as session:
        async with session.get(url) as resp:
            resp.raise_for_status()
            return await resp.text()
