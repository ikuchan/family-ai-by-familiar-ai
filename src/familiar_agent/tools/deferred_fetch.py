"""Deferred fetch tool: fire-and-forget URL fetch, result injected on next turn.

Used after search results identify a URL worth reading in depth.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Awaitable, Callable

from .page_text import FETCH_ALL, fit_page, unread_note
from ..core.redact import chars

logger = logging.getLogger(__name__)

_MAX_CONCURRENT = 3
_MAX_PENDING = 10
_FETCH_TIMEOUT_SEC = 30


async def _cancel_after(task: "asyncio.Task[object]", delay: float) -> None:
    await asyncio.sleep(delay)
    if not task.done():
        task.cancel()


class DeferredFetchTool:
    """Fetches a URL in the background and returns immediately.

    The caller gets an instant acknowledgement; completed page content is
    injected into the system-prompt variable block on the next turn via
    ``pending_context()``.
    """

    def __init__(
        self,
        fetch_fn: Callable[[str, dict], Awaitable[Any]],  # MCP の `call_result`（本文・画像・ok）
    ) -> None:
        self._fetch_fn = fetch_fn
        self._pending: list[dict] = []
        # 完了の渡し先（RH → 完了キュー）。繋がっていれば溜めずに渡す（二重配信を避ける）。
        self._completion_sink = None
        self._running: int = 0
        self._user_turn: bool = False

    def set_user_turn(self, value: bool) -> None:
        """Mark whether the current agent turn is user-initiated (vs. autonomous desire)."""
        self._user_turn = value

    # ── Tool definition ───────────────────────────────────────────────

    def get_tool_definitions(self) -> list[dict]:
        return [
            {
                "name": "fetch_deferred",
                "description": (
                    "バックグラウンドでURLを取得し、結果を待たずに即座に返答できるようにする。"
                    "検索結果で見つけたURLをさらに詳しく調べるときに使う。"
                    # ページを取りに行く判断（知-am・2026-10-07）。抜粋で足りないまま「読み取れなかった」と答えていた。
                    "検索の抜粋に、答えに要る数字や事実が無ければ、いちばん合うページをこれで取りに行く。"
                    "「もっと詳しく調べてきます」と伝えて会話を続けたいときに使うこと。"
                    # 出-ef（2026-12-04・本人）：結果の日を見る順。
                    "読んだページの出来事の日は、本文に出てくる試合・出来事の日付、本文に書かれた最終更新日、"
                    "ページの更新日の順で見る。調べている日と違う日の出来事（前の年の同じ日など）は使わない。"
                    "結果は次のターンで自動的にコンテキストに提供される。"
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "url": {
                            "type": "string",
                            "description": "取得するURL",
                        },
                    },
                    "required": ["url"],
                },
            }
        ]

    # ── Tool execution ────────────────────────────────────────────────

    async def call(self, tool_name: str, tool_input: dict) -> tuple[str, None]:
        if tool_name != "fetch_deferred":
            return f"Unknown tool: {tool_name}", None
        text, _dispatched = await self.dispatch(tool_input)
        return text, None

    async def dispatch(self, tool_input: dict) -> tuple[str, bool]:
        """取得を投げる。2つ目の返り値は**背景タスクを作ったか**である。

        作らずに帰る経路（URL が空・同時実行の上限）では完了も時間切れも来ないので、
        飛行中として数えた側が自分で閉じる必要がある。`deferred_search` と同じ形にする。
        """
        url = str(tool_input.get("url", "")).strip()
        if not url:
            return "URLが空です。", False

        if self._running >= _MAX_CONCURRENT:
            return (
                f"同時に取得できるのは {_MAX_CONCURRENT} 件までです。"
                "しばらくしてから再度お試しください。",
                False,
            )

        user_initiated = self._user_turn
        self._running += 1  # increment synchronously before task starts to prevent race
        intent_id = str(tool_input.get("_intent_id") or "")  # 取得の相手には渡さない
        task = asyncio.create_task(self._run(url, user_initiated, intent_id))
        asyncio.create_task(_cancel_after(task, _FETCH_TIMEOUT_SEC))
        return (
            f"「{url}」をバックグラウンドで取得中… 次のターンで内容をお知らせします。",
            True,
        )

    def set_completion_sink(self, sink) -> None:
        """完了の渡し先を繋ぐ（引数は (url, result, *, failed)）。"""
        self._completion_sink = sink

    def _deliver(self, url: str, result: str, *, failed: bool = False, intent_id: str = "") -> bool:
        """完了を渡し先へ。`intent_id` は意図の uuid（出-cc）で、完了と一緒に返す（同じページを 2 度読んでも取り違えない）。"""
        if self._completion_sink is None:
            return False
        try:
            if not intent_id:
                self._completion_sink(url, result, failed=failed)
            else:  # 意図の uuid を持つときだけ渡す（出-cc）
                self._completion_sink(url, result, failed=failed, intent_id=intent_id)
            return True
        except Exception as e:  # noqa: BLE001
            logger.warning("完了キューへ渡せなかったので溜める: %s", e)
            return False

    async def _run(self, url: str, user_initiated: bool = False, intent_id: str = "") -> None:
        try:
            r = await self._fetch_fn("fetch", {"url": url, "max_length": FETCH_ALL})
            if not r.ok:
                # 取得の道具に代わりは無い。生の文はログにだけ（出-o）。
                logger.warning("deferred fetch の道具が使えなかった（%s）", chars(r.text))
                _msg = f"「{url}」は取得の道具が使えず失敗した{unread_note(url, 0)}"
                if (
                    not self._deliver(url, _msg, failed=True, intent_id=intent_id)
                    and len(self._pending) < _MAX_PENDING
                ):
                    self._pending.append(
                        {"url": url, "result": _msg, "user_initiated": user_initiated}
                    )
                return
            result, seen = fit_page(r.text)
            result += unread_note(url, seen)
            # URL は出さない（固有名詞が入る・2026-11-02）
            logger.info(
                "deferred fetch ページを読んだ（%d 字・見える字 %d 字 → %d 字）",
                len(r.text),
                seen,
                len(result),
            )
            if (
                not self._deliver(url, result, intent_id=intent_id)
                and len(self._pending) < _MAX_PENDING
            ):
                self._pending.append(
                    {"url": url, "result": result, "user_initiated": user_initiated}
                )
        except asyncio.CancelledError:
            logger.warning("deferred fetch timed out after %ds", _FETCH_TIMEOUT_SEC)
            _msg = (
                f"取得がタイムアウトしました（{_FETCH_TIMEOUT_SEC}秒）: {url}{unread_note(url, 0)}"
            )
            if (
                not self._deliver(url, _msg, failed=True, intent_id=intent_id)
                and len(self._pending) < _MAX_PENDING
            ):
                self._pending.append(
                    {
                        "url": url,
                        "result": _msg,
                        "user_initiated": user_initiated,
                    }
                )
            # **再送出する。** 締切の見張りだけでなく終了時のキャンセルもここを通る。
            raise
        except Exception as exc:
            logger.warning("deferred fetch failed: %s", exc, exc_info=True)
            _msg = f"取得中にエラーが発生しました: {exc}{unread_note(url, 0)}"
            if (
                not self._deliver(url, _msg, failed=True, intent_id=intent_id)
                and len(self._pending) < _MAX_PENDING
            ):
                self._pending.append(
                    {
                        "url": url,
                        "result": _msg,
                        "user_initiated": user_initiated,
                    }
                )
        finally:
            self._running -= 1

    # ── Context injection ─────────────────────────────────────────────

    def pending_summary(self) -> str:
        """Return a comma-joined list of pending URLs (does not clear pending)."""
        return "、".join(item["url"] for item in self._pending)

    def pending_context(self) -> str:
        """Return all completed results as a context block, then clear them.

        The URL label is intentionally omitted — it is embedded in the inner_voice
        directive instead, so the LLM never echoes it as output text.
        """
        if not self._pending:
            return ""
        parts = [item["result"][:3000] for item in self._pending]
        self._pending.clear()
        return "\n\n".join(parts)

    @property
    def has_pending(self) -> bool:
        return bool(self._pending)

    @property
    def has_user_initiated_pending(self) -> bool:
        return any(item.get("user_initiated") for item in self._pending)

    @property
    def is_running(self) -> bool:
        return self._running > 0
