"""Gemini Decision 2（Google の判断専用モデル・試用版）を呼ぶ口（環-bi・`設計方針_判定の段` §2.2）。

Jev と同じく、文を書かず判断だけを型で返す。問いの形（choice・score・noul）と答えの形は Jev と同じなので、返りは
`JevAnswer` にそろえ、判定の側（`core/jev_judges`・調停）は変えずに使う。違うのは 3 つ。

- 送り先と鍵：`POST https://generativelanguage.googleapis.com/v1beta/decisions`、鍵は `x-goog-api-key`。
- 材料の欄の名前が `input`（Jev は `state`）。
- 問いの名前は `[A-Za-z0-9_-]` だけ（2026-12-17 に「action_家族の情報源」が断られた）。送るときに置き換え、返りで戻す。

失敗しても例外にせず `ok=False` を返す（Jev の口と同じ）。やり直しはしない。倒すかは包み（`backends/judge`）が決める。
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import re
import time
from typing import Any

from ..core.aio import wait_within
from .jev import JevAnswer, Post, _aiohttp_post

logger = logging.getLogger(__name__)

URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
DEFAULT_MODEL = "gemini-decision-2"

#: 断られたときにログへ残す本文の長さ（Jev の口と同じ）。
_DETAIL_CHARS = 200

_SAFE_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


class GeminiDecisionClient:
    """Gemini Decision 2 を呼ぶ口。鍵が無ければ呼ばない（`available`）。"""

    def __init__(
        self,
        *,
        api_key: str = "",
        model: str = DEFAULT_MODEL,
        timeout: float = 2.0,
        post: "Post | None" = None,
    ) -> None:
        self._api_key = api_key or ""
        self.model = model or DEFAULT_MODEL
        self.timeout = float(timeout)
        self._post: Post = post or _aiohttp_post

    @property
    def available(self) -> bool:
        return bool(self._api_key)

    def with_timeout(self, seconds: float) -> "GeminiDecisionClient":
        """待つ秒だけを変えた写し（元の口は変えない）。"""
        other = copy.copy(self)
        other.timeout = float(seconds)
        return other

    async def ask(self, state: "str | dict | list", questions: "dict[str, dict]") -> JevAnswer:
        """質問の組を送り、答えを返す。失敗は例外にせず `ok=False` で返す。"""
        if not self.available:
            return JevAnswer(ok=False, error="鍵が無い")
        ids: dict[str, str] = {
            k: (k if _SAFE_ID.fullmatch(k) else f"q{i}") for i, k in enumerate(questions)
        }
        back: dict[str, str] = {v: k for k, v in ids.items()}
        text = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
        payload = {
            "model": self.model,
            "input": text,
            "questions": {ids[k]: v for k, v in questions.items()},
        }
        headers = {"x-goog-api-key": self._api_key}
        started = time.monotonic()
        try:
            status, body = await wait_within(
                self._post(URL, headers, payload, self.timeout), self.timeout
            )
        except asyncio.TimeoutError:
            return self._failed(started, f"時間切れ（{self.timeout:.1f} 秒）")
        except Exception as e:  # noqa: BLE001
            return self._failed(started, f"{type(e).__name__}")
        if status != 200:
            # 残高切れの知らせ（`core/credit`）には関わらない。名前「gemini」は主LLM・声の合成と同じで、判断の成功が本物の
            # 知らせを消し、試用版の 402 で家族に知らせてしまう。聞けなければ Jev が答える（見直しの指摘）。
            return self._failed(started, f"HTTP {status}", detail=str(body or "")[:_DETAIL_CHARS])
        answers = body.get("answers") if isinstance(body, dict) else None
        if not isinstance(answers, dict):
            return self._failed(started, "返りの形が違う")
        seconds = time.monotonic() - started
        tokens = _input_tokens(body)
        logger.info("Gemini 判断 %d 問 %.2f 秒（入力 %s 語）", len(questions), seconds, tokens)
        return JevAnswer(
            ok=True,
            answers={back.get(str(k), str(k)): v for k, v in answers.items()},
            model=self.model,
            seconds=seconds,
            input_tokens=tokens,
        )

    @staticmethod
    def _failed(started: float, error: str, detail: str = "") -> JevAnswer:
        if detail:
            logger.warning("Gemini に聞けなかった：%s（%s）", error, detail)
        else:
            logger.warning("Gemini に聞けなかった：%s", error)
        return JevAnswer(ok=False, seconds=time.monotonic() - started, error=error)


def _input_tokens(body: dict) -> "int | None":
    """返りの `usage.total_input_tokens`。無い・形が違うなら None。"""
    usage: Any = body.get("usage")
    tokens = usage.get("total_input_tokens") if isinstance(usage, dict) else None
    return tokens if isinstance(tokens, int) else None
