"""AnthropicBackend（出-d-は）。Anthropic の公式 SDK を使う。

`backend.py` から**中身を変えずに**移した。約束は `core.llm_protocol.LLMBackend`。
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any, cast

from ..core import credit
from .shared import (
    watch_credit,
    _supports_adaptive_thinking,
)
from .types import ToolCall, TurnResult

logger = logging.getLogger(__name__)

#: 窓の会話の区切りの印の間隔（まとまりの数・環-ar 段 D）。API が印から前へ探すのは 20 まとまりまでなので、それより短くする。
_WINDOW_STRIDE = 16


def _is_opus5(model: str) -> bool:
    """Opus 5 系か（名前に `opus-5` を含むもの。Opus 5、5.5、5.6 に当たる）。扱いの違いは呼ぶ側の注釈にある。"""
    return "opus-5" in model


def _text_of(resp) -> str:
    """返りの本文（`TextBlock` を全部つなぐ）。思考ブロックは飛ばす。

    Sonnet 5 は先頭に `ThinkingBlock` を置くことがある。`content[0]` だけを見ると空文字になり、
    REST の層 1 ①が 69 回すべて「返りを読めなかった」（2026-09-15 実機・環-l）。
    """
    from anthropic.types import TextBlock

    parts = [b.text for b in (getattr(resp, "content", None) or []) if isinstance(b, TextBlock)]
    return "".join(parts).strip()


def _cached_system(system: str) -> list[dict]:
    """軽量LLM の呼び出し（`complete`・`complete_with_image`）のシステムの文に、キャッシュの印を付ける（出-dx・2026-11-24）。

    文字列のまま送っていたので、11/21〜23 の haiku の呼び出し 301 回（入力 205 万トークン）でキャッシュの読み書きが 0 だった。
    調停の書き手のシステムの文は呼び出しどうしで変わらず、呼び出しの 80% が前から 5 分以内に続くので、読みで安くなる見込み。
    書くたびに割増がかかるので、5 分以内に続かない呼び出し（夜のまばらな呼び出し）はかえって高くなる。最小の長さに届かなければ
    API がキャッシュしないだけで、壊れはしない。主LLM のキャッシュ（道具が先・モデルが違う）とは分け合わない。
    """
    return [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]


def _log_usage(kind: str, resp, *, tools: int = 0, model: str = "") -> None:
    """呼び出しごとのキャッシュの読み・書きと入力・出力のトークン数を 1 行残す（出-bs の計測・2026-10-19）。

    管理画面に「キャッシュの当たりが低い」と出たが、どこで外れているかを数えられなかった。数だけを出し、
    文の中身は出さない。`usage` が無い・値が None の返りは 0 とみなす。
    行の頭は「主LLM」だが、軽量LLM（同じ型の別のモデル）の呼び出しにも出る。どちらかは `モデル=` で分かる（出-dt）。
    """
    usage = getattr(resp, "usage", None)

    def n(name: str) -> int:
        v = getattr(usage, name, 0)
        return v if isinstance(v, int) else 0

    # 速さ：fast mode で答えたか（`usage.speed`・2026-11-14 本人承認）。無ければ「-」。
    speed = getattr(usage, "speed", None)
    logger.info(
        "主LLM トークン 呼び=%s 読み=%d 書き=%d 入力=%d 出力=%d 道具=%d 速さ=%s モデル=%s",
        kind,
        n("cache_read_input_tokens"),
        n("cache_creation_input_tokens"),
        n("input_tokens"),
        n("output_tokens"),
        tools,
        speed if isinstance(speed, str) else "-",
        model or "-",
    )


class AnthropicBackend:
    """Backend using the official Anthropic SDK."""

    #: 残高切れの知らせで使う担い手の名前（環-z・`core/credit`）。
    credit_name = "anthropic"

    #: Opus 5 系の利用の呼び出し（`complete`・`complete_with_image`）の effort と、考える分として足すトークン数。
    #: Opus 5 系は思考を切る指定（disabled）を 400 で断るので、思考の指定を送らず effort で深さを決める。
    #: 値は `config.py` の `opus_complete_effort`・`opus_complete_extra_tokens`（2026-11-14 本人承認）。
    #: 既定値が `config.py` と二重なのは承知のうえ。`factory.py` が config の値で必ず上書きし、ここはクラスだけで作る
    #: 試験のための既定（作業 4 の計画どおり・見直しで直さないと決めた・2026-11-15 本人）。
    complete_effort = "medium"
    complete_extra_tokens = 2000

    #: 会話の 1 回（`stream_turn`）を fast mode で頼むか（2026-11-14 本人承認。主LLM を Opus 5.6 にした 2026-12-22 からは切ってある）。やり直しは SDK の自動の
    #: やり直しに任せ（2026-11-15 本人）、それでも 429 なら、モデルを替えずに `speed` だけを外して送り直す（本人「ウ」）。
    #: 値は `config.py` の `main_llm_fast`。主LLM だけが持つ（軽量LLM は頼まない）。
    fast = False

    def __init__(
        self,
        api_key: str,
        model: str,
        thinking_mode: str = "auto",
        thinking_budget: int = 10000,
        thinking_effort: str = "high",
        complete_effort: str | None = None,
        complete_extra_tokens: int | None = None,
        fast: bool = False,
    ) -> None:
        import anthropic

        self.client = anthropic.AsyncAnthropic(api_key=api_key)
        self.model = model
        self.thinking_mode = thinking_mode
        self.thinking_budget = thinking_budget
        self.thinking_effort = thinking_effort
        if complete_effort is not None:
            self.complete_effort = complete_effort
        if complete_extra_tokens is not None:
            self.complete_extra_tokens = complete_extra_tokens
        self.fast = fast

    def _build_thinking_params(self, effort: str | None = None) -> dict:
        """Return thinking kwargs for the Anthropic API call.

        Per official docs (https://platform.claude.com/docs/en/build-with-claude/adaptive-thinking):
        - adaptive thinking: no beta header needed (GA feature since Opus/Sonnet 4.6)
        - adaptive mode automatically enables interleaved thinking
        - extended mode on Sonnet 4.6 needs interleaved-thinking-2025-05-14 beta for interleaved support
        - extended mode on Opus 4.6 does NOT support interleaved thinking even with beta header

        Returns a dict that may contain:
          - "thinking": thinking config
          - "output_config": effort level (adaptive mode only)
          - "betas": list of beta header strings (extended mode on Sonnet 4.6 only)
        """
        mode = self.thinking_mode
        if mode == "auto":
            mode = "adaptive" if _supports_adaptive_thinking(self.model) else "disabled"

        # 呼び出しごとの effort（段階2 で軽量LLM が決める）。None ならインスタンスの設定。
        chosen_effort = effort or self.thinking_effort

        if mode == "adaptive":
            # No beta header required — adaptive thinking is GA on Opus 4.6 / Sonnet 4.6.
            # Interleaved thinking is automatically enabled in adaptive mode.
            # effort は high でも必ず送る。既定はモデルで違い、Opus 5.5 と 5.6 は medium（2026-11-14 本人承認）。
            return {"thinking": {"type": "adaptive"}, "output_config": {"effort": chosen_effort}}

        if mode == "extended":
            # budget_tokens is deprecated on Opus 4.6 / Sonnet 4.6 but still accepted.
            # interleaved-thinking-2025-05-14 beta enables interleaved thinking on Sonnet 4.6
            # only (Opus 4.6 extended mode does not support interleaved thinking).
            params: dict = {"thinking": {"type": "enabled", "budget_tokens": self.thinking_budget}}
            if "sonnet-4" in self.model:
                params["betas"] = ["interleaved-thinking-2025-05-14"]
            return params

        # disabled (or unknown)。Opus 5 系は思考を切る指定を 400 で断るので、考えない代わりに effort low で送る
        # （2026-11-14 本人承認）。
        if _is_opus5(self.model):
            return {"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}}
        return {}

    # ── message factories ─────────────────────────────────────────

    def make_user_message(self, content: str | list) -> dict:
        return {"role": "user", "content": content}

    def make_assistant_message(self, result: TurnResult, raw_content: Any) -> dict:  # noqa: ARG002
        return {"role": "assistant", "content": raw_content}

    def make_tool_results(
        self,
        tool_calls: list[ToolCall],
        results: list[tuple[str, str | None]],
    ) -> list[dict]:
        """Returns a one-element list containing the Anthropic tool_result user message."""
        content: list[dict[str, Any]] = []
        for tc, (text, image) in zip(tool_calls, results):
            result_content: list[dict[str, Any]] = [{"type": "text", "text": text or "(empty)"}]
            if image:
                result_content.append(
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/jpeg", "data": image},
                    }
                )
            content.append({"type": "tool_result", "tool_use_id": tc.id, "content": result_content})
        if not content:
            content = [{"type": "text", "text": "(no tool results)"}]
        msgs: list[dict[str, Any]] = [{"role": "user", "content": content}]
        return msgs

    # ── API calls ─────────────────────────────────────────────────

    def _convert_tools(self, tool_defs: list[dict]) -> list[dict]:
        return tool_defs  # already in Anthropic format

    def _flatten_messages(self, messages: list) -> list[dict]:
        """Expand nested lists (from make_tool_results) into a flat message list."""
        flat: list[dict] = []
        for msg in messages:
            if isinstance(msg, list):
                flat.extend(msg)
            else:
                flat.append(msg)
        return flat

    @staticmethod
    def compact_images(messages: list[dict], keep_last: int = 3) -> list[dict]:
        """Strip base64 image data from old tool results, keeping the last `keep_last`.

        Human-like forgetting: the text description of what was seen is preserved;
        only the raw pixel data (base64) is dropped from older turns.

        Inspired by Claude Code's Dk() microcompact (KEEP_LAST=3).
        """
        import copy

        # Collect (msg_idx, tool_result_idx, sub_idx) for every image sub-item
        positions: list[tuple[int, int, int]] = []
        for i, msg in enumerate(messages):
            if not isinstance(msg, dict) or msg.get("role") != "user":
                continue
            content = msg.get("content", [])
            if not isinstance(content, list):
                continue
            for j, item in enumerate(content):
                if not isinstance(item, dict) or item.get("type") != "tool_result":
                    continue
                for k, sub in enumerate(item.get("content", [])):
                    if isinstance(sub, dict) and sub.get("type") == "image":
                        positions.append((i, j, k))

        n_clear = max(0, len(positions) - keep_last)
        to_clear = positions[:n_clear]
        if not to_clear:
            return messages

        messages = copy.deepcopy(messages)
        for msg_i, item_j, sub_k in to_clear:
            messages[msg_i]["content"][item_j]["content"][sub_k] = {
                "type": "text",
                "text": "[image cleared]",
            }
        return messages

    @staticmethod
    def _build_system_param(system: str | tuple[str, ...]) -> str | list[dict]:
        """Convert system prompt to Anthropic API format, adding cache_control when possible.

        If system is a (stable, variable) tuple, the stable block gets
        cache_control so it is reused across turns within the 5-minute window.
        If system is a plain string (e.g. from tests or other callers), pass as-is.

        窓の会話の中なら (stable, 見出し, 行…, variable)（環-ar 段 D）。見出しと行は 1 つずつ別のまとまりにし、
        最後の行にも印を付ける。前の呼び出しの最後の行がまとまりの境目として残るので、行が足されてもそこまでが当たる。
        ただし、印から前へ探すのは 20 まとまりまで。足された行が 20 まとまりまでなら最後の行の印で当たる。それより多く
        足されたときのために、`_WINDOW_STRIDE` まとまりごとの区切りのうち最後のものにも印を付ける。前の呼び出しの
        印が今回の区切りから 20 まとまり以内にあれば当たる。必ずではなく、行が 21 を超えて足されると外れることがある。
        印は道具の末尾・stable・区切り・最後の行の 4 つで、上限の 4 つに収まる。
        """
        if not isinstance(system, tuple):
            return system
        stable, window, variable = system[0], system[1:-1], system[-1] if len(system) > 1 else ""
        blocks: list[dict] = []
        if stable:
            blocks.append({"type": "text", "text": stable, "cache_control": {"type": "ephemeral"}})
        lines: list[dict] = [{"type": "text", "text": t} for t in window if t]
        if lines:
            lines[-1]["cache_control"] = {"type": "ephemeral"}
            stride = (len(lines) - 1) // _WINDOW_STRIDE * _WINDOW_STRIDE
            if stride:
                lines[stride - 1]["cache_control"] = {"type": "ephemeral"}
        blocks.extend(lines)
        if variable:
            blocks.append({"type": "text", "text": variable})
        # Degenerate: if only one block, return as plain string (no cache_control needed)
        if len(blocks) == 1 and "cache_control" not in blocks[0]:
            return blocks[0]["text"]
        return blocks

    @watch_credit
    async def stream_turn(
        self,
        system: str | tuple[str, ...],
        messages: list,
        tools: list[dict],
        max_tokens: int,
        on_text: Callable[[str], None] | None,
        effort: str | None = None,
    ) -> tuple[TurnResult, Any]:
        """Stream one agent turn. Returns (result, raw_content_for_assistant_message).

        `effort` は呼び出しごとの思考の深さ（段階2 で軽量LLM が決める）。None は既定。
        """
        from anthropic.types import MessageParam, ToolParam

        thinking_params = self._build_thinking_params(effort)
        betas = thinking_params.pop("betas", [])

        sys_param = self._build_system_param(system)
        # Build kwargs separately so we only add keys when they have meaningful values.
        # Passing thinking=None, output_config=None, or extra_headers=None are not valid.
        stream_kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": sys_param,
            "tools": cast(list[ToolParam], self._convert_tools(tools)),
            "messages": cast(list[MessageParam], self._flatten_messages(messages)),
        }
        if betas:
            stream_kwargs["extra_headers"] = {"anthropic-beta": ",".join(betas)}
        if "thinking" in thinking_params:
            stream_kwargs["thinking"] = thinking_params["thinking"]
        if "output_config" in thinking_params:
            stream_kwargs["output_config"] = thinking_params["output_config"]
        flat_messages = self._flatten_messages(messages)
        flat_messages = self.compact_images(flat_messages)
        stream_kwargs["messages"] = cast(list[MessageParam], flat_messages)

        import anthropic as _anthropic

        response = None
        # fast mode は 1 回目にだけ頼む。fast mode は別の上限を持つので、SDK のやり直しのあとも 429 なら、待たずに
        # `speed` だけを外した同じ中身で送り直す（本人「ウ」）。ふつうの速さの 429 は、60 秒、120 秒と待って 2 回まで。
        # 直さないと決めたこと（見直しでくり返し出た・2026-11-15 本人）：
        # - fast mode の 429 を次の会話へ持ち越さない。家で 429 の回数と遅れを数えてから決める（課題8 出-dq の (3)）。
        # - fast mode はモデルを見ずに頼む。入れるのは `config.py` で fast を受けるモデルにしたときだけ（Claude API の Opus 5.6 は受けない）。
        fast = self.fast
        _rate_limit_retries = 2
        _attempt = 0
        while True:
            speed: dict = {"extra_body": {"speed": "fast"}} if fast else {}
            try:
                async with self.client.messages.stream(**stream_kwargs, **speed) as stream:  # type: ignore[arg-type]
                    async for chunk in stream.text_stream:
                        if on_text:
                            on_text(chunk)
                    response = await stream.get_final_message()
                break  # success
            except _anthropic.RateLimitError as e:
                # 429 は流し始める前（`async with` に入るとき）に返るので、`on_text` へ同じ言葉を二度渡すことはない（見直しで直さないと決めた）。
                if fast:
                    logger.warning("fast mode が 429。ふつうの速さで送り直す（%s）", e)
                    fast = False
                    continue
                if _attempt >= _rate_limit_retries:
                    raise
                _attempt += 1
                _wait = 60 * _attempt
                logger.warning(
                    "Anthropic 429 rate limit — waiting %ds before retry %d/%d",
                    _wait,
                    _attempt,
                    _rate_limit_retries,
                )
                await asyncio.sleep(_wait)

        assert response is not None
        # ThinkingBlock has no .text attribute — hasattr check excludes it automatically
        text = "".join(b.text for b in response.content if hasattr(b, "text"))
        tool_calls = [
            ToolCall(id=b.id, name=b.name, input=b.input)
            for b in response.content
            if b.type == "tool_use"
        ]
        stop = "tool_use" if tool_calls else "end_turn"
        _log_usage("反復", response, tools=len(tools), model=self.model)  # 出-bs の計測
        in_tok = getattr(response.usage, "input_tokens", 0) if response.usage else 0
        out_tok = getattr(response.usage, "output_tokens", 0) if response.usage else 0
        # Return response.content (including ThinkingBlocks) so interleaved thinking
        # tokens are round-tripped correctly in multi-turn conversations.
        return (
            TurnResult(
                stop_reason=stop,
                text=text,
                tool_calls=tool_calls,
                input_tokens=in_tok,
                output_tokens=out_tok,
            ),
            response.content,
        )

    # ── キャッシュの寿命（出-i）──────────────────────────────────
    # **中身を持つのはここだけ。** `ephemeral` は保存料が無く5分で自然に消えるので、
    # `forget` は API を呼ばずに手元の鍵を落とすだけでよい。Gemini の明示キャッシュは
    # 消さないと課金が続くが、そちらは 出-g で取り下げた（安定部 1,012 トークンが
    # 最小長 1,024 に届かず、作れても保存料のほうが高い）。

    def warm_keys(self) -> "set[str]":
        """いま生きていると見ている鍵。**載せられた確認が取れたものだけ**が入る。"""
        return set(getattr(self, "_warm", {}))

    async def warm(self, key: str, stable: str) -> None:
        """安定部をキャッシュへ載せ、生かす（TTL 5分を跨がせる心拍）。

        1トークンだけ返させる。載せるのが目的で、答えは要らない。

        **載せられなくてもターンは回る。** キャッシュは速さと安さのためのもので、
        機能ではない。失敗したら鍵を覚えないので、次の心拍でやり直す。
        """
        try:
            resp = await self.client.messages.create(
                model=self.model,
                max_tokens=1,
                system=self._build_system_param((stable, "")),  # type: ignore[arg-type]
                messages=[{"role": "user", "content": "."}],
            )
        except Exception as e:  # noqa: BLE001
            logger.debug("キャッシュを温められなかった（続行する）: %s", e)
            return
        usage = getattr(resp, "usage", None)
        read = getattr(usage, "cache_read_input_tokens", 0) or 0
        write = getattr(usage, "cache_creation_input_tokens", 0) or 0
        if not getattr(self, "_warm", None):
            self._warm: dict[str, str] = {}
        self._warm[key] = stable
        logger.debug("キャッシュを温めた key=%s 読み=%d 書き=%d", key, read, write)

    async def forget(self, key: str) -> None:
        """その安定部の鍵を落とす。

        **API は呼ばない。** `ephemeral` に保存料は無く、送らなくなれば5分で自然に消える。
        """
        getattr(self, "_warm", {}).pop(key, None)

    async def aclose(self) -> None:
        """全部の鍵を落とす（終了時）。同じ理由で API は呼ばない。"""
        getattr(self, "_warm", {}).clear()

    def _complete_params(self) -> tuple[dict, int]:
        """利用の呼び出し（`complete`・`complete_with_image`）に付ける指定と、`max_tokens` に足すトークン。

        モデルごとの違いはここだけに置く（2026-11-15 本人「ア」）。

        - 思考を**切る**。指定しないと Sonnet 5 は適応的思考を働かせ、REST の層 2・4 が予算（2,000〜2,500）を
          思考で使い切り `stop=max_tokens`・本文ゼロで返った（2026-09-16 04:31 実機・環-l）。
        - Sonnet 5.5 は `disabled` を 400 で断り、代わりに `between_tools`（返事の前に考えない）を受け取る。
          `between_tools` を受け取るのは Sonnet 5.5 だけで、ほかへ送れば 400 になる（公式の文書・環-al・2026-10-17）。
        - Opus 5 系は思考を切れないので、思考の指定を送らず effort で考える量を決め、考える分のトークンを足す
          （クラスの注釈・2026-11-14 本人承認）。
        """
        if _is_opus5(self.model):
            return {"output_config": {"effort": self.complete_effort}}, self.complete_extra_tokens
        if "sonnet-5-5" in self.model:
            return {"thinking": {"type": "between_tools"}}, 0
        return {"thinking": {"type": "disabled"}}, 0

    @watch_credit
    async def complete(self, prompt: str, max_tokens: int, *, system: str | None = None) -> str:
        """Simple completion (no tools, no streaming) for utility calls."""
        try:
            logger.debug("complete() calling %s with %d chars", self.model, len(prompt))
            msgs: list = [{"role": "user", "content": prompt}]
            extra, more = (
                self._complete_params()
            )  # 思考の指定と足すトークン（モデルごと・`_complete_params`）
            max_tokens += more
            if system:
                # キャッシュの印を付ける（出-dx・2026-11-24・`_cached_system`）。
                extra["system"] = _cached_system(system)
            resp = await self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                messages=msgs,
                **extra,
            )
            _log_usage("利用", resp, model=self.model)  # 出-bs の計測
            if resp.stop_reason == "max_tokens":
                # 足した分で足りているかを家で数えるため（2026-11-14 本人承認）。
                logger.info("利用の呼び出しが上限で止まった（%s・上限 %d）", self.model, max_tokens)
            result = _text_of(resp)
            if not result:
                logger.warning(
                    "complete() empty response from %s: content=%s, stop=%s",
                    self.model,
                    [b.type for b in resp.content],  # 種類だけ（中身は LLM の文なので出さない）
                    resp.stop_reason,
                )
            return result
        except Exception as e:
            credit.note_failure(self.credit_name, e)  # 受け止めた失敗も残高切れなら知らせる（環-z）
            logger.warning("complete() failed: %s", e)
            return ""

    @watch_credit
    async def complete_with_image(
        self, prompt: str, image_b64: str, max_tokens: int = 512, *, system: str | None = None
    ) -> str:
        """Vision completion — sends base64 JPEG alongside text prompt."""
        try:
            extra, more = (
                self._complete_params()
            )  # 思考の指定と足すトークン（モデルごと・`_complete_params`）
            max_tokens += more
            if system:
                # キャッシュの印を付ける（出-dx・2026-11-24・`_cached_system`）。
                extra["system"] = _cached_system(system)
            resp = await self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                **extra,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/jpeg",
                                    "data": image_b64,
                                },
                            },
                        ],
                    }
                ],
            )
            _log_usage("写真", resp, model=self.model)  # 出-bs の計測
            if resp.stop_reason == "max_tokens":  # 上と同じ（足した分で足りているかを家で数える）
                logger.info("利用の呼び出しが上限で止まった（%s・上限 %d）", self.model, max_tokens)
            return _text_of(resp)
        except Exception as e:
            credit.note_failure(self.credit_name, e)  # 受け止めた失敗も残高切れなら知らせる（環-z）
            logger.warning("complete_with_image() failed: %s", e)
            return ""
