"""どのバックエンドも使う下請け（出-d-は）。

一時的な失敗の見分けと再試行、思考の深さを指定できるモデルの判定、道具の説明を
プロンプトへ畳む処理、返答から道具の呼び出しを読む処理、思考タグの濾し器。

**アンダースコアの名前のままにしてある。** テストが直接使っており（`_supports_adaptive_
thinking` は16箇所、`_retry_transient` と `_is_transient_error` は8箇所）、改名は
別の作業になる。
"""

from __future__ import annotations

from typing import Any

import asyncio
import json
import logging
import re
import uuid

from .types import ToolCall

logger = logging.getLogger(__name__)


_TOOLS_PROMPT_HEADER = """\

---
[USING TOOLS]
You MUST use tools by outputting a <tool_call> block. This is the ONLY way to take actions.

RULE: When you want to use a tool, output EXACTLY this pattern and nothing after it:
<tool_call>{{"name": "...", "input": {{...}}}}</tool_call>

Then STOP. Do not write anything after the closing tag. The result will be given to you next.

CONCRETE EXAMPLES:
{examples}

Available tools:
{tools_desc}
[/USING TOOLS]
"""


_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


_TRANSIENT_MARKERS = ("503", "unavailable", "429", "resource_exhausted", "high demand")


def _codes(exc: BaseException) -> "tuple[object, object]":
    """例外の `code` と `status_code` の両方。OpenAI 互換の SDK は `code` に文を、`status_code` に番号を入れるので、
    片方だけ読むと番号を見落とす（出-es 第 10 段の 4・`core/credit.is_credit_exhausted` と同じ読み方）。
    片方が dict など、ハッシュできない値でも落ちないよう、集合でなく組で返す。
    """
    return (getattr(exc, "code", None), getattr(exc, "status_code", None))


def _is_transient_error(exc: BaseException) -> bool:
    """一時的（再試行で回復しうる）エラーか。恒久エラー（400/401 等）は False。

    **残高切れは一時的ではない**（環-z・2026-10-05）。Gemini の 402 は `resource_exhausted` を含むので、以前は
    やり直していた（1 回の依頼で 3 回叩いた）。見分けは `core/credit.is_credit_exhausted`。
    """
    from ..core.credit import is_credit_exhausted, is_limit_reached

    if is_credit_exhausted(exc) or is_limit_reached(
        exc
    ):  # 上限も、戻る日まで戻らない（2026-12-21）
        return False
    # 502 は中継の一時的な失敗で、送り直せば通りうる（出-es 第 13 段）。500 は送った文が長すぎるときにも返り（送り直しても
    # 同じ）、504 は向こうが長く待って切ったあとに返るので、やり直すと待ちが数倍に延びる（見直しの指摘）。どちらもやり直さない。
    if any(c in (429, 502, 503) for c in _codes(exc)):
        return True
    s = str(exc).lower()
    return any(m in s for m in _TRANSIENT_MARKERS)


def _with_system(prompt: str, system: str | None) -> list[Any]:
    """OpenAI 互換の `messages` を組む。システム文があれば先頭へ置く（出-e）。

    返りを `list[Any]` にしてあるのは、SDK が要求する `ChatCompletionMessageParam` の
    合併型へ素の dict が代入できないためである（実行時には受け付ける）。
    """
    msgs: list[Any] = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    return msgs


_INVALID_ARGUMENT_MARKERS = ("invalid_argument", "invalid_request_error")


def _is_invalid_argument(exc: BaseException) -> bool:
    """送ったものの形が受け付けられなかった（400）か。

    同じものを送り直しても直らないので、再試行の合図ではなく、**別の送り方へ進む**
    合図に使う。`_is_transient_error` とは排他である（400 は一時的ではない）。
    """
    if 400 in _codes(exc):
        return True
    s = str(exc).lower()
    return any(m in s for m in _INVALID_ARGUMENT_MARKERS)


def watch_credit(method):
    """担い手の口を包み、残高切れの「知らせたい」を立てる・消す（環-z・2026-10-05）。

    例外が外へ出れば `note_failure`（残高切れなら立つ）。出なければ、中で失敗を受け止めていない（`note_failure` が
    呼ばれていない）ときだけ `note_success`（通った＝回復）。担い手の名前は `self.credit_name`。
    """
    import functools

    from ..core import credit

    @functools.wraps(method)
    async def wrapper(self, *args, **kwargs):
        name = str(getattr(self, "credit_name", "") or "")
        token = credit.failed_in_call.set(False)
        try:
            try:
                result = await method(self, *args, **kwargs)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                credit.note_failure(name, e)
                raise
            if name and not credit.failed_in_call.get():
                credit.note_success(name)
            return result
        finally:
            credit.failed_in_call.reset(token)

    wrapper._watches_credit = True  # type: ignore[attr-defined]
    return wrapper


async def _retry_transient(fn, *, attempts: int, base_sec: float, label: str):
    """`fn`（async・無引数）を一時的エラーで指数バックオフ再試行する。恒久エラーは即送出。"""
    for i in range(attempts):
        try:
            return await fn()
        except Exception as e:  # noqa: BLE001
            if not _is_transient_error(e) or i == attempts - 1:
                raise
            delay = base_sec * (2**i)
            # 誤りの文は送った言葉を引用しうるので、warning には型と番号だけ（ログの決まり）。文は debug。
            logger.warning(
                "%s transient error (retry %d/%d in %.1fs): %s %s",
                label,
                i + 1,
                attempts - 1,
                delay,
                type(e).__name__,
                [c for c in _codes(e) if isinstance(c, int)],
            )
            logger.debug("%s transient error の文: %s", label, e)
            if delay > 0:
                await asyncio.sleep(delay)


# 実 API で確かめた（2026-09-12・出-k-い）：4.6 と 5 系は `thinking: adaptive` を受け、
# `claude-sonnet-4-5` と `claude-haiku-4-5` は 400（"adaptive thinking is not supported"）。
# 以前の "sonnet-4" 前方一致は 4.5 も当ててしまい、主LLM を 4.5 にすると毎回 400 になった。
_ADAPTIVE_THINKING_MODELS = ("sonnet-4-6", "opus-4-6", "sonnet-5", "opus-5")


def _supports_adaptive_thinking(model: str) -> bool:
    """Return True if the model supports adaptive thinking (Sonnet/Opus 4.6 and the 5 family)."""
    return any(m in model for m in _ADAPTIVE_THINKING_MODELS)


def _build_tools_system(system: str, tools: list[dict]) -> str:
    """Append tool descriptions + usage instructions to a system prompt."""
    if not tools:
        return system

    desc_lines = []
    example_lines = []
    for t in tools:
        props = t.get("input_schema", {}).get("properties", {})
        required = t.get("input_schema", {}).get("required", [])
        desc_lines.append(f"- {t['name']}: {t['description']}")

        example_input: dict = {}
        for k in required:
            prop = props.get(k, {})
            ptype = prop.get("type", "string")
            enum = prop.get("enum")
            if enum:
                example_input[k] = enum[0]
            elif ptype == "integer":
                example_input[k] = prop.get("default", 30)
            else:
                example_input[k] = f"<{k}>"
        example_json = json.dumps({"name": t["name"], "input": example_input}, ensure_ascii=False)
        example_lines.append(f"<tool_call>{example_json}</tool_call>")

    tools_desc = "\n".join(desc_lines)
    examples = "\n".join(example_lines)
    return system + _TOOLS_PROMPT_HEADER.format(tools_desc=tools_desc, examples=examples)


def _parse_tool_calls_from_text(text: str) -> list[ToolCall]:
    """Extract <tool_call> JSON blocks from model output."""
    tool_calls = []
    for match in _TOOL_CALL_RE.finditer(text):
        try:
            data = json.loads(match.group(1).strip())
            tool_calls.append(
                ToolCall(
                    id=f"call_{uuid.uuid4().hex[:8]}",
                    name=data["name"],
                    input=data.get("input", {}),
                )
            )
        except (json.JSONDecodeError, KeyError):
            logger.warning("Failed to parse tool_call: %s", match.group(1))
    return tool_calls


class _ThinkingTagFilter:
    """Strips <thinking>...</thinking> blocks from streamed Gemini text chunks.

    Maintains state across calls so tags split across chunk boundaries are
    handled correctly.  Also suppresses parts where part.thought is True
    (structured thinking API).
    """

    _OPEN = "<thinking>"
    _CLOSE = "</thinking>"

    def __init__(self) -> None:
        self._in_thinking = False
        self._buf = ""  # lookahead buffer for partial opening tags

    def feed(self, chunk: str) -> str:
        """Return the portion of *chunk* that should be emitted to the user."""
        self._buf += chunk
        out: list[str] = []
        while True:
            if not self._in_thinking:
                idx = self._buf.find(self._OPEN)
                if idx == -1:
                    # No opening tag in buffer — safe to emit all except a
                    # possible partial tag fragment at the tail.
                    tail = len(self._OPEN) - 1
                    if len(self._buf) > tail:
                        out.append(self._buf[:-tail])
                        self._buf = self._buf[-tail:]
                    break
                out.append(self._buf[:idx])
                self._buf = self._buf[idx + len(self._OPEN) :]
                self._in_thinking = True
            else:
                idx = self._buf.find(self._CLOSE)
                if idx == -1:
                    break  # still inside block — buffer everything
                self._buf = self._buf[idx + len(self._CLOSE) :]
                self._in_thinking = False
        return "".join(out)

    def flush(self) -> str:
        """Return any remaining buffered non-thinking text after streaming ends."""
        if self._in_thinking:
            return ""  # unclosed tag — discard
        result = self._buf
        self._buf = ""
        return result
