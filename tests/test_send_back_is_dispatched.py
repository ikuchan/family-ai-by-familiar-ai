"""発話前の検査の差し戻しも投げっぱなしにする（環-h・段は-2）。

`_act_on_decision` の中に、ループ最後の同期 `stream_turn` が残っていた——発話前の検査が
違反を捕まえたときだけ、主LLM を `await` で呼び直す箇所である。

そこだけ同期だと、言い直しのあいだ（`effort` 次第で数秒〜10秒）**打ち切りが効かず**、
情動・機器のキューがそのぶん待たされる。`Decision` が `system`・`effort` を運んでいたのも、
この差し戻しのためだけだった。

投げっぱなしにすると、**出す反復が2回起きる**。

| 出す反復 | `retries` | やること |
|---|---|---|
| 1回目 | False | say を拾う → 申告 → 発話前の検査 → **違反なら投げて閉じない** |
| 2回目 | True | **検査しない**（1回だけ）→ 話して閉じる |

判定（軽量LLM）・規則・「1回だけ」の決まりは変えない。変えるのは送り方だけである。
"""

from __future__ import annotations

import asyncio
import inspect
from unittest.mock import AsyncMock, MagicMock

from familiar_agent.backends import ToolCall
from familiar_agent.backends.types import TurnResult
from familiar_agent.loop.event_loop import Decision, InformationProcessing
from familiar_agent.loop.request import Request

_VIOLATION = "見ていないのに見たと言っている"


def _ip():
    ip = InformationProcessing.__new__(InformationProcessing)
    # `__new__` は `__init__` を通らないので、求めの器は自分で置く（に-5-に-1）。
    ip._req = Request()
    ip._request_generation = 0
    ip._req.cue = "手がかり"
    ip._req.request_id = "req-1"
    ip._req.lookups = []
    ip._background_tasks = set()
    ip._triggers = asyncio.Queue()
    ip._start_lookup = MagicMock()
    ip._speech_check_violation = AsyncMock(return_value=(None, []))
    ip._speak = AsyncMock(return_value=("直した", "発話"))
    ip._finish = AsyncMock()
    ip._emit = MagicMock()
    ip._tools = MagicMock(return_value=[])
    ip._write_version = AsyncMock(return_value="ver-1")
    ip._dispatch_main_llm = MagicMock()
    a = MagicMock()
    a.backend.stream_turn = AsyncMock()
    a.backend.make_user_message = MagicMock(side_effect=lambda t: {"role": "user", "content": t})
    a.config.max_tokens = 1000
    ip._agent = a
    return ip, a


def _say(text="そこに本があるね", **extra):
    return TurnResult(
        stop_reason="tool_use", text="", tool_calls=[ToolCall("t", "say", {"text": text, **extra})]
    )


def _run(ip, result, *, retries=0, gen=0):
    return asyncio.run(
        ip._act_on_decision(
            Decision(
                result=result,
                memories=[],
                w_id_map={},
                verdict_view="__self__",
                recent_frame="",
                system=("安定", "可変"),
                effort="high",
                capped=False,
                retries=retries,
            ),
            utterance="そこに何がある？",
            gen=gen,
        )
    )


# ── 1. 投げて閉じない ──────────────────────────────────────────────────────


def test_a_violation_is_dispatched_and_the_turn_stays_open():
    """違反なら投げて閉じる**前に**返る。話してしまえば、求めに答えが2件書かれる。"""
    ip, _a = _ip()
    ip._speech_check_violation = AsyncMock(return_value=(_VIOLATION, []))
    assert _run(ip, _say()) == ""
    ip._speak.assert_not_awaited()
    ip._finish.assert_not_awaited()
    ip._dispatch_main_llm.assert_called_once()


def test_the_send_back_does_not_wait_for_the_main_llm():
    """同期の `stream_turn` は残っていない（ここが 段は-2 の目的）。"""
    ip, a = _ip()
    ip._speech_check_violation = AsyncMock(return_value=(_VIOLATION, []))
    _run(ip, _say())
    a.backend.stream_turn.assert_not_awaited()


# ── 2. 何を運ぶか ──────────────────────────────────────────────────────────


def test_the_send_back_carries_the_count_and_the_reason_but_not_the_stopped_answer():
    ip, _a = _ip()
    ip._speech_check_violation = AsyncMock(return_value=(_VIOLATION, []))
    _run(ip, _say("そこに本があるね"))
    kw = ip._dispatch_main_llm.call_args.kwargs
    assert kw["retries"] == 1
    assert kw["send_back"] == _VIOLATION and "original_text" not in kw


def test_the_send_back_message_names_the_violation():
    ip, _a = _ip()
    ip._speech_check_violation = AsyncMock(return_value=(_VIOLATION, []))
    _run(ip, _say())
    sent = ip._dispatch_main_llm.call_args.kwargs["messages"][0]["content"]
    assert "[SELF-CHECK]" in sent
    assert "そこに本があるね" in sent
    assert _VIOLATION in sent


def test_the_send_back_carries_the_facts_to_rewrite_from():
    """言い直しに根拠を添える（出-n・2026-09-13）。

    違反の一文だけ渡すと、2 度目は検査されないまま別の捏造が出た（16:32「東京は晴れ 30℃」）。
    使ってよい事実（届いた結果・申告した記憶）と「事実に無いことは言わない」を明示する。
    """
    ip, _a = _ip()
    ip._speech_check_violation = AsyncMock(return_value=(_VIOLATION, []))
    ip._checker_facts = MagicMock(
        return_value="[この反復で分かっていること]\n…雨のち曇 · 最高 · 25 ℃"
    )
    _run(ip, _say())
    sent = ip._dispatch_main_llm.call_args.kwargs["messages"][0]["content"]
    assert "使ってよい事実" in sent and "雨のち曇 · 最高 · 25 ℃" in sent
    assert "事実に無いことは言わない" in sent


def test_the_send_back_writes_a_version():
    """投げた事実は版に載る（`N番：考えている`）。載らないと求めの状態が飛ぶ。"""
    ip, _a = _ip()
    ip._speech_check_violation = AsyncMock(return_value=(_VIOLATION, []))
    ip._write_version_later = MagicMock()  # type: ignore[method-assign]
    _run(ip, _say())
    # 投げ直したあとの版は裏で書く（出-bz-ろ）。書き終わりを待つものが無い。
    ip._write_version_later.assert_called_once()


# ── 3. 言い直しは検査しない（1回だけ）──────────────────────────────────────


def test_the_reworded_answer_is_checked_again():
    """言い直しも検査する（2026-12-21・本人の決定。それまでは検査しなかった）。通れば話す。"""
    ip, _a = _ip()
    _run(ip, _say("直した"), retries=1)
    ip._speech_check_violation.assert_awaited()
    ip._speak.assert_awaited_once_with("直した")


# ── 4. 言い直しが say を返さなかったら、止められた元の答えは話さず、うまくいかなかったことを話す ──


def test_a_reworded_answer_without_say_does_not_speak_the_stopped_answer():
    """2026-12-21・本人の決定。それまでは元の応答で出していた。"""
    ip, _a = _ip()
    ip._explain_failed_check = AsyncMock(return_value="説明")
    _run(
        ip,
        TurnResult(stop_reason="end_turn", text="うまく言えない", tool_calls=[]),
        retries=1,
    )
    ip._explain_failed_check.assert_awaited_once()
    ip._speak.assert_not_awaited()


# ── 5. 言い直しに渡す道具は say だけ ───────────────────────────────────────


def test_the_reword_is_given_only_say():
    """言い直しは答え直すためのもので、調べ直すためのものではない。

    上限（`capped`）と同じ結論になるが、**理由が違う**ので1つの名前へまとめない。
    """
    src = inspect.getsource(InformationProcessing._run_main_llm)
    assert "capped or retries > 0" in src


# ── 6. 言い直しも「考えた回数」に数える ───────────────────────────────────


def test_the_send_back_goes_through_the_same_door():
    """普段の呼び出しと**同じ口**（`_dispatch_main_llm`）から投げる。

    その口が `_lookups` へ `action="主LLM"` として積むので、言い直しも**考えた回数に
    数えられる**（2026-09-09 の決定）。別の口を作れば数えないことになる。
    """
    src = inspect.getsource(InformationProcessing._act_on_decision)
    assert "self._dispatch_main_llm(" in src
    assert "stream_turn(" not in src, "同期の呼び出しが残っている"


# ── 7. 言い直しの最中でも打ち切れる（段は-2 の目的）────────────────────────


def test_a_reword_of_an_aborted_request_is_dropped():
    ip, _a = _ip()
    ip._request_generation = 3  # 待っているあいだに話しかけられた
    assert _run(ip, _say("直した"), retries=1, gen=1) == ""
    ip._speak.assert_not_awaited()
    ip._finish.assert_not_awaited()
