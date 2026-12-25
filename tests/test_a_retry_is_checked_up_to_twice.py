"""② 言い直した答えにも発話前の検査をかけ、2 回まで言い直させる。3 回とも止まったら、軽量LLM が何がうまくいかなかったかを
話す（2026-12-21・本人の決定）。

12/21 18:16、言い直しは検査しない作りだったので、言い直しが言った別のチームの順位がそのまま声になった。止めた 13 回を
主LLM に言い直させる試し（2 回ずつ）では、言い直し 1 回で 26 回中 17 回、2 回で 25 回が片づき、3 回にしても増えなかった。
言い直しが言葉を返さない・時間切れでも、止められた元の答えは話さず、同じ説明にする。説明に止められた答えの中身は載せない。
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

from familiar_agent.backends import ToolCall
from familiar_agent.backends.types import TurnResult
from familiar_agent.config import AgentConfig
from familiar_agent.core.jev_judges import MIXED_SEND_BACK
from familiar_agent.loop.event_loop import CHECK_FAILED_REASON_MIXED, MAIN_LLM_TIMED_OUT, Decision
from tests.test_act_on_decision import _ip, _turn


def _run(ip, result, *, retries=0, send_back=""):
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
                send_back=send_back,
            ),
            utterance="順位は？",
            gen=0,
        )
    )


def _stopping(ip, why="取り違え：別のもの"):
    ip._speech_check_violation = AsyncMock(return_value=(why, []))
    ip._dispatch_main_llm = MagicMock()
    ip._write_version_later = MagicMock()
    ip._checker_facts = MagicMock(return_value="事実")
    ip._user_content = lambda text, memories: text
    ip._explain_failed_check = AsyncMock(return_value="説明")


def test_twice_is_the_default():
    assert AgentConfig().speech_check_max_retries == 2


def test_a_retry_is_checked_and_sent_back_again():
    ip, _a = _ip()
    ip._agent.config.speech_check_max_retries = 2
    _stopping(ip)
    out = _run(ip, _turn(ToolCall("t", "say", {"text": "5 位"})), retries=1)
    assert out == ""
    ip._speech_check_violation.assert_awaited()
    kw = ip._dispatch_main_llm.call_args.kwargs
    assert kw["retries"] == 2 and kw["send_back"] and "original_text" not in kw
    ip._speak.assert_not_awaited()
    ip._explain_failed_check.assert_not_awaited()


def test_after_the_last_retry_the_light_llm_explains():
    ip, _a = _ip()
    ip._agent.config.speech_check_max_retries = 2
    _stopping(ip)
    out = _run(ip, _turn(ToolCall("t", "say", {"text": "5 位"})), retries=2)
    assert out == "説明"
    ip._dispatch_main_llm.assert_not_called()
    ip._speak.assert_not_awaited()  # 止められた答えは話さない
    ip._explain_failed_check.assert_awaited_once()


def test_a_retry_that_passes_is_spoken():
    """反証の側：言い直しが検査を通れば、そのまま話す。"""
    ip, _a = _ip()
    ip._speak = AsyncMock(return_value=("8 位", "発話"))
    assert _run(ip, _turn(ToolCall("t", "say", {"text": "8 位"})), retries=1) == "8 位"
    ip._speech_check_violation.assert_awaited()


def test_a_retry_without_a_say_does_not_speak_the_stopped_answer():
    ip, _a = _ip()
    _stopping(ip)
    out = _run(ip, _turn(text=""), retries=1, send_back="取り違え")
    assert out == "説明"
    ip._speak.assert_not_awaited()


def test_a_retry_that_timed_out_does_not_speak_the_stopped_answer():
    ip, _a = _ip()
    _stopping(ip)
    ip._answer_timed_out = AsyncMock(return_value="時間切れ")
    timed_out = TurnResult(stop_reason=MAIN_LLM_TIMED_OUT, text="", tool_calls=[])
    out = _run(ip, timed_out, retries=1, send_back="取り違え")
    assert out == "説明"
    ip._answer_timed_out.assert_not_awaited()


def test_the_explanation_is_written_from_the_question_and_the_reason_only():
    from familiar_agent.loop.event_loop import InformationProcessing

    ip, a = _ip()
    ip._finish = AsyncMock()
    ip._speak = AsyncMock(return_value=("確かめられなかった", "発話"))
    a._utility_backend.complete = AsyncMock(return_value="確かめられなかった")
    a._stance_context = MagicMock(return_value="")
    a.config.timeout_answer_wait_sec = 5.0
    ip._req.request_text = "順位は？"
    d = Decision(
        result=_turn(),
        memories=[],
        w_id_map={},
        verdict_view="",
        recent_frame="",
        system=(),
        effort=None,
        capped=False,
        retries=2,
        send_back=MIXED_SEND_BACK,
    )
    got = asyncio.run(InformationProcessing._explain_failed_check(ip, d, gen=0))
    assert got == "確かめられなかった"
    prompt = a._utility_backend.complete.await_args.args[0]
    assert "順位は？" in prompt and CHECK_FAILED_REASON_MIXED in prompt
    assert (
        "取り違え：" not in prompt
    )  # 止めた理由の文はそのまま渡さない（決まりの名前や道具の名前が声になりうる）


def test_a_rule_reason_is_told_in_family_words():
    from familiar_agent.loop.event_loop import CHECK_FAILED_REASON_OTHER, InformationProcessing

    ip, a = _ip()
    ip._finish = AsyncMock()
    a._utility_backend.complete = AsyncMock(return_value="確かめられなかった")
    a._stance_context = MagicMock(return_value="")
    a.config.timeout_answer_wait_sec = 5.0
    d = Decision(
        result=_turn(),
        memories=[],
        w_id_map={},
        verdict_view="",
        recent_frame="",
        system=(),
        effort=None,
        capped=False,
        retries=2,
        send_back="決まり no-invented-knowledge：調べれば分かることは search_deferred で確かめてから話す",
    )
    asyncio.run(InformationProcessing._explain_failed_check(ip, d, gen=0))
    prompt = a._utility_backend.complete.await_args.args[0]
    assert CHECK_FAILED_REASON_OTHER in prompt
    assert "no-invented-knowledge" not in prompt and "search_deferred" not in prompt


def test_when_the_light_llm_cannot_write_a_fixed_line_is_said():
    from familiar_agent.loop.event_loop import (
        CHECK_FAILED_WORDS,
        LOOK_AGAIN_TEXT,
        InformationProcessing,
    )

    ip, a = _ip()
    ip._finish = AsyncMock()
    a._utility_backend.complete = AsyncMock(side_effect=RuntimeError("x"))
    a._stance_context = MagicMock(return_value="")
    a.config.timeout_answer_wait_sec = 5.0
    d = Decision(
        result=_turn(),
        memories=[],
        w_id_map={},
        verdict_view="",
        recent_frame="",
        system=(),
        effort=None,
        capped=False,
        retries=2,
        send_back="取り違え",
    )
    asyncio.run(InformationProcessing._explain_failed_check(ip, d, gen=0))
    assert ip._speak.await_args.args[0] == CHECK_FAILED_WORDS + LOOK_AGAIN_TEXT
