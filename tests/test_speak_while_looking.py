"""調べながら話す 段 1：調べものの返りが届いたあとに主LLM がもっと調べると決めたら、一緒に書いたひとことを声にする（環-bd）。

12/02〜12/06 に 2〜3 回続けて調べた返事は声まで 15〜26 秒かかり、そのあいだ家族に聞こえたのは考える声と電子音だけだった。
調べものと一緒のひとことは声にしていなかった（出-aq 段 7）。本人の決定（2026-12-06）：1 つ調べたら、分かったところまでを
話し始める。食い違えば言い直す。続けて調べる回数の上限はいまのまま。聞き方はいまのまま（段 1）。
"""

from __future__ import annotations

import inspect
from unittest.mock import AsyncMock

from familiar_agent.backends import ToolCall
from familiar_agent.loop import prompt
from familiar_agent.loop.event_loop import InformationProcessing
from familiar_agent.loop.request import Lookup
from tests.test_act_on_decision import _ip as _base_ip
from tests.test_act_on_decision import _run, _turn


def _ip():
    ip, a = _base_ip()
    ip._req_device = lambda: ""
    ip._never_speaks = lambda: False
    ip._delivery_block_reason = lambda: ""
    ip._to_state = AsyncMock()
    return ip, a


SO_FAR = "昨日の試合は 0 対 3 で負けたみたい。もう少し調べるね。"


def _with(*, returned: bool, violation=None):
    ip, a = _ip()
    ip._speech_check_violation = AsyncMock(return_value=(violation, None))
    ip._record_said = AsyncMock()
    if returned:
        ip._req.lookups.append(Lookup(0, "search_deferred", "試合の結果", 0, result="結果の文"))
    _run(
        ip,
        _turn(
            ToolCall("s", "say", {"text": SO_FAR}),
            ToolCall("q", "search_deferred", {"query": "試合の結果 詳しく"}),
        ),
    )
    return ip


def test_after_a_return_the_words_so_far_are_spoken_and_the_search_goes_on():
    ip = _with(returned=True)
    ip._speak.assert_awaited_once()
    assert ip._speak.await_args.args[0] == SO_FAR
    ip._record_said.assert_awaited_once()  # 答えの記録と窓の会話に足す（次の反復の W に載る）
    ip._start_lookup.assert_called_once()  # 続けて調べる
    ip._finish.assert_not_awaited()  # 求めは閉じない


def test_before_any_return_the_words_stay_unspoken():
    """**反証の側**：まだ何も返っていないとき（最初の調べもの）のひとことは、いままでどおり声にしない。"""
    ip = _with(returned=False)
    ip._speak.assert_not_awaited()
    ip._start_lookup.assert_called_once()


def test_a_return_from_the_main_llm_itself_does_not_count():
    """**反証の側**：主LLM の返り（決定）や、失敗した調べものは「分かったこと」にならない。"""
    ip, _a = _ip()
    ip._speech_check_violation = AsyncMock(return_value=(None, None))
    ip._req.lookups.append(
        Lookup(0, "search_deferred", "x", 0, result="道具が使えず失敗した", failed=True)
    )
    ip._req.lookups.append(Lookup(1, "recall", "x", 0, result="思い出した"))
    _run(
        ip,
        _turn(
            ToolCall("s", "say", {"text": SO_FAR}), ToolCall("q", "search_deferred", {"query": "y"})
        ),
    )
    ip._speak.assert_not_awaited()


def test_words_that_break_a_rule_are_dropped_and_the_search_goes_on():
    """**反証の側**：発話前の検査が止めたら声にしない。言い直しは投げず、調べものは続ける。"""
    ip = _with(returned=True, violation="知らないことを知っているふりをしない")
    ip._speak.assert_not_awaited()
    ip._start_lookup.assert_called_once()
    ip._agent.backend.stream_turn.assert_not_called()


def test_the_main_llm_is_told_to_say_what_it_knows_so_far():
    text = prompt.rules_section()
    assert "speak-while-looking" in text
    assert "もう少し調べるね" in text and "言い直す" in text


def test_the_spoken_answer_is_recorded_in_one_place():
    """答えの記録と窓の会話への足し方は、閉じるとき（`_finish`）と途中の声（`_say_on_the_way`）で 1 か所（`_record_said`）。"""
    assert "self._record_said(" in inspect.getsource(InformationProcessing._finish)
    assert "self._record_said(" in inspect.getsource(InformationProcessing._say_on_the_way)


def test_after_the_words_the_head_waits_and_the_ear_is_closed_again():
    """段 1 は聞き方を変えない（見直しの指摘）。話し終えると耳は聞くへ戻るので、続きの返りを待つあいだはまた閉じる。"""
    from tests.test_paju_state import _ids, _run as _fire

    sm = _fire("request_opened", "decide_began", "speech_began", "speech_ended")
    assert not sm.is_deaf()  # 話し終えた直後（書き留めている）
    sm = _fire("request_opened", "decide_began", "speech_began", "speech_ended", "looking_resumed")
    assert sm.is_deaf() and {"thinking", "awaiting"} <= _ids(sm)


def test_the_words_send_the_state_back_to_looking():
    ip = _with(returned=True)
    states = [c.args[0] for c in ip._to_state.await_args_list]
    assert states == ["looking_resumed"]


def test_words_cut_off_by_a_new_request_are_not_put_into_it():
    """**反証の側**（見直しの指摘）：話しているあいだに打ち切られたら、前の求めのひとことを次の求めに入れない。"""
    ip, _a = _ip()
    ip._speech_check_violation = AsyncMock(return_value=(None, None))
    ip._record_said = AsyncMock()
    ip._req.lookups.append(Lookup(0, "search_deferred", "x", 0, result="結果の文"))

    async def _speak(text):
        ip._request_generation += 1  # 声のあいだに次の求めが始まった
        return text, "発話"

    ip._speak = _speak
    _run(
        ip,
        _turn(
            ToolCall("s", "say", {"text": SO_FAR}), ToolCall("q", "search_deferred", {"query": "y"})
        ),
    )
    assert ip._record_said.await_args.kwargs["aborted"] is True
    ip._to_state.assert_not_awaited()


def test_a_device_request_gets_no_words_on_the_way():
    """**反証の側**（見直しの指摘）：端末は最初の say を答えとして受けるので、端末の求めでは途中のひとことを言わない。"""
    ip, _a = _ip()
    ip._req_device = lambda: "tablet"
    ip._speech_check_violation = AsyncMock(return_value=(None, None))
    ip._req.lookups.append(Lookup(0, "search_deferred", "x", 0, result="結果の文"))
    _run(
        ip,
        _turn(
            ToolCall("s", "say", {"text": SO_FAR}), ToolCall("q", "search_deferred", {"query": "y"})
        ),
    )
    ip._speak.assert_not_awaited()
