"""調べながら話す 段 2：途中のひとことのあとの合間に届いた家族の反応に、主LLM を呼ばずにすぐ応じる（環-bd）。

本人の決定（2026-12-06）：いつもすぐ応じ、主LLM ではなく軽いもので反応する。Jev が「軽く返す・調べものを止める・調べ直す・
黙って待つ」から選び、声にする文と調べ直す問いは軽量LLM が書く。合間はひとことのあとだけ（最初の答えまではいまのまま
聞かない）。受ける声は窓の決まりのまま。
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from familiar_agent.core import jev_judges
from familiar_agent.loop.event_loop import InformationProcessing, Trigger
from familiar_agent.loop.request import Lookup, Request


def _answer(pick: str, conf: float = 0.9):
    return SimpleNamespace(ok=True, answers={"react": {"choice": pick, "confidence": conf}})


def _judge(answer):
    client = MagicMock(available=True)
    client.ask = AsyncMock(return_value=answer)
    return asyncio.run(
        jev_judges.judge_reaction(
            client,
            asked="試合の結果は？",
            said="0 対 3 で負けたみたい。",
            reaction="もういいよ",
            min_conf=0.6,
        )
    )


def test_jev_picks_one_of_four():
    assert _judge(_answer("stop")) == jev_judges.REACT_STOP
    assert _judge(_answer("light")) == jev_judges.REACT_LIGHT
    assert _judge(_answer("research")) == jev_judges.REACT_RESEARCH
    assert _judge(_answer("wait")) == jev_judges.REACT_WAIT


def test_an_unsure_or_missing_answer_waits():
    """**反証の側**：迷った・答えが無いときは、害の小さい「黙って待つ」（言い足しとして返りを待つ）へ倒す。"""
    assert _judge(_answer("stop", conf=0.3)) == jev_judges.REACT_WAIT
    assert _judge(None) == jev_judges.REACT_WAIT


def _ip(kind: str, reply: str = "言う：うん、もう少しで分かるよ"):
    ip = InformationProcessing.__new__(InformationProcessing)
    ip._req = Request()
    ip._req.utterance = "試合の結果は？"
    ip._req.said_on_the_way = ["0 対 3 で負けたみたい。もう少し調べるね。"]
    ip._req.lookups = [
        Lookup(1, "search_deferred", "試合の結果", 0, result="結果"),
        Lookup(2, "search_deferred", "詳しく", 0),
    ]
    ip._request_generation = 0
    ip._attach_to_request = AsyncMock()
    ip._speech_check_violation = AsyncMock(return_value=(None, None))
    ip._speak = AsyncMock(return_value=("ひとこと", "発話"))
    ip._record_said = AsyncMock()
    ip._to_state = AsyncMock()
    ip._finish = AsyncMock()
    ip._start_lookup = MagicMock()
    ip._ledger = MagicMock()
    ip._me = lambda: "パジュ"
    a = MagicMock()
    a.config.jev_confidence_min = 0.6
    a._utility_backend.complete = AsyncMock(return_value=reply)
    a._stance_context = MagicMock(return_value="")
    ip._agent = a
    ip._judge_reaction = AsyncMock(return_value=kind)
    return ip


def _react(ip):
    asyncio.run(ip._react_in_gap(Trigger(kind="会話入力", query="へえ", source="voice")))


def test_every_reaction_is_kept_as_an_addition():
    """どの動作でも、反応は言い足しとして求めに残す（返りが届いたとき主LLM が W で読める）。"""
    for kind in (
        jev_judges.REACT_WAIT,
        jev_judges.REACT_LIGHT,
        jev_judges.REACT_STOP,
        jev_judges.REACT_RESEARCH,
    ):
        ip = _ip(kind, reply="言う：ひとこと\n調べる：試合 結果 今日")
        _react(ip)
        ip._attach_to_request.assert_awaited_once()


def test_waiting_says_nothing():
    """**反証の側**：黙って待つなら、声も軽量LLM も使わない。"""
    ip = _ip(jev_judges.REACT_WAIT)
    _react(ip)
    ip._speak.assert_not_awaited()
    ip._agent._utility_backend.complete.assert_not_awaited()


def test_a_light_reply_is_spoken_and_the_search_goes_on():
    ip = _ip(jev_judges.REACT_LIGHT)
    _react(ip)
    assert ip._speak.await_args.args[0] == "うん、もう少しで分かるよ"
    ip._record_said.assert_awaited_once()
    assert [c.args[0] for c in ip._to_state.await_args_list] == ["looking_resumed"]
    ip._finish.assert_not_awaited()
    assert len(ip._req.lookups) == 2  # 調べものは続く


def test_stop_says_so_and_closes_the_request():
    ip = _ip(jev_judges.REACT_STOP, reply="言う：分かった、やめておくね")
    _react(ip)
    assert ip._speak.await_args.args[0] == "分かった、やめておくね"
    ip._finish.assert_awaited_once()
    assert ip._finish.await_args.args[2] == "発話"


def test_research_replaces_the_search_in_flight_and_asks_anew():
    ip = _ip(
        jev_judges.REACT_RESEARCH, reply="言う：今日の試合だね、調べ直すね\n調べる：試合 結果 今日"
    )
    _react(ip)
    # 飛んでいた 2 番は器を残して閉じる（数と番号を保つ・届いた返りは台帳から外れて捨てる）
    assert [lk.index for lk in ip._req.lookups] == [1, 2]
    assert not ip._req.lookups[1].in_flight
    ip._ledger.close_request.assert_called_once()
    _utt, tool_input = ip._start_lookup.call_args.args
    assert tool_input["query"] == "試合 結果 今日"
    assert ip._start_lookup.call_args.kwargs["action"] == "search_deferred"
    assert ip._speak.await_args.args[0] == "今日の試合だね、調べ直すね"


def test_research_without_a_query_just_waits():
    """**反証の側**：軽量LLM が問いを書けなければ、調べものを外さずに待つ。"""
    ip = _ip(jev_judges.REACT_RESEARCH, reply="言う：調べ直すね")
    _react(ip)
    assert ip._req.lookups[1].in_flight
    ip._start_lookup.assert_not_called()


def test_only_words_after_a_remark_get_a_reaction():
    """合間はひとことのあとだけ。まだ何も言っていない求めでは、いままでどおり言い足しにするだけ。"""
    ip = _ip(jev_judges.REACT_LIGHT)
    ip._react_in_gap = AsyncMock()
    t = Trigger(kind="会話入力", query="へえ", source="voice")
    asyncio.run(ip._join_request(t))
    ip._react_in_gap.assert_awaited_once()
    ip._req.said_on_the_way = []
    ip._react_in_gap.reset_mock()
    asyncio.run(ip._join_request(t))
    ip._react_in_gap.assert_not_awaited()
    assert ip._attach_to_request.await_count == 1


def test_the_ear_stays_open_between_words():
    """段 2：途中のひとことを話し終えたあと、続きの返りを待つあいだも耳は聞いている（段 1 では閉じていた）。"""
    from tests.test_paju_state import _ids, _run as _fire

    sm = _fire("request_opened", "decide_began", "speech_began", "speech_ended", "looking_resumed")
    assert not sm.is_deaf() and {"thinking", "awaiting"} <= _ids(sm)


def test_stop_closes_even_when_nothing_could_be_said():
    """**反証の側**（見直しの指摘）：ひとことを書けなくても、止めてと言われた調べものは止めて閉じる。"""
    ip = _ip(jev_judges.REACT_STOP, reply="")
    _react(ip)
    ip._speak.assert_not_awaited()
    ip._finish.assert_awaited_once()
    assert ip._finish.await_args.args[2] == "沈黙"


def test_a_gap_reply_goes_through_the_speech_check():
    """**反証の側**（見直しの指摘）：合間のひとことも発話前の検査に通し、止められたら言わない。"""
    ip = _ip(jev_judges.REACT_LIGHT, reply="言う：3 対 0 で勝ったよ")
    ip._speech_check_violation = AsyncMock(
        return_value=("知らないことを知っているふりをしない", None)
    )
    _react(ip)
    ip._speak.assert_not_awaited()
    assert [c.args[0] for c in ip._to_state.await_args_list] == ["looking_resumed"]


def test_no_research_without_a_search_to_replace():
    """**反証の側**（見直しの指摘）：置き換える調べものが飛んでいなければ、調べ直さない（上限を超えない）。"""
    ip = _ip(jev_judges.REACT_RESEARCH, reply="言う：調べ直すね\n調べる：試合 結果 今日")
    ip._req.lookups[1].result = "届いた"
    _react(ip)
    ip._start_lookup.assert_not_called()


def test_no_gap_while_the_main_llm_is_thinking():
    """**反証の側**（見直しの指摘）：主LLM が考えているあいだの言葉は、言い足しにして主LLM が読む（合間の判定はしない）。"""
    ip = _ip(jev_judges.REACT_LIGHT)
    ip._react_in_gap = AsyncMock()
    ip._req.lookups.append(Lookup(3, "主LLM", "", 0))
    asyncio.run(ip._join_request(Trigger(kind="会話入力", query="へえ", source="voice")))
    ip._react_in_gap.assert_not_awaited()
    ip._attach_to_request.assert_awaited_once()


def test_a_light_reply_is_heard_but_a_stop_reply_is_not():
    """環-bd 段 3：軽い返事は聞く声（`hear=True`）。**反証の側**：止めて閉じる返事は聞かない（求めはすぐ閉じる）。"""
    ip = _ip(jev_judges.REACT_LIGHT)
    ip._req.trigger_kind = "発話"
    asyncio.run(ip._react_in_gap(Trigger(kind="会話入力", query="ふうん", source="voice")))
    assert ip._speak.await_args.kwargs["hear"] is True
    ip = _ip(jev_judges.REACT_STOP, reply="言う：わかった、やめるね")
    ip._req.trigger_kind = "発話"
    asyncio.run(ip._react_in_gap(Trigger(kind="会話入力", query="もういいよ", source="voice")))
    assert ip._speak.await_args.kwargs["hear"] is False
