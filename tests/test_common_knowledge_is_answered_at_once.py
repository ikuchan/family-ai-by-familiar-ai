"""だれでも知っていて変わらないことは、調べずに軽く返す（知-ch・2027-01-01 本人「判定基準を精緻に調整できるなら」）。

調停がネットで調べると決めたときだけ、問いだけを渡して Jev に聞く。線（0.80）に届かない・聞けない・調べてと頼まれた・
聞き直しのときは、いままでどおり調べる。
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from familiar_agent.backends import ToolCall
from familiar_agent.backends.jev import JevAnswer
from familiar_agent.config import AgentConfig
from familiar_agent.core.utterance_meaning import fanout_questions
from familiar_agent.loop.event_loop import Decision, InformationProcessing

from tests._arbiter_fakes import decide, writer_says
from tests.test_act_on_decision import _ip, _turn


def _a(choice: str) -> dict:
    return {"choice": choice, "confidence": 0.9, "probabilities": {choice: 0.9}}


def _jev(common: "float | None", *, action: str = "search_deferred", reask=0.0, follows=0.0):
    """調停の問いと、だれでも知っていることかの問いに、分けて答える偽の Jev。None は聞けなかった。"""

    async def ask(state, questions):
        if "common_knowledge" in questions:
            if common is None:
                return JevAnswer(ok=False, answers={}, error="時間切れ")
            p = {"common": common, "detail": 1 - common}
            got = {"common_knowledge": {"probabilities": p}, "follows": {"noul": follows}}
            return JevAnswer(ok=True, answers=got)
        answers = {"meaning": _a("research"), "action_research": _a(action)}
        return JevAnswer(ok=True, answers={**answers, "re_asked": {"noul": reask}})

    jev = MagicMock()
    jev.available = True
    jev.ask = AsyncMock(side_effect=ask)
    return jev


def _run(jev, said="富士山は何メートル？", **inp):
    writer = writer_says({"text": "3776メートルだよ。", "query": "富士山 高さ"})
    return asyncio.run(decide(jev=jev, writer=writer, utterance=said, **inp))


def _asked_kind(jev) -> "list[str]":
    return [c.args[0] for c in jev.ask.await_args_list if "common_knowledge" in c.args[1]]


@pytest.mark.parametrize("p", [0.80, 0.95])
def test_what_everyone_knows_is_answered_without_searching(p) -> None:
    jev = _jev(p)
    got = _run(jev)
    assert (got.branch, got.text) == ("light", "3776メートルだよ。")
    assert _asked_kind(jev) == ["[いま届いた問い]\n富士山は何メートル？"], (
        "問いだけを渡す（測った形）"
    )


@pytest.mark.parametrize("p", [0.79, 0.0, None])
def test_anything_less_sure_is_still_looked_up(p) -> None:
    got = _run(_jev(p))
    assert (got.branch, got.action) == ("action", "search_deferred")


def test_a_question_that_leans_on_the_talk_is_looked_up() -> None:
    """「首都はどこ？」は、何の首都かが会話にしか無い。会話も渡して聞き、続きの問いなら調べる（見直しの指摘）。"""
    talk = "[窓の会話（古い順）]\n- 15:02:10 パパ：ブラジルってサッカー強いよね"
    jev = _jev(0.99, follows=0.5)
    now = f"{talk}\n- 15:02:31 パパ：首都はどこ？"  # 家では、いまの問いも足されてから届く
    assert _run(jev, "首都はどこ？", window_ctx=now).action == "search_deferred"
    assert _asked_kind(jev) == [f"{talk}\n\n[いま届いた問い]\n首都はどこ？"]


def test_the_first_words_of_a_window_bring_no_talk() -> None:
    jev = _jev(0.95)
    _run(jev, window_ctx="[窓の会話（古い順）]\n- 15:02:10 パパ：富士山は何メートル？")
    assert _asked_kind(jev) == ["[いま届いた問い]\n富士山は何メートル？"]


def test_it_is_never_met_with_silence() -> None:
    """調べていたときは必ず答えた。即答に替えても、返すか黙るかの判定にはかけない（見直しの指摘）。"""
    decider = MagicMock(available=True)
    decider.ask = AsyncMock(
        return_value=JevAnswer(ok=True, answers={"verdict": {"choice": "黙る", "confidence": 0.99}})
    )
    got = _run(_jev(0.95), decider=decider, mood_ctx="快 0.1", quiet_line="掌握 0.38")
    assert got.text == "3776メートルだよ。"
    decider.ask.assert_not_awaited()


def test_the_judge_reads_the_next_holiday_but_not_the_neighbourhood() -> None:
    jev = _jev(0.0)
    season = "[いまの季節とまわり]\n- 暦：次の祝日は1/11（月）成人の日。\n- 近所：川べりの梅"
    _run(jev, "次の祝日は？", season_env=season)
    state = jev.ask.await_args_list[0].args[0]
    assert "成人の日" in state and "梅" not in state


@pytest.mark.parametrize(
    "said",
    [
        "富士山の高さを調べて",
        "ネット見て、富士山は何メートル？",
        "ちゃんと確かめて教えて",
        "富士山の高さを探して",
    ],
)
def test_being_asked_to_look_it_up_is_honoured(said) -> None:
    jev = _jev(0.99)
    got = _run(jev, said)
    assert got.action == "search_deferred" and _asked_kind(jev) == []


def test_a_question_asked_again_is_looked_up() -> None:
    got = _run(_jev(0.99, reask=0.9), "本当に富士山は3776メートル？")
    assert got.action == "search_deferred"


def test_other_lookups_do_not_ask() -> None:
    jev = _jev(0.99, action="get_weather")
    assert _run(jev, "明日の天気は？").action == "get_weather" and _asked_kind(jev) == []


def test_the_line_is_the_measured_one() -> None:
    assert AgentConfig().arbiter_common_min == 0.80


def test_the_next_holiday_is_something_already_at_hand() -> None:
    """次の祝日は暦の行に載っている。調べる問いと読んで、ネットで調べた（2027-01-01 13:50）。"""
    text = fanout_questions(music=False, camera=False, family=[])["meaning"]["criteria"]
    assert "次の祝日" in str(text)


# ── 発話前の検査を通って声になるまで（2027-01-01 21:23・本人「8駄目じゃない？」）─────────────────
# 正しい答えを、取り違えの検査が 2 回止めた。家の記憶に富士山の話はあるが、高さは書かれていないためである。


@pytest.mark.parametrize("text", ["3776メートルだよ。", ""])
def test_the_decision_says_it_comes_from_common_knowledge(text) -> None:
    """軽く返せず主LLM に回るとき（書けなかったとき）も、印は付いたまま渡る。"""
    got = asyncio.run(
        decide(jev=_jev(0.95), writer=writer_says({"text": text}), utterance="富士山は何メートル？")
    )
    assert got.branch == ("light" if text else "full") and got.from_knowledge is True
    assert _run(_jev(0.5)).from_knowledge is False


def _say(ip, text: str, retries: int = 0) -> str:
    """主LLM の返りを、本物の検査に通す。偽の Jev は、取り違えを聞かれたら必ず「はい」と答える。"""

    async def ask(state, questions):
        got = {"broken": {"choice": "ok", "confidence": 0.9}}
        if "mixed" in questions:
            got["mixed"] = {"noul": 0.87}
        return JevAnswer(ok=True, answers=got)

    ip._speech_check_violation = InformationProcessing._speech_check_violation.__get__(ip)
    ip._agent._jev = MagicMock(available=True)
    ip._agent._jev.ask = AsyncMock(side_effect=ask)
    ip._agent.config = AgentConfig()
    ip._to_state = AsyncMock()
    ip._checker_facts = MagicMock(return_value="富士山に登りたいと話した")
    ip._arrived = MagicMock(return_value=[])
    ip._confirm_answered_here = MagicMock(return_value=False)
    ip._paju = MagicMock(return_value=MagicMock(drop_offer=AsyncMock(), make_offer=AsyncMock()))
    ip._record_speech_check = MagicMock()
    ip._me = MagicMock(return_value="パジュ")
    ip._rethink_or_speak = AsyncMock(return_value="")
    ip._dispatch_main_llm = MagicMock()
    ip._write_version_later = MagicMock()
    ip._user_content = lambda text, memories: text
    ip._speak = AsyncMock(return_value=(text, "発話"))
    d = Decision(
        result=_turn(ToolCall("t", "say", {"text": text})),
        memories=[],
        w_id_map={},
        verdict_view="__self__",
        recent_frame="",
        system=("安定", "可変"),
        effort="low",
        capped=False,
        retries=retries,
    )
    return asyncio.run(ip._act_on_decision(d, utterance="富士山は何メートル？", gen=0))


@pytest.mark.parametrize("retries", [0, 1])
def test_a_right_answer_is_spoken_even_when_the_house_does_not_know_it(retries) -> None:
    ip, _a = _ip()
    ip._req.from_knowledge = True
    assert _say(ip, "富士山は3776メートルだよ。", retries) == "富士山は3776メートルだよ。"
    ip._dispatch_main_llm.assert_not_called()


def test_any_other_answer_is_still_stopped_when_mixed_up() -> None:
    """反証の側：天気・結果・値段など、調べる道の答えは、いままでどおり取り違えで止まる。"""
    ip, _a = _ip()
    assert _say(ip, "5 位だよ。") == ""
    assert "取り違え" in ip._dispatch_main_llm.call_args.kwargs["send_back"]
    ip._speak.assert_not_awaited()


def test_the_mark_lasts_only_until_the_next_decision() -> None:
    """調べた結果が届くと調停がもう一度決める。そのあとの答えは、取り違えの検査を受ける。"""
    from familiar_agent.loop import arbiter
    from tests.test_offer_is_kept_for_the_answer import _decide_with, _loop

    ip = _loop()
    _decide_with(ip, arbiter.Decision(branch="full", from_knowledge=True))
    assert ip._req.from_knowledge is True
    _decide_with(ip, arbiter.Decision(branch="full"))
    assert ip._req.from_knowledge is False


def test_words_added_while_thinking_bring_the_check_back() -> None:
    """「あと明日の予定は？」と言い足されたら、家族のことにも答えるので、取り違えの検査を受ける（見直しの指摘）。"""
    from familiar_agent.loop import arbiter
    from tests.test_offer_is_kept_for_the_answer import _decide_with, _loop

    ip = _loop()
    ip._req.added = ["あと明日の予定は？"]
    _decide_with(ip, arbiter.Decision(branch="full", from_knowledge=True))
    assert ip._req.from_knowledge is False


@pytest.mark.parametrize("known", [True, False])
def test_the_check_is_told_that_common_knowledge_needs_no_source(known) -> None:
    """「知らないことを知っているふり」でも正しい答えが止まった。根拠が家に無くてよい問いだと、検査に書いて渡す。"""
    from tests.test_offer_is_kept_for_the_answer import _loop

    ip = _loop()
    ip._req.from_knowledge = known
    assert ("世の中の知識で正しく答えてよい" in ip._checker_facts([])) is known
