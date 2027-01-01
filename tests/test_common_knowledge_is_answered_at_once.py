"""だれでも知っていて変わらないことは、調べずに軽く返す（知-ch・2027-01-01 本人「判定基準を精緻に調整できるなら」）。

調停がネットで調べると決めたときだけ、問いだけを渡して Jev に聞く。線（0.80）に届かない・聞けない・調べてと頼まれた・
聞き直しのときは、いままでどおり調べる。
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from familiar_agent.backends.jev import JevAnswer
from familiar_agent.config import AgentConfig
from familiar_agent.core.utterance_meaning import fanout_questions

from tests._arbiter_fakes import decide, writer_says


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
