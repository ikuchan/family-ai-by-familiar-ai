"""発話前の検査は、事実の中の別のものの数字や名前を、聞かれたものの答えとして言う返事も止める（2026-12-21・本人の決定）。

12/21 18:16、言い直しが「5 位」と言った。その数字は検査に渡した事実の中にあったが、別のチームの数字だった。決まりの問いは
「事実にあるか」は見るが「聞かれたものの数字か」は見ないので通した。同じ呼び出しに取り違えの問いを足し、はいの確率が線
（`AgentConfig.speech_check_mixed_min`・0.5）以上なら止める。言い直しの返事は今までどおり検査しない（②の回数を決めるまで）。
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

from familiar_agent.backends.jev import JevAnswer
from familiar_agent.config import AgentConfig
from familiar_agent.core import jev_judges

_RULES = {"no-invented-knowledge": "知らないことを知っているふりをしない"}


def _client(broken="ok", mixed=0.0):
    c = MagicMock()
    c.available = True
    c.ask = AsyncMock(
        return_value=JevAnswer(
            ok=True,
            answers={"broken": {"choice": broken, "confidence": 0.9}, "mixed": {"noul": mixed}},
        )
    )
    return c


def _judge(client, **kw):
    return asyncio.run(
        jev_judges.judge_speech(
            client,
            response="5 位だよ",
            recent="- 相手：順位は？",
            facts="表の行",
            rules=_RULES,
            min_conf=0.6,
            **{"ask_mixed": True, **kw},
        )
    )


def test_the_line_is_half():
    assert AgentConfig().speech_check_mixed_min == 0.5


def test_the_mixed_question_is_asked_with_the_rules():
    c = _client()
    _judge(c)
    _state, questions = c.ask.await_args.args
    assert "mixed" in questions and "聞いたもの" in questions["mixed"]["instructions"]


def test_a_mixed_up_answer_is_sent_back_even_when_no_rule_is_broken():
    got = _judge(_client(mixed=0.7))
    assert got is not None and "別のもの" in got


def test_below_the_line_it_passes():
    """反証の側：取り違えのはいが線より下なら、今までどおり通す。"""
    assert _judge(_client(mixed=0.49)) is None


def test_a_broken_rule_still_wins():
    got = _judge(_client(broken="no-invented-knowledge", mixed=0.9))
    assert got is not None and got.startswith("決まり no-invented-knowledge：")


def test_the_line_can_be_given():
    assert _judge(_client(mixed=0.7), mixed_min=0.8) is None


def test_without_the_flag_the_mixed_question_is_not_asked():
    """合間のひとこと・途中の報告・確認の問い返しでは聞かない（見直しの指摘）。"""
    c = _client(mixed=0.9)
    assert _judge(c, ask_mixed=False) is None
    _state, questions = c.ask.await_args.args
    assert "mixed" not in questions


def test_only_the_main_answer_and_not_while_confirming_asks_it():
    import inspect

    from familiar_agent.loop import event_loop

    src = inspect.getsource(event_loop)
    assert "ask_mixed=True" not in src
    assert src.count("ask_mixed=not self._req.from_knowledge") == 1
    assert "ask_mixed=ask_mixed and not confirming" in src
