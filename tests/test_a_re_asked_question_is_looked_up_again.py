"""③ 家族がパジュの答えたことをすぐにまた聞いたら、前の答えに納得していないと読み、調べ直す（2026-12-21・本人の決定）。

12/21 18:15〜18:16、試合の道具が別のチームの順位を取ってきたあと、家族は同じことを何度も聞き直した。Jev はそのたびに
「知っていることで答えられる」と読み、前の（取り違えた）答えから短く返した。本人の決定：Jev に「直前に答えたことの聞き直しか」
を判定させ、そうなら調べ直す。線は 0.5（`AgentConfig.arbiter_reask_min`）。主LLM には「相手は前の答えに納得していないようだ」
と渡し、前の答えで調べものを済ませない。
"""

from __future__ import annotations

import asyncio

from familiar_agent.config import AgentConfig
from familiar_agent.core import utterance_meaning as um
from tests._arbiter_fakes import decide, jev_says, writer_says


def _jev(meaning: str, action: str, reask: float, *, research_action: str = "search_deferred"):
    jev = jev_says("light")
    answers = jev.ask.return_value.answers
    answers["meaning"] = {"choice": meaning, "confidence": 0.9, "probabilities": {meaning: 0.9}}
    answers[f"action_{meaning}"] = {"choice": action, "confidence": 0.9}
    answers["action_research"] = {"choice": research_action, "confidence": 0.9}
    answers["re_asked"] = {"noul": reask}
    return jev


def _decide(jev):
    return asyncio.run(
        decide(
            jev=jev,
            writer=writer_says(
                {
                    "text": "はい",
                    "query": "順位",
                    "source": "tavily",
                    "when": "なし",
                    "tool_input": {"kind": "順位"},
                }
            ),
            utterance="さっきの順位って本当？",
            extra_actions=("search_deferred", "get_football"),
        )
    )


def test_the_question_is_asked_with_the_meaning():
    qs = um.fanout_questions(music=False, camera=False, family=[])
    assert "re_asked" in qs and "もう一度聞いている" in qs["re_asked"]["instructions"]


def test_the_line_is_half():
    assert AgentConfig().arbiter_reask_min == 0.5


def test_a_re_asked_answerable_question_is_looked_up_again():
    d = _decide(_jev("answerable", "reply_light", 0.69, research_action="get_football"))
    assert d.branch == "action" and d.action == "get_football"
    assert d.re_asked is True


def test_below_the_line_it_answers_as_before():
    """反証の側：聞き直しでなければ、いままでどおり知っていることで答える。"""
    d = _decide(_jev("answerable", "reply_light", 0.49))
    assert d.branch == "light"
    assert d.re_asked is False


def test_a_re_asked_research_question_is_marked():
    """調べる問いの聞き直しは、道はそのままで印だけ付ける（主LLM への 1 行と、前の答えで済まさないため）。"""
    d = _decide(_jev("research", "search_deferred", 0.9))
    assert d.branch == "action" and d.re_asked is True


# ── ループの側：前の答えで済まさない・主LLM に 1 行添える ──────────────────────────────────


def test_a_re_asked_search_is_not_answered_from_memory(monkeypatch):
    """聞き直しは前の答えに納得していない合図なので、前に調べて答えた記録で調べものを済まさない（見直しの指摘 4）。"""
    from tests.test_recent_answer_before_search import _FINAL, _loop, _run

    ip, asked = _loop(monkeypatch, answer=_FINAL)
    ip._req.re_asked = True
    _run(ip)
    asked.assert_not_awaited()
    ip._dif.lookup.assert_awaited_once()


def test_the_main_llm_is_told_the_family_is_not_satisfied():
    from familiar_agent.loop.event_loop import InformationProcessing
    from familiar_agent.loop.request import Request

    ip = InformationProcessing.__new__(InformationProcessing)
    ip._req = Request()
    assert ip._re_asked_note() == ""
    ip._req.re_asked = True
    note = ip._re_asked_note()
    assert "納得していない" in note and "調べ直" in note


def test_a_new_request_forgets_the_mark():
    from familiar_agent.loop.request import Request

    assert Request().re_asked is False


def test_a_re_asked_question_does_not_go_back_to_memory():
    """聞き直しで調べる問いに替えたら、記憶から答える動作（recall）は選ばない（見直しの指摘）。"""
    jev = _jev("answerable", "reply_light", 0.9, research_action="recall")
    jev.ask.return_value.answers["action_research"] = {
        "choice": "recall",
        "confidence": 0.6,
        "probabilities": {"recall": 0.6, "search_deferred": 0.4},
    }
    d = _decide(jev)
    assert d.branch == "action" and d.action == "search_deferred"


def test_the_note_is_dropped_once_a_lookup_has_gone_out():
    """調べ直しを投げたあと、結果を読む反復では「調べ直して」を添えない（見直しの指摘）。"""
    from familiar_agent.loop.event_loop import InformationProcessing
    from familiar_agent.loop.request import Request

    ip = InformationProcessing.__new__(InformationProcessing)
    ip._req = Request()
    ip._req.re_asked = True
    assert ip._re_asked_note()
    ip._req.lookups.append(object())
    assert ip._re_asked_note() == ""


def test_a_plain_please_say_it_again_is_ruled_out_in_the_question():
    assert "もう一度言ってほしい、だけの頼みは含まない" in um.RE_ASKED
