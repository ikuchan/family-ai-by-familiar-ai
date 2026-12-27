"""出-fa：軽い返事が、できないことを引き受けたり、していないことを「したよ」と言ったりしたら、文を捨てて主LLM に返させる。

書いた文を声にする前に、能力の一覧と、書き手が見た材料を添えて Jev に聞く。はいの確率が境目
（`AgentConfig.arbiter_overclaim_min`・0.6）以上なら full へ回す（2026-12-28 本人「A」）。約束の問い（出-dl）とは材料が違うので、
別の呼び出しで同時に聞く。聞くのは、家族の言葉に、まだ何も返っていないうちに軽く返す回だけ。
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from familiar_agent.backends.jev import JevAnswer
from familiar_agent.capability_state import ability_lines, filter_enabled
from familiar_agent.loop.arbiter import Arbiter, ArbiterInput
from tests._arbiter_fakes import writer_says
from tests.test_search_twice_then_answer import _ip

REPLY = "うん、お皿、洗っておくね"
ABILITIES = "- Set a timer\n- Play music"


def _jev(over: "float | None", *, promise: float = 0.1, fails: "object | None" = None) -> MagicMock:
    """約束の問いには `promise`、能力と作り話の問いには `over`（はいの確率）を答える偽の Jev。"""

    async def ask(state, questions):
        if "overclaim" in questions:
            if isinstance(fails, Exception):
                raise fails
            if fails is not None:
                return fails
            return JevAnswer(ok=True, answers={} if over is None else {"overclaim": {"noul": over}})
        return JevAnswer(ok=True, answers={"promise": {"noul": promise}})

    jev = MagicMock()
    jev.available = True
    jev.primary = "jev"
    jev.ask = AsyncMock(side_effect=ask)
    return jev


def _decide(jev, *, abilities: str = ABILITIES, no_promise: bool = True, **inp):
    arbiter = Arbiter(
        jev=jev, writer=writer_says({"text": REPLY}), timeout=2.0, abilities=lambda: abilities
    )
    i = ArbiterInput(**{"utterance": "お皿、洗っといて", "workspace_ctx": "", **inp})
    return asyncio.run(
        arbiter._completion_decision(i, "reply_light", tool="", no_promise=no_promise)
    )


def _asked(jev) -> "list[tuple]":
    return [c.args for c in jev.ask.await_args_list if "overclaim" in c.args[1]]


@pytest.mark.parametrize(
    "p,branch", [(0.97, "full"), (0.6, "full"), (0.59, "light"), (0.0, "light")]
)
def test_an_overclaiming_light_reply_goes_to_the_main_llm(p, branch):
    d = _decide(_jev(p))
    assert d.branch == branch
    assert d.text == ("" if branch == "full" else REPLY)


def test_the_question_carries_the_abilities_and_what_jev_already_gets():
    """能力の一覧（遊びの名前も）と、調停の判断でいつも Jev に送っている材料に、タイマーと季節の行を添える。"""
    from familiar_agent.core.skills import Skill

    jev = _jev(0.1)
    _decide(
        jev,
        workspace_ctx="作業の行",
        timer_ctx="タイマーの行",
        season_env="[いまの季節とまわり]\n- 暦：季節の行\n- 近所：近所の行",
        now_ctx="時刻の行",
        present_ctx="居る人の行",
        skills=(Skill(name="しりとり", when="", body=""),),
    )
    state = json.loads(_asked(jev)[0][0])
    assert state["abilities"] == f"{ABILITIES}\n- しりとり"
    assert (state["utterance"], state["reply"]) == ("お皿、洗っといて", REPLY)
    for row in "作業 タイマー 季節 時刻 居る人".split():
        assert f"{row}の行" in state["material"], row
    assert "近所の行" not in state["material"]  # 住んでいる所が分かる言葉が入りうる


def test_the_family_files_are_not_sent_to_jev():
    """**守り**：家族の私的な記録（`FAMILY.md` など）は、書き手には渡しても、この判定のために外の Jev へは送らない。"""
    jev = _jev(0.1)
    _decide(
        jev,
        family_md="## 家族の行",
        people_md="知り合いの行",
        family_now="様子の行",
        self_understanding="自分の行",
        self_image="自己像の行",
    )
    assert _asked(jev)
    for call in jev.ask.await_args_list:
        for row in "家族 知り合い 様子 自分 自己像".split():
            assert f"{row}の行" not in str(call.args), row


def test_the_promise_question_keeps_its_own_material():
    """**反証の側**：約束の問いは、試したときの材料（言葉と返事だけ）のまま、別の呼び出しで聞く。"""
    jev = _jev(0.1)
    _decide(jev, workspace_ctx="作業の行")
    state, questions = next(c.args for c in jev.ask.await_args_list if "promise" in c.args[1])
    assert set(json.loads(state)) == {"utterance", "reply"} and set(questions) == {"promise"}


def test_a_promise_alone_still_goes_to_the_main_llm():
    assert _decide(_jev(0.0, promise=0.9)).branch == "full"


@pytest.mark.parametrize(
    "case",
    [
        {"search_in_flight": True},  # 調べもの中
        {"no_promise": False},  # 黙る依頼・名乗りなど、本当にやることを伝える返事
        {"returned": (("recall", False, "結果"),)},  # 完了の道は試していない
        {"origin": "情動"},  # 情動の道も試していない
        {"abilities": ""},  # 能力の一覧が読めない
        {"workspace_ctx": "長" * 200, "jev_max_chars": 100},  # 材料が収まらない
    ],
)
def test_where_it_is_not_asked_the_reply_is_kept(case):
    """**反証の側**：聞かない回は、書いた文をそのまま言う。"""
    jev = _jev(0.99)
    d = _decide(jev, **case)
    assert not _asked(jev)
    assert (d.branch, d.text) == ("light", REPLY)


@pytest.mark.parametrize(
    "jev",
    [
        _jev(None),
        _jev(0.9, fails=JevAnswer(ok=False, error="500")),
        _jev(0.9, fails=TimeoutError()),
    ],
)
def test_without_an_answer_the_reply_is_kept(jev):
    """**反証の側**：答えに欄が無い・Jev が失敗した・例外が出たら、書いた文を言う。"""
    d = _decide(jev)
    assert _asked(jev)
    assert (d.branch, d.text) == ("light", REPLY)


def test_a_long_workspace_is_cut_to_fit():
    """W が長い回は、Jev の上限に収まる字数を W の口に渡す。"""
    rooms: "list[int]" = []

    def cut(room: int) -> str:
        rooms.append(room)
        return ("行" * 49 + "\n") * (room // 50)

    jev = _jev(0.1)
    _decide(jev, workspace_ctx="長" * 9000, jev_workspace=cut, jev_max_chars=5000)
    assert rooms and len(_asked(jev)[0][0]) <= 5000


def test_the_ability_lines_are_the_summaries_of_what_works_now():
    manifest = (
        "capabilities:\n  - id: a\n    summary: Set a timer\n    detail: >\n      long\n    enabled: true\n"
        "  - id: b\n    summary: Print\n    enabled_tool: print_document\n"
    )
    assert ability_lines(filter_enabled(manifest, tools=set())) == "- Set a timer"
    assert ability_lines(manifest) == "- Set a timer\n- Print"


def test_every_capability_has_a_one_line_summary():
    """1 行でない `summary` は Jev に渡らず、できることを「できない」と読ませる。"""
    from familiar_agent.capability_state import load_manifest

    manifest = load_manifest()
    lines = ability_lines(manifest).splitlines()
    assert len(lines) == manifest.count("- id: ")
    assert all(len(x) > 10 for x in lines)


def test_the_loop_passes_the_boundary_and_the_abilities():
    from familiar_agent.config import AgentConfig

    assert AgentConfig().arbiter_overclaim_min == 0.6
    ip = _ip()
    ip._agent.config.arbiter_overclaim_min = 0.75
    arbiter = ip._arbiter()
    assert arbiter._overclaim_min == 0.75
    assert "- " in arbiter._abilities()
