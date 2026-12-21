"""出-dl 原因 2：調べものが動いていないのに、軽い返事が先のことを約束したら、文を捨てて主LLM に考えて返させる。

2026-11-03 19:12、「もう一度調べてみて」への軽い返事が「すぐに確かめて…少々お待ち」と約束し、調べものは立たずに
黙った。書き手への指示 `_NO_PROMISE` があっても出た。書いた文を Jev に「先のことを約束しているか」と聞き、はいの確率が
境目（`AgentConfig.arbiter_promise_min`・0.5）以上なら full へ回す（本人の決定イ）。調べもの中は「調べています」が
正しいので聞かない。
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from familiar_agent.backends.jev import JevAnswer
from familiar_agent.loop.arbiter import Arbiter, ArbiterInput
from familiar_agent.loop.event_loop import Lookup
from tests._arbiter_fakes import decide, writer_says
from tests.test_search_twice_then_answer import _ip

# ── 1. 調停の材料：調べもの中か ───────────────────────────────────────


def _in_flight(*lookups: Lookup) -> bool:
    ip = _ip()
    ip._req.lookups += list(lookups)
    return ip._arbiter_input(utterance="x", workspace_ctx="", present_ctx="").search_in_flight


def test_a_search_without_a_result_is_in_flight():
    assert _in_flight(Lookup(index=1, action="search_deferred", query="語", generation=0))


def test_a_deep_research_without_a_result_is_in_flight():
    assert _in_flight(Lookup(index=1, action="deep_research", query="語", generation=0))


def test_arrived_searches_and_other_tools_are_not_in_flight():
    """**反証の側**：結果の届いた調べもの・思い出しは、調べもの中ではない。"""
    assert not _in_flight(
        Lookup(index=1, action="search_deferred", query="語", generation=0, result="結果"),
        Lookup(index=2, action="recall", query="語", generation=0),
    )


# ── 2. 調停：約束している軽い返事は主LLM へ ────────────────────────────

PROMISE = "すぐに確かめてお伝えします"


def _jev_says(promise: "float | None", *, ok: bool = True) -> MagicMock:
    """意味は「その他」・動作は「軽く返す」、約束の問いには `promise`（はいの確率）を答える偽の Jev。"""
    answers = {
        "meaning": {"choice": "other", "confidence": 0.9, "probabilities": {"other": 0.9}},
        "action_other": {
            "choice": "reply_light",
            "confidence": 0.9,
            "probabilities": {"reply_light": 0.9},
        },
    }
    if promise is not None:
        answers["promise"] = {"type": "noul", "noul": promise}
    jev = MagicMock()
    jev.available = True
    jev.ask = AsyncMock(return_value=JevAnswer(ok=ok, answers=answers))
    return jev


def _decide(jev, **inp):
    return asyncio.run(
        decide(
            jev=jev, writer=writer_says({"text": PROMISE}), utterance="もう一度調べてみて", **inp
        )
    )


def _asked_promise(jev) -> bool:
    return any("promise" in c.args[1] for c in jev.ask.await_args_list)


def test_a_promising_light_reply_goes_to_the_main_llm():
    jev = _jev_says(0.96)
    d = _decide(jev)
    assert d.branch == "full"
    state, questions = next(c.args for c in jev.ask.await_args_list if "promise" in c.args[1])
    assert PROMISE in state and "もう一度調べてみて" in state


def test_the_boundary_counts_as_a_promise():
    """ちょうど境目（0.5）は約束として扱う（`>=`）。"""
    assert _decide(_jev_says(0.5)).branch == "full"


def test_a_light_reply_without_a_promise_is_kept():
    """**反証の側**：約束していなければ、書いた文をそのまま言う。"""
    d = _decide(_jev_says(0.2))
    assert (d.branch, d.text) == ("light", PROMISE)


def test_just_below_the_boundary_is_kept():
    """**反証の側**：境目のすぐ下（0.49）は約束ではない。"""
    assert _decide(_jev_says(0.49)).branch == "light"


def test_while_searching_the_promise_is_not_asked():
    """**反証の側**：調べもの中は「調べています」が正しいので聞かない。"""
    jev = _jev_says(0.96)
    d = _decide(jev, search_in_flight=True)
    assert (d.branch, d.text) == ("light", PROMISE)
    assert not _asked_promise(jev)


def _fails_on_the_promise(failure) -> MagicMock:
    """意味の問いには答え、約束の問いだけで失敗する偽の Jev（`failure` は返りか例外）。"""
    jev = _jev_says(None)
    meaning = jev.ask.return_value

    async def ask(state, questions):
        if "promise" not in questions:
            return meaning
        if isinstance(failure, Exception):
            raise failure
        return failure

    jev.ask = AsyncMock(side_effect=ask)
    return jev


@pytest.mark.parametrize(
    "make",
    [
        lambda: _jev_says(None),  # 答えに欄が無い
        lambda: _fails_on_the_promise(JevAnswer(ok=False, error="HTTP 500")),
        lambda: _fails_on_the_promise(TimeoutError()),
    ],
)
def test_without_an_answer_the_reply_is_kept(make):
    """**反証の側**：答えが無い・Jev が失敗した・例外が出たら、いまどおり書いた文を言う。"""
    jev = make()
    d = _decide(jev)
    assert _asked_promise(jev)
    assert (d.branch, d.text) == ("light", PROMISE)


def test_an_acting_reply_is_not_asked():
    """**反証の側**：黙る依頼・名乗りの返事（約束を止めない）は聞かない。"""
    jev = _jev_says(0.96)
    arbiter = Arbiter(jev=jev, writer=writer_says({"text": PROMISE}), timeout=2.0)
    d = asyncio.run(
        arbiter._completion_decision(
            ArbiterInput(utterance="x", workspace_ctx=""), "reply_light", tool="", no_promise=False
        )
    )
    assert (d.branch, d.text) == ("light", PROMISE)
    assert not _asked_promise(jev)


def test_an_ask_back_is_not_asked():
    """**反証の側**：聞き返しは、いまの「問いになっているか」の検査だけ。"""
    jev = _jev_says(0.96)
    arbiter = Arbiter(jev=jev, writer=writer_says({"text": "どれのこと？"}), timeout=2.0)
    d = asyncio.run(
        arbiter._completion_decision(
            ArbiterInput(utterance="x", workspace_ctx=""), "ask_back", tool="", no_promise=True
        )
    )
    assert (d.branch, d.text) == ("light", "どれのこと？")
    assert not _asked_promise(jev)


def test_the_boundary_comes_from_the_config():
    from familiar_agent.config import AgentConfig

    assert AgentConfig().arbiter_promise_min == 0.5


def test_the_loop_passes_the_boundary_to_the_arbiter():
    ip = _ip()
    ip._agent.config.arbiter_promise_min = 0.75
    assert ip._arbiter()._promise_min == 0.75


# ── 3. 調べものの結果を受けて返す軽い返事も（2026-12-10 実機 07:53・本人「両方」の案 1）──────────────
#
# 試合結果を 2 回調べて 1 ページ読んだあと、結果を受けた軽い返事が「分かったらお知らせします」と約束した。後から知らせる
# 機能は無い。約束を止める指示と見張りは、声に直接返すときにしか付いておらず、結果を受けて返す道（完了）には無かった。

LATER = "結果が分かったらお知らせしますね"


def _after_a_search(jev, monkeypatch, **inp):
    monkeypatch.setattr(
        "familiar_agent.core.completion_kind.kind_of",
        lambda *a, **k: ("頼まれた調べものの答えが届いた", ("reply_light",)),
    )
    writer = writer_says({"text": LATER})
    arbiter = Arbiter(jev=jev, writer=writer, timeout=2.0)
    i = ArbiterInput(
        utterance="試合の結果は？",
        workspace_ctx="",
        returned=[("search_deferred", False, "結果")],
        **inp,
    )
    d = asyncio.run(arbiter._completion_by_rule(i, 0.0))
    return d, writer


def test_a_reply_after_a_search_that_promises_goes_to_the_main_llm(monkeypatch):
    d, writer = _after_a_search(_jev_says(0.96), monkeypatch)
    assert d.branch == "full"
    prompt = writer.complete.await_args_list[0].args[0]
    assert "約束しない" in prompt  # 書き手にも同じ指示を渡す


FUTURE_FACT = "次の試合は土曜の夜7時からですよ"


def test_a_reply_after_a_search_without_a_promise_is_kept(monkeypatch):
    """**反証の側**：Jev が約束でないと答えた結果の伝え方（調べて分かった先の予定など）は、書いた文のまま言う。"""
    monkeypatch.setattr(
        "familiar_agent.core.completion_kind.kind_of",
        lambda *a, **k: ("頼まれた調べものの答えが届いた", ("reply_light",)),
    )
    arbiter = Arbiter(jev=_jev_says(0.12), writer=writer_says({"text": FUTURE_FACT}), timeout=2.0)
    i = ArbiterInput(
        utterance="次の試合はいつ？",
        workspace_ctx="",
        returned=[("search_deferred", False, "結果")],
    )
    d = asyncio.run(arbiter._completion_by_rule(i, 0.0))
    assert (d.branch, d.text) == ("light", FUTURE_FACT)


def test_the_question_asks_whether_the_reply_puts_off_what_is_needed():
    """約束の問いは、応えるのに要ることを先へ送っているかを聞く（環-bi・2026-12-17 本人「AもBもやってください」の案B）。

    申し出る問い（「調べましょうか？」）は、名指しで先送りに数える。前の問いは Jev が申し出を約束と読み違えることに頼っていた
    （Gemini は約束でないと読む）。調べて分かったことを伝えるだけ（次の試合は土曜など）は先送りでない（出-en）。
    """
    from familiar_agent.loop.arbiter import _PROMISE_QUESTION

    assert "先へ送っているか" in _PROMISE_QUESTION
    assert "申し出る" in _PROMISE_QUESTION
    assert "調べて分かったこと" in _PROMISE_QUESTION
    # 見直しの指摘：待たせるだけの一言（11/03 の「…少々お待ち」）と、先の予定の例（出-en）は名指しで残す。
    assert "待たせる" in _PROMISE_QUESTION
    assert "次の試合は土曜" in _PROMISE_QUESTION


def test_a_reply_after_a_search_while_another_is_running_is_not_asked(monkeypatch):
    """**反証の側**：まだ調べものが動いているなら、「調べています」が正しいので聞かない。"""
    jev = _jev_says(0.96)
    d, _w = _after_a_search(jev, monkeypatch, search_in_flight=True)
    assert (d.branch, d.text) == ("light", LATER)
    assert not _asked_promise(jev)


def test_a_real_search_completion_is_guarded(monkeypatch):
    """見直しの指摘：本物の完了の表（`kind_of`）で、頼まれた調べものの答えに Jev が軽く返すを選んでも見張りが効く。"""
    jev = _jev_says(0.96)
    meaning = jev.ask.return_value

    async def ask(state, questions):
        if "action" in questions:
            return JevAnswer(ok=True, answers={"action": {"choice": "reply_light"}})
        return meaning

    jev.ask = AsyncMock(side_effect=ask)
    arbiter = Arbiter(jev=jev, writer=writer_says({"text": LATER}), timeout=2.0)
    arbiter._jev_state = lambda inp, kind: "{}"  # type: ignore[method-assign]
    i = ArbiterInput(
        # 検索の帰りはいつも主LLM（2026-12-21）なので、軽く返すが残る思い出すの帰りで試す。
        utterance="前に話したことは？",
        workspace_ctx="",
        returned=[("recall", False, "結果")],
    )
    d = asyncio.run(arbiter._completion_by_rule(i, 0.0))
    assert d.branch == "full" and _asked_promise(jev)


def _completion(jev, returned):
    arbiter = Arbiter(jev=jev, writer=writer_says({"text": LATER}), timeout=2.0)
    i = ArbiterInput(utterance="x", workspace_ctx="", returned=returned)
    return asyncio.run(arbiter._completion_by_rule(i, 0.0))


def test_a_failed_search_that_promises_goes_to_the_main_llm():
    """見直しの指摘：調べものがうまくいかなかったときの「結果を短く伝える」も、約束していれば主LLM へ。"""
    jev = _jev_says(0.96)
    d = _completion(jev, [("search_deferred", True, "道具が使えず失敗した")])
    assert d.branch == "full" and _asked_promise(jev)


def test_a_device_result_is_not_asked():
    """**反証の側**：機器の結果（タイマーなど）の「3 分後にお知らせします」は本当にやることなので、指示も添えず聞かない。"""
    jev = _jev_says(0.96)
    writer = writer_says({"text": LATER})
    arbiter = Arbiter(jev=jev, writer=writer, timeout=2.0)
    i = ArbiterInput(
        utterance="x", workspace_ctx="", returned=[("set_timer", False, "3 分のタイマーを始めた")]
    )
    d = asyncio.run(arbiter._completion_by_rule(i, 0.0))
    assert not _asked_promise(jev)
    assert (d.branch, d.text) == ("light", LATER)
    assert "約束しない" not in writer.complete.await_args_list[0].args[0]


def test_a_search_asked_again_that_promises_goes_to_the_main_llm():
    """見直しの指摘：同じ調べものをもう一度頼もうとしたときの「結果を短く伝える」も、約束していれば主LLM へ。"""
    from familiar_agent.core.completion_kind import ALREADY_TRIED

    jev = _jev_says(0.96)
    d = _completion(jev, [("search_deferred", False, f"{ALREADY_TRIED}。前の結果")])
    assert d.branch == "full" and _asked_promise(jev)


def _question_sent(i: "ArbiterInput") -> str:
    from familiar_agent.loop.arbiter import _promises

    jev = _jev_says(0.1)
    arbiter = Arbiter(jev=jev, writer=writer_says({"text": "x"}), timeout=2.0)
    asyncio.run(_promises(arbiter, i, "分かったよ"))
    return jev.ask.call_args.args[1]["promise"]["instructions"]


def test_a_reply_to_family_words_is_asked_whether_it_puts_things_off():
    """発話の道で何も返っていない回は、家族の言葉への問い（環-bi 案B）。"""
    from familiar_agent.loop.arbiter import _PROMISE_QUESTION

    i = ArbiterInput(utterance="もう一度調べてみて", workspace_ctx="", origin="発話")
    assert _question_sent(i) == _PROMISE_QUESTION


def test_after_a_result_or_from_inside_the_old_question_is_kept():
    """**反証の側**（見直しの指摘）：完了の道と情動の道は、起点が家族の言葉とは限らないので、そこで試した前の問い（出-en）を使う。"""
    from familiar_agent.loop.arbiter import _PROMISE_QUESTION_AFTER

    done = ArbiterInput(
        utterance="次の試合は？",
        workspace_ctx="",
        origin="発話",
        returned=[("search_deferred", False, "結果")],
    )
    inside = ArbiterInput(utterance="湧いたこと", workspace_ctx="", origin="情動")
    assert _question_sent(done) == _PROMISE_QUESTION_AFTER
    assert _question_sent(inside) == _PROMISE_QUESTION_AFTER
    assert "先の予定" in _PROMISE_QUESTION_AFTER
