"""答えを確かめられなかったら、もう一度調べてよいかを聞き、「はい」なら調べ直す（2026-12-25・本人の決定）。

問いは機械が付け、申し出として預ける（出-dj の口）。「はい」のあとは、いまの申し出と同じ道（主LLM が申し出たことをやる）。
"""

from __future__ import annotations

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from familiar_agent.loop.event_loop import (
    CHECK_FAILED_WORDS,
    LOOK_AGAIN_TEXT,
    Decision,
    InformationProcessing,
)
from familiar_agent.loop import arbiter
from tests.test_act_on_decision import _ip, _turn
from tests.test_offer_is_kept_for_the_answer import _decide_with, _loop

_SESSION = 7
ASKED = "順位は？"


def _explain(
    *,
    written="見分けられなかったよ。",
    outcome="発話",
    confirming=False,
    device="",
    kind="発話",
    held=(),
    added=(),
):
    ip, a = _ip()
    ip._req.trigger_kind = kind
    ip._req.request_text = ASKED
    ip._req.added = [("id", t) for t in added]
    ip._waiting_words = MagicMock(return_value=list(held))
    ip._finish = AsyncMock()
    ip._speak = AsyncMock(side_effect=lambda text: (text, outcome))
    ip._confirming = MagicMock(return_value=confirming)
    ip._req_device = MagicMock(return_value=device)
    ip._wake_window = MagicMock(return_value=MagicMock(session=_SESSION))
    sm = MagicMock(make_offer=AsyncMock())
    ip._paju = MagicMock(return_value=sm)
    a._utility_backend.complete = AsyncMock(return_value=written)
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
    return ip._speak.await_args.args[0], sm.make_offer


@pytest.mark.parametrize(
    "written, head",
    [("見分けられなかったよ。", "見分けられなかったよ。"), ("", CHECK_FAILED_WORDS)],
)
def test_the_question_is_said_and_kept_as_an_offer(written, head):
    said, offer = _explain(written=written)
    assert said == f"{head}{LOOK_AGAIN_TEXT}"
    offer.assert_awaited_once_with(said, session=_SESSION, deep={"look_again": ASKED})


def test_what_was_added_on_the_way_is_looked_up_again_too():
    _said, offer = _explain(added=["女子のほうね"])
    assert offer.await_args.kwargs["deep"] == {"look_again": f"{ASKED}／女子のほうね"}


def test_a_question_that_was_not_heard_is_not_kept():
    _said, offer = _explain(outcome="沈黙")
    offer.assert_not_awaited()


@pytest.mark.parametrize(
    "case", [{"confirming": True}, {"device": "phone"}, {"kind": "機器"}, {"held": ["言い足し"]}]
)
def test_it_asks_only_when_the_next_words_can_answer(case):
    """確認待ちの問いを上書きしない。端末と、誰も聞いていない機器の知らせでは問わない。待っている言い足しがあれば、
    それが問いへの答えとして読まれるので問わない。"""
    said, offer = _explain(**case)
    assert said == "見分けられなかったよ。"
    offer.assert_not_awaited()


# ── 問いのあとの会話 ─────────────────────────────────────────────


def _asked():
    """問いを預けたあとの、本物の窓と状態図を持つループ。"""
    ip = _loop()
    ip._wake_window().open(time.monotonic())

    async def ask():
        await ip._paju().fire("window_opened")
        await ip._paju().make_offer(
            LOOK_AGAIN_TEXT, session=ip._wake_window().session, deep={"look_again": ASKED}
        )

    asyncio.run(ask())
    ip._req.request_text = "はい"
    ip._req.window_session = ip._wake_window().session
    return ip


def _system(ip) -> str:
    return "\n".join(ip._build_system(present_ctx="", workspace_ctx="", iter_ctx=""))


def test_yes_looks_again_for_what_was_asked():
    """「はい」の求めは元の問いの調べ直しになり、前の答えの記録で済まさない。"""
    ip = _asked()
    seen = _decide_with(ip, arbiter.Decision(branch="full", offer_accepted=True))
    assert seen.offer_question == LOOK_AGAIN_TEXT and not seen.offer_deep
    assert ip._req.request_text == ASKED and ip._req.re_asked
    system = _system(ip)
    assert f"聞かれていたのは「{ASKED}」" in system
    assert "納得していないようだ" not in system


@pytest.mark.parametrize("look_again, asked", [(True, ASKED), (False, "はい")])
def test_the_check_after_yes_sees_what_was_asked(look_again, asked):
    """調べ直した答えの検査には、「はい」の記録でなく元の問いを渡す（取り違えを見分けるため）。"""
    ip = _loop()
    ip._req.request_id, ip._req.request_text, ip._req.look_again = "r1", ASKED, look_again
    record = MagicMock(mi=MagicMock(obs_id="r1", content="はい", image_path=None))
    with patch("familiar_agent.loop.event_loop.facts_ctx") as facts:
        ip._checker_facts([record], cap=0, arrived=[])
    assert facts.call_args.kwargs["asked"] == asked


def test_other_talk_in_the_window_is_ordinary_and_ends_the_question():
    """はいと答えずに別の話をしたら、ふつうに読む。そのあとの「はい」では調べ直さない。"""
    ip = _asked()
    ip._req.request_text = "晩ごはん何がいい？"
    _decide_with(ip)
    assert ip._req.request_text == "晩ごはん何がいい？" and not ip._req.re_asked
    assert "パジュの申し出" not in _system(ip)
    assert _decide_with(ip).offer_question == ""


def test_no_answer_until_the_window_closes_forgets_the_question():
    """返事が無いまま窓が閉じたら問いは消え、しばらくして始まった会話には何も残らない。"""
    ip = _asked()
    before = ip._wake_window().session

    async def lapse():
        ip._wake_window().close()
        await ip._paju().fire("window_lapsed")

    asyncio.run(lapse())
    assert not ip._paju().offer_waiting()
    ip._wake_window().open(time.monotonic())  # しばらくして名前で呼ばれた
    assert ip._wake_window().session != before
    ip._req.window_session = ip._wake_window().session
    assert _decide_with(ip).offer_question == ""
    assert ip._req.request_text == "はい" and not ip._req.re_asked
