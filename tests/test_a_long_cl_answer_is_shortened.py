"""cl の長い答えは縮めて言い、「続きがあります」と添える（出-fc・2026-12-30 本人「A：長ければ縮めて言う」）。

12/28 に、60 字くらいの約束に対して 184 字が端末へそのまま届き、読み上げに約 30 秒かかった。
"""

from __future__ import annotations

import asyncio
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from familiar_agent.core import cl_requests as cr
from familiar_agent.loop import workspace as ws
from tests.test_ask_cl import NOW, _not_mail, _tool, cl, state  # noqa: F401

LONG = "今日のメールは九通です。" + "広告が届いています。" * 12
SHORT = "返事が要るのは一通だけです。"


def _backend(reply):
    return SimpleNamespace(complete=AsyncMock(side_effect=reply))


def _late(cl, monkeypatch, backend, *, request="メールのまとめ", answer=LONG, device="phone"):  # noqa: F811
    """道具の待ちが終わったあとに答えが来た形で、見張りの回を 2 度まわし、2 度目の知らせの文を返す。"""
    monkeypatch.setattr("familiar_agent.store.clock.now_utc", lambda: NOW)
    tool = _tool(wait=0.0)
    tool._device = lambda: (device, "papa-id" if device else "")
    asyncio.run(tool.call({"request": request}))
    cl[1](answer, True)
    later = NOW + cr.FRESH + timedelta(seconds=1)
    asyncio.run(cr.settle(later, backend))
    [n] = asyncio.run(cr.settle(later, backend))
    return n["what"]


def test_a_long_late_answer_is_shortened_once(cl, state, monkeypatch):  # noqa: F811
    """端末がつながるまで毎秒見に行くので、縮めるのは 1 度だけ（縮めた文を持っておく）。"""
    b = _backend([SHORT])
    assert _late(cl, monkeypatch, b) == f"さっき{cr.DEVICE_TOLD}{SHORT}続きがあります。"
    assert b.complete.await_count == 1
    assert LONG in b.complete.await_args.args[0]


def test_a_long_late_answer_at_home_is_shortened_too(cl, state, monkeypatch):  # noqa: F811
    what = _late(cl, monkeypatch, _backend([SHORT, SHORT]), device="")
    assert what.endswith(f"{SHORT}続きがあります。")


@pytest.mark.parametrize(
    "request_text, answer",
    [
        ("メールのまとめ", "あ" * cr.LONG),  # 長くない
        ("メールのまとめを詳しく", LONG),
        ("メールのまとめ。" + "前の答え。" * 30 + "これを詳しく", LONG),  # 覚える 80 字より後ろ
        ("さっきのメールの続きを教えて", LONG),
    ],
)
def test_short_or_detailed_answers_are_left_as_they_are(
    cl,  # noqa: F811
    state,  # noqa: F811
    monkeypatch,
    request_text,
    answer,
):
    b = _backend([SHORT])
    assert _late(cl, monkeypatch, b, request=request_text, answer=answer).endswith(answer)
    b.complete.assert_not_awaited()


@pytest.mark.parametrize("reply", ["", "あ" * (cr.LONG + 1), RuntimeError("だめ")])
def test_when_it_cannot_be_shortened_the_answer_still_arrives(cl, state, monkeypatch, reply):  # noqa: F811
    assert _late(cl, monkeypatch, _backend([reply])).endswith(LONG)


def test_more_is_said_only_once(cl, state, monkeypatch):  # noqa: F811
    what = _late(cl, monkeypatch, _backend([SHORT + "続きがあります。"]))
    assert what.count("続きがあります") == 1


def test_procedures_do_not_count_as_more(cl, state, monkeypatch):  # noqa: F811
    """「手続きがあります」で終わっても、残りがあることを伝える。"""
    what = _late(cl, monkeypatch, _backend(["金曜までに出す手続きがあります。"]))
    assert what.endswith("手続きがあります。続きがあります。")


@pytest.mark.parametrize(
    "text, whole",
    [
        ("引き続き今日のメールの要点を", False),
        ("区役所の手続きを調べて", False),
        ("区役所の手つづきを調べて", False),
        ("詳しくなくていいから教えて", False),
        ("詳しく教えて", True),
        ("さっきのつづき", True),
        ("続きを", True),
        ("詳細を教えて", True),
    ],
)
def test_who_wants_the_whole_answer(text, whole):
    assert cr.wants_whole(text) is whole


def test_the_words_do_not_change_when_the_row_cannot_be_written(cl, state, monkeypatch):  # noqa: F811
    """行に書けなくても、次の回に縮め直さない（毎秒モデルを呼ぶ・同じ答えを別の言い方で 2 度知らせる）。"""
    b = _backend([SHORT, "別の言い方です。"])
    monkeypatch.setattr(cr, "_hold", lambda *a: None)
    assert SHORT in _late(cl, monkeypatch, b)
    assert b.complete.await_count == 1


def test_one_answer_is_shortened_a_round_and_short_ones_do_not_wait(cl, state, monkeypatch):  # noqa: F811
    monkeypatch.setattr("familiar_agent.store.clock.now_utc", lambda: NOW)
    for i, text in enumerate([LONG, LONG, "三通です"]):
        asyncio.run(_tool(wait=0.0).call({"request": f"頼み{i}"}))
        cl[1](text, True)
    later = NOW + cr.FRESH + timedelta(seconds=1)
    b = _backend([SHORT, SHORT])
    first = asyncio.run(cr.settle(later, b))
    assert [n["request"] for n in first] == ["頼み0", "頼み2"]
    assert len(asyncio.run(cr.settle(later, b))) == 3


def _returned(answer):
    """その場で返った答えの、主LLM へ渡す文。"""
    lk = SimpleNamespace(
        index=1,
        action="ask_cl",
        query="cl に頼む",
        result=f"{cr.ANSWER_HEAD}{answer}",
        failed=False,
    )
    return ws.just_returned(SimpleNamespace(lookups=[lk]), idx=frozenset({1}))


def test_the_main_llm_is_told_to_shorten_an_answer_on_the_spot():
    """その場の答えは主LLM が言い直すので、もう一度モデルを呼ばずに、縮めるよう添える。答えは全部渡す。"""
    said = _returned(LONG)
    assert LONG in said and said.endswith(cr.SHORTEN_NOTE)
    assert "詳しく聞いている回なら、縮めず" in said  # 詳しく聞いた回かは、主LLM が会話から見る


def test_a_short_answer_on_the_spot_has_no_note():
    assert cr.SHORTEN_NOTE not in _returned("三通です")


def test_the_note_is_not_part_of_what_the_tool_returned(cl, state):  # noqa: F811
    """道具の返りは記憶に書かれるので、主LLM への頼みを混ぜない。"""

    async def go():
        t = asyncio.create_task(_tool(wait=5.0).call({"request": "メールのまとめ"}))
        while not cl[0]:
            await asyncio.sleep(0.01)
        await asyncio.to_thread(cl[1], LONG, True)
        return (await t)[0]

    assert asyncio.run(go()) == f"cl {cr.ANSWER_HEAD}{LONG}"
