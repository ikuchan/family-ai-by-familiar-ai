"""cl の長い答えは縮めて言い、「続きがあります」と添える（出-fc・2026-12-30 本人「A：長ければ縮めて言う」）。

12/28 に、60 字くらいの約束に対して 184 字が端末へそのまま届き、読み上げに約 30 秒かかった。
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from familiar_agent.core import cl_requests as cr
from familiar_agent.loop import workspace as ws
from tests.test_ask_cl import _not_mail, _tool, cl, state  # noqa: F401

LONG = "今日のメールは九通です。" + "広告が届いています。" * 12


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
