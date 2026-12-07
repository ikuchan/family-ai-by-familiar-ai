"""名前で呼ばれた直後の、意味をなさない言葉には聞き返す（2026-12-07・本人の決定ア）。

12/07 15:06、名前の呼びかけ（確かさが足りず仮の呼びかけとして預けた）の続きが崩れて書き起こされ、Jev は「成立しないもの」を
選び、決まりどおり黙った。言い直しは窓が閉じた 1 秒後に届いて捨てられ、本人には「呼んでも黙る」と見えた。名前で呼ばれたなら
話しかけられているので、聞き取れなかったことを伝えて聞き返す（ME/FAMILY 見直し 3-22「聞き取れなかったときは聞き返す」）。
名前の無い言葉は、いままでどおり黙る（テレビや家族どうしの声に話し出さない）。
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

from familiar_agent.backends.jev import JevAnswer
from tests._arbiter_fakes import decide


def _writer():
    """偽の軽量LLM。返すか黙るかの判定には「黙る」と答える（崩れた言葉は意味の通る日本語ではないので、本物もそう答える）。"""
    prompts: "list[str]" = []

    async def complete(prompt, max_tokens=300, *, system=None):
        prompts.append(f"{system or ''}\n{prompt}")
        if "判定：返す" in (system or "") + prompt:
            return "判定：黙る"
        return json.dumps(
            {"text": "ごめん、聞き取れなかった。もう一回言って？"}, ensure_ascii=False
        )

    w = MagicMock()
    w.complete = AsyncMock(side_effect=complete)
    w.prompts = prompts
    return w


def _unformed() -> dict:
    return {
        "choice": "unformed",
        "confidence": 0.6,
        "probabilities": {"unformed": 0.6, "other": 0.25, "off_context": 0.15},
    }


def _run(*, named: bool, typed: bool = False):
    jev = MagicMock()
    jev.available = True
    jev.ask = AsyncMock(return_value=JevAnswer(ok=True, answers={"meaning": _unformed()}))
    writer = _writer()
    d = asyncio.run(
        decide(
            jev=jev, writer=writer, utterance="へんきー", origin="発話", named=named, typed=typed
        )
    )
    return d, writer


def test_a_named_unformed_word_is_asked_back():
    """返すか黙るかの判定にかけない（かけると、崩れた言葉なので必ず黙る）。書き手には聞き取れなかったと渡す。"""
    d, writer = _run(named=True)
    assert (d.branch, d.text) == ("light", "ごめん、聞き取れなかった。もう一回言って？")
    assert not any("判定：返す" in p for p in writer.prompts)
    assert any("聞き取れなかった" in p for p in writer.prompts)


def test_an_unnamed_unformed_word_stays_silent():
    """**反証の側**：名前が無ければ、いままでどおり黙って、書き手も呼ばない。"""
    d, writer = _run(named=False)
    assert (d.branch, d.text) == ("light", "")
    writer.complete.assert_not_awaited()


def test_typed_gibberish_is_not_told_it_was_misheard():
    """**見直しの指摘**：キーボードの言葉も名前つきとして読むが、聞き違えたのではないので、いままでどおり黙る。"""
    d, writer = _run(named=True, typed=True)
    assert (d.branch, d.text) == ("light", "")
    assert not any("聞き取れなかった" in p for p in writer.prompts)


def test_the_writer_is_asked_for_a_question():
    """**見直しの指摘**：問いでない聞き返しは主LLM へ回り、聞き取れなかったことが伝わらない。書き手に問いの形を頼む。"""
    from familiar_agent.loop.arbiter import _MISHEARD

    assert "？" in _MISHEARD
