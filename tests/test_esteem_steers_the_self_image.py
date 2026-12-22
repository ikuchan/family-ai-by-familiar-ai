"""自尊を、休むときの自己像の見直しへ伝える（`設計方針_自尊と期待` 決定 167・168、2026-12-22 本人「Aで」）。

低いと、うまくいかなかったことを振り返って「気がかり」を中心に、高いと「望み」を広げる。ふつうはどちらにも寄せない。
うまくいかなかったことの受け止め方も段で変わる（決定 169、2026-12-22 本人「A」）：低いと自分のこととして引きずり、
ふつうと高いは一歩引いて、見込みと結果の違いとして見る。
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from familiar_agent.core import self_image as si
from familiar_agent.loop import rest_self_image as rsi

MATERIAL = [rsi.Material("m1", "記憶", "聞かれたことに答えた")]


def _asked(monkeypatch, esteem: float) -> str:
    """自尊が `esteem` の晩に、モデルへ頼んだ文。"""
    monkeypatch.setattr(rsi.si, "load", lambda: si.SelfImage())
    monkeypatch.setattr(rsi, "load_current_esteem", lambda: esteem)
    agent = MagicMock()
    agent.backend.complete = AsyncMock(return_value="{}")
    asyncio.run(rsi.update_self_image(agent, MATERIAL))
    return agent.backend.complete.await_args.args[0]


@pytest.mark.parametrize(
    ("esteem", "has", "has_not"),
    [
        (0.2, "「気がかり」を中心に", "「望み」を中心に"),
        (0.81, "「望み」を中心に", "「気がかり」を中心に"),
    ],
)
def test_the_request_leans_by_esteem(monkeypatch, esteem, has, has_not):
    got = _asked(monkeypatch, esteem)
    assert has in got and has_not not in got


@pytest.mark.parametrize(
    ("esteem", "has", "has_not"),
    [
        (0.2, "引きずる", "一歩引いて"),
        (0.5, "一歩引いて", "引きずる"),
        (0.81, "一歩引いて", "引きずる"),
    ],
)
def test_how_a_miss_is_taken_follows_esteem(monkeypatch, esteem, has, has_not):
    got = _asked(monkeypatch, esteem)
    assert has in got and has_not not in got


@pytest.mark.parametrize("esteem", [0.5, 0.81])
def test_lines_that_blame_itself_are_rewritten_after_recovery(monkeypatch, esteem):
    """低いあいだに書いた自分を責める行を、自尊が戻ったあとも残さない。低いあいだは直させない。"""
    assert "責める行が残っていたら" in _asked(monkeypatch, esteem)
    assert "責める行が残っていたら" not in _asked(monkeypatch, 0.2)


def test_an_ordinary_esteem_leans_to_neither_field(monkeypatch):
    """反証の側：ふつうなら、自信のことも、どちらの欄を中心にするかも書かない。"""
    got = _asked(monkeypatch, 0.5)
    assert "自信" not in got and "を中心に" not in got


def test_the_number_is_never_shown(monkeypatch):
    """自己像は数値を書かない一覧なので、頼みにも自尊の数字を出さない。"""
    assert "0.81" not in _asked(monkeypatch, 0.81)
