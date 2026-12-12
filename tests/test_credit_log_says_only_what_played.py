"""クレジット切れの知らせは、鳴らしたときだけ「知らせた」とログに出す（出-es 第 10 段の 3・2026-12-13）。

録音が無いと `say_recorded` は偽を返して鳴らさない。それでも「知らせた」と出していたので、ログから家で聞こえたかを
読み違えた。
"""

from __future__ import annotations

import asyncio
import logging

import pytest

from familiar_agent.io import dif as dif_mod


@pytest.mark.parametrize(("played", "told"), [(True, True), (False, False)])
def test_the_credit_notice_is_logged_only_when_it_played(monkeypatch, caplog, played, told):
    d = dif_mod.DIF()

    async def fake(_name, **_kw):
        return played

    monkeypatch.setattr(d, "say_recorded", fake)
    with caplog.at_level(logging.INFO, logger=dif_mod.__name__):
        assert asyncio.run(d.say_credit("gemini", gain=0.25)) is played
    said = [r for r in caplog.records if "クレジット切れを知らせた" in r.getMessage()]
    assert bool(said) is told
