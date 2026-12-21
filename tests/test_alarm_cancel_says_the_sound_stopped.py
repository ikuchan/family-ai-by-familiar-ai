"""鳴っているアラームを止めたら、返りに「音を止めた」と言う（出-es・2026-12-22 本人「タイマーと同じにする」）。

鳴ったアラームは「掛かっているもの」に数えないので、音を止めても「掛かっているアラームは無い」とだけ返していた。
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from familiar_agent.tools.alarm import AlarmTool


def _cancel(target, *, rang: bool, active=(), fired=(), broken: bool = False) -> "tuple[str, bool]":
    store = MagicMock()
    store.active.return_value = list(active)
    store.recently_fired.return_value = list(fired)
    if broken:
        store.active.side_effect = RuntimeError("host=secret に届かない")
    oif = MagicMock()
    oif.write = AsyncMock(return_value="obs")
    tool = AlarmTool(
        store=lambda: store,
        oif=oif,
        speaker=lambda: "パパ",
        quiet=lambda: None,
        on_cancel=lambda: rang,
        ask=AsyncMock(),
    )
    return asyncio.run(tool.call("cancel_alarm", {"id": target}))


@pytest.mark.parametrize("target", ["all", 3])
def test_stopping_the_sound_is_told_and_counts_as_done(target):
    text, ok = _cancel(target, rang=True)
    assert text.startswith("音を止めた（") and ok, text


@pytest.mark.parametrize("target", ["all", 3])
def test_nothing_rang_says_nothing_about_the_sound(target):
    """**反証の側**：鳴っていなければ、いままでの返りのまま。"""
    assert "音を止めた" not in _cancel(target, rang=False)[0]


def test_the_sound_is_told_even_when_the_record_fails():
    text, ok = _cancel("all", rang=True, broken=True)
    assert text.startswith("音を止めた") and "まだ鳴るかもしれない" in text and not ok
    assert "secret" not in text


def test_missing_another_alarm_is_still_a_failure():
    """**反証の側**：まだ掛かっているアラームがあるのに違う番号で止めたら、音は止めても失敗として返す。

    成功と返すと、家族には止めたと伝わり、掛かったままのアラームが翌朝鳴る（見直しの指摘）。
    """
    text, ok = _cancel(4, rang=True, active=[{"id": 5}])
    assert "音を止めた" in text and "掛かっていない" in text and not ok


def test_the_alarm_that_just_rang_is_done_even_with_another_one_set():
    text, ok = _cancel(3, rang=True, active=[{"id": 5}], fired=[{"id": 3}])
    assert text.startswith("音を止めた（") and ok


def test_a_failed_second_read_still_says_the_sound_stopped():
    """止めたあとの確かめの読みが落ちても、音を止めたと返し、DB の誤りの文を返りに入れない（見直しの指摘）。"""
    store = MagicMock()
    store.active.return_value = [{"id": 5}]
    store.recently_fired.side_effect = RuntimeError("host=secret に届かない")
    tool = AlarmTool(
        store=lambda: store,
        oif=MagicMock(),
        speaker=lambda: "パパ",
        quiet=lambda: None,
        on_cancel=lambda: True,
        ask=AsyncMock(),
    )
    text, ok = asyncio.run(tool.call("cancel_alarm", {"id": 4}))
    assert text.startswith("音を止めた") and "secret" not in text and not ok
