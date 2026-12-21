"""家族に頼まれた調べもの（検索・天気・試合・ニュース）の帰りは、いつも主LLM が答える（2026-12-21・本人の決定）。

18:14・18:15、試合の道具が聞かれたのと別のチームの順位を取ってきたのに、軽量LLM がそのまま短く答えた。帰りの答えを主LLM が
作れば、問いと結果の食い違いに気づいて調べ直せる（今日の帰りの状態で 9 回中 6 回気づいた・近似の試し）。家の記録・予定・
思い出すなど、ほかの道具の帰りと、自分から調べた帰りはいままでどおり。
"""

from __future__ import annotations

import pytest

from familiar_agent.core.completion_kind import kind_of


@pytest.mark.parametrize(
    "action", ["search_deferred", "fetch_deferred", "get_weather", "get_football", "get_news"]
)
def test_a_requested_lookup_goes_only_to_the_main_llm(action):
    got = kind_of(action, failed=False, result="結果", origin="発話")
    assert got == ("頼まれた調べものの答えが届いた", ("reply_full",))


@pytest.mark.parametrize("action", ["recall", "house_rules", "family_schedule"])
def test_other_research_keeps_its_choices(action):
    """反証の側：思い出す・家の決まり・予定の帰りは、いままでどおり軽く返すも選べる。"""
    got = kind_of(action, failed=False, result="結果", origin="発話")
    assert got is not None and "reply_light" in got[1]


@pytest.mark.parametrize("action", ["get_weather", "get_football", "search_deferred"])
def test_a_self_started_lookup_is_unchanged(action):
    """反証の側：自分から調べた帰り（情動）は、いままでどおり黙るか話しかける。"""
    got = kind_of(action, failed=False, result="結果", origin="情動")
    assert got is not None and got[1][0] == "silent"
