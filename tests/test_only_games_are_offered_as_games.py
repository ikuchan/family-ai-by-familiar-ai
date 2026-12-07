"""遊びとして誘うのは「種類：遊び」のスキルだけ（知-bx・2026-12-07）。

天気のスキルを足すまで、スキルはどれも遊びだったので、`skills/` の全部を遊びとして誘っていた。3 行目に「種類：遊び」と
書いたものだけを遊びとし、天気のようなやり方のスキルは誘わない。
"""

from __future__ import annotations

from familiar_agent.core.skills import SKILLS_DIR, Skill, load_skills


def test_the_kind_line_is_read_and_not_part_of_the_body(tmp_path):
    (tmp_path / "a.md").write_text(
        "# しりとり\nいつ要る：しりとりのとき\n種類：遊び\n- 本文\n", encoding="utf-8"
    )
    (tmp_path / "b.md").write_text(
        "# 天気\nいつ要る：天気を聞かれたとき\n- 本文\n", encoding="utf-8"
    )
    got = {s.name: s for s in load_skills(tmp_path)}
    assert got["しりとり"] == Skill("しりとり", "しりとりのとき", "- 本文", kind="遊び")
    assert got["天気"].kind == ""


def test_the_real_skills_mark_the_games_and_the_weather_is_not_one():
    kinds = {s.name: s.kind for s in load_skills(SKILLS_DIR)}
    assert kinds["しりとり"] == kinds["マジカルバナナ"] == "遊び"
    assert kinds["天気"] == ""


def test_the_loop_offers_only_games():
    from familiar_agent.loop.event_loop import InformationProcessing
    from tests.test_event_loop import _agent

    ip = InformationProcessing(_agent(stream_returns=[]))
    ip._skills = tuple(load_skills(SKILLS_DIR))
    names = ip._game_names()
    assert "しりとり" in names and "天気" not in names
