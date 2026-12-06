"""作りを変える提案を、いまの図に色で重ねる（環-bb の残り・2026-12-07）。

本人の決定（2026-11-17 の (3)）：足すもの、消すもの、変えるものを色で分けて見せる。
"""

from __future__ import annotations

from familiar_agent import chart_overlay as co
from familiar_agent.parts_chart import mermaid

_NOW = """flowchart TD
  subgraph I["情報処理"]
    CORE["メイン"]
    W["作業記憶"]
    O["記憶"]
  end
  UI["画面"]
  CORE -->|3| W
  W -->|2| O
  UI --> CORE"""


def _lines(text: str) -> "list[str]":
    return [ln.strip() for ln in text.splitlines()]


def test_the_same_chart_comes_back_unchanged():
    """**反証の側**：提案が変えていなければ、色は 1 つも付かない（いまの図のまま）。"""
    assert co.overlay(_NOW, _NOW) == _NOW
    real = mermaid()
    assert co.overlay(real, real) == real


def test_added_parts_and_arrows_are_green_and_sit_in_their_group():
    proposed = (
        _NOW.replace('    O["記憶"]\n', '    O["記憶"]\n    Q["待ち行列"]\n') + "\n  CORE --> Q"
    )
    got = co.overlay(_NOW, proposed)
    lines = _lines(got)
    assert lines.index('Q["待ち行列"]') < lines.index("end")  # 囲みの中に足す
    assert f"style Q {co.ADD}" in lines
    # 矢印は現れた順に 0 から数える。足した矢印は 4 本目（番号 3）。
    assert "CORE --> Q" in lines and f"linkStyle 3 {co.ADD}" in lines


def test_removed_parts_and_arrows_stay_drawn_in_red_dashes():
    proposed = _NOW.replace('  UI["画面"]\n', "").replace("\n  UI --> CORE", "")
    lines = _lines(co.overlay(_NOW, proposed))
    assert 'UI["画面"]' in lines and "UI --> CORE" in lines  # 消すものも描いたまま
    assert f"style UI {co.REMOVE}" in lines
    assert f"linkStyle 2 {co.REMOVE}" in lines


def test_changed_names_and_counts_are_orange_with_the_new_text():
    proposed = _NOW.replace('W["作業記憶"]', 'W["作業記憶（毎回組む）"]').replace(
        "W -->|2| O", "W -->|5| O"
    )
    lines = _lines(co.overlay(_NOW, proposed))
    assert 'W["作業記憶（毎回組む）"]' in lines and f"style W {co.CHANGE}" in lines
    assert "W -->|5| O" in lines and f"linkStyle 1 {co.CHANGE}" in lines


def test_the_cli_overlays_on_the_parts_chart_from_the_code(tmp_path, capsys):
    proposal = tmp_path / "提案.mmd"
    proposal.write_text(mermaid() + '\n  NEW["新しい部品"]', encoding="utf-8")
    assert co.main([str(proposal)]) == 0
    out = capsys.readouterr().out
    assert 'NEW["新しい部品"]' in out and f"style NEW {co.ADD}" in out


def test_an_added_group_is_drawn_as_a_group_with_its_parts_inside():
    """**見直しの指摘**：足す囲みは、ただの箱でなく囲みとして描き、中身を中に入れる。"""
    proposed = _NOW.replace(
        '  UI["画面"]\n', '  UI["画面"]\n  subgraph T["自律"]\n    G["見張り"]\n  end\n'
    )
    lines = _lines(co.overlay(_NOW, proposed))
    at = lines.index('subgraph T["自律"]')
    assert lines[at + 1] == 'G["見張り"]' and lines[at + 2] == "end"
    assert f"style T {co.ADD}" in lines and f"style G {co.ADD}" in lines


def test_moving_a_part_to_another_group_is_orange_and_says_where():
    """**見直しの指摘**：別の囲みへ移す部品にも色を付け、移す先を名前に添える。"""
    proposed = _NOW.replace('    O["記憶"]\n', "").replace(
        '  UI["画面"]\n', '  UI["画面"]\n  O["記憶"]\n'
    )
    lines = _lines(co.overlay(_NOW, proposed))
    assert 'O["記憶（→ 囲みの外へ移す）"]' in lines and f"style O {co.CHANGE}" in lines


def test_lines_it_cannot_read_are_refused_not_skipped(tmp_path, capsys):
    """**見直しの指摘**：読めない矢印を飛ばすと、残す矢印が消すに見え、色の番号もずれる。黙って飛ばさず断る。"""
    proposal = tmp_path / "提案.mmd"
    proposal.write_text(_NOW + "\n  CORE -.-> O", encoding="utf-8")
    now = tmp_path / "いま.mmd"
    now.write_text(_NOW, encoding="utf-8")
    assert co.main([str(now), str(proposal)]) == 2
    assert "CORE -.-> O" in capsys.readouterr().err
    assert co.main([]) == 2
    assert "いまの図.mmd 提案.mmd" in capsys.readouterr().err
