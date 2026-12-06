"""作りを変える提案を、いまの図に色で重ねる（環-bb の残り・2026-12-07）。

本人の決定（2026-11-17 の (3)）：作りを変える提案は、いまの図に提案を重ね、足すもの、消すもの、変えるものを色で分けて見せる。
いまの図はコードから作る（`parts_chart`）。提案は、いまの図を写して書き換えた Mermaid の flowchart として書く。この道具が
2 つを比べ、いまの図に、足す部品と矢印を緑、消す部品と矢印を赤の点線、変える部品と矢印を橙で重ねた図を作る。

読める形は `parts_chart` が出す形だけ（部品 `ID["名前"]`、囲み `subgraph ID["名前"]` … `end`、矢印 `A --> B` と
`A -->|数| B`）。矢印や部品に見えて読めない行（`-.->`、連ね書き、名前の中の `"` など）があれば、黙って飛ばさずに断る
（飛ばすと、残す矢印が消すように見え、色の番号もずれる）。ほかの行（`flowchart TD` など）は、いまの図ではそのまま残し、
提案では読み飛ばす。

使い方：`uv run python -m familiar_agent.chart_overlay 提案.mmd`（いまの部品の図に重ねる）、
`uv run python -m familiar_agent.chart_overlay いまの図.mmd 提案.mmd`（2 つのファイルを比べる）。
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

USAGE = (
    "使い方：uv run python -m familiar_agent.chart_overlay 提案.mmd（いまの部品の図に重ねる）\n"
    "　　　　uv run python -m familiar_agent.chart_overlay いまの図.mmd 提案.mmd（2 つのファイルを比べる）"
)

#: 足す・消す・変えるの色（仮・本人の確認待ち）。部品の塗りは残し、枠だけを変える。
ADD = "stroke:#15803d,stroke-width:4px"
REMOVE = "stroke:#be123c,stroke-width:3px,stroke-dasharray:6 4"
CHANGE = "stroke:#ea580c,stroke-width:4px"

_NODE = re.compile(r'^\s*([A-Za-z_][\w]*)\["([^"]*)"\]\s*$')
_GROUP = re.compile(r'^\s*subgraph\s+([A-Za-z_][\w]*)\["([^"]*)"\]\s*$')
_END = re.compile(r"^\s*end\s*$")
_EDGE = re.compile(r"^\s*([A-Za-z_][\w]*)\s*-->\s*(?:\|([^|]*)\|\s*)?([A-Za-z_][\w]*)\s*$")
#: 矢印か部品に見える行（読めなければ断る）。
_LOOKS_LIKE = re.compile(r'--|-\.|==|~~~|\["|subgraph')


@dataclass
class Chart:
    """読んだ図。部品（囲みも含む）の名前と入っている囲み、矢印とその札。"""

    labels: dict[str, str] = field(default_factory=dict)
    groups: set[str] = field(default_factory=set)
    parent: dict[str, "str | None"] = field(default_factory=dict)
    edges: dict[tuple[str, str], str] = field(default_factory=dict)


def parse(text: str) -> Chart:
    chart = Chart()
    stack: list[str] = []
    for line in text.splitlines():
        if m := _GROUP.match(line):
            chart.labels[m[1]] = m[2]
            chart.parent[m[1]] = stack[-1] if stack else None
            chart.groups.add(m[1])
            stack.append(m[1])
        elif _END.match(line) and stack:
            stack.pop()
        elif m := _NODE.match(line):
            chart.labels[m[1]] = m[2]
            chart.parent[m[1]] = stack[-1] if stack else None
        elif m := _EDGE.match(line):
            chart.edges[(m[1], m[3])] = m[2] or ""
        elif _LOOKS_LIKE.search(line):
            raise ValueError(f"読めない行：{line.strip()}（部品の図の形で書く）")
    return chart


def overlay(current: str, proposed: str) -> str:
    """いまの図に提案を重ねた Mermaid を返す。いまの図の行の並びはそのまま残す。"""
    now, new = parse(current), parse(proposed)
    added = [n for n in new.labels if n not in now.labels]
    removed = {n for n in now.labels if n not in new.labels}
    # 名前を変える部品と、別の囲みへ移す部品（移した先には描き直さず、名前に移す先を添える）。
    moved = {n for n in now.labels if n in new.labels and now.parent[n] != new.parent[n]}
    changed = {n for n in now.labels if n in new.labels and now.labels[n] != new.labels[n]} | moved
    shown = {
        n: new.labels[n] + (f"（→ {_place(new, n)}へ移す）" if n in moved else "") for n in changed
    }

    def added_under(parent: "str | None", indent: str) -> "list[str]":
        """`parent` の中に足す部品と囲み（足す囲みは中身ごと）。"""
        lines: list[str] = []
        for n in added:
            if new.parent[n] != parent:
                continue
            if n in new.groups:
                lines.append(f'{indent}subgraph {n}["{new.labels[n]}"]')
                lines += added_under(n, indent + "  ")
                lines.append(f"{indent}end")
            else:
                lines.append(f'{indent}{n}["{new.labels[n]}"]')
        return lines

    out: list[str] = []
    links: list[str] = []  # 矢印の番号ごとの色（Mermaid は現れた順に 0 から数える）
    stack: list[str] = []
    for line in current.splitlines():
        if m := _GROUP.match(line):
            out.append(_relabel(line, m, shown))
            stack.append(m[1])
            continue
        if _END.match(line) and stack:
            group = stack.pop()
            indent = line[: len(line) - len(line.lstrip())] + "  "
            out += added_under(group, indent)
            out.append(line)
            continue
        if m := _NODE.match(line):
            out.append(_relabel(line, m, shown))
            continue
        if m := _EDGE.match(line):
            key = (m[1], m[3])
            if key not in new.edges:
                links.append(REMOVE)
                out.append(line)
            elif new.edges[key] != (m[2] or ""):
                links.append(CHANGE)
                out.append(_edge(line[: len(line) - len(line.lstrip())], key, new.edges[key]))
            else:
                links.append("")
                out.append(line)
            continue
        out.append(line)
    # 囲みの外へ足す部品と、足す矢印は末尾に置く。
    out += added_under(None, "  ")
    for key, label in new.edges.items():
        if key not in now.edges:
            links.append(ADD)
            out.append(_edge("  ", key, label))
    out += [f"  style {n} {ADD}" for n in added]
    out += [f"  style {n} {REMOVE}" for n in sorted(removed)]
    out += [f"  style {n} {CHANGE}" for n in sorted(changed)]
    out += [f"  linkStyle {i} {s}" for i, s in enumerate(links) if s]
    return "\n".join(out) + ("\n" if current.endswith("\n") else "")


def _relabel(line: str, m: "re.Match[str]", shown: "dict[str, str]") -> str:
    if m[1] not in shown:
        return line
    return line.replace(f'["{m[2]}"]', f'["{shown[m[1]]}"]', 1)


def _place(chart: Chart, n: str) -> str:
    parent = chart.parent[n]
    return chart.labels[parent] if parent else "囲みの外"


def _edge(indent: str, key: "tuple[str, str]", label: str) -> str:
    return f"{indent}{key[0]} -->|{label}| {key[1]}" if label else f"{indent}{key[0]} --> {key[1]}"


def main(argv: "list[str]") -> int:
    if len(argv) == 1:
        from .parts_chart import mermaid

        current, proposed = mermaid(), Path(argv[0]).read_text(encoding="utf-8")
    elif len(argv) == 2:
        current, proposed = (Path(a).read_text(encoding="utf-8") for a in argv)
    else:
        print(USAGE, file=sys.stderr)
        return 2
    try:
        print(overlay(current, proposed))
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
