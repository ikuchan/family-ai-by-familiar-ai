"""ふだんのログに残った状態図の事象の列を、本物の状態図に流し直して law に当てる（出-eq・`設計方針_守るべき振る舞いの検証`）。

ログの「状態図 <事象> で移った（<移ったあとの状態>）」の行だけを読む。事象の名前と状態の名前は機械の言葉で、家族の言葉は
入らない。起動ごとのログ（`logs/app.*.log`、夜中に切り替わったかけら `logs/app.log.<日付>`、`app.log`）を書かれた順につなぎ、
起動の行で起動ごとに切って、新しい状態図に流し直し、次を確かめる。

- 流し直した状態図が、ログに残った移ったあとの状態と同じになるか（ずれたら、ログと状態図のどちらかが事象を落としている）
- 設計文書から起こした law（`tests/test_laws_of_the_state_chart.py`）が破れないか

破れたら、law だけで確かめながら事象を 1 つずつ外して、最短の列に縮めて出す（出すのは事象の名前と件数だけ）。
ログは大きいので、ファイルを 1 つずつ順に流し読みする（並べて読まない）。

    uv run python scripts/check_state_log.py [ログのファイル …]
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from test_laws_of_the_state_chart import _check  # noqa: E402

LINE = re.compile(r"状態図 ([a-z_]+) で移った（(.*)）\s*$")
START = re.compile(r"familiar-ai (v[0-9a-f.]+) starting")
HOME = Path.home() / ".cache" / "familiar-ai"


def _first_time(path: Path) -> str:
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if line[:4].isdigit():
                return line[:23]
    return ""


def read_runs(paths: "list[Path]") -> "list[tuple[str, list[str], list[str]]]":
    """ファイルを書かれた順に並べてつなぎ、起動の行（`familiar-ai v… starting`）で起動ごとに切る。

    夜中に切り替わったかけら（`app.log.<日付>`）は、同じ起動の続きなので、つないでから切る（見直しの指摘）。
    起動の行より前の行（最初のファイルの途中から始まる起動）は、初めの状態から流し直せないので捨てる。
    返すのは（版、事象の列、移ったあとの状態の列）。
    """
    runs: list[tuple[str, list[str], list[str]]] = []
    cur: "tuple[str, list[str], list[str]] | None" = None
    for p in sorted(paths, key=_first_time):
        with p.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                if "starting" in line and (m := START.search(line)):
                    cur = (m.group(1), [], [])
                    runs.append(cur)
                    continue
                if cur is None or "状態図 " not in line or "で移った" not in line:
                    continue
                if m := LINE.search(line):
                    cur[1].append(m.group(1))
                    cur[2].append(m.group(2))
    return [r for r in runs if r[1]]


def _first_break(events: "list[str]") -> int:
    """law が初めて破れる長さ（破れたら、それより長い列も破れる）。"""
    lo, hi = 1, len(events)
    while lo < hi:
        mid = (lo + hi) // 2
        if _check(events[:mid], real=True) is not None:
            hi = mid
        else:
            lo = mid + 1
    return lo


def shrink(events: "list[str]") -> "list[str]":
    """law が破れたままになるよう事象を外して、短い列にする。

    まず初めて破れたところで切り（見直しの指摘：長い列のまま外していくと何時間もかかる）、半分ずつ、次に 1 つずつ外す。
    """
    cur = events[: _first_break(events)]
    size = max(1, len(cur) // 2)
    while True:
        i = 0
        while i < len(cur):
            trial = cur[:i] + cur[i + size :]
            if trial and _check(trial, real=True) is not None:
                cur = trial
            else:
                i += size
        if size == 1:
            return cur
        size = max(1, size // 2)


def main(paths: "list[Path]") -> int:
    runs = broke = drift = 0
    for version, events, states in read_runs(paths):
        runs += 1
        if (r := _check(events, real=True, logged=states)) is None:
            continue
        if "ログと違う" in r:
            # 書いた版と今の状態図が違うと、ずれる（見直しの指摘）。ずれた起動は law に当てない。
            drift += 1
            print(f"{version}：{r}（{len(events)} 事象）")
            continue
        broke += 1
        short = shrink(events)
        print(f"{version}：{r}（{len(events)} 事象）→ 最短 {len(short)} 事象：{' → '.join(short)}")
    print(f"起動 {runs} 回・状態がずれた {drift} 回・law が破れた {broke} 回")
    return 1 if broke else 0


if __name__ == "__main__":
    given = [Path(a) for a in sys.argv[1:]]
    if not given:
        logs = HOME / "logs"
        given = sorted(logs.glob("app.*.log")) + sorted(logs.glob("app.log.*")) + [HOME / "app.log"]
    sys.exit(main([p for p in given if p.is_file()]))
