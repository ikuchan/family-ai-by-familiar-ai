#!/usr/bin/env python3
"""記-an：想起の評価の問いと正解の組を、家の記録から集めて試験用データの表へ書く（`設計方針_想起を測る評価` §5）。

家族の言葉のうち、パジュが前のことを覚えていないと指摘している言葉（Jev のはいの確率 `FORGOT_MIN` 以上）を問いにし、問いより
10 分以上前の記録から、想起とは別の道で候補を集め、正解を Jev に選ばせる。読み書きは `store/recall_eval` だけを通す。
出すのは Jev の版と件数だけで、家族の言葉は出さない。組のある問いは扱わないので、何度回してもよい（正解は問いごとに 3 件まで）。パジュを止めてから回す
（`--check` は書かないので動いたままでよい）。

    uv run python scripts/collect_ki_an_cases.py --check            # 書かずに、問いと正解の数を数える
    uv run python scripts/collect_ki_an_cases.py --limit 3          # 問い 3 つぶんだけ書いて数える
    uv run python scripts/collect_ki_an_cases.py
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import familiar_agent.config as config  # noqa: E402,F401  .env を読む（DATABASE_URL・鍵）。アプリと同じ読み方にする
from familiar_agent.backends.jev import JevClient  # noqa: E402
from familiar_agent.core import jev_judges  # noqa: E402
from familiar_agent.db import get_db  # noqa: E402
from familiar_agent.store import clock  # noqa: E402
from familiar_agent.store.recall_eval import Record, RecallEvalStore  # noqa: E402
from familiar_agent.store.ruri_backfill import app_is_running  # noqa: E402

#: 問いの言葉と候補の本文を Jev に見せる長さ。
TEXT_CHARS = 800
CANDIDATE_CHARS = 300
#: Jev に同時に聞く数。
CONCURRENCY = 4


async def _hits(store: RecallEvalStore, jev, words: "list[Record]") -> "list[Record]":
    """印のある家族の言葉（古い順）。"""
    sem = asyncio.Semaphore(CONCURRENCY)
    probs: "dict[str, float | None]" = {}

    async def one(w: Record) -> None:
        async with sem:
            probs[w.id] = await jev_judges.judge_forgot(
                jev, text=w.text[:TEXT_CHARS], recent=store.recent(w.id)
            )

    await asyncio.gather(*(one(w) for w in words))
    unanswered = sum(1 for p in probs.values() if p is None)
    if unanswered:
        print(f"印を聞けなかった家族の言葉：{unanswered} 件")
    return [w for w in words if (probs.get(w.id) or 0.0) >= jev_judges.FORGOT_MIN]


async def _collect(
    store: RecallEvalStore, jev, hits: "list[Record]", *, write: bool
) -> "tuple[int, int, int]":
    """問いごとに正解を選び、書く。返りは（正解のあった問い、正解の数、書いた組）。"""
    asked = golds = wrote = 0
    for hit in hits:
        if store.has_pairs(hit.id):
            continue  # 回し直しで正解を増やさない（1 つの問いの正解は `GOLD_MAX` 件まで）
        viewpoint = store.viewpoint_of(hit.id)
        cands = store.candidates(hit.id, viewpoint=viewpoint)
        picked = await jev_judges.judge_gold(
            jev,
            text=hit.text[:TEXT_CHARS],
            recent=store.recent(hit.id),
            candidates=[c.text[:CANDIDATE_CHARS] for c in cands],
        )
        if picked:
            asked += 1
            golds += len(picked)
        if write:
            wrote += sum(
                store.add(hit.id, cands[i].id, viewpoint=viewpoint, source="自動") for i in picked
            )
    return asked, golds, wrote


def main() -> int:
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="書かずに数える")
    ap.add_argument("--limit", type=int, default=0, help="問いをこの数だけ扱う（0 は全部）")
    ap.add_argument("--since", default="2026-06-01", help="この日からの家族の言葉を見る")
    ARGS = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    if not ARGS.check and app_is_running():
        print("パジュが動いています。止めてから回してください（`--check` なら動いたままでよい）。")
        return 2
    jev = JevClient.from_env(timeout=20.0)
    if not jev.available:
        print("Jev の鍵が無いので聞けません。")
        return 2
    since = datetime.fromisoformat(ARGS.since).replace(tzinfo=clock.local_tz())
    store = RecallEvalStore(get_db().conn())
    words = store.family_words(since=since)
    hits = asyncio.run(_hits(store, jev, words))
    todo = hits[: ARGS.limit] if ARGS.limit else hits
    asked, golds, wrote = asyncio.run(_collect(store, jev, todo, write=not ARGS.check))
    print(f"Jev の版：{jev.model}")
    print(f"家族の言葉 {len(words)} 件・印 {len(hits)} 件・扱った問い {len(todo)} 件")
    print(f"正解のあった問い {asked} 件・正解 {golds} 件・書いた組 {wrote} 件")
    return 0


ARGS: argparse.Namespace

if __name__ == "__main__":
    raise SystemExit(main())
