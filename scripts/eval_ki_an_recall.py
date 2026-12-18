#!/usr/bin/env python3
"""記-an：想起の評価。試験用データの表の問いを本物の想起に通し、正解が上位何件に入るかを数える（`設計方針_想起を測る評価` §6）。

DB は読み取りだけで開く（書こうとしたら落ちる）。想起は W に載せた記録の「思い出した時」（`last_recalled_at`）を書くので、
ここではその書き込みを空にする。重みは家族の言葉の求めと同じ「発話」の重みで、揺らさない（同じ問題集なら同じ順位になる）。
気分の軸は平静の気分で採点する。想起の型（記-ak）は聞かない。関連想起の並びは「思い出した時」を読むので、パジュを動かした
あとでは変わりうる（比べる 2 回は続けて回す）。出すのは件数と順位だけで、家族の言葉は出さない。埋め込みの部品を読み込むので、パジュを止めてから
回す（主記憶が足りなくなるため）。

    uv run python scripts/eval_ki_an_recall.py            # 問いの言葉で想起する
    uv run python scripts/eval_ki_an_recall.py --sanity   # 正解の本文で想起する（正解が上位に来なければ、道具の誤り）
    uv run python scripts/eval_ki_an_recall.py --source 自動   # 自動で集めた組だけ（既定は本人の組）
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

# 読み取りだけの接続にする（libpq が読む）。DB をつなぐ部品を読み込む前に置く。
os.environ["PGOPTIONS"] = (
    os.environ.get("PGOPTIONS", "") + " -c default_transaction_read_only=on"
).strip()
# 評価の道具はマイグレーションを当てない（未適用のファイルがあっても本番へ当てに行かない・見直しの指摘）。起動の
# スクリプトに留める印を書かない決まり（`db.apply_or_hold_migrations`）は、パジュを起動する側の話である。
os.environ["HOLD_MIGRATIONS"] = "1"

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import familiar_agent.config as config  # noqa: E402,F401  .env を読む（DATABASE_URL）。アプリと同じ読み方にする
from familiar_agent.config import MemoryConfig  # noqa: E402
from familiar_agent.db import get_db  # noqa: E402
from familiar_agent.io.oif import OIF, Cue, View  # noqa: E402
from familiar_agent.store.observations import ObservationStore  # noqa: E402
from familiar_agent.store.recall_eval import RecallEvalStore, rank_of  # noqa: E402
from familiar_agent.store.ruri_backfill import app_is_running  # noqa: E402
import familiar_agent.tools.memory as memory_module  # noqa: E402
from familiar_agent.mood_register import REST_PAD  # noqa: E402
from familiar_agent.tools.memory import ObservationMemory  # noqa: E402

#: 想起から受け取る件数。W に載るのは `recall_k` 件だが、外れたときの順位も見るため広く取る。
K_SCAN = 200


def _no_touch(self, obs_ids) -> int:  # noqa: ARG001
    """評価では「思い出した時」を書かない（書くと、評価が次の本物の想起の並びを変える）。"""
    return 0


async def _run(sanity: bool, source: "str | None") -> int:
    ObservationStore.touch_recalled = _no_touch  # type: ignore[method-assign]
    # 気分の軸は、いまの気分でなく平静の気分で採点する（いまの気分で採点すると、回すたびに順位が動く・見直しの指摘）。
    memory_module.load_current_mood = lambda: REST_PAD  # type: ignore[attr-defined]
    store = RecallEvalStore(get_db().conn())
    cases, dropped = store.cases(source=source)
    if not cases:
        print("問いがありません。")
        return 1
    memory = ObservationMemory()
    oif = OIF(memory, for_person=memory.for_person)
    cfg = MemoryConfig()
    weights = cfg.recall_weights("発話")
    texts = store.texts([g for c in cases for g in c.golds]) if sanity else {}
    ranks: "list[int | None]" = []
    for c in cases:
        cues = [texts[g] for g in sorted(c.golds) if g in texts] if sanity else [c.text]
        for cue in cues:
            got = await oif.recall(
                Cue(text=cue),
                View(
                    viewpoint=c.viewpoint,
                    k=K_SCAN,
                    floor=cfg.recall_min_score,
                    weights=weights,
                    time_ref=c.at.timestamp(),
                ),
            )
            ranks.append(
                rank_of(
                    [(m.mi.obs_id or m.mi.id, m.mi.timestamp, m.mi.direction) for m in got],
                    c.golds,
                    query_at=c.at,
                )
            )
    w = cfg.recall_k
    inside = sum(1 for r in ranks if r is not None and r <= w)
    print(
        f"{'正解の本文で引いた' if sanity else '問いの言葉で引いた'}：{len(ranks)} 回（問い {len(cases)} 件）"
    )
    print(f"正解の記録が消えた・隠れたので外した組：{dropped} 件")
    print(f"W（上位 {w} 件）に正解が入った：{inside} 回（{inside / len(ranks):.0%}）")
    print("正解の順位：" + "・".join("―" if r is None else str(r) for r in ranks))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sanity", action="store_true", help="正解の本文で想起する（道具の確かめ）")
    ap.add_argument(
        "--source",
        default="本人",
        help="この出どころの組だけを数える（既定は本人。自動の正解は想起の見つけやすい記録に寄る・決定 (7)。all で全部）",
    )
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    if app_is_running():
        print("パジュが動いています。止めてから回してください（埋め込みの部品を読み込むため）。")
        return 2
    return asyncio.run(_run(args.sanity, None if args.source == "all" else args.source))


if __name__ == "__main__":
    raise SystemExit(main())
