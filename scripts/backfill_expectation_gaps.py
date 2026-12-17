#!/usr/bin/env python3
"""過去の反応を、期待との差の表（`expectation_gaps`）へ埋める（`設計方針_自尊と期待` の決定 142）。中身は
`familiar_agent.store.expectation_backfill`。

期待の基準値（返事の率、返事の温かさ）は直近 14 日の反応から作るので、表ができた 12/16 より前の分をここで埋める。12/14 から
は反応の結び目の種類をそのまま使い、それより前は声と家族の言葉を時刻順に並べた近似で読む。その場の判定はアプリと同じ
Jev の問い（`jev_judges.judge_outcome`）で聞き、書くのはアプリの口（`ExpectationGapStore.add`）だけ。そのあと休むと同じ
手順（`rest_gaps.measure_gaps`）で夜の値を測る。夜の値は今日測ったことになるので、返事の温かさが基準値に入るのは明日の
休むからである（今日の基準値は返事の率だけ。過去の日の基準値は、後から測った値で変えない）。近似で作った声の id は `agent_state`
（`expectation_backfill`）に残し、本物の行が 14 日分たまったら外せるようにする。表にもう入っている声は聞き直さないので、
途中で止まっても、何度回してもよい。パジュを止めてから回す（`--check` は書かないので動いたままでよい）。

    uv run python scripts/backfill_expectation_gaps.py --check          # 書かずに、近似と記録の食い違いを数える
    uv run python scripts/backfill_expectation_gaps.py --limit 5        # 少し回して数える
    uv run python scripts/backfill_expectation_gaps.py
    uv run python scripts/backfill_expectation_gaps.py --questions --since 2026-06-01   # 問いかけの声だけを 6 月から

    uv run python scripts/backfill_expectation_gaps.py --unsatisfied --limit 5   # 答えへの返事に Y だけを埋める

`--unsatisfied` は、表にある答えへの返事のうち Y の無い行に、その場で見せた文のまま Y だけを聞いて書く（決定 151、153。
基準と実際を同じ数え方にするため）。夜の値と測った時刻には触らず、夜の値も測らない（閉じた行を開き直さない）。

`--questions` は、問いかけの声（「？」で終わる声）だけを埋める（決定 148）。人ごとの問いかけの区切りは直近 30 回で作るので、
14 日では足りない人の分をさかのぼって埋める。
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import familiar_agent.config as config  # noqa: E402,F401  .env を読む（DATABASE_URL・鍵）。アプリと同じ読み方にする
from familiar_agent.backends.jev import JevClient  # noqa: E402
from familiar_agent.core import jev_judges, parsing, reaction  # noqa: E402
from familiar_agent.core.expectation import is_question  # noqa: E402
from familiar_agent.db import get_db  # noqa: E402
from familiar_agent.loop import rest_gaps  # noqa: E402
from familiar_agent.store import clock  # noqa: E402
from familiar_agent.store import expectation_backfill as eb  # noqa: E402
from familiar_agent.store.expectation_gaps import ExpectationGapStore  # noqa: E402
from familiar_agent.store.ruri_backfill import app_is_running  # noqa: E402

KEY = "expectation_backfill"
#: Y を読めなかった返事に書く印（決定 151。`unsatisfied` は確率なので、負の値は読めなかった印）。
UNREADABLE = -1.0


def _at(text: str) -> datetime:
    dt = datetime.fromisoformat(text)
    return dt if dt.tzinfo else dt.replace(tzinfo=clock.local_tz())


class _Agent:
    """`measure_gaps` が読む口だけを持つ代わり（Jev と、自分の名前）。"""

    def __init__(self, jev, me: str) -> None:
        self._jev, self._me = jev, me

    def _me_name(self) -> str:
        return self._me


def _check(recs, recorded) -> None:
    """近似の読みを、結び目のある声で記録と比べ（締め切りなし）、埋める近似の声を数える（締め切りあり）。"""
    guessed = {o.said_id: o.kind for o, _ in eb.outcomes(recs, gap_sec=ARGS.gap)}
    both = [s for s in recorded if s in {r.id for r in recs}]
    agree = collections.Counter((recorded[s][0], guessed.get(s, "数えない")) for s in both)
    print(f"記録のある声 {len(both)} 件。記録の種類 → 近似の読み：")
    for (rec, gue), n in sorted(agree.items()):
        print(f"  {rec} → {gue}：{n}")
    only = collections.Counter(
        o.kind
        for o, _ in eb.outcomes(recs, gap_sec=ARGS.gap, guess_until=ARGS.until_guess)
        if o.said_id not in recorded
    )
    print("近似で埋める声：" + "、".join(f"{k} {n}" for k, n in sorted(only.items())))


async def _fill(recs, recorded, store, jev, me: str, conn) -> tuple[int, bool]:
    """書いた数と、終わりまで埋めたか（Jev が答えずにやめたら False）。"""
    at = {r.id: r.at for r in recs}
    have = eb.known(conn)
    todo = [
        (o, t)
        for o, t in eb.outcomes(
            recs, gap_sec=ARGS.gap, recorded=recorded, guess_until=ARGS.until_guess
        )
        if o.said_id not in have
        and (not ARGS.questions or is_question(o.said_text))
        and (not ARGS.satisfied or o.kind == reaction.SATISFIED)
    ]
    todo = todo[: ARGS.limit]
    done = 0
    for o, turns in todo:
        talk = reaction.talk_text(turns, me)
        outcome = reaction.outcome_text(o)
        unsat = None
        if o.kind == reaction.SATISFIED:
            emo, good = None, None  # アプリと同じく Jev に聞かない（決定 150）
        else:
            # アプリと同じく、答え（返事を求めない声）への返事にだけ Y を聞く（決定 151）
            answer = any(t.paju and not t.asks and t.obs_id == o.said_id for t in turns)
            emo, _keep, good, unsat = await jev_judges.judge_outcome(
                jev,
                talk=talk,
                outcome=outcome,
                min_conf=0.6,
                me=me,
                ask_unsat=o.kind == reaction.REPLY and answer,
            )
        if o.kind != reaction.SATISFIED and emo is None and good is None:
            # 外の障害（Jev が使えない、時間切れ、残高切れ）。行を書かずにやめ、次に回したときに聞き直す
            print(
                "Jev が答えなかったので、ここでやめます（書いていない声は次に回したときに聞きます）。"
            )
            return done, False
        state = jev_judges.outcome_state(talk=talk, outcome=outcome, me=me)
        if o.said_id not in recorded:
            _remember(
                conn, o.said_id
            )  # 先に印を残す（途中で止まっても、近似の行に印が無いままにならない）
        store.add(
            o.said_id, kind=o.kind, state=state, judged=good, at=at[o.said_id], unsatisfied=unsat
        )
        if ARGS.questions:
            # 区切りに要るのは返事の有無だけ。夜の値の待ちの列に入れない（古い行が上限を埋めて、今日の行に届かなくなる）
            store.set_short(o.said_id, num=0.0, den=0)
        done += 1
    return done, True


def _remember(conn, said_id: str) -> None:
    """近似で作った声の id を 1 つ足して残す（あとで外せるように）。"""
    with conn.cursor() as cur:
        cur.execute("SELECT value_json FROM agent_state WHERE state_key = %s", (KEY,))
        row = cur.fetchone()
        old = (
            json.loads((row[0] if isinstance(row, tuple) else row["value_json"]) or "{}")
            if row
            else {}
        )
        ids = sorted(set(old.get("approx", [])) | {said_id})
        value = {"approx": ids, "gap_sec": ARGS.gap, "at": datetime.now(timezone.utc).isoformat()}
        cur.execute(
            "INSERT INTO agent_state (state_key, value_json, updated_at) VALUES (%s, %s, %s)"
            " ON CONFLICT (state_key) DO UPDATE SET value_json = EXCLUDED.value_json, updated_at = EXCLUDED.updated_at",
            (KEY, json.dumps(value), value["at"]),
        )
    conn.commit()


async def _fill_unsatisfied(conn, store, jev, me: str, limit: int) -> "tuple[int, bool]":
    """答えへの返事で Y の無い行に Y を書く（古い順・`limit` 件まで）。Jev が答えなければそこでやめる。"""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT g.said_id, g.state FROM expectation_gaps g "
            "JOIN observations o ON o.id = g.said_id JOIN observations p ON p.id = o.parent_id "
            "WHERE g.kind = %s AND g.unsatisfied IS NULL AND p.direction = '発話' "
            "ORDER BY g.created_at LIMIT %s",
            (reaction.REPLY, limit),
        )
        rows = [tuple(r) if isinstance(r, tuple) else tuple(r.values()) for r in cur.fetchall()]
    conn.commit()
    done = 0
    skipped = 0
    for sid, state in rows:
        ok, y = await jev_judges.judge_unsatisfied(jev, state=str(state), me=me)
        if not ok:
            print(
                "Jev が答えなかったので、ここでやめます（書いていない行は次に回したときに聞きます）。"
            )
            return done, False
        if y is None:
            # 答えたが Y を読めない：読めなかった印（−1）を書いて閉じる（残すと、古い行が上限を埋めて毎回同じ行で
            # 止まる）。印は 0.5 に届かないので、実際は返事の有無で数える（`expectation.achieved`）
            store.set_unsatisfied(str(sid), UNREADABLE)
            skipped += 1
            continue
        store.set_unsatisfied(str(sid), y)
        done += 1
    if skipped:
        print(f"Y を読めず、読めなかった印を書いた返事：{skipped} 件")
    return done, True


def main() -> int:
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__)
    today = datetime.now(clock.local_tz()).replace(hour=0, minute=0, second=0, microsecond=0)
    ap.add_argument(
        "--since",
        default=(today - timedelta(days=15)).isoformat(),
        help="この時刻より後の記録を見る",
    )
    ap.add_argument("--until", default=None, help="この時刻より前の記録を見る（無ければ今まで）")
    ap.add_argument(
        "--gap", type=float, default=60.0, help="これより空いたら別の会話とみなす秒（仮）"
    )
    ap.add_argument("--limit", type=int, default=100_000, help="Jev に聞く反応の上限")
    ap.add_argument("--check", action="store_true", help="書かずに、近似と記録の食い違いを数える")
    ap.add_argument("--questions", action="store_true", help="問いかけの声だけを埋める（決定 148）")
    ap.add_argument(
        "--unsatisfied",
        action="store_true",
        help="答えへの返事に Y だけを埋める（決定 151、153・夜の値は開き直さない）",
    )
    ap.add_argument(
        "--satisfied",
        action="store_true",
        help="満足だけを、結び目が書かれ始めた後も近似で埋める（決定 150・満足は結び目を持たない）",
    )
    ARGS = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    conn = get_db().conn()
    since = _at(ARGS.since)
    until = _at(ARGS.until) if ARGS.until else datetime.now(timezone.utc)
    if ARGS.satisfied:
        # アプリが最後に反応を書いた時刻までにする（それより後の声は、アプリがまだ結んでいないことがある。先に近似の
        # 満足を書くと、あとでアプリが書く本当の反応が重なって捨てられる）
        with conn.cursor() as cur:
            cur.execute("SELECT max(created_at) FROM expectation_gaps")
            last = cur.fetchone()
        conn.commit()
        last_at = last[0] if isinstance(last, tuple) else (last or {}).get("max")
        if last_at is not None:
            until = min(until, last_at)
    recs = eb.read_records(conn, since=since, until=until)
    recorded = eb.read_recorded(conn)
    # 結び目のある日からは近似で作らない。満足は結び目を持たないので、満足だけを埋めるときは締め切らない
    ARGS.until_guess = None if ARGS.satisfied else eb.first_recorded(conn)
    if ARGS.check:
        _check(recs, recorded)
        return 0
    if app_is_running():
        print(
            "パジュが動いています。止めてから回してください（同じ表に休むと重なって書かないため）。"
        )
        return 2
    jev = JevClient.from_env(timeout=20.0)
    if not jev.available:
        print("Jev が使えません（鍵が無い）。")
        return 2
    me = parsing.me_name(parsing.parse_me_names(parsing.read_me_md()))
    store = ExpectationGapStore(conn)
    if ARGS.unsatisfied:
        n, whole = asyncio.run(_fill_unsatisfied(conn, store, jev, me, ARGS.limit))
        print(f"Y を書いた返事：{n} 件（{'全部' if whole else '途中まで'}）")
        return 0
    n, whole = asyncio.run(_fill(recs, recorded, store, jev, me, conn))
    print(f"その場の判定を書いた反応：{n} 件")
    if ARGS.questions or ARGS.satisfied:
        print(
            "問いかけの声か満足だけを埋めたので、ここでは夜の値は測りません（次の休むが閉じます）。"
        )
        return 0
    if ARGS.limit < 100_000 or not whole:
        # 埋め終わる前に夜の値を測ると、基準の数が足りない行（アプリが書いた今日の行も）が、測れないまま閉じてしまう
        print("埋め終わっていないので、夜の値は測りません。全部を埋めたときに測ります。")
        return 0
    r = asyncio.run(rest_gaps.measure_gaps(_Agent(jev, me), store=store, limit=100_000))
    print(
        f"夜の値：測った {r.measured}・1 行が足りない {r.waiting}・そろわず閉じた {r.closed}・答えなし {r.failed}"
    )
    return 0


ARGS: argparse.Namespace

if __name__ == "__main__":
    raise SystemExit(main())
