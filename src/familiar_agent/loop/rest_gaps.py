"""休む（REST）で、反応ごとの期待との差を測って残す（層 1・`設計方針_自尊と期待` の決定 106、109、111・第 1 段）。

まだ夜の差の無い反応を古い順に読み、その反応の日の前の日までの判定の割合を 1 行にして、Jev に反応を読み直させる（文ニ、ホ、
ヘ・`jev_judges.judge_night_gap`）。測った時刻があること自体が測り済みの印なので、休むが 1 日に何度走っても、反応ごとに 1 回
だけ測る。その反応の日の 1 行が足りない反応（始めの数日、留守の続いたあとなど）は、Jev に聞かず、夜の差を空のまま閉じる。畳み（`rest_fold`）とは結ばない
（畳みの見送りや持ち越しで、測り直しと測り漏れが出るため）。

そのあと、今日の期待の基準値（返事の率と返事の温かさ・決定 141）を計算して `agent_state` に残し、この回に測った反応を、
その反応の日の基準値と比べる（`core/expectation`）。比べた差は、まだパジュのふるまい（気分、自尊、選び方）を変えない。
ログは件数と割合だけで、会話の文は出さない。
"""

from __future__ import annotations

import asyncio
import copy
import functools
import logging
from dataclasses import dataclass

from ..config import MemoryConfig
from ..core import expectation as ex
from ..core import jev_judges

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GapsResult:
    measured: int = 0
    waiting: int = 0  # その反応の日の 1 行が足りず、測らずに閉じた
    failed: int = 0  # Jev が答えなかった（その回の残りは聞かず、次の休むで測る）
    closed: int = 0  # Jev が答えたが 3 つそろわず、閉じた


def night_client(jev):
    """夜に使う呼び手。待ち時間だけ長くした写し（元の呼び手は話す前の検査が使うので変えない）。"""
    from ..backends.jev import JevClient

    if not isinstance(jev, JevClient):
        return jev
    night = copy.copy(jev)
    night.timeout = float(MemoryConfig().gap_night_timeout_sec)
    return night


async def measure_gaps(
    agent, *, store=None, only: "list[str] | None" = None, limit: int = 200
) -> GapsResult:
    """まだ測っていない反応を、古い順に `limit` 件まで測る。`only` は試験で行を絞るため。"""
    if store is None:
        from ..store.expectation_gaps import open_store

        store = open_store()
    m = MemoryConfig()
    days, least = int(m.gap_usual_days), int(m.gap_usual_min)
    jev = getattr(agent, "_jev", None)
    if jev is None or not getattr(jev, "available", False):
        await _keep_todays_baseline(
            store, days=days, gaps=[], facts=await _facts(store)
        )  # 基準値は件数と和だけで作る
        return GapsResult()
    jev = night_client(jev)
    me = agent._me_name()  # その場で見せた文と同じ名前（試した文のまま）
    rows = await asyncio.to_thread(functools.partial(store.unmeasured, only=only, limit=limit))
    facts = await _facts(store)
    # 声ごとの期待は、ループの外（別のスレッド）でまとめて作る（材料が多いと、イベントループを止めるため）
    expects = await asyncio.to_thread(_expectations, rows, facts or [], days)
    measured = waiting = failed = closed = 0
    gaps: "list[ex.Gap]" = []

    async def compare(row, ni) -> None:
        try:
            base = await asyncio.to_thread(
                functools.partial(store.expectation, row.created_at, days=days)
            )
            expected = expects.get(row.said_id)
            gaps.append(ex.compare(kind=row.kind, ni=ni, base=base, expected=expected))
        except Exception:  # noqa: BLE001  比べ損ねても、測るのと今日の基準値は続ける
            logger.warning("rest 反応をその日の期待の基準値と比べられなかった", exc_info=True)

    for row in rows:
        if row.kind == ex.SATISFIED:
            # 満足は返事の中身が無いので、Jev に聞かずに閉じる。有無の差だけ比べる（決定 150）
            await asyncio.to_thread(store.set_short, row.said_id, num=0.0, den=0)
            closed += 1
            await compare(row, None)
            continue
        num, den = await asyncio.to_thread(store.usual, row.created_at, days=days)
        if den < least:
            await asyncio.to_thread(store.set_short, row.said_id, num=num, den=den)
            waiting += 1
            continue
        night = await jev_judges.judge_night_gap(
            jev, line=jev_judges.usual_line(num=num, den=den, me=me), state=row.state, me=me
        )
        if (
            night is None
        ):  # 答えが無い（使えない、時間切れ、残高切れ）：残りも聞かず、どの行も閉じない
            failed += 1
            break
        if not night:  # 答えたが 3 つそろわない：聞き直しても同じになりやすいので閉じる
            await asyncio.to_thread(store.set_short, row.said_id, num=num, den=den)
            closed += 1
            continue
        await asyncio.to_thread(store.set_night, row.said_id, num=num, den=den, night=night)
        measured += 1
        await compare(row, night.get("ni"))
    logger.info(
        "rest 期待との差：測った %d・1 行が足りない %d・そろわず閉じた %d・答えなし %d",
        measured,
        waiting,
        closed,
        failed,
    )
    await _keep_todays_baseline(store, days=days, gaps=gaps, facts=facts)
    return GapsResult(measured=measured, waiting=waiting, failed=failed, closed=closed)


EXPECTATION_KEY = "expectation_baseline"
#: 人ごとの問いかけの区切り（決定 145〜148）。声の前に読む（`loop/actions._ask_ctx`）。
BANDS_KEY = "expectation_bands"


async def _facts(store) -> "list[ex.Fact] | None":
    """期待を作る材料。読めなければ None（比べは全体の返事の率に任せ、残してある区切りは上書きしない）。"""
    try:
        return await asyncio.to_thread(store.facts)
    except Exception:  # noqa: BLE001
        logger.warning("rest 期待を作る材料を読めなかった", exc_info=True)
        return None


def _expectations(rows, facts: "list[ex.Fact]", days: int) -> "dict[str, float | None]":
    """測る行ごとの、その声の期待（`core/expectation.expected_presence`）。"""
    by_id = {f.said_id: f for f in facts}
    return {
        row.said_id: (
            None
            if row.said_id not in by_id
            else ex.expected_presence(by_id[row.said_id], facts, days=days)
        )
        for row in rows
    }


def _put_state(key: str, value) -> None:
    import json
    from datetime import datetime, timezone

    from ..db import get_db

    db = get_db()
    with db.lock:
        conn = db.conn()
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO agent_state (state_key, value_json, updated_at) VALUES (%s, %s, %s)"
                " ON CONFLICT (state_key) DO UPDATE SET value_json = EXCLUDED.value_json,"
                " updated_at = EXCLUDED.updated_at",
                (key, json.dumps(value), datetime.now(timezone.utc).isoformat()),
            )
        conn.commit()


def _save_bands(bands: "dict[str, list]") -> None:
    """人ごとの今日の区切りを `agent_state` に残す（マイグレーションは要らない）。"""
    _put_state(BANDS_KEY, bands)


def _save_baseline(base: "ex.Expectation") -> None:
    """今日の期待の基準値を `agent_state` に残す（決定 141。マイグレーションは要らない）。"""
    _put_state(EXPECTATION_KEY, base.to_json_dict())


async def _keep_todays_baseline(
    store, *, days: int, gaps: "list[ex.Gap]", facts: "list[ex.Fact] | None"
) -> None:
    """今日の基準値を計算して残し、この回に比べた差の件数をログに出す。失敗しても休むは続ける。"""
    from datetime import datetime

    from ..store import clock

    try:
        base = await asyncio.to_thread(
            functools.partial(store.expectation, datetime.now(clock.local_tz()), days=days)
        )
        await asyncio.to_thread(_save_baseline, base)
    except Exception:  # noqa: BLE001
        logger.warning("rest 期待の基準値を残せなかった", exc_info=True)
        return
    bands: dict = {}
    try:
        if facts is None:
            raise RuntimeError(
                "材料を読めなかった"
            )  # 空で上書きすると、声の前の 1 行が誰にも出なくなる
        bands = {
            who: ex.bands_to_json(ex.ask_bands(points))
            for who, points in ex.ask_points(facts).items()
        }
        await asyncio.to_thread(_save_bands, bands)
    except Exception:  # noqa: BLE001
        logger.warning("rest 問いかけの区切りを残せなかった", exc_info=True)
    presence = [g.presence for g in gaps if g.presence is not None]
    content = [g.content for g in gaps if g.content is not None]
    logger.info(
        "rest 期待の基準値と比べた：有無 %d 件（平均の差 %s）・中身 %d 件（平均の差 %s）"
        "・今日の返事の率 %s（反応 %d 件）・返事の温かさ %s（%d 件）・問いかけの区切りのある人 %d",
        len(presence),
        f"{sum(presence) / len(presence):+.2f}" if presence else "なし",
        len(content),
        f"{sum(content) / len(content):+.2f}" if content else "なし",
        "なし" if base.reply_rate is None else f"{base.reply_rate:.2f}",
        base.reactions,
        "なし" if base.warmth is None else f"{base.warmth:.2f}",
        base.warmth_n,
        len(bands),
    )
