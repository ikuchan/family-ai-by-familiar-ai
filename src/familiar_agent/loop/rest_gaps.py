"""休む（REST）で、反応ごとの期待との差を測って残す（層 1・`設計方針_自尊と期待` の決定 106、109、111・第 1 段）。

まだ夜の差の無い反応を古い順に読み、その反応の日の前の日までの判定の割合を 1 行にして、Jev に反応を読み直させる（文ニ、ホ、
ヘ・`jev_judges.judge_night_gap`）。測った時刻があること自体が測り済みの印なので、休むが 1 日に何度走っても、反応ごとに 1 回
だけ測る。その反応の日の 1 行が足りない反応（始めの数日、留守の続いたあとなど）は、Jev に聞かず、夜の差を空のまま閉じる。畳み（`rest_fold`）とは結ばない
（畳みの見送りや持ち越しで、測り直しと測り漏れが出るため）。

測って残すだけで、パジュのふるまい（気分、自信、選び方）は変えない。ログは件数だけで、会話の文は出さない。
"""

from __future__ import annotations

import asyncio
import copy
import functools
import logging
from dataclasses import dataclass

from ..config import MemoryConfig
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
    jev = getattr(agent, "_jev", None)
    if jev is None or not getattr(jev, "available", False):
        return GapsResult()
    jev = night_client(jev)
    if store is None:
        from ..store.expectation_gaps import open_store

        store = open_store()
    m = MemoryConfig()
    days, least = int(m.gap_usual_days), int(m.gap_usual_min)
    me = agent._me_name()  # その場で見せた文と同じ名前（試した文のまま）
    rows = await asyncio.to_thread(functools.partial(store.unmeasured, only=only, limit=limit))
    measured = waiting = failed = closed = 0
    for row in rows:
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
    logger.info(
        "rest 期待との差：測った %d・1 行が足りない %d・そろわず閉じた %d・答えなし %d",
        measured,
        waiting,
        closed,
        failed,
    )
    return GapsResult(measured=measured, waiting=waiting, failed=failed, closed=closed)
