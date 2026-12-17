"""休む（REST）で、反応ごとの期待との差を測って残す（層 1・`設計方針_自尊と期待` の決定 106、109、111・第 1 段）。

まだ夜の差の無い反応を古い順に読み、その反応の日の前の日までの判定の割合を 1 行にして、Jev に反応を読み直させる（文ニ、ホ、
ヘ・`jev_judges.judge_night_gap`）。測った時刻があること自体が測り済みの印なので、休むが 1 日に何度走っても、反応ごとに 1 回
だけ測る。その反応の日の 1 行が足りない反応（始めの数日、留守の続いたあとなど）は、Jev に聞かず、夜の差を空のまま閉じる。畳み（`rest_fold`）とは結ばない
（畳みの見送りや持ち越しで、測り直しと測り漏れが出るため）。

そのあと、今日の期待の基準値（返事の率と返事の温かさ・決定 141）を計算して `agent_state` に残し、この回に測った反応を、
その反応の日の基準値と比べる（`core/expectation`）。閉じる行ごとに、閉じる前に 1 回だけ自尊を期待との差で動かして残す
（決定 153）。比べた差と自尊は、まだパジュのふるまい（気分、選び方）を変えない。
ログは件数と割合だけで、会話の文は出さない。
"""

from __future__ import annotations

import asyncio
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
    from ..backends.judge import JudgeClient

    if not isinstance(jev, (JevClient, JudgeClient)):
        return jev
    return jev.with_timeout(float(MemoryConfig().gap_night_timeout_sec))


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
    measured = waiting = failed = closed = 0
    gaps: "list[ex.Gap]" = []
    by_id = {f.said_id: f for f in facts or []}
    try:
        esteem, since = await asyncio.to_thread(_load_esteem_since)
    except Exception:  # noqa: BLE001  外の障害：行を閉じない（閉じると自尊に数えられないまま残る）
        logger.warning("rest 自尊を読めなかったので、今夜は行を閉じない", exc_info=True)
        await _keep_todays_baseline(store, days=days, gaps=[], facts=facts)
        return GapsResult(failed=1)
    if facts is None:  # 外の障害：同じく行を閉じない
        await _keep_todays_baseline(store, days=days, gaps=[], facts=None)
        return GapsResult(failed=1)
    moved: "list[float]" = []

    async def compare(row, ni) -> bool:
        """閉じる行を、その日の基準と比べ、自尊を動かして残す。行を閉じるどの枝でも、閉じる前に 1 回だけ呼ぶ（決定 153）。
        失敗（外の障害）なら False：呼び手はその行を閉じずに、その回をやめる（閉じると自尊に数えられないまま残る）。"""
        nonlocal esteem
        try:
            base = await asyncio.to_thread(
                functools.partial(store.expectation, row.created_at, days=days)
            )
            fact = by_id.get(row.said_id)
            # 声ごとの期待は、ループの外（別のスレッド）で作る（材料が多いと、イベントループを止めるため）
            got = (
                None
                if fact is None
                else await asyncio.to_thread(
                    functools.partial(
                        _terms, fact, facts or [], fallback=base.reply_rate, days=days
                    )
                )
            )
            gaps.append(
                ex.compare(
                    kind=row.kind,
                    ni=ni,
                    base=base,
                    expected=None if got is None else got[0],
                    actual=None if got is None else got[1],
                )
            )
            if fact is not None and got is not None and fact.at >= since:
                # 自尊を始める前の行（埋める道具が書いた過去の反応）では動かさない（過去を数え直さない）
                # 期待は基準＋見込みの差（決定 152）。実際は基準と同じ数え方（`ex.terms`）
                exp = got[2]
                esteem = ex.esteem_step(esteem, actual=got[1], expected=exp)
                moved.append(got[1] - exp)
                await asyncio.to_thread(
                    _save_esteem, esteem
                )  # 行ごとに残す（途中で止まっても失わない）
        except Exception:  # noqa: BLE001  行を閉じずに、この回をやめる。今日の基準値は続ける
            logger.warning("rest 反応をその日の期待の基準値と比べられなかった", exc_info=True)
            return False
        return True

    for row in rows:
        if row.kind == ex.SATISFIED:
            # 満足は返事の中身が無いので、Jev に聞かずに閉じる。有無の差だけ比べる（決定 150）
            if not await compare(row, None):
                failed += 1
                break
            await asyncio.to_thread(store.set_short, row.said_id, num=0.0, den=0)
            closed += 1
            continue
        num, den = await asyncio.to_thread(store.usual, row.created_at, days=days)
        if den < least:
            if not await compare(row, None):
                failed += 1
                break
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
        if not await compare(row, night.get("ni") if night else None):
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
    if moved:
        logger.info(
            "rest 自尊を動かした：%d 件（差の平均 %+.2f）・自尊 %.3f",
            len(moved),
            sum(moved) / len(moved),
            esteem,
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


def _terms(fact, facts, *, fallback, days) -> "tuple[float, float, float] | None":
    """その声の (基準, 実際, 自尊に使う期待〔基準＋見込みの差〕)。比べられなければ None。"""
    got = ex.terms(fact, facts, fallback=fallback, days=days)
    if got is None:
        return None
    base, actual, source = got
    # 見込み P は満足の見込みなので、満足の側で数えた基準（声の種類の率）にだけ足す
    exp = ex.esteem_expectation(fact, facts, base=base, days=days) if source == ex.ORIGIN else base
    return base, actual, exp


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


#: 自尊の値（決定 153）。欲求の esteem（`drive_register`）とは別のもの。
ESTEEM_KEY = ex.ESTEEM_KEY


def _load_esteem() -> float:
    return _load_esteem_since()[0]


def _load_esteem_since():
    """残してある自尊と、数え始めた時刻（家の時間・aware）。無ければ始めの値（上限・今のパジュのまま・決定 118）と
    今にして、すぐ残す。始めた時刻より前に書かれた反応（埋める道具が書いた過去の反応）は自尊に数えない。"""
    import json
    from datetime import datetime, timezone

    from ..db import get_db

    db = get_db()
    with db.lock:
        conn = db.conn()
        with conn.cursor() as cur:
            cur.execute("SELECT value_json FROM agent_state WHERE state_key = %s", (ESTEEM_KEY,))
            row = cur.fetchone()
        conn.commit()
    if row is None:
        now = datetime.now(timezone.utc)
        _save_esteem(ex.ESTEEM_TOP, since=now)
        return ex.ESTEEM_TOP, now
    raw = row[0] if isinstance(row, tuple) else row["value_json"]
    data = json.loads(raw) if isinstance(raw, str) else raw
    data = data if isinstance(data, dict) else {}
    try:
        value = min(ex.ESTEEM_TOP, max(0.0, float(data["value"])))
    except (KeyError, TypeError, ValueError):
        value = ex.ESTEEM_TOP
    try:
        since = datetime.fromisoformat(str(data["since"]))
        if since.tzinfo is None:
            raise ValueError("時差の無い時刻")
    except (KeyError, TypeError, ValueError):
        # 始めた時刻が無ければ今にして残す（過去の行を数え直さない）
        since = datetime.now(timezone.utc)
        _save_esteem(value, since=since)
    return value, since


def _save_esteem(value: "float | None", *, since=None) -> None:
    """自尊（と数え始めた時刻）を `agent_state` に残す（マイグレーションは要らない）。`since` を渡さなければ、残してある
    時刻を引き継ぐ。None は消す（試験で始めに戻すため）。"""
    from ..db import get_db

    if value is None:
        db = get_db()
        with db.lock:
            conn = db.conn()
            with conn.cursor() as cur:
                cur.execute("DELETE FROM agent_state WHERE state_key = %s", (ESTEEM_KEY,))
            conn.commit()
        return
    if since is None:
        import json

        db = get_db()
        with db.lock:
            conn = db.conn()
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT value_json FROM agent_state WHERE state_key = %s", (ESTEEM_KEY,)
                )
                row = cur.fetchone()
            conn.commit()
        if row is not None:
            raw = row[0] if isinstance(row, tuple) else row["value_json"]
            data = json.loads(raw) if isinstance(raw, str) else raw
            since = data.get("since") if isinstance(data, dict) else None
        if since is None:  # 引き継ぐ時刻が無ければ今（過去の行を数え直さない）
            from datetime import datetime, timezone

            since = datetime.now(timezone.utc)
    out: "dict[str, object]" = {"value": round(float(value), 4)}
    if since is not None:
        out["since"] = since if isinstance(since, str) else since.isoformat()
    _put_state(ESTEEM_KEY, out)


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
