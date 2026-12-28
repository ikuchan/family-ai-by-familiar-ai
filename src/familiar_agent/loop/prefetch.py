"""先回りして調べたことの知らせ待ち（記-ag 段 2・段 3・2026-11-25・`設計方針_先回りして調べておく`）。

段 2（`keep`）：SEEKING の求めで調べものの結果が届いて閉じたら、軽量LLM に、家族に知らせる値打ちがあるかと、知らせる
中身と、何時間で古くなるかを聞く。値打ちがあれば知らせ待ち（`agent_state` の `STATE_KEY`）に置く。
段 3（`take_due`・`content`）：T（自律機構）の輪が、そばに人が居て黙っていなければ、古くなっていず知らせていないものを
取り出して知らせ済みにし、`機器` の求め `KIND` を積む。話すかどうかと言い方は主LLM が決め、在席の門はいつものまま。門に
止められたら、ほかの言えなかったことと同じく「言いたかったこと」として記録に残り、差し出し直しはしない。古くなったものは
知らせずに捨てる。知らせ済みも古くなるまで残し、判定に見せて同じことを何度も知らせない（同じかは字の一致だけで比べ、
言い換えは判定の頼みの言葉で防ぐ）。

知らせ待ちはパジュの状態（耳・頭・口・体が何をしているか）ではなく、調べた結果の記録なので、状態図には描かない。
DB の読み書きは同期なので、呼び手が `asyncio.to_thread` で回す（`keep` は中で回す）。読んで書き直すところは `_LOCK` で
順に回す（判定の裏の仕事と T の輪が重なっても、片方の書き込みを消さない）。読めなかったときは書かない（空として上書き
しない）。値は `config.DriveConfig` の `prefetch_*`（どれも仮）。

出-as（言えなかったことを保留して人が来たら配ることはしない）の例外で、先回りして調べた結果に限る（本人の決定）。
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import threading
import re
from datetime import date, datetime, timedelta

from ..config import DriveConfig
from ..core import dates_from_now, not_interested, state_json
from ..core.helpers import strip_code_fence
from ..store import clock

logger = logging.getLogger(__name__)

STATE_KEY = "prefetched_notices"
KIND = "調べておいたこと"  # `機器` の求めの種類
#: 先回りの知らせは中身から話し始める（出-em）。書き手が「タイマーとアラームのお知らせです。」で始めた。書き手にも主LLM にも
#: 届くよう知らせの中身に書く。避ける語を名指しすると、その語を言わせ、O の記録にも残るので、することだけを書く。
OPEN_WITH = "調べた中身から話し始めて"
TIMEOUT_SEC = 60.0
PER_TURN = 3  # 1 つの求めで知らせる数（求めの言葉は 500 字で切られる）
_LOCK = threading.Lock()  # 知らせ待ちを読んで書き直すところを順に回す
MAX_TOKENS = 300
_OBJECT = re.compile(r"\{.*\}", re.S)

PROMPT = """あなたは家庭のロボット。家族に聞かれる前に、自分から次のことを調べた。

[いま]
{now}

[調べた結果]
{results}

[もう知らせ待ちにあるか、知らせたこと]
{known}

家族に知らせる値打ちがあるかを決める。値打ちがあるのは、家族が気にかけていそうなことで、新しい結果や情報が分かった
とき（試合の結果など）。調べても分からなかった、前から知られていること、家族に関係が薄いことは
値打ちが無い。もう知らせ待ちにあるか知らせたことと同じなら、値打ちは無い。
調べた結果のページは書かれた日のもので、古いことがある。[いま] より前の日のこと（過ぎた日の天気など）は、新しい情報として
書かれていても、過ぎた日のことは値打ちが無い。
調べた結果が「確認できなかった」「はっきりしない」と言っていれば値打ちは無い。
知らせる中身の日は、[いま] の今日から見た言い方（今日・明日・明後日・◯日（曜日））で書き、ページの「明日」「今週末」を
そのまま写さない。
"date" には、知らせる出来事の日を YYYY-MM-DD で書く。日は、本文に出てくる試合・出来事の日付、本文に書かれた最終更新日、
ページの更新日の順で見る。年は結果の中の年を写し、[いま] の年で補わない（前の年の同じ日のページがある）。結果に年が書かれて
いなければ空にする。

出力は JSON だけにする（説明は書かない）：
{{"tell": true か false, "what": "知らせる中身（1〜2 文・事実だけ）", "date": "出来事の日", "hours": 何時間で古くなるか（数）}}
"""


def _parse(raw: str, today: "date | None" = None) -> "tuple[str, float] | None":
    """返りを（知らせる中身, 古くなるまでの時間）にする。値打ちが無い・読めなければ None。

    `today` を渡せば、出来事の日（`date`）が今日より `prefetch_past_days` 日を超えて前なら None（出-ef・12/03 07:32 に
    去年の同じ日の試合を「今日の結果」として置いた。頼みの言葉だけでは 3 回とも置いた）。日が書かれていなければ見ない。
    """
    m = _OBJECT.search(strip_code_fence(str(raw or "")))
    if m is None:
        return None
    try:
        got = json.loads(m.group(0))
    except ValueError:
        return None
    if not isinstance(got, dict) or got.get("tell") is not True:
        return None
    what = str(got.get("what") or "").strip()
    if not what:
        return None
    cfg = DriveConfig()
    if today is not None:
        try:
            on = date.fromisoformat(str(got.get("date") or "").strip())
        except ValueError:
            on = None
        if on is not None and on < today - timedelta(days=cfg.prefetch_past_days):
            logger.info("先回りして調べた結果：出来事の日が %s で古いので置かない", on)
            return None
    hours = got.get("hours")
    if (
        isinstance(hours, bool)
        or not isinstance(hours, (int, float))
        or not math.isfinite(hours)
        or hours <= 0
    ):
        hours = cfg.prefetch_default_hours
    return what, min(float(hours), cfg.prefetch_max_hours)


def _items() -> "list[dict] | None":
    """知らせ待ちの項目。無ければ空、読めなければ None（呼び手は書かない）。"""
    ok, raw = state_json.read_checked(STATE_KEY)
    if not ok:
        return None
    return [x for x in raw if isinstance(x, dict)] if isinstance(raw, list) else []


def _time(x: dict, key: str) -> "datetime | None":
    """項目の時刻。無い・読めない・時差が無いときは None（読めない項目で輪を止めない）。"""
    try:
        t = datetime.fromisoformat(str(x.get(key)))
    except (TypeError, ValueError):
        return None
    return t if t.tzinfo is not None else None


def _fresh(items: "list[dict]", now: datetime) -> "list[dict]":
    out = []
    for x in items:
        until = _time(x, "until")
        if until is not None and until > now and x.get("what"):
            out.append(x)
    return out


async def keep(agent, results: str, *, now: datetime) -> bool:
    """調べた結果に知らせる値打ちがあれば、知らせ待ちに置く。置いたら True。

    もう知らせ待ちにあるもの、知らせたもの（古くなっていないもの）を判定に見せ、同じことは置かない。軽量LLM が無ければ
    聞かない（主LLM で毎回聞かない）。呼べない・読めないときは置かずに続ける。
    """
    backend = agent._utility_backend
    if backend is agent.backend or not results.strip():
        return False
    items = await asyncio.to_thread(_items)
    if items is None:
        return False
    known = _fresh(items, now)
    prompt = PROMPT.format(
        # 今日の日時（出-ec）。無いと、土曜より前に書かれたページの「土曜は雨」を日曜に新しい知らせとして置いた（11/29）。
        now=clock.now_local_str(now),
        results=results[:2000],
        known="\n".join(f"- {x['what']}" for x in known) or "（無い）",
    )
    logger.debug("先回りの知らせの判定の頼み（%d 字）：%s", len(prompt), prompt)
    try:
        raw = await asyncio.wait_for(backend.complete(prompt, max_tokens=MAX_TOKENS), TIMEOUT_SEC)
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001
        logger.warning("先回りの知らせの判定を呼べなかった（置かない）", exc_info=True)
        return False
    today = now.astimezone().date()
    got = _parse(raw, today=today)
    # 知らせ待ちは最長 24 時間残る。「明日は雨」を次の朝に言わないよう、置いた日から見た日付にする（出-ek・本人
    # 「相対日付による記録を許さない」）。
    what = dates_from_now.absolutize(got[0], today) if got is not None else ""
    if got is None or any(x["what"] == what for x in known):
        logger.info("先回りして調べた結果：知らせる値打ちは無い")
        return False
    # 判定を待つあいだに断られることもあるので、置く直前に読む（記-ap）。読めないときも置かない。
    left_out = await asyncio.to_thread(not_interested.load)
    if (
        left_out is None
        or await not_interested.about(backend, what, not_interested.topics(left_out)) is not False
    ):
        logger.info("先回りして調べた結果：家族が興味を示さなかった話題なので置かない")
        return False
    hours = got[1]
    item = {
        "what": what,
        "at": now.isoformat(),
        "until": (now + timedelta(hours=hours)).isoformat(),
        "found": True,  # 自分から調べたもの（頼まれて覚えた試合の終わりと分ける・記-ap）
    }
    if not await asyncio.to_thread(_append, item, now, DriveConfig().prefetch_max_items):
        return False
    logger.info(
        "先回りして調べた結果を知らせ待ちに置いた（%d 字・%.0f 時間で古くなる）", len(what), hours
    )
    return True


def _append(item: dict, now: datetime, keep_n: int) -> bool:
    """知らせ待ちに 1 件足す（古いものは捨て、多ければ知らせ済みの古いほうから捨てる）。読めなければ書かない。

    同じ文がもう待っていれば足さずに真を返す（同じことを 2 度知らせない）。
    """
    with _LOCK:
        latest = _items()
        if latest is None:
            return False
        items = _fresh(latest, now)
        if any(x.get("what") == item.get("what") for x in items):
            return True
        items.append(item)
        while len(items) > keep_n:
            # 知らせ済みを先に捨てる（まだ知らせていないものを、知らせ済みのために押し出さない・見直しの指摘）。
            told = next((i for i, x in enumerate(items) if x.get("told")), 0)
            items.pop(told)
        return state_json.write(STATE_KEY, items)


def put(item: dict, now: datetime) -> bool:
    """ほかの見張りが知らせ待ちに 1 件載せる口（サッカーの試合の終わり・知-by 段 2）。上限は先回りの知らせと同じ。"""
    return _append(item, now, DriveConfig().prefetch_max_items)


async def drop_refused(backend) -> None:
    """知らせ待ちのうち、いま断られた話題のことを知らせ済みにして、声にしない（記-ap）。"""
    items = await asyncio.to_thread(_items)
    rows = await asyncio.to_thread(not_interested.load)
    left_out = not_interested.topics(rows or [])
    waiting = [x["what"] for x in items or [] if x.get("found") and not x.get("told")]
    gone = {w for w in waiting if await not_interested.about(backend, w, left_out) is not False}
    if gone:
        await asyncio.to_thread(_mark_told, gone)


def _mark_told(whats: "set[str]") -> None:
    with _LOCK:
        items = _items() or []
        hit = [x for x in items if x.get("what") in whats]
        for x in hit:
            x["told"] = True
        if hit and state_json.write(STATE_KEY, items):
            logger.info("先回りの知らせ：断られた話題の %d 件を知らせないことにした", len(hit))


def take_due(*, now: datetime) -> "list[str]":
    """知らせ待ちのうち、古くなっていず知らせていないものを `PER_TURN` 件まで取り出し、知らせ済みにする。

    古くなったものは捨てる。書けなければ何も返さない（書けないまま毎回知らせない）。
    """
    with _LOCK:
        items = _items()
        if not items:
            return []
        fresh = _fresh(items, now)
        due: "list[str]" = []
        for x in fresh:
            if x.get("told"):
                continue
            if len(due) >= PER_TURN:
                break
            x["told"] = True
            due.append(str(x["what"]))
        if not due and len(fresh) == len(items):
            return []
        if not state_json.write(STATE_KEY, fresh):
            return []
    if len(fresh) < len(items):
        logger.info("先回りの知らせ：古くなった %d 件を知らせずに捨てた", len(items) - len(fresh))
    return due


def is_turn(request_text: str) -> bool:
    """その求めが、先回りの知らせの `機器` の求めか（求めの言葉は「[種類] 中身」）。"""
    return str(request_text or "").startswith(f"[{KIND}]")


def content(whats: "list[str]", *, now: "datetime | None" = None, max_days: int = 0) -> str:
    """`機器` の求めの中身。主LLM が、そばに居る家族に知らせるかと言い方を決める。

    知らせ待ちは日付で置いてある（出-ek）。`now`（その場の時計）があれば、知らせる日から見た言い方にして日付を添える
    （W と同じ書き換え・書き手に日付の引き算を任せない）。`max_days` は W と同じ上限（0 なら書き換えない）。
    """
    if now is not None:
        whats = [dates_from_now.rewrite(w, now, max_days=max_days) for w in whats]
    return (
        # 書き手は機器の知らせを「タイマーとアラームのお知らせです。」で始めた（出-em・12/03）。主LLM へ倒れても届くよう中身に書く。
        f"家族に聞かれる前に、先回りして調べておいたこと。そばに居る家族に、{OPEN_WITH}短く知らせる：\n"
        + "\n".join(f"- {w}" for w in whats)
    )
