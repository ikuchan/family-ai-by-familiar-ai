"""まだ終わっていない試合の見守り（知-by 段 2・2026-12-10 本人「終わったら知らせる」・`設計方針_サッカーの試合`）。

家族に聞かれた試合が終わっていなければ覚え（`agent_state` の `STATE_KEY`）、T（自律機構）の輪が試合の番号で終わったかを
引く。終わったら、知らせの文を返す。知らせるのは呼び手（T の輪）が先回りの知らせ待ち（記-ag）に載せて行う（居れば知らせ、
居なければ来たときに知らせ、古くなれば捨てる）。始まってから `KEEP` を過ぎたものは知らせずに捨てる。

見守りはパジュの状態（耳・頭・口・体が何をしているか）ではなく、頼まれたことの記録なので、状態図には描かない（先回りの
知らせ待ちと同じ）。DB の読み書きは同期なので、呼び手が `asyncio.to_thread` で回す。読んで書き直すところは `_LOCK` で順に回す。
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timedelta

from . import football_sources as fs
from . import state_json

logger = logging.getLogger(__name__)

STATE_KEY = "football_watch"
#: 道具の返りに書く印。この行があるときだけ「終わったら知らせる」と言ってよい（約束の見張りが見る）。
WATCH_MARK = "【覚えた】"
#: 始まる前の試合を覚える先の長さ（仮）。これより先の試合は日程として答えるだけ。
HORIZON = timedelta(hours=3)
#: 始まってから覚えておく長さ（仮）。延長と中断を見込んで、過ぎたら知らせずに捨てる。
KEEP = timedelta(hours=4)
#: 覚えておく試合の数（仮）。
MAX_ITEMS = 6
#: 1 回の問いで覚える試合の数の上限（仮）。これより多く動いていれば、どれのことか分からないので覚えない。
WIDE_MAX = 2
#: T の輪が終わったかを引く間（秒・仮）。
POLL_SEC = 300.0
#: 知らせ待ちに載せる文の頭と、知らせ待ちに残す長さ（仮）。居なければ来たときに知らせ、過ぎたら捨てる。
TOLD_AS = "頼まれて覚えていた試合が終わった："
CALLED_OFF_AS = "頼まれて覚えていた試合が、行われなかった："
TELL_WITHIN = timedelta(hours=12)
_LOCK = threading.Lock()


def _read() -> "list[dict]":
    ok, raw = state_json.read_checked(STATE_KEY)
    if not ok:
        raise RuntimeError("見守りを読めなかった")
    return [x for x in raw if isinstance(x, dict)] if isinstance(raw, list) else []


def _write(items: "list[dict]") -> bool:
    return state_json.write(STATE_KEY, items)


def _kickoff(x: dict) -> "datetime | None":
    try:
        t = datetime.fromisoformat(str(x.get("kickoff")))
    except (TypeError, ValueError):
        return None
    return t if t.tzinfo is not None else None


def _alive(items: "list[dict]", now: datetime) -> "list[dict]":
    return [x for x in items if (t := _kickoff(x)) is not None and t + KEEP > now and x.get("id")]


def candidates(events: "list[dict]", now: datetime, *, team: str = "") -> "list[dict]":
    """覚える試合：試合中か、`HORIZON` のうちに始まる試合（ESPN の試合の番号があるもの）。チームで絞られたらそのチームだけ。"""
    out: list[dict] = []
    want = team.strip().lower()
    for ev in events:
        if want and not any(want in fs._names(c) for c in fs._sides(ev)):
            continue
        t = fs._kickoff(ev)
        state, _word = fs._status(ev)
        if t is None or not ev.get("id") or t + KEEP <= now:
            continue  # 始まって `KEEP` を過ぎた試合は見守れないので覚えない（覚えたと言ってすぐ捨てない・出-eo の law）
        if state == "in" or (state == "pre" and now - fs.KICKOFF_LAG <= t <= now + HORIZON):
            out.append({"id": str(ev["id"]), "kickoff": t.isoformat()})
    return out


def add(items: "list[dict]", now: datetime) -> int:
    """見守りに足す。同じ試合は 2 度足さない。前に覚えた試合は押し出さない（約束したので）。

    渡した試合がすべて見守りに収まるときだけ足し、その数（いま足したもの＋前から覚えていたもの）を返す。収まらない・
    読めない・書けないときは 0（一部だけ覚えて「覚えた」と言わない・見直しの指摘）。
    """
    if not items:
        return 0
    with _LOCK:
        try:
            have = _alive(_read(), now)
        except RuntimeError:
            return 0
        known = {x["id"] for x in have}
        new = [x for x in items if x["id"] not in known]
        if len(have) + len(new) > MAX_ITEMS:
            logger.warning(
                "サッカー：覚える上限（%d 試合）を超えるので、%d 試合を覚えなかった",
                MAX_ITEMS,
                len(new),
            )
            return 0
        if new and not _write(have + new):
            return 0
    if new:
        logger.info("サッカー：終わっていない %d 試合を覚えた", len(new))
    return len(items)


def watched(now: datetime) -> "list[str]":
    """終わったかを引く試合の番号（覚えている全部・始まる前の延期や中止も早く分かるように）。"""
    try:
        items = _alive(_read(), now)
    except RuntimeError:
        return []
    return [x["id"] for x in items]


def _line(ev: dict, state: str, now: datetime) -> str:
    """知らせの 1 行。延期・中止は日程の行（日程の窓は「今」から始まるので、始まる時刻を今として並べる）。"""
    kind = "結果" if state == "post" else "日程"
    at = (fs._kickoff(ev) or now) if state == "not" else now
    got = fs.match_lines([ev], kind=kind, now=at, days=0)
    if got:
        return got[0].removeprefix("- ")
    # 日時が読めないときも、名前と得点で知らせる（黙って消さない・見直しの指摘）。
    home, away = fs._sides(ev)
    word = fs._status(ev)[1]
    return f"{word} {fs._name(home)} {fs._score(home)}-{fs._score(away)} {fs._name(away)}".strip()


def settle(got: "dict[str, dict]", now: datetime) -> "list[dict]":
    """引いた試合（番号 → ESPN の試合の形）のうち、終わったもの・延期や中止になったものの知らせ（`id`・`what`）。

    見守りから外すのは、知らせ待ちに載せたあとに呼び手が `forget` で行う（載せられなければ次の回にまた知らせる）。
    古くなったものは、ここで知らせずに捨てる。
    """
    with _LOCK:
        try:
            items = _read()
        except RuntimeError:
            return []
        # 始まる時刻が後へずれた試合は、新しい時刻から数える（ずれただけで捨てない・見直しの指摘）。
        moved = False
        for x in items:
            t = fs._kickoff(got[x["id"]]) if x.get("id") in got else None
            if t is not None and (old := _kickoff(x)) is not None and t > old:
                x["kickoff"], moved = t.isoformat(), True
        alive = _alive(items, now)
        if (moved or len(alive) < len(items)) and _write(alive) and len(alive) < len(items):
            logger.info(
                "サッカー：終わりを確かめられないまま古くなった %d 試合を捨てた",
                len(items) - len(alive),
            )
    out: list[dict] = []
    for x in alive:
        ev = got.get(x["id"])
        if ev is None:
            continue
        state = fs._status(ev)[0]
        if state in ("post", "not"):
            lead = TOLD_AS if state == "post" else CALLED_OFF_AS
            out.append({"id": x["id"], "what": f"{lead}{_line(ev, state, now)}"})
    return out


def forget(ids: "list[str]", now: datetime) -> bool:
    """知らせ待ちに載せた試合を見守りから外す。"""
    if not ids:
        return True
    with _LOCK:
        try:
            items = _alive(_read(), now)
        except RuntimeError:
            return False
        return _write([x for x in items if x["id"] not in set(ids)])
