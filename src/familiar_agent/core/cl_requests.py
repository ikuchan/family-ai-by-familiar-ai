"""cl（このサーバで動く対話の Claude Code）への頼み中の記録と、チャンネルの口との受け渡し（環-bj・`設計方針_clに頼む`）。

パジュは、cl が読み込んだチャンネルの口（`mcp/cl_channel`）の Unix ソケットに頼みを送り、返事を引く。道具（`tools/ask_cl`）の
回で答えが出なければ、頼み中として覚え（`agent_state` の `STATE_KEY`）、T（自律機構）の輪が返事を引く。答えが来たら、
呼び手が先回りの知らせ待ち（記-ag）に載せる（居れば知らせ、居なければ来たときに、古くなれば捨てる）。

頼み中はパジュの状態（耳・頭・口・体が何をしているか）ではなく、頼まれたことの記録なので、状態図には描かない（サッカーの
見守りと同じ）。DB の読み書きは同期なので、呼び手が `asyncio.to_thread` で回す。読んで書き直すところは `_LOCK` で順に回す。
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import threading
from datetime import datetime, timedelta
from typing import Any

import aiohttp

from ..store import clock
from . import state_json
from .aio import wait_within

logger = logging.getLogger(__name__)

STATE_KEY = "cl_requests"
#: 口の待ち受けの名前（`mcp/cl_channel/server.py` の `SOCKET` と同じ場所）。
SOCKET_NAME = "familiar-ai-cl.sock"
#: 1 回の受け渡しの上限（秒）。
HTTP_TIMEOUT_SEC = 5.0
#: 頼み中を覚えておく長さ（仮）。過ぎたら答えを待たずに外す。
KEEP = timedelta(hours=24)
#: 覚えておく頼みの数（仮）。多ければ古いほうから外す。
MAX_ITEMS = 10
#: 頼みの文を覚える長さ（字）。知らせの文に添え、長い答えを縮めるときにも渡す。
REQUEST_HEAD = 400
#: T の輪が返事を引く間（秒・2026-12-30 本人「毎秒見る」）。
POLL_SEC = 1.0
#: DB の読み書きに失敗した回のあと、次に引くまで（秒・仮）。毎秒くり返すと、警告でログが埋まる。
RETRY_SEC = 30.0
#: 頼んでからこの間は見張りが引かない。道具がその場で答えを待っているあいだに、見張りも同じ答えを知らせ待ちに載せないため
#: （道具の待ち `tools.ask_cl.WAIT_SEC` と、最後の 1 回の受け渡しを足した長さより長く）。
FRESH = timedelta(seconds=30)
#: 宛先を選んだ頼みは、道具が長く待たないので早く引く（`tools.ask_cl.WAIT_NAMED_SEC` と受け渡し 1 回より長く）。
FRESH_NAMED = timedelta(seconds=8)
#: 知らせ待ちに載せる文の頭と、長さの上限（字・仮）と、知らせ待ちに残す長さ（仮）。
TOLD_AS = "頼まれて cl に聞いた答え"
LOST_AS = "cl に頼んだことが届かなかった"
#: 声で言わない人の答え（口が `private` を付け、本文は渡さない）。頼みの文も添えない（家では、その場に居る人が聞く）。
PRIVATE = "そもそもを見て"
PRIVATE_TOLD = (
    f"頼んだことの答えが来た。中身は分からないので、「答えが来たよ。{PRIVATE}」とだけ言う"
)
#: 上の答えが来たときに家で言う文。AI には書かせない（言い方が崩れると、届いた中身を知っているように聞こえる）。
PRIVATE_SAY = f"答えが来たよ。{PRIVATE}"
DEVICE_PRIVATE = f"頼まれたことの答えが来たよ。{PRIVATE}"
#: 名簿を読み直す間（秒）と、読めなかったときに次に読むまで（秒・仮）。
PEOPLE_SEC = 3600.0
PEOPLE_RETRY_SEC = 60.0
#: 端末へそのまま送る文（主LLM を通らず、読み上げもされるので、主LLM の書いた頼みの文は添えない）。
#: 頭に `asked_when` を付ける。
DEVICE_TOLD = "頼まれたことの答えです。"
DEVICE_LOST = "頼まれたことが、cl に届かなかったみたいです。もう一度頼んでください。"
#: 頼んでからこれより短ければ「さっき」と言う（仮）。
JUST_NOW = timedelta(hours=1)
TELL_MAX = 300
#: これより長い答えは縮めて言う（字・仮）。cl には 60 字くらいと頼んであるが、守られないことがある
#: （出-fc・2026-12-30 本人「A：長ければ縮めて言う」）。
LONG = 100
#: 縮めた文の終わりに付ける。家族が続きを聞いたら、主LLM が cl に頼み直す。
MORE = "続きがあります。"
#: 縮めるのを待つ上限（秒・仮）。試しでは 1〜2 秒だった。過ぎたら、縮めずに届ける。
SHORTEN_WAIT_SEC = 10.0
#: 道具の返りの頭（その場の答え）。前に、答えた人の名前が付く。
ANSWER_HEAD = "の答え："
#: その場の答えに添える、主LLM への頼み（主LLM はどのみち言い直すので、別に縮めない）。
SHORTEN_NOTE = (
    f"（長いので、頼みにいちばん答えている所だけを 60 字くらいで言い、最後に「{MORE}」と添える。"
    "家族が詳しく聞いている回なら、縮めずに言う）"
)
SHORTEN_PROMPT = """次の答えを、声で伝えるために縮めます。頼みにいちばん答えている所だけを抜き出し、話し言葉の 1 文か 2 文、合わせて 60 字くらいで書いてください。
- 残りは、聞かれたらあとで話すので書かない。
- 答えに書いてあることだけを書く。頼みごと、期限、すすめを、答えに無いのに足さない。
- 日付、時刻、金額、数、「できなかった」「まだ」は、答えのとおりに写す。
その文だけを返してください。

頼み：{request}
答え：{answer}"""
TELL_WITHIN = timedelta(hours=12)
_LOCK = threading.Lock()
#: 前の回に口につながらなかったか（毎秒引くので、ログには変わり目だけ書く）。
_away = False
#: 縮めた文（頼みの id → 文）。行に書けなかったときや、知らせたあと外せなかったときに、縮め直して言い方が変わらないように持つ。
_short: "dict[str, str]" = {}


class Unreachable(Exception):
    """口につながらない（cl が居ない・口が無い）。外の障害なので、頼み中は外さない。"""


def socket_path() -> str:
    """口の待ち受けの場所。実行時の場所（`XDG_RUNTIME_DIR`）が無ければ空（口もそこでしか待ち受けない）。"""
    base = os.environ.get("XDG_RUNTIME_DIR") or ""
    return os.path.join(base, SOCKET_NAME) if base else ""


async def _request(
    method: str, path: str, *, json_body: "dict | None" = None
) -> "tuple[int, dict]":
    sock = socket_path()
    if not sock:
        raise Unreachable("XDG_RUNTIME_DIR が無い")
    try:
        conn = aiohttp.UnixConnector(path=sock)
        timeout = aiohttp.ClientTimeout(total=HTTP_TIMEOUT_SEC)
        async with aiohttp.ClientSession(connector=conn, timeout=timeout) as session:
            async with session.request(method, f"http://localhost{path}", json=json_body) as resp:
                try:
                    body = await resp.json(content_type=None)
                except Exception:  # noqa: BLE001
                    body = {}
                return resp.status, body if isinstance(body, dict) else {}
    except (aiohttp.ClientError, OSError, TimeoutError) as exc:
        raise Unreachable(type(exc).__name__) from exc


async def people() -> "list[dict[str, str]]":
    """頼める人の名簿（`to`・`name`・`does`）。名簿の無い古い口（400・404）なら空。読めなければ `Unreachable`。"""
    status, body = await _request("GET", "/people")
    if status in (400, 404):
        return []
    got = body.get("people") if isinstance(body, dict) else None
    if status != 200 or not isinstance(got, list):
        raise Unreachable(f"名簿を読めない（{status}）")
    return [
        {k: str(p.get(k) or "") for k in ("to", "name", "does")}
        for p in got
        if isinstance(p, dict) and p.get("to") and p.get("name")
    ]


async def send(request_id: str, text: str, who: str, to: str = "") -> int:
    """頼みを口へ送り、口の返事の番号（200 は受けた）を返す。`to` は頼む相手（空なら、ふだんの頼みを受ける人）。"""
    body = {"request_id": request_id, "text": text, "who": who, **({"to": to} if to else {})}
    status, _ = await _request("POST", "/ask", json_body=body)
    return status


async def replies(request_id: str, after: int = 0) -> "list[dict] | None":
    """`after` 番目より後の返事（`text`・`done`）。口が知らない番号なら None。つながらなければ `Unreachable`。"""
    status, body = await _request("GET", f"/reply?request_id={request_id}&after={max(after, 0)}")
    if status == 404:
        return None
    if status != 200:
        raise Unreachable(f"HTTP {status}")
    got = body.get("replies")
    return [r for r in got if isinstance(r, dict)] if isinstance(got, list) else []


def answer_of(got: "list[dict]") -> "str | None":
    """返事のうち、答え（`done`）の文。まだ答えが無ければ None。声で言わない人の答えは、本文があっても読まない。"""
    for r in got:
        if r.get("done") is True:
            if r.get("private") is True:
                return PRIVATE
            return str(r.get("text") or "")
    return None


def wants_whole(request: str) -> bool:
    """詳しく・続きを、と頼んでいるか（「手続き」「引き続き」「詳しくなくて」は数えない）。その答えは縮めない。"""
    return re.search(r"(?:詳|くわ)し(?!くな)|詳細|(?<![手き])(?:続|つづ)き", request) is not None


def note_for(result: str) -> str:
    """その場で返った答えが長いとき、主LLM へ渡す文にだけ添える頼み（O に書く版には入れない）。"""
    head, sep, answer = result.partition(ANSWER_HEAD)
    long = bool(sep) and len(head) <= 20 and len(answer) > LONG
    return SHORTEN_NOTE if long else ""


async def shorten(backend: Any, request: str, answer: str) -> str:
    """長い答えを主LLM に縮めさせる。縮められなければ元の答え（届けるほうを取る）。"""
    try:
        got = await wait_within(
            backend.complete(SHORTEN_PROMPT.format(request=request, answer=answer), 200),
            SHORTEN_WAIT_SEC,
        )
    except Exception:  # noqa: BLE001
        logger.warning("cl：長い答えを縮められなかったので、そのまま届ける", exc_info=True)
        return answer
    text = str(got or "").strip()
    if not text or len(text) > LONG:
        logger.info("cl：長い答えが短くならなかったので、そのまま届ける（%d 字）", len(answer))
        return answer
    logger.info("cl：長い答えを縮めた（%d 字 → %d 字）", len(answer), len(text))
    return text if re.search(r"(?<!手)続きがあります。?$", text) else text + MORE


# ── 頼み中の記録（agent_state） ──────────────────────────────────────


def _read() -> "list[dict]":
    ok, raw = state_json.read_checked(STATE_KEY)
    if not ok:
        raise RuntimeError("頼み中を読めなかった")
    return [x for x in raw if isinstance(x, dict) and x.get("id")] if isinstance(raw, list) else []


def _at(x: dict) -> "datetime | None":
    try:
        t = datetime.fromisoformat(str(x.get("at")))
    except (TypeError, ValueError):
        return None
    return t if t.tzinfo is not None else None


def _alive(items: "list[dict]", now: datetime) -> "list[dict]":
    return [x for x in items if (t := _at(x)) is not None and now - t < KEEP]


def remember(
    request_id: str,
    request: str,
    now: datetime,
    *,
    device: str = "",
    person: str = "",
    name: str = "",
) -> bool:
    """答えの出ていない頼みを覚える。書けたら真。`device`・`person` は頼んだ端末の名前と人の id（家は空）。

    `name` は宛先を選んで頼んだ人の名前（空なら、ふだんの頼みを受ける人）。"""
    item = {
        "id": request_id,
        "request": str(request)[:REQUEST_HEAD],
        "at": now.isoformat(),
        "device": device,
        "person": person,
        "name": name,
        "whole": wants_whole(request),
    }
    with _LOCK:
        try:
            items = _alive(_read(), now)
        except RuntimeError:
            return False
        items.append(item)
        if len(items) > MAX_ITEMS:
            logger.warning("cl：頼み中が多いので、古い %d 件を捨てた", len(items) - MAX_ITEMS)
        return state_json.write(STATE_KEY, items[-MAX_ITEMS:])


def pending(now: datetime) -> "list[dict]":
    """頼み中（古くなったものは外して書き直す）。読めなければ RuntimeError。"""
    with _LOCK:
        items = _read()
        alive = _alive(items, now)
        if len(alive) < len(items) and state_json.write(STATE_KEY, alive):
            logger.info("cl：答えの来ないまま古くなった頼み %d 件を外した", len(items) - len(alive))
    return alive


def forget(ids: "list[str]", now: datetime) -> bool:
    """知らせ待ちに載せた頼みを頼み中から外す。"""
    if not ids:
        return True
    with _LOCK:
        try:
            items = _alive(_read(), now)
        except RuntimeError:
            return False
        return state_json.write(STATE_KEY, [x for x in items if x["id"] not in set(ids)])


def _hold(request_id: str, answer: str) -> None:
    """端末へ送れるまで、来た答えを頼み中の行に持つ（待つあいだに cl が起動し直すと、口は答えを忘れる）。"""
    with _LOCK:
        try:
            items = _read()
        except RuntimeError:
            return  # 次の回にまた引く
        for x in items:
            if x["id"] == request_id:
                x["answer"] = answer
        state_json.write(STATE_KEY, items)


def asked_when(at: "datetime | None", now: datetime) -> str:
    """端末へ送る文の頭に付ける、頼んだ時刻（「さっき」「午前8時5分に」「きのうの午後9時に」）。

    端末がつながるまで 24 時間待つので、朝に頼んだ「今日のメール」が夜に届くことがある（2026-12-28 本人「A」）。
    """
    if at is None or now - at < JUST_NOW:
        return "さっき"
    t, today = at.astimezone(clock.local_tz()), now.astimezone(clock.local_tz()).date()
    day = "" if t.date() == today else "きのうの"  # `KEEP` が 24 時間なので、おとといは無い
    minute = f"{t.minute}分" if t.minute else ""
    return f"{day}{'午前' if t.hour < 12 else '午後'}{t.hour % 12}時{minute}に"


def told(request: str, answer: str, *, when: str = "", name: str = "", at: str = "") -> str:
    """知らせ待ちに載せる、答えの文。端末へは、頼んだ時刻（`when`）を頭に付けて、そのまま声になる文にする。"""
    if answer == PRIVATE:
        # 時刻は、2 つ目の知らせを「もう知らせた文」として捨てさせないため（`prefetch._append` は文で比べる）。
        return when + DEVICE_PRIVATE if when else f"{at}{name}に{PRIVATE_TOLD}"
    if name:
        head = (
            f"{when}頼まれて{name}に聞いた答えです。"
            if when
            else f"頼まれて{name}に聞いた答え（頼み：{str(request)[:40]}）："
        )
        return f"{head}{answer}"[:TELL_MAX]
    if when:
        return f"{when}{DEVICE_TOLD}{answer}"[:TELL_MAX]
    return f"{TOLD_AS}（頼み：{str(request)[:40]}）：{answer}"[:TELL_MAX]


def lost(request: str, name: str = "", at: str = "") -> str:
    """知らせ待ちに載せる、頼みが届かなかった文。相手を選んだ頼みは、声で言わない人かが分からないので、頼みの文を添えない。"""
    if name:
        return f"{at}{name}に頼んだことが届かなかった"
    return f"{LOST_AS}（頼み：{str(request)[:40]}）"[:TELL_MAX]


async def settle(now: datetime, backend: Any = None) -> "list[dict]":
    """頼み中の返事を引き、知らせの文（`id`・`what`・頼んだ端末 `device` と人 `person`）を返す。外すのは、知らせ待ちに載せたあとに呼び手が `forget` で行う。

    終わりの形（コード規約「待ちの列の終わりの形」）：答えが来た→知らせる（閉じる）。口が知らない番号（404）→二度と答えが
    来ないので「届かなかった」を知らせる（閉じる）。長い答えは `backend`（主LLM）で縮める。つながらない→外の障害なので、その回はもう引かず、次の回に回す。
    """
    global _away
    items = await asyncio.to_thread(pending, now)
    out: list[dict] = []
    down = False
    shortened = False
    for gone in set(_short) - {str(x["id"]) for x in items}:
        del _short[gone]
    for x in items:
        at = _at(x)
        if at is not None and now - at < (FRESH_NAMED if x.get("name") else FRESH):
            continue  # 道具がまだその場で答えを待っているかもしれない（2 度知らせない）
        name = str(x.get("name") or "")
        to = {k: str(x.get(k) or "") for k in ("id", "device", "person", "request", "name")}
        when = asked_when(at, now) if to["device"] else ""
        clock_at = f"{at.astimezone(clock.local_tz()):%H:%M:%S} に" if at is not None else ""
        if x.get("answer"):
            out.append({**to, "what": told("", str(x["answer"]), when=when, name=name)})
            continue
        if down:
            continue
        try:
            got = await replies(str(x["id"]))
        except Unreachable:
            if not _away:
                logger.info("cl：口につながらないので、頼み中 %d 件はつながるまで待つ", len(items))
            down = True  # もう持っている答えは、このあとも届ける
            continue
        if got is None:
            out.append(
                {
                    **to,
                    "what": when + DEVICE_LOST
                    if when
                    else lost(x.get("request", ""), name, clock_at),
                }
            )
            continue
        answer = answer_of(got)
        if answer is not None:
            if backend is not None and not x.get("whole") and len(answer) > LONG:
                if to["id"] not in _short:
                    if shortened:  # 1 回に 1 件。残りは次の回に（ほかの答えを待たせない）
                        continue
                    shortened = True
                    _short[to["id"]] = await shorten(backend, to["request"], answer)
                answer = _short[to["id"]]
            if to["device"]:
                await asyncio.to_thread(_hold, to["id"], answer[:TELL_MAX])
            out.append(
                {
                    **to,
                    "what": told(x.get("request", ""), answer, when=when, name=name, at=clock_at),
                }
            )
    _away = down
    return out
