"""cl（このサーバで動く対話の Claude Code）への頼み中の記録と、チャンネルの口との受け渡し（環-bj・`設計方針_clに頼む`）。

パジュは、cl が読み込んだチャンネルの口（`mcp/cl_channel`）の Unix ソケットに頼みを送り、返事を引く。道具（`tools/ask_cl`）の
回で答えが出なければ、頼み中として覚え（`agent_state` の `STATE_KEY`）、T（自律機構）の輪が返事を引く。来た答えは行に
持ち、頼んだ人だと分かったときに伝える（環-bw・`loop/asker_notice`。端末からの頼みは端末へ）。伝えられないまま
古くなった答えは捨てず、口へ返して（`give_back`）本人の画面に出してもらう。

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

from ..config import MemoryConfig
from ..store import clock
from . import dates_from_now, state_json
from .aio import wait_within

logger = logging.getLogger(__name__)

STATE_KEY = "cl_requests"
#: 口の待ち受けの名前（`mcp/cl_channel/server.py` の `SOCKET` と同じ場所）。
SOCKET_NAME = "familiar-ai-cl.sock"
#: 1 回の受け渡しの上限（秒）。
HTTP_TIMEOUT_SEC = 5.0
#: 頼み中を覚えておく長さ。答えが来ていれば、来てから数える（環-bw・2027-01-01 本人「3日取っておき」）。
KEEP = timedelta(days=3)
#: 覚えておく頼みの数（仮）。多ければ、答えの来ている古いほうから口へ返す。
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
#: 頼んだ人がだれか分からないときの呼びかけの印（あとに名前）。調停はこれを見て、AI に書かせずに決まった文を言う。
CALL_AS = "名前だけ呼ぶ："
#: 頼んだ人へ伝える、機器の求めの中身の頭。
FOR_ASKER = "頼まれていたことの返事が来た"
#: 呼ばれた人への決まった返事。すぐあとに機械が伝えるので、約束の検査に掛けない（`arbiter`）。
CALL_ANSWERS = ("いま言うね", "に直接話すことなんだ")
#: 呼びかけを 1 日に言う回数と、数えておく鍵（環-bw・2027-01-01 本人「1日3度まで」）。
CALLS_A_DAY = 3
CALLS_KEY = "cl_name_calls"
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


def progress_of(got: "list[dict]") -> "tuple[int, str]":
    """途中の知らせ（`done` でない返事）の数と、いちばん新しい文。受けた印だけの文は数えない。声で言わない人の文は読まない。"""
    texts = ["" if r.get("private") else str(r.get("text") or "") for r in got if not r.get("done")]
    texts = [t for t in texts if not re.fullmatch(r"受け(?:た|ました)。?", t.strip())]
    return len(texts), texts[-1].strip() if texts else ""


def _until_of(got: "list[dict]") -> str:
    """答えに付いた期限（過ぎたら言わない）。無ければ空。"""
    return next((str(r.get("until") or "") for r in got if r.get("done") is True), "")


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


def _at(x: dict, key: str = "at") -> "datetime | None":
    try:
        t = datetime.fromisoformat(str(x.get(key)))
    except (TypeError, ValueError):
        return None
    return t if t.tzinfo is not None else None


def _alive(items: "list[dict]", now: datetime) -> "list[dict]":
    """覚えておく行。答えの来た行と口へ返す行は、古くなっても残す（口へ返してから外す）。"""
    return [x for x in items if (t := _at(x)) is not None and (now - t < KEEP or x.get("answer"))]


def _stale(x: dict, now: datetime) -> bool:
    """もう言わずに口へ返す行か（あふれた・答えが来てから `KEEP` を過ぎた・期限を過ぎた）。"""
    if not x.get("answer"):
        return False  # あふれた頼みも、答えが来るまで持つ（口は、答えの無い頼みを返しても画面に出さない）
    if x.get("give_back"):
        return True
    came, until = _at(x, "came") or _at(x), _at(x, "until")
    return (came is not None and now - came >= KEEP) or (until is not None and now >= until)


def remember(
    request_id: str,
    request: str,
    now: datetime,
    *,
    device: str = "",
    person: str = "",
    name: str = "",
    who: str = "",
) -> bool:
    """答えの出ていない頼みを覚える。書けたら真。`device` は頼んだ端末の名前（家は空）、`person`・`who` は頼んだ人の id と名前。

    `name` は宛先を選んで頼んだ人の名前（空なら、ふだんの頼みを受ける人）。"""
    item = {
        "id": request_id,
        "request": str(request)[:REQUEST_HEAD],
        "at": now.isoformat(),
        "device": device,
        "person": person,
        "name": name,
        "who": who,
        "whole": wants_whole(request),
    }
    with _LOCK:
        try:
            items = _alive(_read(), now)
        except RuntimeError:
            return False
        kept = [x for x in items if not x.get("give_back")]
        over = sorted(kept, key=lambda x: not x.get("answer"))[: max(0, len(kept) + 1 - MAX_ITEMS)]
        for x in over:
            x["give_back"] = True
        if over:
            logger.warning("cl：頼み中が多いので、古い %d 件を口へ返す", len(over))
        return state_json.write(STATE_KEY, [*items, item])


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


def _note(request_id: str, **fields: Any) -> bool:
    """頼み中の行に書き足す。書けなければ偽。"""
    with _LOCK:
        try:
            items = _read()
        except RuntimeError:
            return False
        for x in items:
            if x["id"] == request_id:
                x.update(fields)
        return state_json.write(STATE_KEY, items)


def _hold(request_id: str, answer: str, now: datetime, until: str = "") -> bool:
    """伝えられるまで、来た答えを頼み中の行に持つ（待つあいだに cl が起動し直すと、口は答えを忘れる）。書けなければ次の回にまた引く。"""
    return _note(request_id, answer=answer, came=now.isoformat(), until=until)


def heard_progress(request_id: str, count: int) -> bool:
    """途中の知らせを `count` 番目まで伝えた。同じ知らせを 2 度言わない。"""
    return _note(request_id, progress=count)


def give_up(ids: "list[str]") -> bool:
    """何度やっても声にならない答えを、次の回に口へ返す印を付ける。"""
    return all([_note(i, give_back=True) for i in ids])


async def give_back(request_id: str) -> bool:
    """伝えられなかった答えを口へ返す（口が本人の画面に出す）。外してよければ真。つながらなければ `Unreachable`。"""
    status, got = await _request("POST", "/untold", json_body={"request_id": request_id})
    # 口が知らない頼みは外す。`/untold` の無い口の 404（not found）では、答えを消さずに持つ。
    return status == 200 or (status == 404 and got.get("error") == "unknown request_id")


def calls_today(now: datetime) -> int:
    """きょう名前だけ呼んだ回数。読めなければ、もう呼ばない数を返す。"""
    ok, raw = state_json.read_checked(CALLS_KEY)
    if not ok:
        return CALLS_A_DAY
    day = now.astimezone(clock.local_tz()).date().isoformat()
    return int(raw.get("n") or 0) if isinstance(raw, dict) and raw.get("day") == day else 0


def count_call(now: datetime) -> bool:
    """名前だけ呼んだことを数える。"""
    day = now.astimezone(clock.local_tz()).date().isoformat()
    return state_json.write(CALLS_KEY, {"day": day, "n": calls_today(now) + 1})


def asked_when(at: "datetime | None", now: datetime) -> str:
    """端末へ送る文の頭に付ける、頼んだ時刻（「さっき」「午前8時5分に」「きのうの午後9時に」）。

    伝えられるまで待つので、朝に頼んだ「今日のメール」が夜に届くことがある（2026-12-28 本人「A」）。
    """
    if at is None or now - at < JUST_NOW:
        return "さっき"
    t, today = at.astimezone(clock.local_tz()), now.astimezone(clock.local_tz()).date()
    days = (today - t.date()).days
    day = {0: "", 1: "きのうの", 2: "おとといの"}.get(days, f"{t.month}月{t.day}日の")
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


def noted(text: str) -> str:
    """機器の求めの中身のうち、記録に書いてよい形。頼んだ人あての答えは中身を除く（声にしなかった答えが、ほかの人との会話で
    思い出されないように）。ほかの文は、そのまま。"""
    head, found, _ = text.partition(FOR_ASKER)
    return f"{head}{FOR_ASKER}（中身は頼んだ人にだけ伝える）" if found else text


def for_asker(n: dict) -> str:
    """頼んだ人へ家で伝える、機器の求めの中身。何の答えかを先に言わせる（日がたつと、何のことか分からない）。"""
    if n["kind"] == "private":
        return f"頼まれていたことの答え：\n- {PRIVATE_TOLD}"
    about = f"{n['when']}{n['who']}に頼まれた「{n['request'][:40]}」"
    if (
        n["kind"] == "lost" and n["name"]
    ):  # 声で言わない人への頼みかもしれないので、頼みの文を出さない（`lost` と同じ）
        about = f"{n['when']}{n['who']}に頼まれ、{n['name']}に頼んだこと"
    by = f"{n['name']}に聞いた" if n["name"] else ""
    what = {
        "answer": f"の、{by}答え：{n['text']}",
        "progress": f"の、途中の知らせ（答えはまだ）：{n['text']}",
        "lost": "は、相手に届かなかった。もう一度頼んでほしい",
    }[n["kind"]]
    return (
        f"{FOR_ASKER}。いまそばに居る{n['who']}に、いつの何のことかを先に短く言い、続けて返事を伝える。"
        f"返事に無いことは足さない：\n- {about}{what}"
    )


def call_out(names: "list[str]") -> str:
    """頼んだ人がだれか分からないときに、名前だけ呼ぶ機器の求めの中身。"""
    return f"頼んだ人を呼ぶ：\n- {CALL_AS}{'と'.join(names)}"


def call_say(utterance: str) -> str:
    """名前だけ呼ぶ求めなら、言う文（AI には書かせない。中身があるように話すため）。違えば空。"""
    _, found, names = utterance.partition(f"- {CALL_AS}")
    return f"{names.strip()}あての知らせがあるよ" if found else ""


def after_call(names: "list[str]", here: bool, other: bool = False) -> str:
    """名前を呼んだあとの会話で書き手に渡す 1 行。中身を渡していないので、聞かれても作らせない。"""
    to = "と".join(names)
    say = (
        f"いま話しているのは{to}で、この返事のすぐあとに機械が中身を伝える。届いた言葉が、呼ばれたことへの短い返事"
        f"（「なに？」「はい」「{names[0]}だよ」「何の知らせ？」など）なら、「{CALL_ANSWERS[0]}」とだけ答える。聞き返さない"
        if here
        else f"いま話しているのは{to}ではない。届いた言葉が、呼ばれたことへの短い返事（「なに？」など）か、何の知らせかの問いなら、「{to}{CALL_ANSWERS[1]}」とだけ答える"
        if other
        else f"いま話しているのが{to}かは、声で分かっていない。届いた言葉が、呼ばれたことへの短い返事（「なに？」など）なら、"
        f"{to}に直接話すことだと言い、だれかを聞く。違う人だと言われたら、「{to}{CALL_ANSWERS[1]}」とだけ答える"
    )
    return (
        f"さっき自分から「{to}あての知らせがあるよ」と言った。中身はここに無いので、推し量って言わない。{say}。"
        "ほかの話なら、ふつうに答える。"
    )


def _as_of(answer: str, x: dict, now: datetime) -> str:
    """日をまたいで伝える答えの「明日」などを、いまから見た言い方にする。同じ日なら、そのまま。"""
    came = _at(x, "came")
    if came is None or answer == PRIVATE:
        return answer
    here, then = now.astimezone(clock.local_tz()), came.astimezone(clock.local_tz())
    if here.date() == then.date():
        return answer
    days = MemoryConfig().relative_date_max_days
    return dates_from_now.rewrite(
        dates_from_now.absolutize(answer, then.date()), here, max_days=days
    )


def _answered(answer: str, name: str, when: str, x: dict, at: str) -> dict:
    return {
        "kind": "private" if answer == PRIVATE else "answer",
        "text": answer[:TELL_MAX],
        "what": told(str(x.get("request") or ""), answer, when=when, name=name, at=at),
    }


async def settle(now: datetime, backend: Any = None) -> "list[dict]":
    """頼み中の返事を引き、知らせ（`id`・文 `what`・種類 `kind`・頼んだ端末 `device` と人 `person`）を返す。外すのは、伝えたあとに呼び手が `forget` で行う。

    終わりの形（コード規約「待ちの列の終わりの形」）：答えが来た→知らせる（閉じる）。口が知らない番号（404）→二度と答えが
    来ないので「届かなかった」を知らせる（閉じる）。伝えられないまま古くなった→口へ返す（閉じる）。途中の知らせ→1 度だけ
    知らせ、行は残す。長い答えは `backend`（主LLM）で縮める。つながらない→外の障害なので、その回はもう引かず、次の回に回す。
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
        if _stale(x, now):
            if not down:
                try:
                    if await give_back(str(x["id"])):
                        await asyncio.to_thread(forget, [str(x["id"])], now)
                        logger.info("cl：伝えられなかった答えを口へ返した")
                except Unreachable:
                    down = True
            continue
        name = str(x.get("name") or "")
        to = {k: str(x.get(k) or "") for k in ("id", "device", "person", "request", "name", "who")}
        to["when"] = asked_when(at, now)
        when = to["when"] if to["device"] else ""
        clock_at = f"{at.astimezone(clock.local_tz()):%H:%M:%S} に" if at is not None else ""
        if x.get("answer"):
            out.append(
                {**to, **_answered(_as_of(str(x["answer"]), x, now), name, when, x, clock_at)}
            )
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
        if x.get("give_back"):  # あふれた頼み。言わずに、答えを持って次の回に口へ返す
            late = PRIVATE if got is None else answer_of(got)
            if late is not None:
                await asyncio.to_thread(_hold, to["id"], late[:TELL_MAX], now)
            continue
        if got is None:
            out.append(
                {
                    **to,
                    "kind": "lost",
                    "text": "",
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
            until = _until_of(got)
            expired = _stale({"answer": answer, "came": now.isoformat(), "until": until}, now)
            if expired or to["device"] or to["person"]:
                await asyncio.to_thread(_hold, to["id"], answer[:TELL_MAX], now, until)
            if expired:
                continue  # 引いたときには期限を過ぎていた。言わずに、次の回に口へ返す
            out.append({**to, **_answered(answer, name, when, x, clock_at)})
            continue
        count, text = progress_of(got)
        if count > int(x.get("progress") or 0) and text:
            out.append(
                {
                    **to,
                    "kind": "progress",
                    "count": count,
                    "text": text[:TELL_MAX],
                    "what": f"{when}頼まれたことの、途中の知らせです。{text}"[:TELL_MAX],
                }
            )
    _away = down
    return out
