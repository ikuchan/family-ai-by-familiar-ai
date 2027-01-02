"""スマホなどの端末に返せていないこと（環-br・2026-12-28 本人「返せてないことをサーバ側で覚えておいて欲しい」）。

端末の求めは、答える前にパジュが止まったり端末が切れたりすると、聞かれたことごと消えていた。答えが届くまで DB
（`agent_state` の `STATE_KEY`）に覚え、次につながったときに 1 回だけ「答えますか？」と確かめる（本人「B」）。

- `QUESTION`：端末から聞かれ、まだ答えを送れていない問い。求めごとに 1 行。答えを送れたか、返しようがないと黙ったら消す。
- `MORE`：「続きがあります」と伝えた直後の言葉に黙った（続きを頼まれたのに聞き違えたおそれ・本人「イ」）。cl にもう一度頼めたら消す。

終わりの形：聞くのは 1 件に 1 回。「はい」なら返せていないことに戻し（`reopen`）、ほかの言葉なら消す。答えが無ければ
`ANSWER_WITHIN` で消す。聞けないまま `KEEP` を過ぎたら聞かずに消す。何件かあれば新しいものを聞き、古いものは忘れる。

パジュの状態（耳・頭・口・体）ではなく、頼まれたことの記録なので、状態図には描かない（`cl_requests` と同じ）。DB の読み書きは
同期なので、呼び手が `asyncio.to_thread` で回す。覚えた言葉はログに出さない。
"""

from __future__ import annotations

import logging
import threading
import uuid
from datetime import datetime, timedelta

from . import cl_requests, state_json
from ..store import clock

logger = logging.getLogger(__name__)

STATE_KEY = "device_owed"
#: 端末ごとの、最後に話した人。
LAST_KEY = "device_owed_last"
QUESTION = "問い"
MORE = "続き"
#: 足りない答えを伝えて「もう一度聞く？」と尋ねた（環-bz）。覚えたときから、答えを待っている。
AGAIN = "聞き直し"
#: 覚えておく長さ（2026-12-28 本人。cl の答えを 3 日待つようにしたあとも、聞かれたことは 24 時間のまま）。
KEEP = timedelta(hours=24)
#: 確かめたあと、次の言葉をその答えとして読む長さ（仮）。
ANSWER_WITHIN = timedelta(minutes=10)
#: T の輪が見る間（秒・仮）。アプリは開いているあいだだけつながるので、cl の答えを引く間（30 秒）より短くする。
POLL_SEC = 5.0
#: 覚える字数と、確かめる文に入れる字数。
TEXT_MAX = 500
QUOTE_MAX = 40
_LOCK = threading.Lock()


def _time(x: dict, key: str) -> "datetime | None":
    try:
        t = datetime.fromisoformat(str(x.get(key) or ""))
    except ValueError:
        return None
    return t if t.tzinfo is not None else None


def _alive(x: dict, now: datetime) -> bool:
    at, asked = _time(x, "at"), _time(x, "asked")
    if at is None or now - at >= KEEP:
        return False
    return asked is None or now - asked <= ANSWER_WITHIN


def _load() -> "list[dict] | None":
    ok, raw = state_json.read_checked(STATE_KEY)
    if not ok:
        return None  # 読めないときは書かない（空として上書きしない）
    return [x for x in raw if isinstance(x, dict)] if isinstance(raw, list) else []


def asked_again(device: str, person: str, text: str, now: datetime) -> None:
    """「もう一度聞く？」と尋ねたところなので、次の言葉をその答えとして読む。`text` は「はい」のときにすること。"""
    row = {"id": uuid.uuid4().hex, "device": device, "person": person, "kind": AGAIN}
    row |= {"text": str(text)[:TEXT_MAX], "at": now.isoformat(), "asked": now.isoformat()}
    with _LOCK:
        items = _load()
        if items is not None:
            rest = [x for x in items if _alive(x, now)]
            rest = [x for x in rest if (x.get("device"), x.get("kind")) != (device, AGAIN)]
            state_json.write(STATE_KEY, [*rest, row])


def owe(device: str, person: str, kind: str, text: str, now: datetime, item_id: str = "") -> str:
    """返せていないことを覚えて、その行の番号を返す。`item_id` の行があれば、言葉だけを直す（言い足し）。

    求めごとに自分の行を持ち、ほかの行は触らない（つなぎ直してすぐ話しても、前の問いを失わない）。
    """
    with _LOCK:
        items = _load()
        if items is None:
            return item_id
        alive = [x for x in items if _alive(x, now)]
        text = str(text)[:TEXT_MAX]
        if item_id:  # 行がもう無ければ（返せた・cl に頼み直せた）、足さない
            new = [{**x, "text": text} if x.get("id") == item_id else x for x in alive]
            state_json.write(STATE_KEY, new)
            return item_id
        row = {"id": uuid.uuid4().hex, "device": device, "person": person, "kind": kind}
        row |= {"text": text}
        # 同じ言葉をもう一度聞かれたら、前の行はいらない（いま答えるので、あとで確かめない）
        rest = [
            x for x in alive if x.get("asked") or any(x.get(k) != row[k] for k in row if k != "id")
        ]
        new = [*rest, {**row, "at": now.isoformat()}]
        return row["id"] if state_json.write(STATE_KEY, new) else ""


def _drop(gone) -> None:
    with _LOCK:
        items = _load()
        rest = [x for x in items or [] if not gone(x)]
        if items and len(rest) < len(items):
            state_json.write(STATE_KEY, rest)


def clear(item_id: str) -> None:
    """返せた（または返さなくてよくなった）行を消す。"""
    _drop(lambda x: x.get("id") == item_id)


def clear_more(device: str, person: str, now: datetime) -> None:
    """cl に頼み直せたので、いま覚えたばかりの「続き」を消す。前からある「続き」は、別の頼みかもしれないので残す。"""

    def gone(x: dict) -> bool:
        at = _time(x, "at")
        mine = (x.get("device"), x.get("person"), x.get("kind")) == (device, person, MORE)
        return mine and at is not None and now - at <= ANSWER_WITHIN

    _drop(gone)


def note_person(device: str, person: str) -> None:
    """その端末で最後に話した人を残す（起動し直しても、別の人に問いを見せない）。変わったときだけ書く。"""
    with _LOCK:
        ok, raw = state_json.read_checked(LAST_KEY)
        last = raw if isinstance(raw, dict) else {}
        if ok and last.get(device) != person:
            state_json.write(LAST_KEY, {**last, device: person})


def _waiting(items: "list[dict]", device: str, now: datetime) -> "list[dict]":
    return [x for x in items if x.get("device") == device and x.get("asked") and _alive(x, now)]


def waiting(device: str, now: datetime) -> bool:
    """確かめて、答えを待っているか（そのあいだは、ほかの問いや遅れた答えを重ねない）。"""
    return bool(_waiting(_load() or [], device, now))


def due(now: datetime) -> "list[dict]":
    """まだ確かめていないもの（新しい順）。答えを待っている端末のぶんと、最後に話したのが別の人の端末のぶんは出さない。"""
    with _LOCK:
        items = _load()
        if not items:
            return []
        alive = [x for x in items if _alive(x, now)]
        if len(alive) < len(items):
            state_json.write(STATE_KEY, alive)
    raw = state_json.read_checked(LAST_KEY)[1]
    last = raw if isinstance(raw, dict) else {}
    out = [
        x
        for x in alive
        if not _waiting(alive, str(x.get("device")), now)
        and last.get(x.get("device"), x.get("person")) == x.get("person")
    ]
    return sorted(out, key=lambda x: str(x.get("at")), reverse=True)


def mark_asked(item: dict, now: datetime) -> bool:
    """確かめた印を付ける。同じ人の同じ種類の、もっと古いものは忘れる（つながるたびに 1 つずつ聞かない）。

    書けなければ偽（書けないまま聞くと、何度も聞く）。
    """

    def older(x: dict) -> bool:
        same = all(x.get(k) == item.get(k) for k in ("device", "person", "kind"))
        return same and x != item and str(x.get("at")) <= str(item.get("at"))

    with _LOCK:
        items = _load()
        if not items or item not in items:
            return False
        return state_json.write(
            STATE_KEY,
            [{**x, "asked": now.isoformat()} if x == item else x for x in items if not older(x)],
        )


def asked(device: str, person: str, now: datetime) -> "tuple[str, dict] | None":
    """その人にその端末で確かめて、答えを待っているもの（確かめた文, 行）。消すのは答えを読んだあと（`reopen`・`clear`）。"""
    for x in _waiting(_load() or [], device, now):
        if x.get("person") == person:
            return question(x, _time(x, "asked") or now), x
    return None


def reopen(item_id: str, now: datetime) -> None:
    """「はい」と言われた、または伝えられなかったので、返せていないことに戻す（次につながったら、もう一度確かめる）。"""
    with _LOCK:
        items = _load()
        if items:
            again = [
                {k: v for k, v in x.items() if k != "asked"} | {"back": now.isoformat()}
                if x.get("id") == item_id
                else x
                for x in items
            ]
            state_json.write(STATE_KEY, again)


def asked_text(item: dict, now: datetime) -> str:
    """答えるときに読む問い。時間がたっていれば聞かれた時刻を添える（きのうの夜の「明日」を、今日から数えないように）。"""
    text, at = str(item.get("text") or ""), _time(item, "at")
    if at is None or item.get("kind") in (MORE, AGAIN):
        return text
    tz = clock.local_tz()
    if now - at < cl_requests.JUST_NOW and at.astimezone(tz).date() == now.astimezone(tz).date():
        return text
    # 1 時間たっていなくても、日をまたいでいれば時刻で言う（「さっき」では日が分からない）
    return f"（{cl_requests.asked_when(at, max(now, at + cl_requests.JUST_NOW))}聞かれた）{text}"


def question(item: dict, now: datetime) -> str:
    """端末へ送る、確かめる文。1 時間以上たっていれば、聞かれた時刻を言う（`cl_requests.asked_when`）。"""
    when = cl_requests.asked_when(_time(item, "at"), now)
    if item.get("kind") == MORE:
        return f"{when}お伝えしたことに、まだ続きがあります。聞きますか？"
    if item.get("kind") == AGAIN:
        return f"{when}お伝えしたことは、足りないところがありました。もう一度聞きますか？"
    text = str(item.get("text") or "")
    quote = text if len(text) <= QUOTE_MAX else text[:QUOTE_MAX] + "…"
    return f"{when}聞かれた「{quote}」に、まだ答えていません。答えますか？"
