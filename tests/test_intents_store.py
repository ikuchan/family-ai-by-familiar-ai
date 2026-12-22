"""意図の台帳の記録（`store/intents`・出-cc・2026-10-13・本人の決定）。

投げたときに 1 行足し、終わったときに状態・失敗の印・結果の字数・終わった時刻を書く。書くのは別スレッドで、順番は
崩さない（終わりの更新が始まりの追加より先に走ると 0 行の更新になる）。書けなくても例外を外へ出さない。
"""

from __future__ import annotations

import asyncio
import os
import uuid

import psycopg2
import psycopg2.extras

from familiar_agent.store import intents

_DB_URL = os.environ["DATABASE_URL"]


def _row(intent_id: str) -> dict:
    with psycopg2.connect(_DB_URL, cursor_factory=psycopg2.extras.RealDictCursor) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM intents WHERE id = %s", (intent_id,))
            got = cur.fetchone()
    return dict(got) if got else {}


def test_an_intent_is_opened_and_ended_in_order():
    iid = str(uuid.uuid4())

    async def go():
        intents.opened(
            iid, request_id="req-1", origin="発話", action="set_timer", query="タイマーを掛ける"
        )
        intents.ended(iid, state=intents.RETURNED, failed=False, result_chars=12)
        await intents.flush()

    asyncio.run(go())
    row = _row(iid)
    assert (row["request_id"], row["origin"], row["action"]) == ("req-1", "発話", "set_timer")
    assert (row["state"], row["failed"], row["result_chars"]) == (intents.RETURNED, False, 12)
    assert row["ended_at"] is not None and row["ended_at"] >= row["opened_at"]


def test_an_open_intent_has_no_end():
    iid = str(uuid.uuid4())

    async def go():
        intents.opened(iid, request_id="req-2", origin="情動", action="look", query="出入口")
        await intents.flush()

    asyncio.run(go())
    row = _row(iid)
    assert row["state"] == intents.OPEN and row["ended_at"] is None


def test_a_broken_db_does_not_raise(monkeypatch, caplog):
    """**反証の側**：書けなくても例外を外へ出さず、警告 1 行だけ。"""

    def boom(*a, **k):
        raise RuntimeError("down")

    monkeypatch.setattr(intents, "_insert", boom)
    intents.opened(str(uuid.uuid4()), request_id="r", origin="発話", action="recall", query="x")
    assert "意図の記録を残せなかった" in caplog.text


def test_the_states_are_named():
    assert (intents.OPEN, intents.RETURNED, intents.ABORTED, intents.CLOSED, intents.LATE) == (
        "開いている",
        "結果が届いた",
        "打ち切った",
        "求めと一緒に閉じた",
        "閉じた後に届いた",
    )


def test_the_last_time_a_place_was_seen_counts_only_what_came_back():
    """前に見た時刻（記-al 決定 165）。投げただけ・失敗・打ち切りは見たことにならず、道は問わない（見直しの指摘）。"""
    action = f"試験の道具{uuid.uuid4()}"

    def put(origin: str, state: "str | None", failed: bool = False) -> None:
        iid = str(uuid.uuid4())
        intents._insert(intent_id=iid, request_id="r", origin=origin, action=action, query="")
        if state is not None:
            intents._update(intent_id=iid, state=state, failed=failed, result_chars=1)

    put("情動", None)
    put("情動", intents.RETURNED, failed=True)
    put("情動", intents.ABORTED)
    put("情動", intents.CLOSED)
    put("情動", intents.LATE)  # 閉じた後に届いた結果は読まずに捨てている
    put("情動", intents.NOT_SENT)  # 使い切った・記憶の答えで済ませた調べもの
    assert intents.last_seen((action,)) == {action: None}
    put("発話", intents.RETURNED)
    first = intents.last_seen((action,))[action]
    put("情動", intents.RETURNED)
    last = intents.last_seen((action, "無い道具"))
    assert first is not None and first.tzinfo is not None
    assert last[action] is not None and last[action] > first and last["無い道具"] is None


def test_the_room_was_seen_only_when_a_picture_was_taken():
    """部屋（look）は、写真の残った観察から読む：see で見た回も数え、撮れなかった回は数えない（見直しの指摘）。"""

    def mark(at: str, image_path: "str | None", direction: str = "観察") -> None:
        with psycopg2.connect(_DB_URL) as conn, conn.cursor() as cur:
            cur.execute(
                "INSERT INTO observations (id, content, timestamp, direction, image_path) "
                "VALUES (%s, '見た。', %s, %s, %s)",
                (str(uuid.uuid4()), at, direction, image_path),
            )

    mark("2099-01-01T00:00:00+00:00", "/tmp/a.jpg")
    mark("2099-01-02T00:00:00+00:00", None)
    mark("2099-01-03T00:00:00+00:00", "/tmp/b.jpg", direction="会話")
    iid = str(uuid.uuid4())
    intents._insert(intent_id=iid, request_id="r", origin="情動", action="look", query="")
    intents._update(intent_id=iid, state=intents.RETURNED, failed=False, result_chars=1)
    at = intents.last_seen(("look",))["look"]
    assert at is not None and at.isoformat().startswith("2099-01-01")
