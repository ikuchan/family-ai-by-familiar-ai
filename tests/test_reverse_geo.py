"""緯度経度から市区町村を引く口（`io/reverse_geo`・2026-12-13 本人「必要なら市町村名を取り出せばいい」「キャッシュ持って
ください」）。外へはつながない（偽の取りに行く口と、偽の DB を渡す）。"""

from __future__ import annotations

import asyncio
import logging

from familiar_agent.core.device_place import Town
from familiar_agent.io import reverse_geo
from familiar_agent.io.reverse_geo import Locator

MUNI = "GSI.MUNI_ARRAY[\"13101\"] = '13,東京都,13101,千代田区';\n"
LAT, LON = 35.681, 139.767  # 公の地点（東京駅のあたり）
TOWN = Town("13101", "東京都千代田区")


def _locator(answer, calls, *, table=MUNI):
    async def fetch_json(url):
        calls.append(url)
        if isinstance(answer, Exception):
            raise answer
        return answer

    async def fetch_text(url):
        calls.append(url)
        return table

    return Locator(fetch_json=fetch_json, fetch_text=fetch_text)


class _Db:
    """偽の DB（`store/geo_places.GeoPlaceStore` と同じ口）。"""

    def __init__(self):
        self.rows: dict = {}

    def load(self, lat, lon):
        return self.rows.get((lat, lon))

    def save(self, lat, lon, town):
        self.rows[(lat, lon)] = town


def test_a_position_becomes_its_town_and_is_asked_once():
    calls: list = []
    loc = _locator({"results": {"muniCd": "13101", "lv01Nm": "丸の内一丁目"}}, calls)

    async def go():
        first = await loc(LAT, LON)
        n = len(calls)
        return first, await loc(LAT, LON), n

    first, second, n = asyncio.run(go())
    assert first == second == TOWN
    assert calls[0] == reverse_geo.REVERSE_URL.format(lat=LAT, lon=LON)
    assert len(calls) == n  # 同じ所は 2 度引かない


def test_the_sea_or_abroad_is_nothing():
    assert asyncio.run(_locator({}, [])(34.0, 140.5)) is None


def test_a_code_missing_from_the_table_is_nothing():
    assert asyncio.run(_locator({"results": {"muniCd": "99999"}}, [])(LAT, LON)) is None


def test_a_failure_is_nothing_and_the_log_does_not_carry_the_position(caplog):
    caplog.set_level(logging.WARNING)
    err = OSError(f"つながらない {reverse_geo.REVERSE_URL.format(lat=LAT, lon=LON)}")
    assert asyncio.run(_locator(err, [])(LAT, LON)) is None
    assert "OSError" in caplog.text and str(LAT) not in caplog.text and str(LON) not in caplog.text


def test_after_a_failure_it_does_not_ask_again_for_a_while(monkeypatch):
    """引けなかったあとしばらくは引きに行かない（つながらないあいだ、言葉ごとに上限まで待たせない・見直しの指摘）。"""
    now = [100.0]
    monkeypatch.setattr(reverse_geo, "_clock", lambda: now[0])
    calls: list = []
    loc = _locator(OSError("つながらない"), calls)

    async def go():
        assert await loc(LAT, LON) is None
        assert await loc(35.0, 139.0) is None  # 別の地点でも
        n = len(calls)
        now[0] += reverse_geo.BACKOFF_SEC + 1
        await loc(LAT, LON)
        return n, len(calls)

    n, after = asyncio.run(go())
    assert n == 1 and after == 2


def test_a_slow_table_does_not_hold_the_words_and_is_used_as_soon_as_it_is_read(monkeypatch):
    """市区町村の一覧（大きい）を読むのが遅くても、1 回に待つのは上限まで。一覧は裏で読み続け、読み終えたら次の言葉から
    名前になる。読んでいるあいだの待ちきれなさは引く口の失敗ではないので、引きに行かない時間を始めない（見直しの指摘）。"""
    monkeypatch.setattr(reverse_geo, "TIMEOUT_SEC", 0.05)
    monkeypatch.setattr(reverse_geo, "_clock", lambda: 100.0)  # 時は進めない
    tables: list = []

    async def go():
        ready = asyncio.Event()

        async def fetch_json(url):
            return {"results": {"muniCd": "13101"}}

        async def fetch_text(url):
            tables.append(url)
            await ready.wait()
            return MUNI

        loc = Locator(fetch_json=fetch_json, fetch_text=fetch_text)
        first = await loc(LAT, LON)
        ready.set()
        await asyncio.sleep(0.01)
        return first, await loc(LAT, LON)

    first, second = asyncio.run(go())
    assert first is None and second == TOWN
    assert len(tables) == 1  # 待ちきれなくても読み直さない（裏で読み終えたものを使う）


def test_an_unreadable_table_is_a_failure_and_is_read_again_later(monkeypatch, caplog):
    """一覧の形が変わった・誤りのページが返ったときは、空の一覧を持ち続けず失敗とし、あとで読み直す（見直しの指摘）。"""
    now = [100.0]
    monkeypatch.setattr(reverse_geo, "_clock", lambda: now[0])
    caplog.set_level(logging.WARNING)
    tables = ["<html>誤り</html>", MUNI]
    calls: list = []

    async def fetch_json(url):
        return {"results": {"muniCd": "13101"}}

    async def fetch_text(url):
        calls.append(url)
        return tables.pop(0)

    async def go():
        loc = Locator(fetch_json=fetch_json, fetch_text=fetch_text)
        first = await loc(LAT, LON)
        now[0] += reverse_geo.BACKOFF_SEC + 1
        return first, await loc(LAT, LON)

    first, second = asyncio.run(go())
    assert first is None and "ValueError" in caplog.text
    assert second == TOWN and len(calls) == 2


def test_a_place_is_kept_in_the_db_and_read_from_it_after_a_restart():
    """本人「キャッシュ持ってください」（DB に持つ）。引いた市区町村を DB に覚え、起動し直しても外へ引きに行かない。"""
    db = _Db()
    first = _locator({"results": {"muniCd": "13101"}}, [])
    first._store = lambda: db

    async def ask_and_let_it_save():
        got = await first(LAT, LON)
        await asyncio.gather(*first._saving)  # 答えを返してから裏で書く
        return got

    assert asyncio.run(ask_and_let_it_save()) == TOWN
    assert db.rows == {(LAT, LON): TOWN}

    again: list = []
    restarted = _locator(OSError("つながらない"), again)  # 外へ引けば失敗する
    restarted._store = lambda: db
    assert asyncio.run(restarted(LAT, LON)) == TOWN
    assert again == []


def test_nothing_found_is_not_kept():
    db = _Db()
    loc = _locator({}, [])
    loc._store = lambda: db
    assert asyncio.run(loc(34.0, 140.5)) is None
    assert db.rows == {}


def test_a_slow_db_does_not_hold_the_words_past_the_limit(monkeypatch):
    """DB の鍵をほかが長く持っていても、1 回に待つのは上限まで（DB も上限の中・見直しの指摘）。"""
    import threading

    monkeypatch.setattr(reverse_geo, "DB_TIMEOUT_SEC", 0.05)
    held = threading.Event()

    class SlowDb(_Db):
        def load(self, lat, lon):
            held.wait(2.0)
            return None

    loc = _locator({"results": {"muniCd": "13101"}}, [])
    loc._store = SlowDb

    async def go():
        loop = asyncio.get_running_loop()
        started = loop.time()
        got = await loc(LAT, LON)
        return got, loop.time() - started

    got, took = asyncio.run(go())
    held.set()
    # DB を待ちきれなければ覚えていないものとして外へ引く（DB が遅いのは引く口の失敗ではない）
    assert got == TOWN and took < 1.0


def test_a_slow_db_write_does_not_lose_the_answer_or_start_the_backoff(monkeypatch):
    """DB に書くのが遅くても、引けた答えは返り、引きに行かない時間も始めない（書くのは返したあと裏で・見直しの指摘）。"""
    import threading

    monkeypatch.setattr(reverse_geo, "TIMEOUT_SEC", 0.05)
    release = threading.Event()
    calls: list = []

    class SlowSave(_Db):
        def save(self, lat, lon, town):
            release.wait(2.0)

    loc = _locator({"results": {"muniCd": "13101"}}, calls)
    loc._store = SlowSave

    async def go():
        first = await loc(LAT, LON)
        n = len(calls)
        await loc(35.0, 139.0)  # 別の地点は、引きに行く
        return first, n, len(calls)

    first, n, after = asyncio.run(go())
    release.set()
    assert first == TOWN and after == n + 1


def test_the_db_store_is_made_off_the_event_loop():
    """DB の口を作る（接続し直しうる）のもスレッドの中で（イベントループを止めない・見直しの指摘）。"""
    import threading

    made_in: list = []
    loop_thread = threading.get_ident()

    def make():
        made_in.append(threading.get_ident())
        return _Db()

    loc = _locator({"results": {"muniCd": "13101"}}, [])
    loc._store = make
    asyncio.run(loc(LAT, LON))
    assert made_in and loop_thread not in made_in
