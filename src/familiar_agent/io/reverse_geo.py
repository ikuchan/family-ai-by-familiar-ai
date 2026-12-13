"""緯度経度から市区町村を引く（端末が添えた居場所・2026-12-13 本人「必要なら市町村名を取り出せばいい」）。

国土地理院の逆ジオコーダー（`LonLatToAddress`）で市区町村のコード（5 桁）を引き、国土地理院の市区町村の一覧（`muni.js`・
大きく、変わらないので 1 度だけ読む）で名前と親の市にする（`core/device_place.Town`）。コードは天気の道具の地点と同じ。

緯度経度は丸めてから送り（`core/device_place.coords`）、丸めた値でメモリと DB（`store/geo_places`・本人「キャッシュ持って
ください」）に覚えて、起動し直しても同じ所を 2 度引かない。返事を待たせないよう、1 回に待つのは DB も含めて上限まで。ログには
緯度経度も名前も出さない。外の口の誤りの文は送った URL（緯度経度）を含むので、例外の型だけを出す。
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

import aiohttp

from ..core import device_place
from ..core.device_place import Town

logger = logging.getLogger(__name__)

REVERSE_URL = (
    "https://mreversegeocoder.gsi.go.jp/reverse-geocoder/LonLatToAddress?lat={lat}&lon={lon}"
)
MUNI_URL = "https://maps.gsi.go.jp/js/muni.js"
#: 1 回に待つ時間の上限（秒・仮）。返事を待たせないよう短くし、過ぎたら居場所は車の中だけにする。
TIMEOUT_SEC = 3.0
#: DB に覚えている所を読む時間の上限（秒・仮）。DB の鍵をほかが長く持っていても待たせない。引く口の時間とは別に数える。
DB_TIMEOUT_SEC = 0.5
#: 引けなかったあと、引きに行かない時間（秒・仮）。つながらないあいだ、言葉ごとに上限まで待たせない。
BACKOFF_SEC = 60.0
#: メモリに覚えておく地点の数（仮）。DB にも覚えるので、ここは起動中に繰り返し聞く所のためだけ。
CACHE_MAX = 64
#: 失敗の時刻を測る時計（試験はこれだけを差し替える。time.monotonic を差し替えると asyncio の時計も止まる）
_clock = time.monotonic
_HEADERS = {"User-Agent": "Mozilla/5.0"}  # 名乗らない一般の名前（天気の道具と同じ）


class Locator:
    """緯度経度 → 市区町村（`Town`）。引けなければ None。海の上や国の外も None。"""

    def __init__(
        self,
        *,
        fetch_json: "Callable[[str], Awaitable[Any]] | None" = None,
        fetch_text: "Callable[[str], Awaitable[str]] | None" = None,
        store: "Callable[[], Any] | None" = None,
    ) -> None:
        self._fetch_json = fetch_json or _get_json
        self._fetch_text = fetch_text or _get_text
        self._names: "dict[str, Town] | None" = None
        # 市区町村の一覧を読む仕事。待ちきれなくても止めずに読み続け、次の言葉から使う
        self._loading: "asyncio.Task[dict[str, Town]] | None" = None
        self._failed_at: "float | None" = None  # 最後に引けなかった時刻（`_clock()`）
        self._seen: "dict[tuple[float, float], Town | None]" = {}
        # 覚えておく DB の口（`store/geo_places.GeoPlaceStore` を返す・2026-12-13 本人「キャッシュ持ってください」）。
        # 無ければメモリだけ（試験と、DB の無い起動）
        self._store = store
        self._saving: "set[asyncio.Task[Any]]" = (
            set()
        )  # 裏で DB に書いている仕事（消えないように持つ）

    async def __call__(self, lat: float, lon: float) -> "Town | None":
        key = (lat, lon)
        if key in self._seen:
            return self._seen[key]
        try:
            kept = await asyncio.wait_for(self._db("load", *key), DB_TIMEOUT_SEC)
        except asyncio.TimeoutError:
            kept = None  # DB が遅いのは引く口の失敗ではない（引きに行かない時間を始めない）
        if kept is not None:
            self._remember(key, kept)
            return kept
        if self._failed_at is not None and _clock() - self._failed_at < BACKOFF_SEC:
            return None
        try:
            got = await asyncio.wait_for(self._look(*key), TIMEOUT_SEC)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 引けなければ車の中だけにする（言葉は受ける）
            if not self._loading_names(e):
                self._failed_at = _clock()
            # 誤りの文は URL（緯度経度）を含むので、型だけを出す
            logger.warning("居場所：市区町村を引けなかった（%s）", type(e).__name__)
            return None
        self._failed_at = None
        self._remember(key, got)
        if got is not None:
            # 引けた所だけ覚える（海の上などは覚えない）。答えを返してから裏で書く（DB が遅くても待たせない）
            task = asyncio.ensure_future(self._db("save", *key, got))
            self._saving.add(task)
            task.add_done_callback(self._saving.discard)
        return got

    def _loading_names(self, e: Exception) -> bool:
        """一覧を読んでいるあいだの待ちきれなさか（引く口の失敗ではないので、引きに行かない時間を始めない）。"""
        pending = self._loading is not None and not self._loading.done()
        return isinstance(e, asyncio.TimeoutError) and self._names is None and pending

    def _remember(self, key: "tuple[float, float]", got: "Town | None") -> None:
        if len(self._seen) >= CACHE_MAX:
            self._seen.pop(next(iter(self._seen)))
        self._seen[key] = got

    async def _db(self, op: str, *args: Any) -> Any:
        """DB の口を、イベントループの外で呼ぶ。読めない・書けないときは覚えていないものとして続ける。"""
        if self._store is None:
            return None
        try:
            # 口を作る（接続し直しうる）所から、スレッドの中で（イベントループを止めない）
            store = self._store
            return await asyncio.to_thread(lambda: getattr(store(), op)(*args))
        except Exception as e:  # noqa: BLE001 覚えられなくても言葉は受ける
            what = "読め" if op == "load" else "書け"
            logger.warning("居場所：覚えている市区町村を%sなかった（%s）", what, type(e).__name__)
            return None

    async def _look(self, lat: float, lon: float) -> "Town | None":
        data = await self._fetch_json(REVERSE_URL.format(lat=lat, lon=lon))
        code = str(((data or {}).get("results") or {}).get("muniCd") or "").strip()
        if not code.isdigit():
            return None  # 海の上・国の外（返りが空）
        if self._names is None:
            if self._loading is None or (self._loading.done() and self._loading.exception()):
                self._loading = asyncio.ensure_future(self._load_names())
            # 待ちきれずに切られても、一覧を読む仕事は止めない（shield）
            self._names = await asyncio.shield(self._loading)
        return self._names.get(code.zfill(5))

    async def _load_names(self) -> "dict[str, Town]":
        names = device_place.municipalities(await self._fetch_text(MUNI_URL))
        if not names:
            # 形が変わった・誤りのページが返ったなど。空の一覧を持ち続けると、どこも黙って引けなくなる
            raise ValueError("市区町村の一覧が読めない")
        return names


async def _get_json(url: str) -> Any:
    timeout = aiohttp.ClientTimeout(total=TIMEOUT_SEC)
    async with aiohttp.ClientSession(timeout=timeout, headers=_HEADERS) as session:
        async with session.get(url) as resp:
            resp.raise_for_status()
            return await resp.json(content_type=None)


async def _get_text(url: str) -> str:
    # 一覧（約 110 KB）は裏で読み続けるので、1 回に待つ上限より長くてよい
    timeout = aiohttp.ClientTimeout(total=TIMEOUT_SEC * 10)
    async with aiohttp.ClientSession(timeout=timeout, headers=_HEADERS) as session:
        async with session.get(url) as resp:
            resp.raise_for_status()
            return await resp.text()
