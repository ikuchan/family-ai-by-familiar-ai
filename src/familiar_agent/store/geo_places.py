"""端末の居場所の市区町村を覚える保存層（`geo_places`・2026-12-13 本人「キャッシュ持ってください」）。

丸めた緯度経度（1000 分の 1 度）ごとに、国土地理院で引いた市区町村のコードと名前を持つ。起動し直しても、同じ地点を外へ
引きに行かない。時刻は持たない（家族がいつどこに居たかの記録にしない）。引くのは `io/reverse_geo.Locator`。
"""

from __future__ import annotations

from ..core.device_place import Town
from ..db import under_db_lock


def _key(lat: float, lon: float) -> "tuple[int, int]":
    return round(lat * 1000), round(lon * 1000)


@under_db_lock
class GeoPlaceStore:
    """`geo_places` の読み書き。"""

    def __init__(self, conn) -> None:
        self._conn = conn

    def load(self, lat: float, lon: float) -> "Town | None":
        """覚えている市区町村。無ければ None。"""
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT city, name, parent FROM geo_places WHERE lat_e3 = %s AND lon_e3 = %s",
                _key(lat, lon),
            )
            row = cur.fetchone()
        self._conn.commit()  # 読むだけでも開いたトランザクションを閉じる（ほかの保存先と接続を分け合うため）
        if row is None:
            return None
        if isinstance(row, tuple):
            return Town(row[0], row[1], row[2])
        return Town(row["city"], row["name"], row["parent"])

    def save(self, lat: float, lon: float, town: Town) -> None:
        with self._conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO geo_places (lat_e3, lon_e3, city, name, parent) VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (lat_e3, lon_e3) DO UPDATE
                   SET city = EXCLUDED.city, name = EXCLUDED.name, parent = EXCLUDED.parent
                """,
                (*_key(lat, lon), town.city, town.name, town.parent),
            )
        self._conn.commit()
