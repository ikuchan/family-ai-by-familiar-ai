"""端末の居場所の市区町村を覚える保存層（`geo_places`・083・2026-12-13 本人「キャッシュ持ってください」）。"""

from __future__ import annotations

import os

import psycopg2

from familiar_agent.core.device_place import Town
from familiar_agent.store.geo_places import GeoPlaceStore

LAT, LON = 35.681, 139.767  # 公の地点（東京駅のあたり）


def _store():
    from familiar_agent.db import get_db

    return GeoPlaceStore(get_db().conn())


def test_a_saved_place_comes_back_and_an_unknown_one_does_not():
    s = _store()
    s.save(LAT, LON, Town("13101", "東京都千代田区"))
    assert s.load(LAT, LON) == Town("13101", "東京都千代田区")
    assert s.load(LAT, 139.768) is None  # 隣の地点（約 100 m 先）は別


def test_saving_again_replaces_and_the_parent_city_is_kept():
    s = _store()
    s.save(-33.857, 151.215, Town("99104", "架空市中区", "99100"))
    s.save(-33.857, 151.215, Town("99105", "架空市西区", "99100"))
    assert s.load(-33.857, 151.215) == Town("99105", "架空市西区", "99100")


def test_the_table_has_no_time_column():
    """家族がいつどこに居たかの記録にしない（時刻の列を持たない）。"""
    conn = psycopg2.connect(os.environ["DATABASE_URL"])
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT column_name, data_type FROM information_schema.columns "
                "WHERE table_name = 'geo_places' ORDER BY ordinal_position"
            )
            cols = cur.fetchall()
            cur.execute(
                "SELECT a.attname FROM pg_index i JOIN pg_attribute a ON a.attrelid = i.indrelid "
                "AND a.attnum = ANY(i.indkey) WHERE i.indrelid = 'geo_places'::regclass AND i.indisprimary"
            )
            pk = sorted(r[0] for r in cur.fetchall())
    finally:
        conn.close()
    assert cols == [
        ("lat_e3", "integer"),
        ("lon_e3", "integer"),
        ("city", "text"),
        ("name", "text"),
        ("parent", "text"),
    ]
    assert pk == ["lat_e3", "lon_e3"]
