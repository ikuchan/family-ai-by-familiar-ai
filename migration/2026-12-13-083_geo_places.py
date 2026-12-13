"""端末の居場所の市区町村を覚える表 `geo_places` を足す（2026-12-13 本人「キャッシュ持ってください」で「DB に持つ」を選んだ）。

端末が言葉に添えた緯度経度（`core/device_place.coords` で 1000 分の 1 度に丸めたもの）から、国土地理院で市区町村のコードと
名前を引く（`io/reverse_geo`）。引いた結果をここに覚え、起動し直しても同じ地点を外へ引きに行かない。

- `lat_e3`・`lon_e3`：丸めた緯度経度を 1000 倍した整数（浮動小数の等しさで引かない）。主キー。
- `city`：市区町村のコード（5 桁）。`name`：「都道府県＋市区町村」。`parent`：政令市の区なら親の市のコード（ほかは空）。
- 時刻は持たない（家族がいつどこに居たかの記録にしない）。市区町村の境はめったに変わらない。

行は家族が端末から話した地点の数だけ（約 100 m 四方ごと）。索引は主キーだけ。冪等（`IF NOT EXISTS`）。
src を import せず自前完結させる。
"""

from __future__ import annotations


def upgrade(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS geo_places (
                lat_e3 integer NOT NULL,
                lon_e3 integer NOT NULL,
                city   text NOT NULL,
                name   text NOT NULL,
                parent text NOT NULL DEFAULT '',
                PRIMARY KEY (lat_e3, lon_e3)
            )
            """
        )
