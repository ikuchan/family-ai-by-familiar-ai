"""端末が言葉に添えた居場所を、答えの参考の一言と天気の地点にする（2026-12-13 本人・g-bowl の依頼）。純関数。

本人の決定（2026-12-13）：「聞かれたことを答える時の参考にしてください。聞いてる人は今「」にいる、という説明でいい」
「DBに記録したりJevの判断には必要」「端末から緯度経度だけ送らせて、必要なら市町村名を取り出せばいい」。

端末は `say` に `place`（`lat`・`lon`・`in_car`）を添える。機体はここで検めて丸め（`coords`）、国土地理院で市区町村の
コードを引き（`io/reverse_geo`）、市区町村の一覧（`municipalities`）で名前にする。一言とコード（`Where`）は求めのあいだだけ
持ち（`Request.place`）、一言は話し手の欄に、市区町村（`Town`）は天気の道具に渡す。緯度経度は一言に入れず、ログにも出さない
（DB には丸めた緯度経度と市区町村だけを覚える・`store/geo_places`）。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

#: 丸める桁（1000 分の 1 度・約 100 m・仮）。市区町村を引くのに、それより細かい位置は要らない。
DIGITS = 3

_TAIL = "聞かれたことに答えるときの参考にする"
#: 国土地理院の市区町村の一覧（`muni.js`）の 1 行：GSI.MUNI_ARRAY["13101"] = '13,東京都,13101,千代田区';
_MUNI = re.compile(r"MUNI_ARRAY\[\"(\d+)\"\]\s*=\s*'[^,']*,([^,']*),[^,']*,([^']*)'")


@dataclass(frozen=True)
class Town:
    """市区町村。`city` はコード（5 桁）、`name` は「都道府県＋市区町村」、`parent` は政令市の区なら親の市のコード（ほかは空）。

    国土地理院は政令市では区のコードを返すが、家の地点（ME.md）と気象庁の地域の一覧は市で持つことがあるので、親も持つ。
    """

    city: str
    name: str
    parent: str = ""


@dataclass(frozen=True)
class Where:
    """求めが持つ居場所。`note` は話し手の欄に添える一言、`town` は天気の地点（引けなければ None）。"""

    note: str
    town: "Town | None" = None


def _number(v: object, limit: float) -> "float | None":
    # 真偽は数として受けない。json.loads は NaN と Infinity も読むので、有限かも見る
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    f = float(v)
    return f if math.isfinite(f) and -limit <= f <= limit else None


def coords(raw: object) -> "tuple[float, float] | None":
    """`place` の緯度経度を検めて丸める。崩れていれば None（居場所の位置だけを捨てる）。"""
    if not isinstance(raw, dict):
        return None
    lat, lon = _number(raw.get("lat"), 90.0), _number(raw.get("lon"), 180.0)
    if lat is None or lon is None:
        return None
    return round(lat, DIGITS), round(lon, DIGITS)


def in_car(raw: object) -> bool:
    """車の中か。真偽の真そのものだけを真とする。"""
    return isinstance(raw, dict) and raw.get("in_car") is True


def municipalities(table: str) -> "dict[str, Town]":
    """市区町村の一覧（国土地理院の `muni.js`）を、5 桁のコード → 市区町村にする。政令市の区（「横浜市　中区」のように全角の
    空白で区切る）には、同じ都道府県の市の名前の行から親の市のコードを付ける。"""
    rows = [(code.zfill(5), pref, town) for code, pref, town in _MUNI.findall(table)]
    by_name = {(pref, town): code for code, pref, town in rows}
    return {
        code: Town(
            code,
            (pref + town).replace("\u3000", "").replace(" ", ""),
            by_name.get((pref, town.split("\u3000")[0]), "") if "\u3000" in town else "",
        )
        for code, pref, town in rows
    }


def where(*, in_car: bool, town: "Town | None") -> "Where | None":
    """居場所の一言と市区町村。市区町村が引けなければ車の中だけ。何も分からなければ None。"""
    if town is not None and town.name:
        return Where(
            f"聞いている人はいま「{town.name}」にいる{'（車の中）' if in_car else ''}。{_TAIL}",
            town,
        )
    if in_car:
        return Where(f"聞いている人はいま車の中にいる。{_TAIL}")
    return None
