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
    """求めが持つ居場所。`note` は話し手の欄に添える一言、`town` は天気の地点（引けなければ None）、`in_car` は車の中か
    （行き先を画面に出す道具は、車の中の端末の求めにだけ出す・課題9 §8.15）。"""

    note: str
    town: "Town | None" = None
    in_car: bool = False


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


_PREF = re.compile(r"^(?:北海道|東京都|(?:京都|大阪)府|.{2,3}?県)")


def town_called(towns: "dict[str, Town]", said: str) -> "Town | None":
    """言われた市区町村の名前（「都道府県＋市区町村」）から引く。都道府県が無ければ、1 つに決まるときだけ。決まらなければ None。

    郡の名前は付いていてもよい（一覧には無い）。区だけの名前は、政令市の区とも突き合わせる（「北区」を東京と決めない）。
    """
    name = "".join(said.split()).replace("ヶ", "ケ")
    if name in ("東京", "東京都"):
        name = "東京都新宿区"  # 都庁のある区（ほかの県は、書き手が県庁のある市を書く）
    pref = _PREF.match(name)
    head, tail = (pref.group(), name[pref.end() :]) if pref else ("", name)
    if not tail:
        return None
    for t in (tail, re.sub(r"^.{1,4}?郡", "", tail)):
        ends = (t, f"市{t}") if t.endswith("区") and "市" not in t else (t,)
        found = [
            x
            for x in towns.values()
            if x.name.startswith(head)
            and (
                (rest := _PREF.sub("", x.name.replace("ヶ", "ケ"))) == t
                or (len(ends) > 1 and rest.endswith(ends[1]))
            )
        ]
        if found:
            # 一覧に同じ名前が 2 行ある市町村（富谷市と、北方領土にもある泊村）は、コードの小さいほうがいまの市町村
            return min(found, key=lambda x: x.city) if len({x.name for x in found}) == 1 else None
    return None


def where(*, in_car: bool, town: "Town | None") -> "Where | None":
    """居場所の一言と市区町村。市区町村が引けなければ車の中だけ。何も分からなければ None。"""
    if town is not None and town.name:
        return Where(
            f"聞いている人はいま「{town.name}」にいる{'（車の中）' if in_car else ''}。{_TAIL}",
            town,
            in_car,
        )
    if in_car:
        return Where(f"聞いている人はいま車の中にいる。{_TAIL}", in_car=True)
    return None


#: 行き先の名前の字数の上限（仮）。場所の名前はこれより短く、長い文が名前として渡るのを止める。
DESTINATION_MAX = 100
#: 行き先を車の端末の画面へ渡す道具（課題9 §8.15・2026-12-26 本人・g-bowl の依頼）。主LLM に渡す定義。
DESTINATION_TOOL = {
    "name": "set_destination",
    "description": (
        "車の画面に行き先を出す（〜まで何分？・行き先は〜・行き先を消して）。所要時間は端末が調べて画面に出すので、"
        "分や距離は言わない。"
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "言われた行き先の名前をそのまま（家・会社もそのまま）",
            },
            "clear": {"type": "boolean", "description": "行き先を消してと言われたときだけ true"},
        },
    },
}


def destination_order(tool_input: dict) -> "dict | str":
    """行き先の道具の入力を、端末へ送る中身にする（空の名前は、端末が行き先を消す）。使えなければ、訳の文を返す。

    消すのは `clear` が真のときだけで、名前が空なのを「消す」と読まない（場所を言わない「あと何分？」で消えてしまう）。
    両方あれば名前を出す（「いまのは消して、本屋にして」）。
    """
    raw = tool_input.get("name")
    if isinstance(raw, int) and not isinstance(raw, bool):
        raw = str(raw)  # 数字だけの名前は、道具の呼び出しの字から数に直されて届くことがある
    name = raw.strip() if isinstance(raw, str) else ""
    if not name and tool_input.get("clear") is True:
        return {"name": ""}
    if not name:
        return "行き先の名前が無いので渡していない。着くまでの時間は知らないので言わず、どこまで行くのかを短く聞く"
    if len(name) > DESTINATION_MAX:
        return "行き先の名前が長すぎる。場所の名前だけを渡す"
    return {"name": name}
