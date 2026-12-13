"""天気予報を気象庁とウェザーニュースから読む（知-bx・2026-12-07・本人の決定 A）。純関数。

12/07 07:24 に、人の問いを検索で調べ、古い抜粋をもとに雨の日を晴れと伝えた。天気は検索に任せず、2 つの予報元を
機械が読み、今日と明日の天気・気温・降水確率を並べる。どちらを信じるか・どう言うかは、スキル `skills/天気.md` に書く。

- 地点は `ME.md` の「天気のページ」の URL の末尾の数（市区町村のコード）から決める。地名をコードに書かない（git に入る）。
- 気象庁：予報の JSON（鍵なし）。市区町村のコードから、地域の一覧（`area.json`）で一次細分区域と府県予報区を引く。
- ウェザーニュース：市区町村のページ（HTML）の「今日の天気」「明日の天気」の欄。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime
from html import unescape
from typing import Any

from .season_sources import weather_url_of

JMA_AREA_URL = "https://www.jma.go.jp/bosai/common/const/area.json"
JMA_FORECAST_URL = "https://www.jma.go.jp/bosai/forecast/data/forecast/{office}.json"
#: ウェザーニュースの市区町村のページ。県の欄は読まれない（12/07 に確かめた・どの綴りでも同じページが返る）。
WN_URL = "https://weathernews.jp/onebox/tenki/jp/{city}/"

#: 「天気のページ」の URL の末尾の市区町村のコード（Yahoo!天気の形 `…/{県}/{地域}/{市区町村}.html`）。
_CITY = re.compile(r"/jp/\d+/\d+/(\d{4,5})\.html?(?:[?#].*)?$")


@dataclass(frozen=True)
class Day:
    """1 日分の予報。無い値は空。`rain` は（時間帯、降水確率%）の並び。"""

    label: str
    sky: str
    high: str = ""
    low: str = ""
    rain: "tuple[tuple[str, str], ...]" = ()


@dataclass(frozen=True)
class Area:
    """気象庁の引き先。府県予報区（`office`）と一次細分区域（`class10`）。"""

    office: str
    class10: str


def city_code_of(me_md: str) -> str:
    """`ME.md` の「天気のページ」から市区町村のコード（5 桁）。無ければ空。行の読み方は季節の層と同じ口を使う。"""
    city = _CITY.search(weather_url_of(me_md))
    return city.group(1).zfill(5) if city else ""


def _area_of(areas: "dict[str, Any]", c20: "dict[str, Any]") -> "Area":
    c10 = areas["class15s"][c20["parent"]]["parent"]
    return Area(office=str(areas["class10s"][c10]["parent"]), class10=str(c10))


def jma_area_of(areas: "dict[str, Any]", city: str, parent: str = "") -> "Area | None":
    """地域の一覧（`area.json`）で、市区町村のコードから府県予報区と一次細分区域を引く。引けなければ None。

    `parent` は政令市の区の親の市のコード（端末の居場所・`core/device_place.Town`）。国土地理院は政令市では区のコードを返すが、
    気象庁の一覧は政令市の区や分かれた町を持たない（「横浜市北部」のように市の中を分けて持つ）。そこでコードごとに（区、親の
    市の順）、一覧の行そのもの、無ければコードの頭が同じ行で引く。頭が同じ行が別の一次細分区域にまたがるなら決めない（東部と
    西部を取り違えるため。気象庁は読まず、もう 1 つの予報元で答える）。
    """
    try:
        c20s = areas["class20s"]
        for code in (c for c in (city, parent) if c):
            if f"{code}00" in c20s:
                return _area_of(areas, c20s[f"{code}00"])
            found = {_area_of(areas, c20) for key, c20 in c20s.items() if key.startswith(code)}
            if found:
                return found.pop() if len(found) == 1 else None
    except (KeyError, TypeError):
        return None
    return None


def _day_of(stamp: str) -> date:
    return datetime.fromisoformat(stamp).date()


def _label(day: date, today: date) -> str:
    return {0: "今日", 1: "明日"}.get((day - today).days, "")


def jma_days(forecast: "list[dict[str, Any]]", area: Area, today: date) -> "tuple[str, list[Day]]":
    """予報の JSON から、発表の時刻（「11時」）と今日・明日の予報。読めなければ（空, []）。

    気温は観測点ごとで、並びは一次細分区域の並びと同じ（気象庁の JSON の約束）。今日の最低気温は、朝の発表のあとは
    最高と同じ値が入るので使わない（最低は明日の分だけ）。
    """
    try:
        head = forecast[0]
        issued = datetime.fromisoformat(head["reportDatetime"])
        sky_ts, rain_ts, temp_ts = head["timeSeries"][:3]
        i = next(k for k, a in enumerate(sky_ts["areas"]) if a["area"]["code"] == area.class10)
    except (KeyError, IndexError, TypeError, ValueError, StopIteration):
        return "", []
    days: "dict[date, dict[str, Any]]" = {}

    def slot(d: date) -> "dict[str, Any]":
        return days.setdefault(d, {"sky": "", "high": "", "low": "", "rain": []})

    for stamp, sky in zip(sky_ts["timeDefines"], sky_ts["areas"][i].get("weathers", [])):
        slot(_day_of(stamp))["sky"] = re.sub(
            r"\s+", " ", sky
        ).strip()  # 「晴れ　夜　くもり」の区切りを残す
    rain_area = rain_ts["areas"][i] if i < len(rain_ts.get("areas", [])) else {}
    for stamp, pop in zip(rain_ts["timeDefines"], rain_area.get("pops", [])):
        at = datetime.fromisoformat(stamp)
        slot(at.date())["rain"].append((f"{at.hour}〜{at.hour + 6}時", pop))
    temp_area = temp_ts["areas"][i] if i < len(temp_ts.get("areas", [])) else {}
    for stamp, value in zip(temp_ts["timeDefines"], temp_area.get("temps", [])):
        at = datetime.fromisoformat(stamp)
        if at.hour == 9:
            slot(at.date())["high"] = value
        elif at.hour == 0 and at.date() > issued.date():
            slot(at.date())["low"] = value
    out = [
        Day(label, v["sky"], v["high"], v["low"], tuple(v["rain"]))
        for d, v in sorted(days.items())
        if (label := _label(d, today)) and v["sky"]
    ]
    return f"{issued.hour}時", out


_WN_CARD = re.compile(r"<h3[^>]*>\s*(今日|明日)の天気\s*<span>[^<]*</span>")
_WN_SKY = re.compile(r'<p class="status pc">([^<]*)</p>')
_WN_HIGH = re.compile(r'<div class="high">\s*<dt>最高</dt>\s*<dd>(-?\d+)')
_WN_LOW = re.compile(r'<div class="low">\s*<dt>最低</dt>\s*<dd>(-?\d+)')
_WN_TABLE = re.compile(r'<table class="precipitation">(.*?)</table>', re.S)
_WN_CELL = re.compile(r"<td><span>([^<]*)")


def wn_days(page: str) -> "list[Day]":
    """ウェザーニュースのページから、今日・明日の予報。読めなければ空。"""
    out: list[Day] = []
    marks = list(_WN_CARD.finditer(page or ""))
    for k, m in enumerate(marks):
        end = marks[k + 1].start() if k + 1 < len(marks) else len(page)
        seg = page[m.end() : end]
        sky = _WN_SKY.search(seg)
        if sky is None:
            continue
        high, low = _WN_HIGH.search(seg), _WN_LOW.search(seg)
        rain: "tuple[tuple[str, str], ...]" = ()
        table = _WN_TABLE.search(seg)
        if table is not None:
            head, _, body = table.group(1).partition("</thead>")
            times = [unescape(t).strip() for t in _WN_CELL.findall(head)]
            pops = [unescape(p).strip() for p in _WN_CELL.findall(body)]
            rain = tuple(zip(times, pops))
        out.append(
            Day(
                m.group(1),
                unescape(sky.group(1)).strip(),
                high.group(1) if high else "",
                low.group(1) if low else "",
                rain,
            )
        )
    return out


def _line(day: Day) -> str:
    parts = [day.sky]
    temps = [f"{k}{v}℃" for k, v in (("最高", day.high), ("最低", day.low)) if v]
    if temps:
        parts.append("・".join(temps))
    known = [(t, p) for t, p in day.rain if p and p not in ("-", "--")]
    if known:
        parts.append("雨の確率 " + "・".join(f"{t} {p}%" for t, p in known))
    return f"{day.label}：" + "、".join(parts)


def summary(jma: "tuple[str, list[Day]]", wn: "list[Day]") -> str:
    """2 つの予報元を並べた返り（主LLM と書き手が読む）。読めなかった予報元は、読めなかったと書く。"""
    issued, jdays = jma
    lines = [f"気象庁（{issued}発表）" if jdays else "気象庁：読めなかった"]
    lines += [f"  {_line(d)}" for d in jdays]
    lines.append("ウェザーニュース" if wn else "ウェザーニュース：読めなかった")
    lines += [f"  {_line(d)}" for d in wn]
    return "\n".join(lines)
