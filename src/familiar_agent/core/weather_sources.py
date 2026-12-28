"""天気予報を気象庁とウェザーニュースから読む（知-bx・2026-12-07・本人の決定 A）。純関数。

12/07 07:24 に、人の問いを検索で調べ、古い抜粋をもとに雨の日を晴れと伝えた。天気は検索に任せず、2 つの予報元を
機械が読み、今日と明日の天気・気温・降水確率を並べる。明後日から先は、2 つの週の予報も読む
（知-cb・2026-12-16。週末を聞かれて答えられなかった。気象庁は 1 週間先、ウェザーニュースは 2 週間先まで）。どちらを信じるか・どう言うかは、スキル `skills/天気.md` に書く。

- 地点は `ME.md` の「天気のページ」の URL の末尾の数（市区町村のコード）から決める。地名をコードに書かない（git に入る）。
- 気象庁：予報の JSON（鍵なし）。市区町村のコードから、地域の一覧（`area.json`）で一次細分区域と府県予報区を引く。
- ウェザーニュース：市区町村のページ（HTML）の「今日の天気」「明日の天気」の欄。週の欄は絵なので読まない。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date, datetime
from html import unescape
from typing import Any

from .season_sources import weather_url_of

logger = logging.getLogger(__name__)

JMA_AREA_URL = "https://www.jma.go.jp/bosai/common/const/area.json"
JMA_FORECAST_URL = "https://www.jma.go.jp/bosai/forecast/data/forecast/{office}.json"
#: 長期予報（知-cc）。`term` は P1M（1 か月・毎週木曜）か P3M（3 か月・月 1 回）、`center` は地方予報区。
JMA_LONG_URL = "https://www.jma.go.jp/bosai/season/data/{term}/{center}.json"
#: ウェザーニュースの市区町村のページ。県の欄は読まれない（12/07 に確かめた・どの綴りでも同じページが返る）。
WN_URL = "https://weathernews.jp/onebox/tenki/jp/{city}/"

#: 気象庁の天気のコードと短い言葉（気象庁の予報のページ `bosai/forecast/` に埋め込まれた表を 2026-12-16 に写した）。
#: 週の予報はコードだけで文が無いので、これで言葉にする。表に無いコードの日は、天気を作らずに落とす。
JMA_SKY: "dict[str, str]" = {
    "100": "晴",
    "101": "晴時々曇",
    "102": "晴一時雨",
    "103": "晴時々雨",
    "104": "晴一時雪",
    "105": "晴時々雪",
    "106": "晴一時雨か雪",
    "107": "晴時々雨か雪",
    "108": "晴一時雨か雷雨",
    "110": "晴後時々曇",
    "111": "晴後曇",
    "112": "晴後一時雨",
    "113": "晴後時々雨",
    "114": "晴後雨",
    "115": "晴後一時雪",
    "116": "晴後時々雪",
    "117": "晴後雪",
    "118": "晴後雨か雪",
    "119": "晴後雨か雷雨",
    "120": "晴朝夕一時雨",
    "121": "晴朝の内一時雨",
    "122": "晴夕方一時雨",
    "123": "晴山沿い雷雨",
    "124": "晴山沿い雪",
    "125": "晴午後は雷雨",
    "126": "晴昼頃から雨",
    "127": "晴夕方から雨",
    "128": "晴夜は雨",
    "130": "朝の内霧後晴",
    "131": "晴明け方霧",
    "132": "晴朝夕曇",
    "140": "晴時々雨で雷を伴う",
    "160": "晴一時雪か雨",
    "170": "晴時々雪か雨",
    "181": "晴後雪か雨",
    "200": "曇",
    "201": "曇時々晴",
    "202": "曇一時雨",
    "203": "曇時々雨",
    "204": "曇一時雪",
    "205": "曇時々雪",
    "206": "曇一時雨か雪",
    "207": "曇時々雨か雪",
    "208": "曇一時雨か雷雨",
    "209": "霧",
    "210": "曇後時々晴",
    "211": "曇後晴",
    "212": "曇後一時雨",
    "213": "曇後時々雨",
    "214": "曇後雨",
    "215": "曇後一時雪",
    "216": "曇後時々雪",
    "217": "曇後雪",
    "218": "曇後雨か雪",
    "219": "曇後雨か雷雨",
    "220": "曇朝夕一時雨",
    "221": "曇朝の内一時雨",
    "222": "曇夕方一時雨",
    "223": "曇日中時々晴",
    "224": "曇昼頃から雨",
    "225": "曇夕方から雨",
    "226": "曇夜は雨",
    "228": "曇昼頃から雪",
    "229": "曇夕方から雪",
    "230": "曇夜は雪",
    "231": "曇海上海岸は霧か霧雨",
    "240": "曇時々雨で雷を伴う",
    "250": "曇時々雪で雷を伴う",
    "260": "曇一時雪か雨",
    "270": "曇時々雪か雨",
    "281": "曇後雪か雨",
    "300": "雨",
    "301": "雨時々晴",
    "302": "雨時々止む",
    "303": "雨時々雪",
    "304": "雨か雪",
    "306": "大雨",
    "308": "雨で暴風を伴う",
    "309": "雨一時雪",
    "311": "雨後晴",
    "313": "雨後曇",
    "314": "雨後時々雪",
    "315": "雨後雪",
    "316": "雨か雪後晴",
    "317": "雨か雪後曇",
    "320": "朝の内雨後晴",
    "321": "朝の内雨後曇",
    "322": "雨朝晩一時雪",
    "323": "雨昼頃から晴",
    "324": "雨夕方から晴",
    "325": "雨夜は晴",
    "326": "雨夕方から雪",
    "327": "雨夜は雪",
    "328": "雨一時強く降る",
    "329": "雨一時みぞれ",
    "340": "雪か雨",
    "350": "雨で雷を伴う",
    "361": "雪か雨後晴",
    "371": "雪か雨後曇",
    "400": "雪",
    "401": "雪時々晴",
    "402": "雪時々止む",
    "403": "雪時々雨",
    "405": "大雪",
    "406": "風雪強い",
    "407": "暴風雪",
    "409": "雪一時雨",
    "411": "雪後晴",
    "413": "雪後曇",
    "414": "雪後雨",
    "420": "朝の内雪後晴",
    "421": "朝の内雪後曇",
    "422": "雪昼頃から雨",
    "423": "雪夕方から雨",
    "425": "雪一時強く降る",
    "426": "雪後みぞれ",
    "427": "雪一時みぞれ",
    "450": "雪で雷を伴う",
}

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
    """気象庁の引き先。府県予報区（`office`）、一次細分区域（`class10`）、長期予報の地方予報区（`center`）。"""

    office: str
    class10: str
    center: str = ""


def city_code_of(me_md: str) -> str:
    """`ME.md` の「天気のページ」から市区町村のコード（5 桁）。無ければ空。行の読み方は季節の層と同じ口を使う。"""
    city = _CITY.search(weather_url_of(me_md))
    return city.group(1).zfill(5) if city else ""


def _area_of(areas: "dict[str, Any]", c20: "dict[str, Any]") -> "Area":
    c10 = areas["class15s"][c20["parent"]]["parent"]
    office = str(areas["class10s"][c10]["parent"])
    center = str(areas.get("offices", {}).get(office, {}).get("parent", ""))
    return Area(office=office, class10=str(c10), center=center)


def jma_area_of(areas: "dict[str, Any]", city: str, parent: str = "") -> "Area | None":
    """地域の一覧（`area.json`）で、市区町村のコードから府県予報区と一次細分区域を引く。引けなければ None。

    `parent` は政令市の区の親の市のコード（端末の居場所・`core/device_place.Town`）。国土地理院は政令市では区のコードを返すが、
    気象庁の一覧は政令市の区や分かれた町を持たない（「横浜市北部」のように市の中を分けて持つ）。そこでコードごとに（区、親の
    市の順）、一覧の行そのもの、無ければコードの頭が同じ行で引く。頭が同じ行が別の一次細分区域にまたがるなら決めない（東部と
    西部を取り違えるため。近い日の予報は、もう 1 つの予報元で答える）。長期予報の地方だけは、1 つに決まれば返す。
    """
    try:
        c20s = areas["class20s"]
        for code in (c for c in (city, parent) if c):
            if f"{code}00" in c20s:
                return _area_of(areas, c20s[f"{code}00"])
            found = {_area_of(areas, c20) for key, c20 in c20s.items() if key.startswith(code)}
            if found:
                if len(found) == 1:
                    return found.pop()
                # 区域は決めないが、長期予報の地方はどの区域でも同じなら使える（仙台市や神戸市・知-ce）
                centers = {a.center for a in found if a}
                if len(centers) == 1 and (center := centers.pop()):
                    return Area(office="", class10="", center=center)
                return None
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


_WEEKDAYS = "月火水木金土日"


def _week_label(day: date, today: date) -> str:
    """週の予報の日の呼び方。明後日は「明後日（12月9日・水）」、その先は「12月10日（木）」。"""
    stamp = f"{day.month}月{day.day}日"
    youbi = _WEEKDAYS[day.weekday()]
    return f"明後日（{stamp}・{youbi}）" if (day - today).days == 2 else f"{stamp}（{youbi}）"


def _week_area_index(
    areas: "list[dict[str, Any]]", class10: str, class10_areas: "list[dict[str, Any]]"
) -> "int | None":
    """週の予報の地域のうち、家の一次細分区域に当たるものの位置。決まらなければ None。"""
    codes = [a["area"]["code"] for a in areas]
    if len(codes) == 1:
        return 0
    if class10 in codes:
        return codes.index(class10)
    class10s = {a["area"]["code"] for a in class10_areas}
    grouped = [k for k, c in enumerate(codes) if c not in class10s]
    return grouped[0] if len(grouped) == 1 else None


def jma_week(forecast: "list[dict[str, Any]]", area: Area, today: date) -> "list[Day]":
    """予報の JSON の 2 つ目（週の予報）から、明後日より先の日。無ければ空。

    週の予報は府県の広い地域ごとで、たいていの府県予報区は 1 つ。2 つ以上あるときは、家の一次細分区域と同じコードの
    地域を読む。無ければ、一次細分区域のどれでもないコードの地域（いくつかの区域をまとめた週の地域。鹿児島の 460100 など）が
    1 つだけならそれを読み、それも決まらなければ読まない（取り違えるため）。一次細分区域の一覧は 1 つ目の予報の地域で知る。
    気温の観測点も地域と同じ並び。今日と明日は細かい予報にあるので読まない。
    """
    try:
        sky_ts, temp_ts = forecast[1]["timeSeries"][:2]
        areas = sky_ts["areas"]
        i = _week_area_index(areas, area.class10, forecast[0]["timeSeries"][0]["areas"])
        if i is None:
            logger.warning("天気：週の予報の地域を決められなかった（%d 地域）", len(areas))
            return []
        sky_area = areas[i]
        temp_area = temp_ts["areas"][i] if i < len(temp_ts.get("areas", [])) else {}
    except (KeyError, IndexError, TypeError, ValueError, StopIteration):
        return []
    codes, pops = sky_area.get("weatherCodes", []), sky_area.get("pops", [])
    lows, highs = temp_area.get("tempsMin", []), temp_area.get("tempsMax", [])
    out: list[Day] = []
    for k, stamp in enumerate(sky_ts["timeDefines"]):
        day = _day_of(stamp)
        if (day - today).days < 2:
            continue
        code = codes[k] if k < len(codes) else ""
        sky = JMA_SKY.get(code, "")
        if not sky:
            # 表に無いコード（気象庁が足したなど）。天気を作らずに落とし、落としたことを残す
            logger.warning(
                "天気：週の予報の天気のコードを言葉にできず、その日を落とした（コード %s）",
                code or "なし",
            )
            continue
        pop = pops[k] if k < len(pops) else ""
        out.append(
            Day(
                _week_label(day, today),
                sky,
                highs[k] if k < len(highs) else "",
                lows[k] if k < len(lows) else "",
                (("一日", pop),) if pop else (),
            )
        )
    return out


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


#: 週の欄の 1 日ぶん（過ぎた日は class に past が付くので読まない）。天気は絵の番号だけで、言葉は無い。
_WN_WEEK = re.compile(r'<ul[^>]*class="wxweek_content">(.*?)</ul>', re.S)
_WN_WEEK_DAY = re.compile(
    r'<p class="day[^"]*">\s*(\d+)\s*</p>.*?<p class="dow[^"]*">\s*\(([^)<]*)\)', re.S
)
_WN_WEEK_ICON = re.compile(r"wxicon/(\d+)\.png")
_WN_WEEK_NUM = {
    k: re.compile(rf'<li class="{k}">\s*<p>(-?\d+)<span>') for k in ("high", "low", "rain")
}


def _wn_date(day: int, today: date) -> "date | None":
    """週の欄の「日」だけから日付を作る。今日の日より小さければ来月。ありえない日（31 日の無い月など）は None。"""
    year, month = today.year, today.month
    if day < today.day:
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    try:
        return date(year, month, day)
    except ValueError:
        return None


def wn_week(page: str, today: date) -> "list[Day]":
    """ウェザーニュースのページの週の欄から、明後日より先の日（知-cb・2026-12-16 本人）。読めなければ空。

    天気は絵の番号だけで、番号は気象庁の天気のコードと同じなので、`JMA_SKY` で言葉にする（今日と明日の欄の言葉と
    くもり 200・雨時々止む 302 で一致を確かめた）。表に無い番号の日は、天気を空にして気温と雨の確率だけ返す。日付は「日」と曜日しか無いので、
    今日から月を決め、曜日が合わなければ取り違えと見て落とす。
    """
    out: list[Day] = []
    for block in _WN_WEEK.findall(page or ""):
        head = _WN_WEEK_DAY.search(block)
        day = _wn_date(int(head.group(1)), today) if head else None
        dow = head.group(2) if head else ""
        # 曜日の欄が曜日（祝日なら「祝」など）でなければ確かめられないので、確かめるのは曜日のときだけ
        if day is None or (dow in _WEEKDAYS and _WEEKDAYS[day.weekday()] != dow):
            logger.warning("天気：ウェザーニュースの週の欄で日付を読めず、その日を落とした")
            continue
        if (day - today).days < 2:
            continue
        icon = _WN_WEEK_ICON.search(block)
        code = icon.group(1) if icon else ""
        sky = JMA_SKY.get(code, "")
        if not sky:
            # 気象庁に無い番号（ウェザーニュースだけの絵など）。気温と雨の確率は残し、天気だけ空にする
            logger.warning(
                "天気：ウェザーニュースの週の欄の天気の絵の番号を言葉にできなかった（番号 %s）",
                code or "なし",
            )
        num = {k: (m.group(1) if (m := r.search(block)) else "") for k, r in _WN_WEEK_NUM.items()}
        out.append(
            Day(
                _week_label(day, today),
                sky,
                num["high"],
                num["low"],
                (("一日", num["rain"]),) if num["rain"] else (),
            )
        )
    return out


def _line(day: Day) -> str:
    parts = [day.sky] if day.sky else []
    temps = [f"{k}{v}℃" for k, v in (("最高", day.high), ("最低", day.low)) if v]
    if temps:
        parts.append("・".join(temps))
    known = [(t, p) for t, p in day.rain if p and p not in ("-", "--")]
    if known:
        parts.append("雨の確率 " + "・".join(f"{t} {p}%" for t, p in known))
    return f"{day.label}：" + "、".join(parts)


#: 返りの終わりに置く、長期予報の欄の見出し。
LONG_HEAD = "長期予報（気象庁・その地方の、平年と比べた傾向。何日が晴れかは分からない）"

#: 長期予報の文は数字を全角で書く。1 回目から読める形（半角）にそろえる。
_HALF = str.maketrans("０１２３４５６７８９％", "0123456789%")


def _month_day(stamp: str) -> str:
    day = _day_of(stamp)
    return f"{day.month}月{day.day}日"


def jma_long(name: str, page: "dict[str, Any]", center: str) -> "list[str]":
    """気象庁の長期予報（1 か月・3 か月）から、その地方の文だけを並べた行。読めなければ空（知-cc）。

    文（天候・気温・降水量・降雪量）は気象庁の言葉のまま使う。階級ごとの確率の数は、文と同じことなので読まない。`refId` は
    `timeDefines` の並びの番号（1 か月なら週、3 か月なら月）で、その始まりの日を頭に書く（「1週目」だけでは日が分からない）。
    """

    def features(section: "list[dict[str, Any]]") -> "list[dict[str, Any]]":
        return [i["feature"] for i in section if i.get("areaCode") == center and "feature" in i]

    def clean(text: str) -> str:
        return text.translate(_HALF).strip()

    try:
        whole = "".join(
            clean(text)
            for info in page["metInfos"]
            for f in features(info["items"])
            for text in (f.get("situation", ""), *(e["text"] for e in f.get("elements", [])))
        )
        parts: "dict[int, str]" = {}
        for f in features(page["timeInfos"]):
            told = [("", t) for t in f.get("situations", [])]
            told += [(e["kind"], t) for e in f.get("elements", []) for t in e["texts"]]
            for kind, t in told:
                ref, text = int(t["refId"]), clean(t["text"])
                # 1 か月予報の週の文は「1週目は、低い確率60%」で、何が低いのかを言わない。
                parts[ref] = parts.get(ref, "") + (text if kind in text else f"{kind}：{text}")
        starts = page["timeDefines"]
        lines = [
            f"    {_month_day(starts[r - 1])}から：{text}" for r, text in sorted(parts.items())
        ]
        if not whole and not lines:
            return []
        issued, since = _month_day(page["reportDatetime"]), _month_day(page["targetDatetime"])
        return [f"  {name}（{issued}発表・{since}から）：{whole}", *lines]
    except (KeyError, IndexError, TypeError, ValueError):
        return []


def summary(jma: "tuple[str, list[Day]]", wn: "list[Day]", long: "list[str] | None" = None) -> str:
    """2 つの予報元を並べた返り（主LLM と書き手が読む）。読めなかった予報元は、読めなかったと書く。

    `long` は長期予報の行（`jma_long`。読めなかった予報は、そう書いた行）。None なら欄を書かない。
    """
    issued, jdays = jma
    lines = [f"気象庁（{issued}発表）" if jdays else "気象庁：読めなかった"]
    lines += [f"  {_line(d)}" for d in jdays]
    lines.append("ウェザーニュース" if wn else "ウェザーニュース：読めなかった")
    lines += [f"  {_line(d)}" for d in wn]
    if long is not None:
        lines += [LONG_HEAD, *long]
    return "\n".join(lines)


def without_long(text: str) -> str:
    """返りの文から長期予報の欄を外す。自分から見た天気を知らせるかの判定は頭の 2000 字しか読まないので、近い日だけを渡す。"""
    return text.partition(f"\n{LONG_HEAD}")[0]
