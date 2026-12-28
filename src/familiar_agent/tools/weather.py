"""天気を取る道具（知-bx・2026-12-07・本人の決定 A・`設計方針_天気`）。

気象庁の予報（JSON）とウェザーニュースのページを同時に読み、今日と明日の天気・気温・降水確率を並べて返す。明後日から先は
2 つの週の予報（気象庁は 1 週間先、ウェザーニュースは 2 週間先まで）を足す（知-cb・2026-12-16）。その先は、気象庁の 1 か月予報と
3 か月予報を足す（知-cc・2026-12-27）。読むのと並べるのは機械（`core/weather_sources`）で、どう言うか（2 つが違うときの言い方）はスキル `skills/天気.md` に書く。
調停の候補（調べたい意味の動作）と主LLM の道具の両方に載る。結果はその場で返り、何を言うかは次の反復が決める。
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Callable
from datetime import date
from typing import Any

import aiohttp

from ..core import weather_sources as ws
from ..core import device_place
from ..core.device_place import Town
from ..io.reverse_geo import MUNI_URL

logger = logging.getLogger(__name__)

#: 1 つの予報元を読む時間の上限（秒・仮）。2 つは同時に読む。
FETCH_TIMEOUT_SEC = 10.0
#: 長期予報を待つ時間の上限（秒）。近い日を聞かれたときも一緒に読むので、短くして答えを待たせない（いつもは 0.2 秒ほど）。
LONG_TIMEOUT_SEC = 3.0
#: 名乗らない一般の名前（外のサイトへ、作り手の名前を毎回送らない）。
_HEADERS = {"User-Agent": "Mozilla/5.0"}

TOOL_DEFINITIONS: "list[dict[str, Any]]" = [
    {
        "name": "get_weather",
        "description": (
            "天気予報を、気象庁とウェザーニュースの 2 つから取る（今日と明日の天気・最高と最低の気温・"
            "降水確率。明後日から先は週の予報。気象庁は 1 週間先、ウェザーニュースは 2 週間先まで。その先は気象庁の 1 か月予報と 3 か月予報で、平年と比べた傾向）。週末や数日先、来月や 3 か月先までの見通しを"
            "聞かれたときもこれを使う。場所を言わなければ家のあたり（端末から話している人が家の外に居れば、その人がいま居るあたり）。"
            "場所を言って聞かれたら、その場所のある市区町村を place に書く。"
            "天気・気温・雨・傘を尋ねられたら、検索ではなくこれを使う。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "place": {
                    "type": "string",
                    "description": "聞かれた場所のある市区町村（〇〇県〇〇市のように都道府県から）。"
                    "県だけなら県庁のある市。同じ名前の場所がいくつもあって決められなければ「不明」。場所を言われていないとき、「家」「ここ」「外」のときは書かない",
                },
                "called": {
                    "type": "string",
                    "description": "言われたとおりの場所の名前（「お台場」）。place と一緒に必ず書く",
                },
            },
        },
    },
]


class WeatherTool:
    def __init__(
        self,
        *,
        me_md: Callable[[], str],
        today: "Callable[[], date] | None" = None,
        fetch_json: "Callable[[str], Any] | None" = None,
        fetch_text: "Callable[[str], Any] | None" = None,
    ) -> None:
        self._me_md = me_md  # 地点は `ME.md` の「天気のページ」から（読み直しにも付いていく）
        self._today = today or date.today
        self._fetch_json = fetch_json or _get_json
        self._fetch_text = fetch_text or _get_text
        self._areas: "dict[str, Any] | None" = (
            None  # 地域の一覧（大きく、変わらないので 1 度だけ読む）
        )

        self._towns: "dict[str, Town]" = {}  # 市区町村の一覧（場所を言って聞かれたときに読む）

    def get_tool_definitions(self) -> "list[dict[str, Any]]":
        """地点が分からなければ空（調停にも主LLM にも載せない。載せても必ず失敗する）。"""
        if not ws.city_code_of(self._me_md()):
            return []
        return [dict(d) for d in TOOL_DEFINITIONS]

    async def call(
        self, tool_input: "dict[str, Any] | None" = None, *, town: "Town | None" = None
    ) -> "tuple[str, bool]":
        """（返りの文, 読めたか）。2 つとも読めなければ偽。

        `tool_input`：場所を言って聞かれたときの市区町村（`place`）と、言われたとおりの名前（`called`・知-ce）。`town` より先に見る。
        どこか決まらなければ予報を返さず、聞き返すよう書く（家の予報をよその天気として言わないため）。

        `town`：端末から話している人がいま居る市区町村（2026-12-13 本人「はい」）。家と別の市区町村ならそこの天気を引き、返りの
        頭に「家ではない」と書く（道具の説明は「家のあたり」なので、書かなければ家の天気と読まれる）。家と同じ市区町村（政令市の
        区なら親の市も見る）なら家の天気として返す（端末の人が家に居るとき「家ではない」と書かない）。
        """
        asked = str((tool_input or {}).get("place") or "").strip()
        named = (tool_input or {}).get("called")  # 書いていなければ None（空と分ける）
        called = str(named or "").strip()
        if named is not None and _NO_PLACE.fullmatch(called):
            # 言われた名前が場所でなければ、場所を言われていない（家の予報）。市区町村が書いてあっても、書き手が作ったもの
            asked = ""
        elif _NO_PLACE.fullmatch(asked):
            # 名前だけあるか、「不明」とだけ書いてあれば、場所は言われているので聞き返す
            asked = "不明" if called or asked == "不明" else ""
        called = called or ("聞かれた場所" if asked == "不明" else asked)
        if asked:
            try:
                town = device_place.town_called(await self._municipalities(), asked)
            except Exception as e:  # noqa: BLE001 読めなければ、家の予報で代えずに失敗とする
                logger.warning("天気：市区町村の一覧を読めなかった（%s）", type(e).__name__)
                return "聞かれた場所の天気予報を読めなかった", False
            if town is None:
                logger.info("天気：聞かれた場所の市区町村が決まらないので、予報を取らない")
                return (
                    f"「{called}」がどこの市区町村か決まらず、予報を取っていない。どこの都道府県のどのあたりかを聞き返す",
                    True,
                )
        home = ws.city_code_of(self._me_md())
        at_home = town is not None and bool(home) and home in (town.city, town.parent)
        away = town if town and town.name and not at_home else None
        city = away.city if away else home
        if not city:
            logger.warning("天気：ME.md に天気のページが無いので、地点が分からない")
            return "家の地点が分からない（ME.md に天気のページが無い）", False
        started = time.monotonic()
        # 地域の一覧は 1 度だけ読み、近い日と長期予報の口が同じ結果（読めなかったことも）を使う。
        area = asyncio.ensure_future(self._area(city, away))
        jma, wn, month, season = await asyncio.gather(
            self._jma(area, away),
            self._wn(city, away),
            self._long("P1M", "1か月", area, away),
            self._long("P3M", "3か月", area, away),
        )
        logger.info(
            "天気：読んだ（気象庁 %d 日・ウェザーニュース %d 日・%.1f 秒）",
            len(jma[1]),
            len(wn),
            time.monotonic() - started,
        )
        if not jma[1] and not wn:
            return "天気予報を読めなかった（気象庁もウェザーニュースも）", False
        body = ws.summary(jma, wn, month + season)
        if asked and town is not None:
            home_or_not = "家のある所" if away is None else "家ではない"
            head = (
                f"【地点】聞かれた「{called}」は「{town.name}」とみて、そこの予報（{home_or_not}）"
            )
            return f"{head}\n{body}", True
        if away is None:
            return body, True
        return f"【地点】聞いている人がいま居る「{away.name}」のあたり（家ではない）\n{body}", True

    async def _municipalities(self) -> "dict[str, Town]":
        """国土地理院の市区町村の一覧（大きく、変わらないので 1 度だけ読む）。"""
        if not self._towns:
            self._towns = device_place.municipalities(await self._fetch_text(MUNI_URL))
            if not self._towns:
                raise ValueError("市区町村の一覧が読めない")
        return self._towns

    async def _area(self, city: str, away: "Town | None") -> "ws.Area | None":
        """気象庁の引き先。`away` は家の外の市区町村（家なら None）。"""
        if self._areas is None:
            self._areas = await self._fetch_json(ws.JMA_AREA_URL)
        return ws.jma_area_of(self._areas or {}, city, away.parent if away else "")

    async def _jma(
        self, place: "asyncio.Future[ws.Area | None]", away: "Town | None" = None
    ) -> "tuple[str, list[ws.Day]]":
        try:
            area = await place
            if area is None or not area.class10:
                logger.warning("天気：気象庁の地域の一覧で地点を引けなかった")
                return "", []
            forecast = await self._fetch_json(ws.JMA_FORECAST_URL.format(office=area.office))
            issued, days = ws.jma_days(forecast, area, self._today())
            # 明後日から先は週の予報（知-cb）。今日と明日が読めなければ、週だけでは答えない
            return issued, (days + ws.jma_week(forecast, area, self._today())) if days else []
        except Exception as e:  # noqa: BLE001 読めなければその予報元を「読めなかった」とする
            _warn("気象庁", e, away is not None)
            return "", []

    async def _long(
        self,
        term: str,
        name: str,
        place: "asyncio.Future[ws.Area | None]",
        away: "Town | None" = None,
    ) -> "list[str]":
        """気象庁の長期予報の行（知-cc）。読めなければ、そう書いた 1 行（近い日の天気はいつもどおり返す）。"""
        lines: "list[str]" = []
        try:
            area = await place
            if area is not None and area.center:
                url = ws.JMA_LONG_URL.format(term=term, center=area.center)
                page = await asyncio.wait_for(self._fetch_json(url), LONG_TIMEOUT_SEC)
                lines = ws.jma_long(name, page, area.center)
        except Exception as e:  # noqa: BLE001
            _warn(f"気象庁の{name}予報", e, away is not None)
        return lines or [f"  {name}：読めなかった"]

    async def _wn(self, city: str, away: "Town | None" = None) -> "list[ws.Day]":
        try:
            page = await self._fetch_text(ws.WN_URL.format(city=city))
            days = ws.wn_days(page)
            # 明後日から先は週の欄（知-cb）。今日と明日が読めなければ、週だけでは答えない（気象庁と同じ）
            return (days + ws.wn_week(page, self._today())) if days else []
        except Exception as e:  # noqa: BLE001
            _warn("ウェザーニュース", e, away is not None)
            return []


#: 場所の名前でない言い方。書き手は「家のあたりは明日雨？」に「不明・家のあたり」と書く（指示の文では直らなかった・知-ce）。
_NO_PLACE = re.compile(
    r"(?:不明|近所|(?:(?:今日|明日|明後日|あさって|今週|来週|週末|今月|来月|今|いま)の?)?(?:天気)?|"
    r"(?:お?家|お?うち|自宅|ここ|こっち|こちら|外|今いる(?:所|ところ|場所))"
    r"(?:の(?:あたり|辺り?|近く|近所|周り|まわり|周辺|ほう|方))?|この(?:あたり|辺り?|近く|近所|周辺))?"
)


def _warn(source: str, e: Exception, away: bool) -> None:
    """読めなかったことを残す。家の外の地点なら、誤りの文（送った URL に地点のコードが入る）を出さず型だけにする。"""
    if away:
        logger.warning("天気：%sを読めなかった（家の外の地点・%s）", source, type(e).__name__)
    else:
        logger.warning("天気：%sを読めなかった", source, exc_info=e)


async def _get_json(url: str) -> Any:
    timeout = aiohttp.ClientTimeout(total=FETCH_TIMEOUT_SEC)
    async with aiohttp.ClientSession(timeout=timeout, headers=_HEADERS) as session:
        async with session.get(url) as resp:
            resp.raise_for_status()
            return await resp.json(content_type=None)


async def _get_text(url: str) -> str:
    timeout = aiohttp.ClientTimeout(total=FETCH_TIMEOUT_SEC)
    async with aiohttp.ClientSession(timeout=timeout, headers=_HEADERS) as session:
        async with session.get(url) as resp:
            resp.raise_for_status()
            return await resp.text()
