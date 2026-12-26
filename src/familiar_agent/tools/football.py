"""サッカーの試合の結果・日程・順位を取る道具（知-by 段 1・2026-12-10・本人の決定・`設計方針_サッカーの試合`）。

12/10 07:52、試合の結果を検索で調べ、日付の無い抜粋から「まだ結果が出ていない」と答えた。取り先（ESPN の公開の取り口・鍵なし）
から、日本時間で 1 試合 1 行にして返す。対象は `ME.md` の「見ているサッカー」に書き、節が無ければ調停にも主LLM にも載らない。
読むのと並べるのは機械（`core/football_sources`）。結果はその場で返り、何を言うかは次の反復が決める。
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any

import aiohttp

from ..core import football_sources as fs
from ..core import football_watch as fw

logger = logging.getLogger(__name__)

#: 1 回に読む時間の上限（秒・仮）。
FETCH_TIMEOUT_SEC = 10.0
#: 窓の既定（日・仮）。結果は今日を含む 3 日、日程は今日から 7 日。
RESULT_DAYS = 3
FIXTURE_DAYS = 7
DAYS_MAX = 30
#: 順位で返す上からのチーム数（仮）。
STANDING_TOP = 10
#: 対象を渡されず、すべてを並べるときの順位のチーム数（仮）。
STANDING_TOP_ALL = 5
#: 名乗らない一般の名前（外のサイトへ、作り手の名前を毎回送らない）。
_HEADERS = {"User-Agent": "Mozilla/5.0"}
_SITE = "https://site.api.espn.com/apis/site/v2/sports/soccer"
_STANDINGS = "https://site.api.espn.com/apis/v2/sports/soccer"
#: 予備の取り先（API-Football・鍵あり）。無料の枠は日付で引くだけ、日本時間の昨日〜明日（2026-12-10 に確かめた）。
_BACKUP = "https://v3.football.api-sports.io"
#: チームの日程は今のシーズンの分だけなので、見つからないときに「無かった」と言い切らせない（2026-12-22 本人の決定）。
NOT_THIS_SEASON = (
    "- 該当する試合は無い（見たのは今のシーズンだけ。前のシーズンの試合は検索で確かめる）"
)
#: 代表の得点の経過を待つ秒。得点はもう読めているので、長くは待たせない。
GOALS_SEC = 3.0
KINDS = ("結果", "日程", "順位")
_WEEKDAY = "月火水木金土日"


def tool_definition(targets: "list[fs.Target]") -> "dict[str, Any]":
    return {
        "name": "get_football",
        "description": (
            "家族が見ているサッカーの大会と代表の、試合の結果（だれが何分に点を入れたかも）・日程・順位を取る（時刻は日本時間）。"
            "これらの試合の結果、次の試合、順位を尋ねられたら、検索ではなくこれを使う。"
            "チームの名前は英語の綴りの一部でよい（例：大会の中の 1 チームに絞るとき）。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "enum": [t.name for t in targets],
                    "description": "対象（省くと、見ているものをすべて並べる）",
                },
                "kind": {"type": "string", "enum": list(KINDS)},
                "team": {
                    "type": "string",
                    # 2026-12-21、日本語の名前を英語に直し違え、別のチームの順位を取ってきた（本人の決定：先に綴りを調べさせる）。
                    "description": (
                        "絞るチームの名前（英語の綴りの一部・任意）。海外のチームは日本語の名前を英語の綴りに直して渡す。"
                        "綴りが確かでなければ、先に search_deferred で綴りを確かめてから渡す（分かっていれば調べない。"
                        "調べものは 1 回の求めで 2 回まで）"
                    ),
                },
                "days": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": DAYS_MAX,
                    "description": (
                        f"リーグ戦だけ：結果は今日を含む何日（既定 {RESULT_DAYS}）、日程は今日から何日先まで"
                        f"（既定 {FIXTURE_DAYS}）。代表やクラブは直近と次の 5 試合"
                    ),
                },
            },
            "required": ["kind"],
        },
    }


class FootballTool:
    def __init__(
        self,
        *,
        me_md: Callable[[], str],
        now: "Callable[[], datetime] | None" = None,
        fetch_json: "Callable[[str], Any] | None" = None,
        backup_key: "Callable[[], str] | None" = None,
        fetch_backup: "Callable[[str, str], Any] | None" = None,
    ) -> None:
        self._me_md = me_md  # 対象は `ME.md` の「見ているサッカー」から（読み直しにも付いていく）
        self._now = now or (lambda: datetime.now(fs.JST))
        self._fetch_json = fetch_json or _get_json
        # 予備の取り先（API-Football・段 3）の鍵は資格情報なので `.env`。無ければ予備を使わない。
        self._backup_key = backup_key or (lambda: os.environ.get("API_FOOTBALL_KEY", "").strip())
        self._fetch_backup = fetch_backup or _get_backup_json

    def targets(self) -> "list[fs.Target]":
        return fs.targets_of(self._me_md())

    def get_tool_definitions(self) -> "list[dict[str, Any]]":
        """見ているサッカーが無ければ空（調停にも主LLM にも載せない）。"""
        targets = self.targets()
        return [tool_definition(targets)] if targets else []

    async def call(
        self, tool_input: "dict[str, Any]", *, watch: bool = False
    ) -> "tuple[str, bool]":
        """（返りの文, 読めたか）。どれも読めなければ偽（古い答えを作らない）。

        対象を渡されなければ、見ている対象をすべて並べる（調停が道具を選ぶ道は入力を渡さない・「試合の結果は？」）。
        `watch`：家族に頼まれて読んだとき。終わっていない試合を覚え、終わったら知らせる（段 2）。
        """
        targets = self.targets()
        name = str(tool_input.get("target") or "").strip()
        kind = str(tool_input.get("kind") or "結果")
        if kind not in KINDS:
            return f"取るものが分からない（選べるのは {'・'.join(KINDS)}）", False
        # 呼び名が合わなければ（調停の書き手は呼び名を知らない）すべてを並べる。順位は表のある対象だけ。
        chosen = [t for t in targets if t.name == name] or targets
        if kind == "順位" and chosen and not any(t.league for t in chosen):
            return f"{'・'.join(t.name for t in chosen)}には順位表が無い（代表やクラブ）", True
        if kind == "順位":
            chosen = [t for t in chosen if t.league]
        if not chosen:
            return (
                f"対象が分からない（選べるのは {'・'.join(t.name for t in targets) or 'なし'}）",
                False,
            )
        team = str(tool_input.get("team") or "").strip()
        if team and not team.isascii():
            team = ""  # 取り先の名前は英語。日本語の名前で絞るとどの試合も落ちるので、絞らない（見直しの指摘）
        try:
            days = int(tool_input.get("days") or 0)
        except (TypeError, ValueError):
            days = 0
        days = min(max(days, 0), DAYS_MAX) or (FIXTURE_DAYS if kind == "日程" else RESULT_DAYS)
        top = STANDING_TOP if len(chosen) == 1 else STANDING_TOP_ALL
        now = self._now()
        started = time.monotonic()
        days_read: "dict[str, asyncio.Task[Any]]" = {}  # 予備は同じ日を 1 回だけ引く（1 日 100 回の枠）
        seen: list[dict] = []  # ESPN で読んだ試合（段 2：終わっていない試合を覚える）
        got = await asyncio.gather(
            *(self._read(t, kind, team, days, now, top, days_read, seen, watch) for t in chosen),
            return_exceptions=True,
        )
        body: list[str] = []
        read = 0
        sources: set[str] = set()
        for t, g in zip(chosen, got):
            if isinstance(g, BaseException):
                body += [f"{t.name}の{kind}", "- 読めなかった（取り先が答えない）"]
                continue
            lines, note, source = g
            sources.add(source)
            if kind == "順位" and not lines:
                # 順位の行が 1 つも無い（代表・クラブ、取り先の形が変わった）は、読めたことにしない（見直しの指摘）。
                body += [f"{t.name}の{kind}{note}", "- 順位を読めなかった"]
                continue
            read += 1
            body += [f"{t.name}の{kind}{note}", *(lines or ["- 該当する試合は無い"])]
        logger.info(
            "サッカー：読んだ（%d／%d 件・%s・%.1f 秒）",
            read,
            len(chosen),
            kind,
            time.monotonic() - started,
        )
        if not read:
            return "試合の情報を読めなかった（取り先が答えない）", False
        head = [
            f"【いま】{now:%Y-%m-%d}（{_WEEKDAY[now.weekday()]}）{now:%H:%M}",
            f"【出典】{'・'.join(sorted(sources))}（{now:%H:%M} に取得・時刻は日本時間）",
        ]
        if watch and kind == "結果":
            # 頼まれて読んだ試合が終わっていなければ覚える（段 2・本人「終わったら知らせる」）。覚えたときだけ、
            # 「終わったら知らせる」と言ってよい（約束の見張りがこの印を見る）。
            cands = fw.candidates(seen, now, team=team)
            # 多くの試合が動いていれば、どれのことか分からないので覚えない（大会ごと覚えて、頼まれていない試合まで
            # 知らせてしまう・見直しの指摘）。
            if len(cands) > fw.WIDE_MAX:
                cands = []
            added = await asyncio.to_thread(fw.add, cands, now)
            if added:
                body.append(
                    f"{fw.WATCH_MARK}終わっていない {added} 試合を覚えた。終わったら、そばに居る家族に知らせる"
                    "（「終わったら知らせるね」と言ってよい）"
                )
        return "\n".join(head + body), True

    async def events_by_id(self, ids: "list[str]") -> "dict[str, dict]":
        """試合の番号 → ESPN の試合の形（段 2：覚えている試合が終わったかを引く）。読めなかった番号は入れない。"""
        got = await asyncio.gather(
            *(self._fetch_json(f"{_SITE}/all/summary?event={i}") for i in ids),
            return_exceptions=True,
        )
        out: dict[str, dict] = {}
        for i, g in zip(ids, got):
            if isinstance(g, BaseException):
                logger.warning(
                    "サッカー：覚えている試合を読めなかった（%s）", type(g).__name__, exc_info=g
                )
                continue
            comp = ((g.get("header") or {}).get("competitions") or [None])[0]
            if isinstance(comp, dict):
                out[i] = {"id": i, "date": comp.get("date"), "competitions": [comp]}
        return out

    async def _with_goals(self, events: "list[dict]") -> "list[dict]":
        """代表の日程には得点の経過が無いので、番号で引いて写す。添えものなので、読めない・遅いなら無しで返す。

        写すのは経過だけ。試合の状態や分は日程のものを使う（番号で引いた側には無いことがあり、見守りとも食い違う）。
        """

        async def one(e: dict) -> dict:
            i = str(e.get("id") or "")
            if not i:
                return e
            try:
                full = await asyncio.wait_for(self.events_by_id([i]), GOALS_SEC)
            except Exception as x:  # noqa: BLE001
                logger.warning(
                    "サッカー：得点の経過を読めなかった（%s）", type(x).__name__, exc_info=x
                )
                return e
            more = fs._comp(full.get(i) or {}).get("details")
            return {**e, "competitions": [{**fs._comp(e), "details": more}]} if more else e

        return list(await asyncio.gather(*(one(e) for e in events)))

    async def _read(
        self,
        target: fs.Target,
        kind: str,
        team: str,
        days: int,
        now: datetime,
        top: int,
        days_read: "dict[str, asyncio.Task[Any]]",
        seen: "list[dict] | None" = None,
        goals: bool = False,
    ) -> "tuple[list[str], str, str]":
        """（行, 添え書き, 出典）。ESPN が答えなければ、結果と日程だけ予備の取り先で補う（段 3）。"""
        try:
            lines, note = await self._lines(target, kind, team, days, now, top, seen, goals)
            return lines, note, "ESPN"
        except Exception as e:
            # 大会のコードは INFO 以上に出さない（家族が見ている大会が分かる・試験からも外した）。どれかは debug で見る。
            logger.debug("サッカー：読めなかった対象のコード %s", target.league or target.team)
            logger.warning(
                "サッカー：読めなかった（%s・%s・%s）",
                "リーグ" if target.league else "チーム",
                kind,
                type(e).__name__,
                exc_info=e,
            )
            key = self._backup_key()
            want = fs.backup_days(kind, now, 0 if target.team else days)
            if kind == "順位" or not key or not target.backup or not want:
                raise
        try:
            fixtures: list[dict] = []
            for day in want:
                if day not in days_read:
                    url = f"{_BACKUP}/fixtures?date={day}&timezone=Asia/Tokyo"
                    days_read[day] = asyncio.ensure_future(self._fetch_backup(url, key))
                data = await days_read[day]
                if (data or {}).get("errors"):
                    # 断った理由の種類（回数の枠・鍵・日付など）だけを残す。鍵は入らない。
                    raise RuntimeError(
                        f"予備の取り先が断った：{sorted((data or {}).get('errors') or {})}"
                    )
                fixtures += list((data or {}).get("response") or [])
        except Exception as e:
            logger.warning(
                "サッカー：予備でも読めなかった（%s・%s・%s）",
                "リーグ" if target.league else "チーム",
                kind,
                type(e).__name__,
                exc_info=e,
            )
            raise
        events = [fs.backup_event(fx) for fx in fixtures if fs.backup_matches(fx, target)]
        logger.info(
            "サッカー：予備で読んだ（%s・%s・%d 日・%d 試合）",
            "リーグ" if target.league else "チーム",
            kind,
            len(want),
            len(events),
        )
        lines = fs.match_lines(
            events, kind=kind, now=now, days=0 if target.team else days, team=team
        )
        if target.team:
            lines = (
                lines[-5:] if kind == "結果" else lines[:5]
            )  # ESPN の道と同じ形（直近と次の 5 試合）
        span = "〜".join(d[5:].replace("-", "/") for d in (want[0], want[-1]))
        return (
            lines,
            f"（予備の取り先・{span} だけ）",
            "API-Football（予備）",
        )

    async def _lines(
        self,
        target: fs.Target,
        kind: str,
        team: str,
        days: int,
        now: datetime,
        top: int,
        seen: "list[dict] | None" = None,
        goals: bool = False,
    ) -> "tuple[list[str], str]":
        """`seen`：読んだ試合を足す（終わっていない試合を覚えるため・段 2）。`goals`：得点の経過を付ける（決定 12）。"""
        seen = seen if seen is not None else []
        if kind == "順位":
            data = await self._fetch_json(f"{_STANDINGS}/{target.league}/standings")
            return fs.standing_lines(data, top=top, team=team), ""
        if target.team:
            # チーム（代表など）は大会をまたぐので、そのチームの日程から引く。代表は今後の試合が載らないことがある。
            base = f"{_SITE}/all/teams/{target.team}"
            if kind == "結果":
                data = await self._fetch_json(f"{base}/schedule")
                events = list(data.get("events") or [])
                seen += events
                shown = [
                    e for e in events if fs.match_lines([e], kind=kind, now=now, days=0, team=team)
                ]
                shown = sorted(shown, key=lambda e: str(e.get("date")))[-5:]
                if goals:
                    shown = await self._with_goals(shown)
                lines = fs.match_lines(shown, kind=kind, now=now, days=0, team=team, goals=goals)
                return lines or [NOT_THIS_SEASON], "（直近 5 試合まで）"
            # 次の 1 試合（`nextEvent`）は添えもの。読めなくても日程は返す（見直しの指摘）。
            got: "list[Any]" = list(
                await asyncio.gather(
                    self._fetch_json(f"{base}/schedule?fixture=true"),
                    self._fetch_json(base),
                    return_exceptions=True,
                )
            )
            if isinstance(got[0], BaseException):
                raise got[0]
            info: "dict[str, Any]" = {} if isinstance(got[1], BaseException) else got[1]
            events = list(got[0].get("events") or []) + list(
                (info.get("team") or {}).get("nextEvent") or []
            )
            seen += events
            return fs.match_lines(events, kind=kind, now=now, days=0, team=team)[
                :5
            ], "（次の 5 試合まで）"
        start, end = fs.window(kind, now, days)
        assert start is not None and end is not None
        datas = await asyncio.gather(
            *(
                self._fetch_json(f"{_SITE}/{target.league}/scoreboard?dates={m}")
                for m in fs.months(start, end)
            )
        )
        events = [ev for d in datas for ev in (d.get("events") or [])]
        seen += events
        last = (
            now if kind == "結果" else end - timedelta(days=1)
        )  # 日程の終わりは次の日の 0 時（含まない）
        span = f"（{start:%m/%d}〜{last:%m/%d}）"
        return fs.match_lines(events, kind=kind, now=now, days=days, team=team, goals=goals), span


async def _get_json(url: str) -> Any:
    timeout = aiohttp.ClientTimeout(total=FETCH_TIMEOUT_SEC)
    async with aiohttp.ClientSession(timeout=timeout, headers=_HEADERS) as s:
        async with s.get(url) as r:
            r.raise_for_status()
            return await r.json(content_type=None)


async def _get_backup_json(url: str, key: str) -> Any:
    timeout = aiohttp.ClientTimeout(total=FETCH_TIMEOUT_SEC)
    headers = {**_HEADERS, "x-apisports-key": key}
    async with aiohttp.ClientSession(timeout=timeout, headers=headers) as s:
        async with s.get(url) as r:
            r.raise_for_status()
            return await r.json(content_type=None)
