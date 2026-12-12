"""今日の予定の行に、いまとの関係を書き添える（出-eg ⑦・2026-12-05 本人の承認）。

家族の予定表の行（`- 12-05（土） 09:00〜10:00 …`・`mcp/calendar_mcp`）は、取った時刻のまま W に載る。12/05 09:14 に、軽い返事は
10:45 と 11:25 のピアノを「11時45分から」と言い、09:00 から始まっていたテニスに「間に合うように準備を」と言った。時刻の
引き算を書き手に任せず、W を組むたびに今日の行へ「もう始まっている・あと N 分で終わる」「あと N 分で始まる」「もう終わった」を
添える。

- 今日かは月日と曜日で見る（去年の同じ月日の記録が思い出されても添えない）。明日より先の行と、予定でない行には触らない。
- 終わりが始まり以前の時刻なら、次の日に終わる（夜をまたぐ・何日も続く予定の行は終わりの日を持たない）。
- 前に添えた書き添えが記録に写っていたら、置き換える（二重にしない）。

先読みした予定は、毎回 W の頭に載せる（`schedule_block`・12/05 本人の決定ア）。09:13 の W には予定表の行が無く、
前日の記憶の文だけから時刻を思い出していた。12/12 本人「予定はいつも渡したい」で、今日だけから今日を含む 7 日ぶんに広げ、
明日から先の行には日付の後ろに「明日」「明後日」「N日後」を添える。
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta

_WEEKDAYS = "月火水木金土日"
#: 予定表の行の日と時刻（`12-05（土） 09:00〜10:00`・終わりは無いことがある）と、前に添えた書き添え。
_LINE = re.compile(
    r"(?P<md>[0-9]{2}-[0-9]{2})（(?P<wd>.)）\s+(?P<sh>[0-9]{2}):(?P<sm>[0-9]{2})"
    r"(?:〜(?P<eh>[0-9]{2}):(?P<em>[0-9]{2}))?"
    r"(?:（(?:あと|もう)[^）]*）)?"
)
_DAY = 24 * 60


def _span(minutes: int) -> str:
    h, m = divmod(minutes, 60)
    if h and m:
        return f"{h} 時間 {m} 分"
    return f"{h} 時間" if h else f"{m} 分"


def _where(now: datetime, start: int, end: "int | None") -> str:
    """いま（分）と、始まり・終わり（その日の 0 時からの分）の関係。"""
    at = now.hour * 60 + now.minute
    if at < start:
        return f"あと {_span(start - at)}で始まる"
    if end is None:
        return f"もう始まった・{_span(at - start)}前"
    if end <= start:
        end += _DAY  # 次の日に終わる
    if at < end:
        return f"もう始まっている・あと {_span(end - at)}で終わる"
    return "もう終わった"


def annotate(text: str, now: datetime) -> str:
    """`text` の中の今日（`now` の月日と曜日）の予定の行に、時刻の直後で関係を括弧で添える。"""
    today, weekday = f"{now:%m-%d}", _WEEKDAYS[now.weekday()]

    def add(m: "re.Match[str]") -> str:
        bare = (
            m.group(0)[: m.end("em") - m.start(0)]
            if m.group("em")
            else m.group(0)[: m.end("sm") - m.start(0)]
        )
        if m.group("md") != today or m.group("wd") != weekday:
            return m.group(0)
        start = int(m.group("sh")) * 60 + int(m.group("sm"))
        end = int(m.group("eh")) * 60 + int(m.group("em")) if m.group("eh") else None
        return f"{bare}（{_where(now, start, end)}）"

    return _LINE.sub(add, text or "")


def _now() -> datetime:
    from ..store import clock

    return clock.now_utc().astimezone(clock.local_tz())


def annotate_now(text: str) -> str:
    """いまの時刻で `annotate` する（W を組むときに使う）。"""
    return annotate(text, _now())


#: 予定表の行の頭（`- 12-05（土）`）。
_ROW = re.compile(r"^- (?P<md>[0-9]{2}-[0-9]{2})（(?P<wd>.)）")


def _far(days: int) -> str:
    """今日から何日先かの言い方（`dates_from_now` と同じ言葉）。"""
    return {1: "明日", 2: "明後日"}.get(days, f"{days}日後")


#: W の頭に置く予定の見出し（12/05 本人の決定ア・12/12 本人の決定で 7 日に広げた）。日数は言わない（先読みは 3 時間前までの
#: 読みを使うので、0 時を過ぎた直後の最後の 1 日はまだ読んでいない）。
HEAD = "[家族の予定（予定表・今日から先・1 時間ごとに読む）]"


def schedule_block(body: "str | None", now: "datetime | None" = None, days: int = 7) -> str:
    """先読みした予定の本文（`schedule_watch.fresh`）から、今日から `days` 日の行を取り、枠にする。

    今日の行には、いまとの関係を添える（`annotate`）。明日から先の行には、日付の後ろに今日から何日先かを添える。
    日は月日と曜日の両方で見る（去年の同じ月日の行は取らない）。読めていない（予定の道具が無い家・まだ読んでいない・
    読みが古い）なら空。今日の行が無ければ「今日始まる予定は入っていない」と書き（書き手が予定を作らないように）、
    1 行も無ければそう書く（日数は言わない。先読みは 3 時間前までの読みを使うので、0 時を過ぎた直後の最後の 1 日は
    まだ読んでいない）。予定表の行は始まりの日しか持たないので、前の日から続いている予定は今日の行にならない。
    """
    if body is None:
        return ""
    now = now or _now()
    ahead: "dict[str, int]" = {}
    for i in range(days):
        d = now + timedelta(days=i)
        ahead[f"{d:%m-%d}（{_WEEKDAYS[d.weekday()]}）"] = i
    rows: "list[str]" = []
    today = False
    for ln in body.splitlines():
        m = _ROW.match(ln)
        if m is None or (n := ahead.get(f"{m['md']}（{m['wd']}）")) is None:
            continue
        if n == 0:
            today = True
            rows.append(annotate(ln, now))
        else:
            rows.append(ln.replace(f"（{m['wd']}）", f"（{m['wd']}・{_far(n)}）", 1))
    if not rows:
        rows = ["今日から先に始まる予定は、読んだ予定表に入っていない。"]
    elif not today:
        rows.insert(0, "今日始まる予定は入っていない。")
    return HEAD + "\n" + "\n".join(rows)
