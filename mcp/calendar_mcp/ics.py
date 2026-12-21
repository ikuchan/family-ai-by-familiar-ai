"""ICS（iCalendar）を読み、JST の日付範囲の予定へ展開する（依存ゼロ）。

読むのは `VEVENT` の `DTSTART`／`DTEND`／`SUMMARY`／`RRULE`／`EXDATE`／`UID`／`RECURRENCE-ID`／`STATUS` だけ。
1 回だけ動かした回（`RECURRENCE-ID`）は元の日から外し、動かした日にだけ出す。取りやめた予定（`STATUS:CANCELLED`）は出さない。繰り返しは
`FREQ=DAILY|WEEKLY|MONTHLY|YEARLY` と `UNTIL`／`COUNT`／`BYDAY`／`INTERVAL` まで展開する。
それ以外の繰り返しは**黙って落とさず**、その日の予定として題名だけ出し「展開できない形」と添える。
"""

from __future__ import annotations


import contextlib
import calendar
import re
from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Asia/Tokyo")
_WEEKDAYS = {"MO": 0, "TU": 1, "WE": 2, "TH": 3, "FR": 4, "SA": 5, "SU": 6}
_SUPPORTED_FREQ = ("DAILY", "WEEKLY", "MONTHLY", "YEARLY")
#: 展開できる RRULE の部分（`設計方針_家の予定との接続` §2 の 3）。ほかの部分（BYSETPOS・BYWEEKNO など）があれば展開しない。
_SUPPORTED_PARTS = frozenset(
    {"FREQ", "INTERVAL", "COUNT", "UNTIL", "BYDAY", "WKST", "BYMONTHDAY", "BYMONTH"}
)
_BYDAY = re.compile(r"^([+-]?\d{1,2})?(MO|TU|WE|TH|FR|SA|SU)$")


@dataclass(frozen=True)
class Event:
    summary: str
    start_local: datetime  # JST。終日は 00:00
    end_local: datetime | None
    all_day: bool
    note: str = ""  # 「繰り返し（展開できない形）」など


@dataclass(frozen=True)
class RawEvent:
    summary: str
    start: datetime | date
    end: datetime | date | None
    rrule: dict[str, str] | None
    exdates: tuple[date, ...]
    uid: str = ""
    #: 1 回だけ動かした回なら、元の回の日（JST）。
    recurrence_id: date | None = None
    cancelled: bool = False


@dataclass(frozen=True)
class Calendar:
    name: str
    events: tuple[RawEvent, ...]
    #: いちばん新しい LAST-MODIFIED（UTC）。無ければ None（知-l：変えてから映るまでの遅れを測る）。
    newest_modified: datetime | None = None


def _unfold(text: str) -> list[str]:
    """折り返し（次行が空白で始まる）を戻す。"""
    lines: list[str] = []
    for raw in text.replace("\r\n", "\n").split("\n"):
        if raw.startswith((" ", "\t")) and lines:
            lines[-1] += raw[1:]
        else:
            lines.append(raw)
    return lines


def _parse_dt(value: str, params: dict[str, str]) -> datetime | date:
    value = value.strip()
    if params.get("VALUE") == "DATE" or re.fullmatch(r"\d{8}", value):
        return date(int(value[:4]), int(value[4:6]), int(value[6:8]))
    m = re.fullmatch(r"(\d{8})T(\d{6})(Z?)", value)
    if not m:
        raise ValueError(f"日時が読めない: {value}")
    d, t, z = m.groups()
    naive = datetime(int(d[:4]), int(d[4:6]), int(d[6:8]), int(t[:2]), int(t[2:4]), int(t[4:6]))
    if z:
        return naive.replace(tzinfo=timezone.utc).astimezone(TZ)
    tzid = params.get("TZID")
    tz = ZoneInfo(tzid) if tzid else TZ
    return naive.replace(tzinfo=tz).astimezone(TZ)


def _split_prop(line: str) -> tuple[str, dict[str, str], str]:
    head, _, value = line.partition(":")
    parts = head.split(";")
    name = parts[0].upper()
    params = {}
    for p in parts[1:]:
        k, _, v = p.partition("=")
        params[k.upper()] = v
    return name, params, value


def parse_ics(text: str) -> Calendar:
    name = ""
    newest: datetime | None = None
    events: list[RawEvent] = []
    cur: dict | None = None
    for line in _unfold(text):
        if not line:
            continue
        pname, params, value = _split_prop(line)
        if pname == "X-WR-CALNAME":
            name = value.strip()
        elif pname == "BEGIN" and value.strip() == "VEVENT":
            cur = {
                "summary": "",
                "start": None,
                "end": None,
                "rrule": None,
                "exdates": [],
                "uid": "",
                "recurrence_id": None,
                "cancelled": False,
            }
        elif pname == "END" and value.strip() == "VEVENT" and cur is not None:
            if cur["start"] is not None:
                events.append(
                    RawEvent(
                        summary=cur["summary"],
                        start=cur["start"],
                        end=cur["end"],
                        rrule=cur["rrule"],
                        exdates=tuple(cur["exdates"]),
                        uid=cur["uid"],
                        recurrence_id=cur["recurrence_id"],
                        cancelled=cur["cancelled"],
                    )
                )
            cur = None
        elif cur is not None:
            if pname == "SUMMARY":
                cur["summary"] = value.replace("\\,", ",").replace("\\n", " ").strip()
            elif pname == "DTSTART":
                cur["start"] = _parse_dt(value, params)
            elif pname == "DTEND":
                cur["end"] = _parse_dt(value, params)
            elif pname == "LAST-MODIFIED":
                with contextlib.suppress(ValueError):
                    t = datetime.strptime(value.strip(), "%Y%m%dT%H%M%SZ").replace(
                        tzinfo=timezone.utc
                    )
                    newest = t if newest is None or t > newest else newest
            elif pname == "RRULE":
                cur["rrule"] = {
                    k.upper(): v
                    for k, _, v in (p.partition("=") for p in value.split(";") if p.strip())
                }
            elif pname == "UID":
                cur["uid"] = value.strip()
            elif pname == "RECURRENCE-ID":
                with contextlib.suppress(ValueError):
                    r = _parse_dt(value, params)
                    cur["recurrence_id"] = r.date() if isinstance(r, datetime) else r
            elif pname == "STATUS":
                cur["cancelled"] = value.strip().upper() == "CANCELLED"
            elif pname == "EXDATE":
                for v in value.split(","):
                    d = _parse_dt(v, params)
                    cur["exdates"].append(
                        d if isinstance(d, date) and not isinstance(d, datetime) else d.date()
                    )
    return Calendar(name=name, events=_apply_overrides(events), newest_modified=newest)


def _apply_overrides(events: "list[RawEvent]") -> "tuple[RawEvent, ...]":
    """1 回だけ動かした回・取りやめた回を、同じ UID の繰り返しの元の日から外す。取りやめた予定は出さない。

    動かした回（`RECURRENCE-ID`）は、それ自体が 1 回だけの予定として動かした日に出る。元の繰り返しが同じ日にも出すと、
    同じ予定が 2 回出た（出-es 第 12 段・見直しの指摘 80）。
    """
    moved: dict[str, set[date]] = {}
    for ev in events:
        if ev.uid and ev.recurrence_id is not None:
            moved.setdefault(ev.uid, set()).add(ev.recurrence_id)
    out: list[RawEvent] = []
    for ev in events:
        if ev.cancelled:
            continue
        if ev.rrule and ev.recurrence_id is None and ev.uid in moved:
            ev = replace(ev, exdates=tuple(ev.exdates) + tuple(sorted(moved[ev.uid])))
        out.append(ev)
    return tuple(out)


def _local_start(start: datetime | date) -> tuple[datetime, bool]:
    if isinstance(start, datetime):
        return start.astimezone(TZ), False
    return datetime.combine(start, time(0, 0), tzinfo=TZ), True


_INT = re.compile(r"^[+-]?\d{1,3}$")


def _ints(v: str) -> "list[int]":
    """「,」で分けた整数。崩れた値（「--5」など）は読まない（数が合わなくなり、展開できない形になる）。"""
    return [int(x.strip()) for x in v.split(",") if _INT.match(x.strip())]


def _bydays(rule: dict[str, str]) -> "list[tuple[int | None, int]] | None":
    """BYDAY を（第何・曜日）の組に。読めない値があれば None（展開しない）。"""
    out: list[tuple[int | None, int]] = []
    for x in rule.get("BYDAY", "").split(","):
        if not x.strip():
            continue
        m = _BYDAY.match(x.strip())
        if m is None:
            return None
        out.append((int(m.group(1)) if m.group(1) else None, _WEEKDAYS[m.group(2)]))
    return out


def _month_days(y: int, m: int, rule: dict[str, str], base: date) -> "list[date]":
    """その月の繰り返しの日（月ごと・年ごと）。BYMONTHDAY（負は末日から）と BYDAY（「2TU」は第 2 火曜、「-1FR」は最後の
    金曜）があれば両方に当たる日、どちらも無ければ基準日と同じ日。その日が無い月（31 日、2 月 29 日）は空で、数にも入れない
    （RFC 5545 §3.3.10。Google カレンダーも出さない）。2026-12-21 まで、月末に寄せ、BYDAY を見ずに同じ日付に出していた。"""
    end = calendar.monthrange(y, m)[1]
    days = set(range(1, end + 1))
    if "BYMONTHDAY" in rule:
        days &= {v if v > 0 else end + 1 + v for v in _ints(rule["BYMONTHDAY"]) if v}
    by = _bydays(rule) or []
    if by:
        hit = set()
        for k, w in by:
            same = [d for d in range(1, end + 1) if date(y, m, d).weekday() == w]
            if k is None:
                hit |= set(same)
            elif 0 < k <= len(same):
                hit.add(same[k - 1])
            elif 0 < -k <= len(same):
                hit.add(same[k])
        days &= hit
    if "BYMONTHDAY" not in rule and not by:
        days &= {base.day}
    return [date(y, m, d) for d in sorted(days)]


def _expandable(freq: str, rule: dict[str, str]) -> bool:
    """展開できる形か。BYSETPOS などの部分、読めない BYDAY、決まりに無い組み合わせ（毎日・毎週の第何曜、毎週の BYMONTHDAY、
    月を決めない毎年の BYDAY）は展開しない。"""
    by = _bydays(rule)
    if freq not in _SUPPORTED_FREQ or set(rule) - _SUPPORTED_PARTS or by is None:
        return False
    if rule.get("WKST", "MO") not in _WEEKDAYS:
        return False
    # 値が読めないか範囲の外なら展開しない（当たる日が無いまま、基準日も出さずに消えるのを防ぐ・2026-12-21 見直しの指摘）
    if any(k is not None and not 1 <= abs(k) <= 5 for k, _ in by):
        return False
    for part, top in (("BYMONTHDAY", 31), ("BYMONTH", 12)):
        if part in rule:
            pieces = [x.strip() for x in rule[part].split(",")]
            nums = _ints(rule[part])
            if not pieces or len(nums) != len(pieces) or any(not 1 <= abs(v) <= top for v in nums):
                return False
            if part == "BYMONTH" and any(v < 0 for v in nums):
                return False
    if freq in ("DAILY", "WEEKLY") and any(k is not None for k, _ in by):
        return False
    if freq == "WEEKLY" and "BYMONTHDAY" in rule:
        return False
    return not (freq == "YEARLY" and by and "BYMONTH" not in rule)


def _period_start(freq: str, rule: dict[str, str], base: date, n: int) -> date:
    """n 番目の区切り（日・週・月・年）の初めの日。"""
    if freq == "DAILY":
        return base + timedelta(days=n)
    if freq == "WEEKLY":
        ws = _WEEKDAYS[rule.get("WKST", "MO")]
        return base - timedelta(days=(base.weekday() - ws) % 7) + timedelta(weeks=n)
    if freq == "MONTHLY":
        k = base.month - 1 + n
        return date(base.year + k // 12, k % 12 + 1, 1)
    return date(base.year + n, 1, 1)


def _candidates(
    freq: str, rule: dict[str, str], base: date, step: int, interval: int
) -> "list[date]":
    """step 番目の区切り（日・週・月・年）の、繰り返しの日の候補（基準日より前は除く）。"""
    months = _ints(rule.get("BYMONTH", ""))
    by = _bydays(rule) or []
    if freq == "DAILY":
        d = base + timedelta(days=step * interval)
        ok = (not months or d.month in months) and (not by or d.weekday() in {w for _, w in by})
        if "BYMONTHDAY" in rule:
            end = calendar.monthrange(d.year, d.month)[1]
            ok = ok and d.day in {v if v > 0 else end + 1 + v for v in _ints(rule["BYMONTHDAY"])}
        return [d] if ok else []
    if freq == "WEEKLY":
        ws = _WEEKDAYS[rule.get("WKST", "MO")]
        start = base - timedelta(days=(base.weekday() - ws) % 7) + timedelta(weeks=step * interval)
        wanted = {w for _, w in by} or {base.weekday()}
        days = sorted(start + timedelta(days=(w - ws) % 7) for w in wanted)
        return [d for d in days if d >= base and (not months or d.month in months)]
    if freq == "MONTHLY":
        k = base.month - 1 + step * interval
        y, m = base.year + k // 12, k % 12 + 1
        if months and m not in months:
            return []
        return [d for d in _month_days(y, m, rule, base) if d >= base]
    y = base.year + step * interval
    if not months:
        months = list(range(1, 13)) if "BYMONTHDAY" in rule else [base.month]
    return [d for m in sorted(months) for d in _month_days(y, m, rule, base) if d >= base]


def _until(rule: dict[str, str]) -> datetime | date | None:
    """終わり。時刻つきなら時刻まで（JST）、日付だけなら日付。時刻つきを日付に丸めると、終わりの時刻より後の回が
    その日に 1 つ多く出た（出-es 第 12 段・見直しの指摘 76）。"""
    v = rule.get("UNTIL")
    if not v:
        return None
    return _parse_dt(v, {})


def _occurrences(ev: RawEvent, first: date, last: date) -> list[tuple[date, str]]:
    """その予定が `first`〜`last`（両端含む）に起きる日と但し書きを返す。"""
    start_local, _ = _local_start(ev.start)
    base = start_local.date()
    if not ev.rrule:
        return [(base, "")] if first <= base <= last else []
    freq = ev.rrule.get("FREQ", "")
    # 展開できない形、当たる日の無い形（2 月 30 日など）、読めない値（間隔・回数・終わりの日）は、黙って落とさず、
    # 基準日が範囲内ならそのまま出す。1 つの予定の例外で、予定表の読み取り全体を落とさない（2026-12-21 見直しの指摘）。
    try:
        if _expandable(freq, ev.rrule) and _lands(freq, ev.rrule, base):
            return _expand(ev, ev.rrule, freq, base, first, last)
    except (ValueError, OverflowError):
        pass
    return [(base, "繰り返し（展開できない形）")] if first <= base <= last else []


def _lands(freq: str, rule: dict[str, str], base: date) -> bool:
    """基準日から 8 年あまり（うるう日の 2 巡り）のうちに、当たる日が 1 つでもあるか。"""
    interval = max(1, int(rule.get("INTERVAL", "1")))
    horizon = base + timedelta(days=3000)
    step = 0
    while _period_start(freq, rule, base, step * interval) <= horizon:
        if _candidates(freq, rule, base, step, interval):
            return True
        step += 1
    return False


def _expand(
    ev: RawEvent, rule: dict[str, str], freq: str, base: date, first: date, last: date
) -> "list[tuple[date, str]]":
    interval = max(1, int(rule.get("INTERVAL", "1")))
    count = int(rule["COUNT"]) if "COUNT" in rule else None
    until = _until(rule)
    start_local, all_day = _local_start(ev.start)

    def past_until(d: date) -> bool:
        if until is None:
            return False
        if isinstance(until, datetime):
            at = (
                datetime.combine(d, time(0, 0), tzinfo=TZ)
                if all_day
                else datetime.combine(d, start_local.timetz())
            )
            return at > until
        return d > until

    out: list[tuple[date, str]] = []
    n = 0
    step = 0
    # 回数（COUNT）が無ければ、範囲の少し手前の区切りから数える。毎日の繰り返しを基準日から 1 日ずつ数えると、
    # 古くから続く予定（1995 年からの毎日など）が上限の 10,000 回に先に届き、いまの回が消えた（見直しの指摘 77・79）。
    span = {"DAILY": 1, "WEEKLY": 7}.get(freq)
    if count is None and span and first > base:
        step = max(0, (first - base).days // (span * interval) - 1)
    lead = step
    while True:
        if _period_start(freq, rule, base, step * interval) > last:
            return out  # 当たる日の無い形（2 月 30 日など）でも、範囲を過ぎたらやめる（年が 9999 を越えない）
        cands = _candidates(freq, rule, base, step, interval)
        for d in cands:
            if past_until(d):
                return out
            n += 1
            if count is not None and n > count:
                return out
            if d in ev.exdates:
                continue
            if d > last:
                return out
            if d >= first:
                out.append((d, ""))
        step += 1
        if step - lead > 10000:
            return out


def events_between(cal: Calendar, first: date, days: int) -> list[Event]:
    last = first + timedelta(days=max(1, days) - 1)
    found: list[Event] = []
    for ev in cal.events:
        start_local, all_day = _local_start(ev.start)
        duration = None
        if ev.end is not None:
            end_local, _ = _local_start(ev.end)
            duration = end_local - start_local
        for d, note in _occurrences(ev, first, last):
            s = (
                datetime.combine(d, start_local.timetz())
                if not all_day
                else datetime.combine(d, time(0, 0), tzinfo=TZ)
            )
            e = (s + duration) if duration is not None else None
            found.append(
                Event(summary=ev.summary, start_local=s, end_local=e, all_day=all_day, note=note)
            )
    # 同じ日の終日・同じ時刻の予定にも決まった順を付ける。ICS の VEVENT の順は取得のたびに変わり、
    # 毎時「変わった」と記録していた（情-s・2026-10-17）。
    found.sort(
        key=lambda e: (
            e.start_local.date(),
            not e.all_day,
            e.start_local,
            e.summary,
            e.end_local or e.start_local,
        )
    )
    return found
