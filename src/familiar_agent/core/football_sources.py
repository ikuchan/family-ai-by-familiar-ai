"""サッカーの試合を読む純関数（知-by 段 1・2026-12-10・`設計方針_サッカーの試合`）。

取り先（ESPN の公開の取り口）の JSON から、日本時間で日を区切って 1 試合 1 行の文にする。取り先の日付は UTC で、12/10 07:52 に
尋ねられた試合は、取り先では 12/09、日本時間では 12/10 の未明だった。対象の大会とチームは `ME.md` の「見ているサッカー」に
書き、名前をコードにも git にも書かない（天気の地点と同じ）。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

logger = logging.getLogger(__name__)

JST = timezone(timedelta(hours=9))
SECTION = "見ているサッカー"
#: 始まったのに取り先がまだ「予定」と返す試合を、日程に残す時間（仮）。過ぎた延期・中止は日程に並べない（見直しの指摘）。
KICKOFF_LAG = timedelta(hours=2)
_WEEKDAY = "月火水木金土日"
_LEAGUE = re.compile(r"^[a-z0-9_]+\.[a-z0-9_.]+$")
_TEAM = re.compile(r"^チーム\s*(\d+)$")
#: 終わっていない（予定に並べる）状態の名前。取り先は延期・中止も `post` で返すことがある。
_NOT_PLAYED = {
    "STATUS_POSTPONED": "延期",
    "STATUS_CANCELED": "中止",
    "STATUS_ABANDONED": "中止",
}
#: 途中で止まった試合。得点があるので結果の側に並べる（見直しの指摘）。
_HALTED = {"STATUS_SUSPENDED": "中断"}


@dataclass(frozen=True)
class Target:
    """見ているサッカーの 1 行。リーグ戦なら `league`、チーム（代表など）なら `team`（ESPN のチームの番号）。"""

    name: str
    league: str = ""
    team: str = ""
    #: 予備の取り先（API-Football）での番号。リーグ戦なら大会の、チームならチームの番号（段 3・仮）。無ければ予備を使わない。
    backup: str = ""


def targets_of(me_md: str) -> "list[Target]":
    """`ME.md` の節「見ているサッカー」の `- 呼び名：取り先のコード` を読む。読めない行は飛ばす。"""
    out: list[Target] = []
    inside = False
    for raw in (me_md or "").splitlines():
        line = raw.strip()
        if line.startswith("#"):
            inside = line.lstrip("#").strip() == SECTION
            continue
        if not inside or not line.startswith("-"):
            continue
        name, sep, code = line.lstrip("-").strip().replace(":", "：", 1).partition("：")
        name, code = name.strip(), code.strip().lower()
        code, _, backup = code.partition("予備")
        code, backup = code.strip(), backup.strip()
        backup = backup.lstrip("：: ")
        backup = backup if backup.isdigit() else ""
        if not sep or not name:
            continue
        if _LEAGUE.match(code):
            out.append(Target(name, league=code, backup=backup))
        elif m := _TEAM.match(code):
            out.append(Target(name, team=m.group(1), backup=backup))
    return out


def months(start: datetime, end: datetime) -> "list[str]":
    """日本時間の窓を UTC に直して、またぐ月（`YYYYMM`）を並べる。取り先は日の範囲を断る（400 番）ので月で引く。"""
    a = start.astimezone(timezone.utc).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    b = end.astimezone(timezone.utc)
    out: list[str] = []
    while a <= b:
        out.append(a.strftime("%Y%m"))
        a = (a + timedelta(days=32)).replace(day=1)
    return out


def window(kind: str, now: datetime, days: int) -> "tuple[datetime | None, datetime | None]":
    """日本時間の窓。結果は今日を含む `days` 日、日程は今（の少し前）から `days` 日先の終わりまで。0 は先を限らない。"""
    today = now.astimezone(JST).replace(hour=0, minute=0, second=0, microsecond=0)
    if days <= 0:
        return (now - KICKOFF_LAG, None) if kind == "日程" else (None, None)
    if kind == "日程":
        return now - KICKOFF_LAG, today + timedelta(days=days + 1)
    return today - timedelta(days=days - 1), now


def _kickoff(ev: dict) -> "datetime | None":
    raw = str(ev.get("date") or "")
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).astimezone(JST)
    except ValueError:
        return None


def _comp(ev: dict) -> dict:
    comps = ev.get("competitions") or [{}]
    return comps[0] if isinstance(comps[0], dict) else {}


def _status(ev: dict) -> "tuple[str, str]":
    """（`pre`／`in`／`post`／`not`, 状態の語）。延期・中止は `not`（予定の側）にする。"""
    st = _comp(ev).get("status") or ev.get("status") or {}
    typ = st.get("type") or {}
    name = str(typ.get("name") or "")
    if name in _NOT_PLAYED:
        return "not", _NOT_PLAYED[name]
    if name in _HALTED:
        return "in", _HALTED[name]
    state = str(typ.get("state") or "")
    if state == "in":
        clock = str(st.get("displayClock") or "").strip()
        return "in", f"試合中 {clock}".strip()
    if state == "post":
        return "post", "試合終了"
    return "pre", "予定"


def _score(c: dict) -> str:
    s = c.get("score")
    if isinstance(s, dict):
        s = s.get("displayValue", "")
    return str(s if s is not None else "").strip()


def _sides(ev: dict) -> "tuple[dict, dict]":
    cs = [c for c in (_comp(ev).get("competitors") or []) if isinstance(c, dict)]
    home = next((c for c in cs if c.get("homeAway") == "home"), cs[0] if cs else {})
    away = next((c for c in cs if c is not home), {})
    return home, away


def _name(c: dict) -> str:
    return str((c.get("team") or {}).get("displayName") or "")


def _names(c: dict) -> str:
    t = c.get("team") or {}
    return " ".join(
        str(t.get(k) or "") for k in ("displayName", "shortDisplayName", "name", "abbreviation")
    ).lower()


def _day(t: datetime, timed: bool = True) -> str:
    day = f"{t.month}/{t.day}（{_WEEKDAY[t.weekday()]}）"
    return f"{day}{t:%H:%M}" if timed else f"{day}時刻未定"


#: 得点の経過の見出し。これがある返りは、経過まで話せる長さの返事にする（`_researched`）。
GOALS_MARK = "【得点】"


def goals_text(ev: dict) -> str:
    """だれが何分に決めたかと、その時点の得点。経過が無い・結果の得点と合わないなら空（違う経過を話さない）。"""
    home, away = _sides(ev)
    ids = [str((c.get("team") or {}).get("id") or "") for c in (home, away)]
    score = [0, 0]
    told: list[str] = []
    for d in _comp(ev).get("details") or []:
        if not d.get("scoringPlay") or d.get("shootout"):
            continue
        team = str((d.get("team") or {}).get("id") or "")
        if not team or team not in ids:
            return ""
        side = ids.index(team)
        score[side] += 1
        clock = str((d.get("clock") or {}).get("displayValue") or "").replace("'", "")
        # 選手の名前は、大会の一覧では `athletesInvolved`、番号で引いた試合では `participants[].athlete` に入る
        people = d.get("athletesInvolved") or [
            p.get("athlete") or {} for p in d.get("participants") or []
        ]
        who = str((people[0] if people else {}).get("displayName") or "")
        if d.get("ownGoal"):
            # 取り先のチームは点が入った側で、選手はその相手の側
            who = f"相手の{who}のオウンゴール" if who else "オウンゴール"
        elif d.get("penaltyKick"):
            who = f"{who}・PK" if who else "PK"
        scorer = " ".join(x for x in (_name((home, away)[side]), who) if x)
        told.append(f"{clock}分 {scorer}（{score[0]}-{score[1]}）")
    if not told or [str(n) for n in score] != [_score(home), _score(away)]:
        return ""
    return GOALS_MARK + "、".join(told)


def match_lines(
    events: "list[dict]",
    *,
    kind: str,
    now: datetime,
    days: int,
    team: str = "",
    goals: bool = False,
) -> "list[str]":
    """結果（終わった・試合中）か日程（始まっていない・延期・中止）を、日本時間の窓で選んで 1 試合 1 行にする。

    `goals`：得点の経過を行の後ろに付ける（結果を聞かれたとき・決定 12）。
    """
    start, end = window(kind, now, days)
    want = (team or "").strip().lower()
    rows: list[tuple[datetime, str]] = []
    seen: set[str] = set()
    for ev in events:
        t = _kickoff(ev)
        if t is None:
            continue
        state, word = _status(ev)
        if (kind == "日程") != (state in ("pre", "not")):
            continue
        # 時刻未定の試合は、取り先の仮の時刻（0 時 UTC）でなく、その日の終わりまで日程に残す（見直しの指摘）。
        timed = _comp(ev).get("timeValid", True) is not False
        at = t if timed else t.astimezone(JST).replace(hour=23, minute=59)
        if (start and at < start) or (end and t >= end):
            continue
        home, away = _sides(ev)
        if want and want not in _names(home) and want not in _names(away):
            continue
        # 時刻の決まっていない試合（取り先は 0 時 UTC で返す）に、それらしい時刻を付けない（見直しの指摘）。
        day = _day(t, timed=timed)
        if state in ("pre", "not"):
            line = f"- {day} {word} {_name(home)} 対 {_name(away)}"
        else:
            line = f"- {day} {word} {_name(home)} {_score(home)}-{_score(away)} {_name(away)}"
            if goals:
                try:
                    line += goals_text(ev)
                except (AttributeError, TypeError):  # 経過の形が変わっても、得点は返す
                    logger.warning("サッカー：得点の経過の形が読めなかった", exc_info=True)
        if line not in seen:
            seen.add(line)
            rows.append((t, line))
    rows.sort(key=lambda r: r[0])
    return [line for _t, line in rows]


def _stat(entry: dict, key: str) -> int:
    for s in entry.get("stats") or []:
        if s.get("name") == key:
            try:
                return int(float(s.get("value")))
            except (TypeError, ValueError):
                return 0
    return 0


#: 聞かれた名前のチームが表に無いときに足す行（出-es 第 12 段）。上位の行だけが返ると、主LLM が聞かれたチームの順位を
#: 上位の行から言ってしまった（2026-12-21 の取り違え）。主LLM が読む道具の返りにだけ入り、家族には直接聞こえない。
TEAM_NOT_IN_TABLE = (
    "- 「{team}」に当たるチームはこの表に無い（このチームの順位は、この表からは言えない）"
)


def standing_lines(data: "dict[str, Any]", *, top: int, team: str = "") -> "list[str]":
    """順位表の上から `top` チームと、名前を渡されたらそのチームの行。組が複数あれば組ごとに並べる。

    名前を渡されて、どの組にも当たる行が無ければ、そう 1 行足す（`TEAM_NOT_IN_TABLE`）。
    """
    want = (team or "").strip().lower()
    found = False
    out: list[str] = []
    children = list(data.get("children") or [])
    for child in children:
        entries = (child.get("standings") or {}).get("entries") or []
        if len(children) > 1 and entries:
            out.append(
                f"{child.get('name') or '組'}"
            )  # 組ごとの見出し（無いとどの組の 1 位か分からない）
        entries = sorted(entries, key=lambda e: _stat(e, "rank") or 999)
        for i, e in enumerate(entries):
            mine = bool(want) and want in _names(e)
            found = found or mine
            if i >= top and not mine:
                continue
            out.append(
                f"- {_stat(e, 'rank')} 位 {_name(e)} 勝ち点 {_stat(e, 'points')}"
                f"（{_stat(e, 'gamesPlayed')} 試合 {_stat(e, 'wins')} 勝 {_stat(e, 'ties')} 分 "
                f"{_stat(e, 'losses')} 敗）"
            )
    if want and not found:
        out.append(TEAM_NOT_IN_TABLE.format(team=team.strip()))
    return out


# ── 予備の取り先（API-Football・段 3）──────────────────────────────────

#: 予備の取り先の試合の状態（`fixture.status.short`）→ ESPN の形（`state`, 状態の名前）。無いものは予定として読む。
_BACKUP_STATUS = {
    "NS": ("pre", ""),
    "TBD": ("pre", ""),
    "1H": ("in", ""),
    "HT": ("in", ""),
    "2H": ("in", ""),
    "ET": ("in", ""),
    "BT": ("in", ""),
    "P": ("in", ""),
    "LIVE": ("in", ""),
    "FT": ("post", ""),
    "AET": ("post", ""),
    "PEN": ("post", ""),
    "AWD": ("post", ""),
    "WO": ("post", ""),
    "PST": ("post", "STATUS_POSTPONED"),
    "CANC": ("post", "STATUS_CANCELED"),
    "ABD": ("post", "STATUS_ABANDONED"),
    "SUSP": ("in", "STATUS_SUSPENDED"),
    "INT": ("in", "STATUS_SUSPENDED"),
}
#: 無料の枠で引ける日（日本時間の昨日・今日・明日）。
BACKUP_SPAN_DAYS = 1


def backup_event(fx: dict) -> dict:
    """予備の取り先の 1 試合を、ESPN の試合の形にする（並べるのは `match_lines` に任せる）。"""
    f = fx.get("fixture") or {}
    st = f.get("status") or {}
    short = str(st.get("short") or "")
    state, name = _BACKUP_STATUS.get(short, ("pre", ""))
    if not f.get("timestamp"):
        return {}  # 日時の無い試合は並べない（ESPN の道と同じく `_kickoff` が None になる）
    t = datetime.fromtimestamp(int(f["timestamp"]), timezone.utc)
    teams, goals = fx.get("teams") or {}, fx.get("goals") or {}

    def side(where: str) -> dict:
        g = goals.get(where)
        return {
            "homeAway": where,
            "team": {"displayName": str((teams.get(where) or {}).get("name") or "")},
            "score": "" if g is None else str(g),
        }

    elapsed = st.get("elapsed")
    return {
        "date": t.strftime("%Y-%m-%dT%H:%MZ"),
        "competitions": [
            {
                "timeValid": short != "TBD",
                "status": {
                    "type": {"state": state, "name": name},
                    # ハーフタイムは「試合中 45'」と言わない（見直しの指摘）。
                    "displayClock": (
                        "ハーフタイム"
                        if short in ("HT", "BT")
                        else f"{elapsed}'"
                        if state == "in" and elapsed
                        else ""
                    ),
                },
                "competitors": [side("home"), side("away")],
            }
        ],
    }


def backup_matches(fx: dict, target: Target) -> bool:
    """予備の取り先の試合が、この対象のものか（リーグ戦は大会の番号、チームは両チームの番号で見る）。"""
    if not target.backup:
        return False
    if target.league:
        return str((fx.get("league") or {}).get("id")) == target.backup
    teams = fx.get("teams") or {}
    return target.backup in {str((teams.get(w) or {}).get("id")) for w in ("home", "away")}


def backup_days(kind: str, now: datetime, days: int) -> "list[str]":
    """予備で引く日（日本時間の `YYYY-MM-DD`）。窓と、無料の枠（昨日〜明日）の重なりだけ。"""
    today = now.astimezone(JST).replace(hour=0, minute=0, second=0, microsecond=0)
    start, end = window(kind, now, days)
    out: list[str] = []
    for k in range(-BACKUP_SPAN_DAYS, BACKUP_SPAN_DAYS + 1):
        d = today + timedelta(days=k)
        if start is not None and d + timedelta(days=1) <= start:
            continue
        if end is not None and d >= end:
            continue
        if kind == "結果" and d > now:
            continue
        out.append(f"{d:%Y-%m-%d}")
    return out
