"""試合の結果を聞かれたら、だれが何分に決めたかまで話す（知-by・2026-12-26 本人の「B」・`設計方針_サッカーの試合` 決定 12）。"""

import asyncio
import copy
from datetime import datetime
from types import SimpleNamespace

import pytest

from familiar_agent.core import football_sources as fs
from familiar_agent.tools import football
from familiar_agent.tools.football import FootballTool

pytestmark = pytest.mark.usefixtures("no_watch")

NOW = datetime(2026, 12, 10, 8, 40, tzinfo=fs.JST)


@pytest.fixture
def no_watch(monkeypatch):
    monkeypatch.setattr(football.fw, "add", lambda *a, **k: 0)  # 見守りの記録（DB）は使わない


def _goal(clock, team, who, **extra):
    return {
        "clock": {"displayValue": clock},
        "team": {"id": team},
        "scoringPlay": True,
        "athletesInvolved": [{"displayName": who}] if who else [],
        **extra,
    }


def _ev(goals, home="2", away="1", *, state="post"):
    return {
        "id": "77",
        "date": "2026-12-09T17:45Z",
        "competitions": [
            {
                "status": {"type": {"state": state, "name": ""}},
                "competitors": [
                    {"homeAway": "home", "team": {"id": "1", "displayName": "A"}, "score": home},
                    {"homeAway": "away", "team": {"id": "2", "displayName": "B"}, "score": away},
                ],
                "details": goals,
            }
        ],
    }


GOALS = [
    _goal("12'", "1", "選手一"),
    {"clock": {"displayValue": "30'"}, "team": {"id": "2"}, "scoringPlay": False},  # 警告など
    _goal("60'", "2", "選手二", penaltyKick=True),
    _goal("90'+4'", "1", "選手三", ownGoal=True),
]
TOLD = "【得点】12分 A 選手一（1-0）、60分 B 選手二・PK（1-1）、90+4分 A 相手の選手三のオウンゴール（2-1）"


def _lines(ev, **kw):
    return fs.match_lines([ev], kind="結果", now=NOW, days=3, **kw)


def test_the_goals_are_listed_with_the_score_at_that_time():
    assert _lines(_ev(GOALS), goals=True) == [f"- 12/10（木）02:45 試合終了 A 2-1 B{TOLD}"]


def test_without_asking_the_line_stays_short():
    """**反証の側**：終わったときの知らせ（見守り）は、得点だけのまま。"""
    assert _lines(_ev(GOALS)) == ["- 12/10（木）02:45 試合終了 A 2-1 B"]


def test_goals_that_do_not_add_up_are_not_told():
    """得点の数が結果と合わなければ、違う経過を話さないように書かない。"""
    assert "【得点】" not in _lines(_ev(GOALS[:1]), goals=True)[0]
    assert "【得点】" not in _lines(_ev([], "0", "0"), goals=True)[0]


def test_a_shootout_is_not_counted_and_a_missing_name_is_left_out():
    ev = _ev([_goal("12'", "1", ""), _goal("120'", "2", "選手二", shootout=True)], "1", "0")
    assert _lines(ev, goals=True)[0].endswith("【得点】12分 A（1-0）")


def _tool(pages):
    asked: list[str] = []

    async def fetch(url):
        asked.append(url)
        page = next(p for k, p in pages.items() if k in url)
        if isinstance(page, Exception):
            raise page
        if page == "hang":
            await asyncio.sleep(30)
        return page

    me = "## 見ているサッカー\n\n- 一のリーグ：aaa.1\n- 代表：チーム 1\n"
    return FootballTool(me_md=lambda: me, now=lambda: NOW, fetch_json=fetch), asked


def _call(tool, target, *, asked=True):
    text, ok = asyncio.run(tool.call({"target": target, "kind": "結果"}, watch=asked))
    assert ok
    return text


def test_the_tool_tells_the_goals_of_a_league_match():
    tool, asked = _tool({"scoreboard": {"events": [_ev(GOALS)]}})
    assert TOLD in _call(tool, "一のリーグ") and len(asked) == 1


def test_looking_by_itself_keeps_the_lines_short():
    """**見直しの指摘**：自分から見たときは話さない。長い行は、先回りの判定が読む 2000 字を先の試合だけで使い切る。"""
    tool, _ = _tool({"scoreboard": {"events": [_ev(GOALS)]}})
    assert "【得点】" not in _call(tool, "一のリーグ", asked=False)
    tool, asked = _tool({"schedule": {"events": [_ev([])]}})
    assert "【得点】" not in _call(tool, "代表", asked=False) and len(asked) == 1


def _summary(goals):
    """番号で引いた試合の本物の形：選手の名前は `participants[].athlete` に入る（scoreboard と違う・見直しの指摘）。"""
    details = []
    for g in goals:
        d = {k: v for k, v in g.items() if k != "athletesInvolved"}
        d["participants"] = [{"athlete": a} for a in g.get("athletesInvolved") or []]
        details.append(d)
    return {"header": {"competitions": [{"details": details}]}}


@pytest.mark.parametrize("broken", [None, [], {"header": None}, TimeoutError(), "hang"])
def test_the_score_is_told_even_if_the_goals_cannot_be_read(broken, monkeypatch):
    """**見直しの指摘**：経過は添えもの。読めない・返らないときも、読めている得点を待たせず返す。"""
    monkeypatch.setattr(football, "GOALS_SEC", 0.05)
    tool, _ = _tool({"schedule": {"events": [_ev([])]}, "summary": broken})
    text = _call(tool, "代表")
    assert "試合終了 A 2-1 B" in text and "【得点】" not in text


def test_one_slow_match_does_not_hide_the_goals_of_the_others(monkeypatch):
    """**見直しの指摘**：待つ上限は試合ごと。1 つが返らなくても、ほかの試合の経過は付ける。"""
    monkeypatch.setattr(football, "GOALS_SEC", 0.05)
    slow = _ev([]) | {"id": "8", "date": "2026-10-01T17:45Z"}
    tool, _ = _tool(
        {"schedule": {"events": [slow, _ev([])]}, "event=8": "hang", "event=77": _summary(GOALS)}
    )
    assert TOLD in _call(tool, "代表")


@pytest.mark.parametrize("odd", [None, {**GOALS[0], "athletesInvolved": [None]}])
def test_an_odd_goal_entry_leaves_the_scores_readable(odd):
    """**見直しの指摘**：経過の形がおかしくても、読めている得点まで失わない。"""
    good = _ev(GOALS) | {"date": "2026-12-09T20:00Z"}
    got = fs.match_lines([_ev([odd, *GOALS]), good], kind="結果", now=NOW, days=3, goals=True)
    assert got == [
        "- 12/10（木）02:45 試合終了 A 2-1 B",
        f"- 12/10（木）05:00 試合終了 A 2-1 B{TOLD}",
    ]


def test_a_match_in_play_keeps_the_minute_of_the_schedule():
    """**見直しの指摘**：番号で引いた側には経過の分が無い。日程の試合に得点だけを足す。"""
    live = _ev([], state="in")
    live["competitions"][0]["status"]["displayClock"] = "92'"
    tool, _ = _tool({"schedule": {"events": [live]}, "summary": _summary(GOALS)})
    assert f"試合中 92' A 2-1 B{TOLD}" in _call(tool, "代表")


def test_a_national_team_match_is_read_once_more_for_its_goals():
    """代表の日程には得点の経過が無いので、並べる試合だけを番号で引く。引けなければ得点だけを返す。"""
    short = _ev([])
    old = copy.deepcopy(short) | {"id": "1", "date": "2026-01-01T17:45Z"}
    rest = [
        copy.deepcopy(short) | {"id": str(i), "date": f"2026-0{i}-02T17:45Z"} for i in range(2, 6)
    ]
    page = _summary(GOALS)
    tool, asked = _tool(
        {"schedule": {"events": [short, old, *rest]}, "event=77": page, "summary": TimeoutError()}
    )
    text = _call(tool, "代表")
    assert TOLD in text and text.count("試合終了") == 5
    assert len(asked) == 6 and not any(u.endswith("event=1") for u in asked)


def test_the_reply_is_long_enough_only_when_there_are_goals():
    from familiar_agent.loop.event_loop import InformationProcessing

    def researched(action, result):
        lk = SimpleNamespace(action=action, result=result)
        return InformationProcessing._researched(
            SimpleNamespace(_req=SimpleNamespace(lookups=[lk]))
        )

    assert researched("get_football", f"A 2-1 B{TOLD}")
    assert not researched("get_football", "- 1 位 A")
    assert not researched("get_football", None)
    assert not researched("get_weather", "【得点】")


def test_the_skill_tells_how_the_match_went():
    from familiar_agent.core.skills import load_skills

    (sk,) = [s for s in load_skills() if s.name == "サッカー"]
    assert fs.GOALS_MARK in sk.body and "カタカナ" in sk.body
