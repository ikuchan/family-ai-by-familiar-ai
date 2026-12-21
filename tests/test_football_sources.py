"""サッカーの試合を読む純関数（知-by 段 1・2026-12-10・`設計方針_サッカーの試合`）。

2026-12-10 07:52、試合の結果を検索で調べ、日付の無い抜粋から「まだ結果が出ていない」と答えた。取り先（ESPN）には、その前の夜
（日本時間では 12/10 の未明）に終わった試合が「試合終了」として入っていた。取り先の日付は UTC なので、日本時間に直してから
日を区切る。大会とチームの名前はコードにも git にも書かない（`ME.md` に書く）ので、試験の名前は作った名前を使う。
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from familiar_agent.core import football_sources as fs

JST = timezone(timedelta(hours=9))
NOW = datetime(2026, 12, 10, 8, 40, tzinfo=JST)

ME = """# パジュについて

## 見ているサッカー

- 一のリーグ：aaa.1
- 二のリーグ：bbb.champions
- 代表：チーム 1
- 書き間違い：あいう
"""


def _event(when: str, state: str, home: str, away: str, hs="", as_="", *, name="", clock=""):
    status = {
        "displayClock": clock,
        "type": {
            "state": state,
            "name": name
            or {"pre": "STATUS_SCHEDULED", "in": "STATUS_FIRST_HALF"}.get(
                state, "STATUS_FULL_TIME"
            ),
            "completed": state == "post",
        },
    }
    return {
        "date": when,
        "competitions": [
            {
                "status": status,
                "competitors": [
                    {"homeAway": "home", "team": {"displayName": home}, "score": hs},
                    {"homeAway": "away", "team": {"displayName": away}, "score": as_},
                ],
            }
        ],
    }


def test_the_targets_come_from_me_md():
    got = fs.targets_of(ME)
    assert [(t.name, t.league, t.team) for t in got] == [
        ("一のリーグ", "aaa.1", ""),
        ("二のリーグ", "bbb.champions", ""),
        ("代表", "", "1"),
    ]


def test_without_the_section_there_are_no_targets():
    """**反証の側**：節が無ければ対象は無い（道具は載らない）。"""
    assert fs.targets_of("# パジュについて\n\n## 住んでいるところ\n\n- 一のリーグ：aaa.1\n") == []


def test_months_cover_the_japan_window_in_utc():
    """日本時間の窓を UTC に直して、またぐ月をすべて引く（範囲の指定は取り先に断られる）。"""
    start = datetime(2026, 12, 1, 0, 0, tzinfo=JST)  # UTC では 11/30 15:00
    assert fs.months(start, start + timedelta(days=2)) == ["202611", "202612"]


def test_a_match_last_night_utc_is_today_in_japan():
    """取り先の 12/09 17:45Z は日本時間の 12/10 02:45。今朝の「試合の結果は？」に入る（07:52 に取りこぼした形）。"""
    ev = _event("2026-12-09T17:45Z", "post", "チームA", "チームB", "2", "1")
    out = fs.match_lines([ev], kind="結果", now=NOW, days=1)
    assert out == ["- 12/10（木）02:45 試合終了 チームA 2-1 チームB"]


def test_results_and_fixtures_split_by_state():
    evs = [
        _event("2026-12-09T20:00Z", "in", "チームC", "チームD", "0", "0", clock="63'"),
        _event("2026-12-12T15:00Z", "pre", "チームE", "チームF"),
        _event(
            "2026-12-12T15:00Z", "post", "チームG", "チームH", "1", "1", name="STATUS_POSTPONED"
        ),
    ]
    assert fs.match_lines(evs, kind="結果", now=NOW, days=3) == [
        "- 12/10（木）05:00 試合中 63' チームC 0-0 チームD"
    ]
    assert fs.match_lines(evs, kind="日程", now=NOW, days=7) == [
        "- 12/13（日）00:00 予定 チームE 対 チームF",
        "- 12/13（日）00:00 延期 チームG 対 チームH",
    ]


def test_old_and_far_matches_are_left_out():
    """**反証の側**：窓の外（3 日より前の結果・7 日より先の日程）は返さない。"""
    evs = [
        _event("2026-12-06T15:00Z", "post", "チームA", "チームB", "3", "0"),
        _event("2026-12-20T15:00Z", "pre", "チームC", "チームD"),
    ]
    assert fs.match_lines(evs, kind="結果", now=NOW, days=3) == []
    assert fs.match_lines(evs, kind="日程", now=NOW, days=7) == []


def test_a_team_name_narrows_the_matches():
    evs = [
        _event("2026-12-09T17:45Z", "post", "Alpha United", "Beta", "2", "1"),
        _event("2026-12-09T17:45Z", "post", "Gamma", "Delta", "0", "1"),
    ]
    out = fs.match_lines(evs, kind="結果", now=NOW, days=1, team="alpha")
    assert out == ["- 12/10（木）02:45 試合終了 Alpha United 2-1 Beta"]


def test_a_team_schedule_score_can_be_an_object():
    """チームの日程の得点は `{"value", "displayValue"}` の形で返る。"""
    ev = _event("2026-11-17T10:00Z", "post", "代表A", "代表B")
    for c, v in zip(ev["competitions"][0]["competitors"], ("2", "0")):
        c["score"] = {"value": float(v), "displayValue": v}
    out = fs.match_lines([ev], kind="結果", now=NOW, days=0)
    assert out == ["- 11/17（火）19:00 試合終了 代表A 2-0 代表B"]


def test_standings_show_the_top_and_the_asked_team():
    def entry(rank, name, pts):
        stats = {"rank": rank, "points": pts, "gamesPlayed": 15, "wins": 9, "ties": 3, "losses": 3}
        return {
            "team": {"displayName": name},
            "stats": [{"name": k, "value": float(v)} for k, v in stats.items()],
        }

    data = {
        "children": [{"standings": {"entries": [entry(i, f"T{i}", 40 - i) for i in range(1, 21)]}}]
    }
    out = fs.standing_lines(data, top=3, team="t15")
    assert out == [
        "- 1 位 T1 勝ち点 39（15 試合 9 勝 3 分 3 敗）",
        "- 2 位 T2 勝ち点 38（15 試合 9 勝 3 分 3 敗）",
        "- 3 位 T3 勝ち点 37（15 試合 9 勝 3 分 3 敗）",
        "- 15 位 T15 勝ち点 25（15 試合 9 勝 3 分 3 敗）",
    ]


def test_standings_say_when_the_asked_team_is_not_in_the_table():
    """聞かれた名前のチームが表に無ければ、そう 1 行書く（出-es 第 12 段・指摘 78）。

    上位の行だけが返ると、主LLM が聞かれたチームの順位を上位の行から言ってしまう（2026-12-21 の取り違え）。
    """

    def entry(rank, name):
        stats = {
            "rank": rank,
            "points": 40 - rank,
            "gamesPlayed": 15,
            "wins": 9,
            "ties": 3,
            "losses": 3,
        }
        return {
            "team": {"displayName": name},
            "stats": [{"name": k, "value": float(v)} for k, v in stats.items()],
        }

    data = {"children": [{"standings": {"entries": [entry(i, f"T{i}") for i in range(1, 21)]}}]}
    out = fs.standing_lines(data, top=3, team="Nowhere")
    assert out[:3] == [
        f"- {i} 位 T{i} 勝ち点 {40 - i}（15 試合 9 勝 3 分 3 敗）" for i in (1, 2, 3)
    ]
    assert out[3] == fs.TEAM_NOT_IN_TABLE.format(team="Nowhere")
    assert len(out) == 4
    # 当たれば足さない・名前を渡されなければ足さない
    assert len(fs.standing_lines(data, top=3, team="t5")) == 4  # 上位 3 と T5 の行だけ
    assert len(fs.standing_lines(data, top=3)) == 3
