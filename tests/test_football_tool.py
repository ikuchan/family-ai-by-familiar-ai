"""サッカーの試合の道具（知-by 段 1・2026-12-10・`設計方針_サッカーの試合`）。本物の取り先は呼ばない。"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone

from familiar_agent.tools.football import FootballTool

JST = timezone(timedelta(hours=9))
NOW = datetime(2026, 12, 10, 8, 40, tzinfo=JST)
ME = "## 見ているサッカー\n\n- 一のリーグ：aaa.1\n- 代表：チーム 1\n"


def _ev(when, state, home, away, hs="", as_=""):
    return {
        "date": when,
        "competitions": [
            {
                "status": {"type": {"state": state, "name": "", "completed": state == "post"}},
                "competitors": [
                    {"homeAway": "home", "team": {"displayName": home}, "score": hs},
                    {"homeAway": "away", "team": {"displayName": away}, "score": as_},
                ],
            }
        ],
    }


def _row(rank, name):
    stats = {"rank": rank, "points": 30, "gamesPlayed": 15, "wins": 9, "ties": 3, "losses": 3}
    return {
        "team": {"displayName": name},
        "stats": [{"name": k, "value": float(v)} for k, v in stats.items()],
    }


def _row_line(rank, name):
    return f"- {rank} 位 {name} 勝ち点 30（15 試合 9 勝 3 分 3 敗）"


def _tool(pages, *, me=ME, key="", backup=None):
    asked: list[str] = []
    backup_asked: list[str] = []

    async def fetch_backup(url, k):
        backup_asked.append(url)
        for day, page in (backup or {}).items():
            if day in url:
                if isinstance(page, Exception):
                    raise page
                return page
        return {"response": []}

    async def fetch(url):
        asked.append(url)
        for key, page in pages.items():
            if key in url:
                if isinstance(page, Exception):
                    raise page
                return page
        return {}

    tool = FootballTool(
        me_md=lambda: me,
        now=lambda: NOW,
        fetch_json=fetch,
        backup_key=lambda: key,
        fetch_backup=fetch_backup,
    )
    tool.backup_asked = backup_asked  # type: ignore[attr-defined]
    return tool, asked


def _call(tool, **inp):
    return asyncio.run(tool.call(inp))


def test_results_come_with_now_and_source_in_japan_time(caplog):
    tool, asked = _tool(
        {
            "scoreboard?dates=202612": {
                "events": [_ev("2026-12-09T17:45Z", "post", "チームA", "チームB", "2", "1")]
            }
        }
    )
    with caplog.at_level(logging.INFO):
        text, ok = _call(tool, target="一のリーグ", kind="結果")
    assert ok
    assert text.splitlines()[:3] == [
        "【いま】2026-12-10（木）08:40",
        "【出典】ESPN（08:40 に取得・時刻は日本時間）",
        "一のリーグの結果（12/08〜12/10）",
    ]
    assert "- 12/10（木）02:45 試合終了 チームA 2-1 チームB" in text
    assert asked == [
        "https://site.api.espn.com/apis/site/v2/sports/soccer/aaa.1/scoreboard?dates=202612"
    ]
    # ログには大会の名前もチームの名前も出さない（コードと件数だけ）
    assert "チームA" not in caplog.text and "一のリーグ" not in caplog.text


def test_standings_use_the_other_path():
    data = {
        "children": [
            {
                "standings": {
                    "entries": [
                        {"team": {"displayName": "T1"}, "stats": [{"name": "rank", "value": 1.0}]}
                    ]
                }
            }
        ]
    }
    tool, asked = _tool({"standings": data})
    text, ok = _call(tool, target="一のリーグ", kind="順位")
    assert ok and "- 1 位 T1" in text
    assert asked == ["https://site.api.espn.com/apis/v2/sports/soccer/aaa.1/standings"]


def test_a_team_target_reads_the_team_schedule():
    past = {
        "events": [
            _ev(f"2026-11-{d:02d}T10:00Z", "post", "代表A", "代表B", "1", "0") for d in range(1, 9)
        ]
    }
    tool, asked = _tool({"teams/1/schedule": past})
    text, ok = _call(tool, target="代表", kind="結果")
    assert ok and text.count("試合終了") == 5  # 直近 5 試合まで
    assert "- 11/8（日）" in text and "- 11/3（火）" not in text


def test_an_empty_team_schedule_says_it_only_looked_at_this_season():
    """チームの日程は今のシーズンの分だけなので、見つからなければそう添える（2026-12-22 本人の決定）。

    **反証の側**：大会の結果（日で引く）には添えない。
    """
    tool, _ = _tool({"teams/1/schedule": {"events": []}, "scoreboard": {"events": []}})
    assert "今のシーズンだけ" in _call(tool, target="代表", kind="結果")[0]
    assert "今のシーズンだけ" not in _call(tool, target="一のリーグ", kind="結果")[0]


def test_a_fetch_failure_is_a_failure_not_an_old_answer():
    """**反証の側**：取り先が答えなければ失敗として返し、古い答えを作らない。"""
    tool, _ = _tool({"scoreboard": TimeoutError()})
    text, ok = _call(tool, target="一のリーグ", kind="結果")
    assert not ok and "読めなかった" in text


def test_an_unknown_target_lists_every_target():
    """調停の書き手は呼び名を知らない。合わない呼び名なら、断らずにすべてを並べる（見直しの指摘）。"""
    tool, asked = _tool({"scoreboard": {"events": []}, "teams/1/schedule": {"events": []}})
    text, ok = _call(tool, target="知らない大会", kind="結果")
    assert ok and "一のリーグの結果" in text and "代表の結果" in text


def test_without_the_section_the_tool_is_not_offered():
    """**反証の側**：`ME.md` に見ているサッカーが無ければ、調停にも主LLM にも載らない。"""
    tool, _ = _tool({}, me="## 住んでいるところ\n")
    assert tool.get_tool_definitions() == []
    tool, _ = _tool({})
    (d,) = tool.get_tool_definitions()
    assert d["name"] == "get_football"
    assert d["input_schema"]["properties"]["target"]["enum"] == ["一のリーグ", "代表"]


def test_without_a_target_every_target_is_listed():
    """調停が道具を選ぶ道は入力を渡さない（「試合の結果は？」）。見ている対象をすべて並べる。"""
    past = {"events": [_ev("2026-11-17T10:00Z", "post", "代表A", "代表B", "1", "0")]}
    tool, asked = _tool(
        {
            "scoreboard?dates=202612": {
                "events": [_ev("2026-12-09T17:45Z", "post", "チームA", "チームB", "2", "1")]
            },
            "teams/1/schedule": past,
        }
    )
    text, ok = _call(tool)
    assert ok and "一のリーグの結果" in text and "代表の結果" in text
    assert len(asked) == 2


def test_one_target_failing_still_returns_the_others():
    """**反証の側**：1 つが読めなくても、読めたものは返す。どれも読めなければ失敗。"""
    tool, _ = _tool({"scoreboard": TimeoutError(), "teams/1/schedule": {"events": []}})
    text, ok = _call(tool)
    assert ok and "- 読めなかった（取り先が答えない）" in text


# ── つなぎ（天気の道具と同じ口・知-bx をなぞる）────────────────────────


def test_the_arbiter_offers_football_when_research_is_meant():
    from familiar_agent.core import utterance_meaning as um

    assert "get_football" in um.ACTIONS_BY_MEANING["research"]
    offered = um.fanout_questions(music=False, camera=False, family=[], tools={"get_football"})
    assert "get_football" in offered["action_research"]["criteria"]
    hidden = um.fanout_questions(music=False, camera=False, family=[], tools=set())
    assert "get_football" not in hidden["action_research"]["criteria"]


def test_the_main_llm_can_call_it_and_its_result_is_research():
    from familiar_agent.core.completion_kind import is_research
    from familiar_agent.loop import actions
    from familiar_agent.loop.workspace import RETURN_WITHOUT_RECALL

    assert "get_football" in actions._FULL_ACTIONS and "get_football" in actions._LOOKUP_ACTIONS
    assert actions._query_label("get_football", {}) == "サッカーの試合を見る"
    assert (
        actions._query_label("get_football", {"target": "代表", "kind": "結果"})
        == "サッカーの試合を見る「代表・結果」"
    )
    assert is_research("get_football")
    assert "get_football" in RETURN_WITHOUT_RECALL  # 前に話した別の日の結果を並べない


def test_the_loop_offers_the_tool_only_with_the_section():
    from familiar_agent.loop.event_loop import InformationProcessing
    from tests.test_event_loop import _agent

    ip = InformationProcessing(_agent(stream_returns=[]))
    ip._agent._football_tool = _tool({})[0]
    assert "get_football" in ip._extra_actions()
    ip._agent._football_tool = _tool({}, me="")[
        0
    ]  # **反証の側**：見ているサッカーが無ければ載せない
    assert "get_football" not in ip._extra_actions()
    ip._agent._football_tool = None  # **反証の側**：器が無ければ載せない
    assert "get_football" not in ip._extra_actions()


def test_the_loop_runs_the_tool_and_returns_a_completion():
    from familiar_agent.loop.event_loop import InformationProcessing, Lookup, _has_result
    from tests.test_event_loop import _agent

    ip = InformationProcessing(_agent(stream_returns=[]))
    ip._agent._football_tool = _tool(
        {
            "scoreboard?dates=202612": {
                "events": [_ev("2026-12-09T17:45Z", "post", "チームA", "チームB", "2", "1")]
            }
        }
    )[0]
    inp = {"target": "一のリーグ", "kind": "結果"}

    async def go():
        ip._req.lookups.append(
            Lookup(index=1, action="get_football", query="サッカーの試合を見る", generation=0)
        )
        await ip._run_lookup_body("get_football", inp, "サッカーの試合を見る", None, 1)
        t = ip._triggers.get_nowait()
        await ip.close()
        return t

    t = asyncio.run(go())
    assert (t.kind, t.failed) == ("完了", False) and "試合終了 チームA 2-1 チームB" in t.result
    # 発話前の検査に、根拠のある結果として渡る（知-bn の判定を通る）
    lk = Lookup(index=1, action="get_football", query="q", generation=0, result=t.result)
    assert _has_result(lk)


# ── 見直しの指摘 ────────────────────────────────────────────────


def test_old_postponed_matches_do_not_fill_the_next_fixtures():
    """過ぎた延期の試合で、次の試合が押し出されない。始まって間もない「予定」は残す（取り先の遅れ）。"""
    old = _ev("2026-09-03T10:00Z", "post", "代表A", "代表B")
    old["competitions"][0]["status"]["type"]["name"] = "STATUS_POSTPONED"
    just = _ev("2026-12-09T23:00Z", "pre", "代表A", "代表C")  # 日本時間 08:00・40 分前に始まった
    nxt = _ev("2027-03-26T10:00Z", "pre", "代表A", "代表D")
    tool, _ = _tool({"teams/1/schedule?fixture=true": {"events": [old, just, nxt]}})
    text, ok = _call(tool, target="代表", kind="日程")
    assert ok and "9/3" not in text
    assert "代表C" in text and "代表D" in text


def test_the_next_event_lookup_failing_keeps_the_schedule():
    nxt = _ev("2027-03-26T10:00Z", "pre", "代表A", "代表D")
    tool, _ = _tool(
        {
            "teams/1/schedule?fixture=true": {"events": [nxt]},
            "all/teams/1": TimeoutError(),
        }
    )
    text, ok = _call(tool, target="代表", kind="日程")
    assert ok and "代表D" in text


def test_standings_with_no_rows_are_not_a_success():
    """**反証の側**：順位の行が無い（代表・取り先の形が変わった）だけなら、読めたことにしない。"""
    tool, _ = _tool({"standings": {}})
    text, ok = _call(tool, target="一のリーグ", kind="順位")
    assert not ok
    # 代表には順位表が無い。取り先の失敗ではなく、そう答える（見直しの指摘）。
    tool, asked = _tool({})
    text, ok = _call(tool, target="代表", kind="順位")
    assert ok and "順位表が無い" in text and asked == []
    # 対象を渡されずに順位を引いたら、表のある対象だけを並べる
    tool, _ = _tool({"standings": {"children": [{"standings": {"entries": [_row(1, "チームA")]}}]}})
    text, ok = _call(tool, kind="順位")
    assert ok and "代表" not in text and "1 位 チームA" in text


def test_a_requested_football_result_does_not_offer_search_again():
    """検索で調べ直すと、日付の無い抜粋が取り先の得点と食い違う。"""
    from familiar_agent.core.completion_kind import kind_of

    got = kind_of("get_football", failed=False, result="x", origin="発話", spent_with_results=False)
    assert got == (
        "頼まれた調べものの答えが届いた",
        ("reply_full",),
    )  # 帰りはいつも主LLM（2026-12-21）


def test_search_tells_the_main_llm_to_use_the_football_tool():
    """主LLM は検索の説明も読む。試合の結果を検索の例に挙げたままだと、検索を選ぶ（見直しの指摘）。"""
    from unittest.mock import AsyncMock

    from familiar_agent.tools.deferred_search import DeferredSearchTool

    (d,) = DeferredSearchTool(AsyncMock()).get_tool_definitions()
    assert "get_football" in d["description"]
    assert "・試合の結果など" not in d["description"]  # 例は「ほかの試合の結果」に


def test_football_results_reach_the_deep_research_material():
    from familiar_agent.loop.event_loop import InformationProcessing, Lookup
    from tests.test_event_loop import _agent

    ip = InformationProcessing(_agent(stream_returns=[]))
    ip._req.lookups.append(
        Lookup(index=1, action="get_football", query="q", generation=0, result="試合終了 2-1")
    )
    assert "- サッカーの試合：試合終了 2-1" in ip._search_results()


def test_the_arbiter_writes_the_input_for_the_football_tool():
    """**見直しの指摘**：入力を書かせないと、調停の道ではいつも結果を返していた（「次の試合いつ？」に過去の得点）。"""
    from familiar_agent.loop.arbiter import _writer_needs

    needs = _writer_needs(None, {"branch": "action", "action": "get_football"})  # type: ignore[arg-type]
    assert "tool_input" in needs


def test_groups_suspended_and_untimed_matches():
    from familiar_agent.core import football_sources as fs

    data = {
        "children": [
            {"name": "A 組", "standings": {"entries": [_row(1, "チームA")]}},
            {"name": "B 組", "standings": {"entries": [_row(1, "チームB")]}},
        ]
    }
    assert fs.standing_lines(data, top=5) == [
        "A 組",
        _row_line(1, "チームA"),
        "B 組",
        _row_line(1, "チームB"),
    ]
    halted = _ev("2026-12-09T10:00Z", "in", "チームA", "チームB", "1", "0")
    halted["competitions"][0]["status"]["type"]["name"] = "STATUS_SUSPENDED"
    (line,) = fs.match_lines([halted], kind="結果", now=NOW, days=3)
    assert "中断 チームA 1-0 チームB" in line
    tbd = _ev("2026-12-20T00:00Z", "pre", "チームA", "チームB")
    tbd["competitions"][0]["timeValid"] = False
    (line,) = fs.match_lines([tbd], kind="日程", now=NOW, days=30)
    assert "時刻未定" in line and "09:00" not in line


def test_a_half_width_colon_and_capitals_are_read():
    from familiar_agent.core import football_sources as fs

    assert fs.targets_of("## 見ているサッカー\n- 一のリーグ: AAA.1\n") == [
        fs.Target("一のリーグ", league="aaa.1")
    ]


def test_the_skill_for_how_to_say_it_is_read():
    """どう言うかはスキル（天気と同じ形）。やり方のスキルで、遊びとして誘わない。"""
    from familiar_agent.core.skills import load_skills

    (sk,) = [s for s in load_skills() if s.name == "サッカー"]
    assert "試合" in sk.when and sk.kind == "" and "get_football" in sk.body


# ── 見直しの指摘（3 回目）────────────────────────────────────────


def test_standings_with_only_teams_say_there_is_no_table():
    me = "## 見ているサッカー\n- 代表：チーム 1\n- もう一つの代表：チーム 2\n"
    tool, asked = _tool({}, me=me)
    text, ok = _call(tool, kind="順位")
    assert ok and "順位表が無い" in text and asked == []


def test_a_team_name_not_in_english_does_not_filter_everything_out():
    tool, _ = _tool(
        {
            "scoreboard?dates=202612": {
                "events": [_ev("2026-12-09T17:45Z", "post", "Team A", "Team B", "2", "1")]
            }
        }
    )
    text, ok = _call(tool, target="一のリーグ", kind="結果", team="チームエー")
    assert ok and "Team A 2-1 Team B" in text


def test_an_untimed_fixture_stays_until_its_day_ends():
    from familiar_agent.core import football_sources as fs

    tbd = _ev("2026-12-10T00:00Z", "pre", "チームA", "チームB")  # 日本時間 12/10 09:00 は仮の時刻
    tbd["competitions"][0]["timeValid"] = False
    late = NOW.replace(hour=15)
    assert fs.match_lines([tbd], kind="日程", now=late, days=7)
    timed = _ev(
        "2026-12-10T00:00Z", "pre", "チームA", "チームB"
    )  # **反証の側**：時刻のある試合は落ちる
    assert fs.match_lines([timed], kind="日程", now=late, days=7) == []


def test_a_wider_window_is_a_different_lookup():
    from familiar_agent.loop import actions

    a = actions._query_label("get_football", {"kind": "結果"})
    b = actions._query_label("get_football", {"kind": "結果", "days": 14})
    assert a != b


def test_a_self_started_football_lookup_does_not_offer_search_either():
    from familiar_agent.core.completion_kind import kind_of

    _why, nexts = kind_of(
        "get_football", failed=False, result="x", origin="情動", spent_with_results=False
    )
    assert "search_deferred" not in nexts


def test_football_comes_after_search_in_the_material():
    from familiar_agent.loop.event_loop import InformationProcessing, Lookup
    from tests.test_event_loop import _agent

    ip = InformationProcessing(_agent(stream_returns=[]))
    ip._req.lookups += [
        Lookup(index=1, action="get_football", query="q1", generation=0, result="試合"),
        Lookup(index=2, action="search_deferred", query="q2", generation=0, result="検索"),
    ]
    got = ip._search_results()
    assert got.index("検索") < got.index("試合")


def test_the_arbiter_path_keeps_the_input_and_a_second_kind_is_a_new_lookup():
    """**相談役の指摘**：調停の道で書き手の入力が道具まで残り、結果のあとに日程を引いても「既に調べた」で弾かれない。"""
    from unittest.mock import AsyncMock, MagicMock

    from familiar_agent.backends.jev import JevAnswer
    from familiar_agent.loop import actions
    from tests._arbiter_fakes import decide, writer_says

    jev = MagicMock()
    jev.available = True
    answers = {
        "meaning": {"choice": "research", "confidence": 0.9, "probabilities": {"research": 0.9}},
        "action_research": {
            "choice": "get_football",
            "confidence": 1.0,
            "probabilities": {"get_football": 1.0},
        },
    }
    jev.ask = AsyncMock(return_value=JevAnswer(ok=True, answers=answers))
    d = asyncio.run(
        decide(
            jev=jev,
            writer=writer_says({"tool_input": {"kind": "日程"}}),
            utterance="次の試合いつ？",
            origin="発話",
            extra_actions=("get_football",),
        )
    )
    assert (d.branch, d.action, d.tool_input) == ("action", "get_football", {"kind": "日程"})
    # ループは見出しを入力から作り直す（`_start_lookup`）。結果と日程は別の調べもの
    assert actions._query_label("get_football", {"kind": "結果"}) != actions._query_label(
        "get_football", d.tool_input
    )


# ── 段 3：ESPN が答えないときの予備（API-Football・無料は昨日〜明日の日付で引くだけ）────────────

ME_B = "## 見ているサッカー\n\n- 一のリーグ：aaa.1 予備 7\n- 代表：チーム 1 予備 9\n"


def _fx(ts, short, home, away, hid, aid, hg, ag, league=7, elapsed=None):
    return {
        "fixture": {"timestamp": ts, "status": {"short": short, "elapsed": elapsed}},
        "league": {"id": league},
        "teams": {"home": {"id": hid, "name": home}, "away": {"id": aid, "name": away}},
        "goals": {"home": hg, "away": ag},
    }


# 2026-12-09T17:45Z（日本時間 12/10 02:45）
TS = 1796838300


def test_the_backup_number_is_read_from_me_md():
    from familiar_agent.core import football_sources as fs

    assert fs.targets_of(ME_B) == [
        fs.Target("一のリーグ", league="aaa.1", backup="7"),
        fs.Target("代表", team="1", backup="9"),
    ]


def test_when_espn_does_not_answer_the_backup_gives_the_results():
    day = {"response": [_fx(TS, "FT", "チームA", "チームB", 1, 2, 2, 1)]}
    tool, _ = _tool(
        {"scoreboard": TimeoutError()},
        me=ME_B,
        key="k",
        backup={"2026-12-10": day},
    )
    text, ok = _call(tool, target="一のリーグ", kind="結果")
    assert ok and "12/10（木）02:45 試合終了 チームA 2-1 チームB" in text
    assert "API-Football" in text  # 出典に予備を書く
    # 予備は昨日〜明日の日付で引くだけ（無料の枠）。結果の 3 日は昨日と今日だけを引く
    assert all(("2026-12-09" in u) or ("2026-12-10" in u) for u in tool.backup_asked)


def test_the_backup_reads_each_day_once_for_every_target():
    """対象が 2 つでも、同じ日は 1 回だけ引く（1 日 100 回の枠）。代表はチームの番号で選ぶ。"""
    day = {
        "response": [
            _fx(TS, "FT", "チームA", "チームB", 1, 2, 2, 1),
            _fx(TS, "FT", "代表A", "代表B", 9, 8, 0, 0, league=99),
        ]
    }
    tool, _ = _tool(
        {"scoreboard": TimeoutError(), "teams/1": TimeoutError()},
        me=ME_B,
        key="k",
        backup={"2026-12-10": day, "2026-12-09": {"response": []}},
    )
    text, ok = _call(tool, kind="結果")
    assert ok and "チームA 2-1 チームB" in text and "代表A 0-0 代表B" in text
    assert sorted(tool.backup_asked) == sorted(set(tool.backup_asked))


def test_without_a_key_or_a_backup_number_espn_failing_is_a_failure():
    """**反証の側**：鍵が無い・予備の番号が無ければ、いままでどおり読めなかったと返す。"""
    tool, _ = _tool({"scoreboard": TimeoutError()}, me=ME_B)
    assert not _call(tool, target="一のリーグ", kind="結果")[1]
    tool, _ = _tool({"scoreboard": TimeoutError()}, key="k")  # ME の行に予備が無い
    assert not _call(tool, target="一のリーグ", kind="結果")[1]
    assert tool.backup_asked == []


def test_standings_and_far_fixtures_have_no_backup():
    """無料の枠では順位も先の日程も取れない。予備に聞かずに、読めなかったと返す。"""
    tool, _ = _tool({"standings": TimeoutError()}, me=ME_B, key="k")
    assert not _call(tool, target="一のリーグ", kind="順位")[1]
    assert tool.backup_asked == []


def test_backup_statuses_become_the_same_words():
    from familiar_agent.core import football_sources as fs

    evs = [
        fs.backup_event(_fx(TS, "2H", "A", "B", 1, 2, 1, 0, elapsed=63)),
        fs.backup_event(_fx(TS, "PST", "C", "D", 3, 4, None, None)),
        fs.backup_event(_fx(TS + 86400, "TBD", "E", "F", 5, 6, None, None)),
        fs.backup_event(_fx(TS, "SUSP", "G", "H", 7, 8, 1, 1)),
    ]
    got = fs.match_lines(evs, kind="結果", now=NOW, days=3)
    assert any("試合中 63' A 1-0 B" in x for x in got)
    assert any("中断 G 1-1 H" in x for x in got)
    fix = fs.match_lines(evs, kind="日程", now=NOW.replace(hour=1), days=7)
    assert any("延期 C 対 D" in x for x in fix)
    assert any("時刻未定 予定 E 対 F" in x for x in fix)


def test_backup_review_points():
    """見直しの指摘：予備の失敗をログに残す・チームは 5 試合まで・予備：7 も読む・日時の無い試合とハーフタイム。"""
    from familiar_agent.core import football_sources as fs

    assert fs.targets_of("## 見ているサッカー\n- 一のリーグ：aaa.1 予備：7\n")[0].backup == "7"
    assert (
        fs.match_lines(
            [fs.backup_event(_fx(None, "FT", "A", "B", 1, 2, 1, 0))], kind="結果", now=NOW, days=0
        )
        == []
    )
    (ht,) = fs.match_lines(
        [fs.backup_event(_fx(TS, "HT", "A", "B", 1, 2, 1, 0, elapsed=45))],
        kind="結果",
        now=NOW,
        days=3,
    )
    assert "ハーフタイム" in ht and "45'" not in ht
    many = {
        "response": [_fx(TS - k * 600, "FT", f"代表{k}", "代表Z", 9, 8, 1, 0) for k in range(7)]
    }
    tool, _ = _tool({"teams/1": TimeoutError()}, me=ME_B, key="k", backup={"2026-12-10": many})
    text, ok = _call(tool, target="代表", kind="結果")
    assert ok and sum(1 for x in text.splitlines() if "試合終了" in x) == 5


def test_a_backup_refusal_is_logged_without_the_key(caplog):
    tool, _ = _tool(
        {"scoreboard": TimeoutError()},
        me=ME_B,
        key="ひみつのかぎ",
        backup={"2026-12-10": {"errors": {"requests": "limit"}}},
    )
    with caplog.at_level(logging.WARNING):
        text, ok = _call(tool, target="一のリーグ", kind="結果")
    assert not ok
    assert "予備でも読めなかった" in caplog.text and "requests" in caplog.text
    assert "ひみつのかぎ" not in caplog.text


def test_the_team_field_says_to_check_a_foreign_spelling_first():
    """2026-12-21 18:14・18:15、主LLM が日本語のチーム名を英語に直し違え、別のチームの順位だけを取ってきた（本人の決定：説明で
    「綴りが確かでなければ、先に調べてから渡す」と頼む）。"""
    tool, _ = _tool({})
    (d,) = tool.get_tool_definitions()
    desc = d["input_schema"]["properties"]["team"]["description"]
    assert "英語の綴り" in desc and "確かでなければ" in desc and "search_deferred" in desc
