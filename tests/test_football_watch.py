"""まだ終わっていない試合を覚えて、終わったら知らせる（知-by 段 2・2026-12-10 本人「終わったら知らせる」）。

聞かれた試合が終わっていなければ覚え（`agent_state` の見守り）、T の輪が試合の番号で終わったかを引き、終わったら先回りの
知らせ待ちに載せる（居れば知らせ、居なければ来たときに知らせ、古くなれば捨てる・記-ag の配り方をそのまま使う）。
覚えたときだけ「終わったら知らせるね」と言ってよい（約束の見張り・出-en の例外）。
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

from familiar_agent.core import football_watch as fw

JST = timezone(timedelta(hours=9))
NOW = datetime(2026, 12, 10, 3, 30, tzinfo=JST)


def _ev(eid, when, state, home="チームA", away="チームB", hs="", as_="", name=""):
    return {
        "id": eid,
        "date": when,
        "competitions": [
            {
                "status": {"type": {"state": state, "name": name}, "displayClock": "63'"},
                "competitors": [
                    {"homeAway": "home", "team": {"displayName": home}, "score": hs},
                    {"homeAway": "away", "team": {"displayName": away}, "score": as_},
                ],
            }
        ],
    }


def _store(monkeypatch, start=None):
    box = {"v": list(start or [])}
    monkeypatch.setattr(fw, "_read", lambda: list(box["v"]))
    monkeypatch.setattr(fw, "_write", lambda v: box.update(v=list(v)) or True)
    return box


# ── 覚える試合 ───────────────────────────────────────────────


def test_matches_in_play_or_about_to_start_are_candidates():
    evs = [
        _ev("1", "2026-12-09T17:45Z", "in"),  # 試合中
        _ev("2", "2026-12-09T20:00Z", "pre"),  # 日本時間 05:00（1 時間半後）
        _ev("3", "2026-12-10T10:00Z", "pre"),  # 日本時間 19:00（15 時間半後）
        _ev("4", "2026-12-09T15:00Z", "post"),  # もう終わった
    ]
    assert [c["id"] for c in fw.candidates(evs, NOW)] == ["1", "2"]


def test_adding_keeps_each_match_once_and_drops_old_ones(monkeypatch):
    box = _store(monkeypatch, [{"id": "9", "kickoff": "2026-12-09T10:00:00+00:00"}])  # 古い
    evs = [_ev("1", "2026-12-09T17:45Z", "in")]
    assert fw.add(fw.candidates(evs, NOW), NOW) == 1
    assert (
        fw.add(fw.candidates(evs, NOW), NOW) == 1
    )  # 前から覚えている試合も「見守っている」に数える
    assert [x["id"] for x in box["v"]] == ["1"]  # 同じ試合は 2 度覚えない


def test_earlier_promises_are_not_pushed_out(monkeypatch):
    """**見直しの指摘**：上限を超えるなら、前に覚えた（約束した）試合を押し出さず、新しい試合を覚えない。"""
    k = "2026-12-09T18:00:00+00:00"
    box = _store(monkeypatch, [{"id": str(i), "kickoff": k} for i in range(5)])
    new = [{"id": f"n{i}", "kickoff": k} for i in range(3)]
    assert fw.add(new, NOW) == 0  # 一部だけ覚えて「覚えた」と言わない
    assert [x["id"] for x in box["v"]] == ["0", "1", "2", "3", "4"]


# ── 道具：頼まれたときだけ覚え、覚えたら言ってよいと書く ─────────────────


def _tool(monkeypatch, events):
    from familiar_agent.tools.football import FootballTool

    _store(monkeypatch)

    async def fetch(url):
        return {"events": events}

    return FootballTool(
        me_md=lambda: "## 見ているサッカー\n- 一のリーグ：aaa.1\n",
        now=lambda: NOW,
        fetch_json=fetch,
        backup_key=lambda: "",
    )


def test_a_requested_lookup_remembers_an_unfinished_match(monkeypatch):
    tool = _tool(monkeypatch, [_ev("1", "2026-12-09T17:45Z", "in", hs="0", as_="0")])
    text, ok = asyncio.run(tool.call({"kind": "結果"}, watch=True))
    assert ok and fw.WATCH_MARK in text and "終わったら" in text
    assert [x["id"] for x in fw._read()] == ["1"]
    text, _ = asyncio.run(tool.call({"kind": "結果"}, watch=True))  # もう一度聞かれても、言ってよい
    assert fw.WATCH_MARK in text


def test_a_wide_question_with_many_live_matches_remembers_none(monkeypatch):
    """**見直しの指摘**：3 試合以上が当たれば、どれのことか分からないので覚えない。"""
    live = [_ev(str(i), "2026-12-09T17:45Z", "in", home=f"Team{i}") for i in range(3)]
    tool = _tool(monkeypatch, live)
    text, _ = asyncio.run(tool.call({"kind": "結果"}, watch=True))
    assert fw.WATCH_MARK not in text and fw._read() == []
    text, _ = asyncio.run(
        tool.call({"kind": "結果", "team": "team1"}, watch=True)
    )  # チームで絞れば覚える
    assert fw.WATCH_MARK in text and [x["id"] for x in fw._read()] == ["1"]


def test_without_watch_or_with_only_finished_matches_nothing_is_remembered(monkeypatch):
    """**反証の側**：自分から見たとき（watch なし）と、終わった試合だけのときは覚えない。"""
    tool = _tool(monkeypatch, [_ev("1", "2026-12-09T17:45Z", "in")])
    text, _ = asyncio.run(tool.call({"kind": "結果"}))
    assert fw.WATCH_MARK not in text and fw._read() == []
    tool = _tool(monkeypatch, [_ev("1", "2026-12-09T15:00Z", "post", hs="2", as_="1")])
    text, _ = asyncio.run(tool.call({"kind": "結果"}, watch=True))
    assert fw.WATCH_MARK not in text and fw._read() == []


# ── 終わったかを引いて、知らせの文にする ───────────────────────────


def test_a_finished_match_becomes_a_notice(monkeypatch):
    _store(
        monkeypatch,
        [
            {"id": "1", "kickoff": "2026-12-09T17:45:00+00:00"},
            {"id": "2", "kickoff": "2026-12-09T18:00:00+00:00"},
        ],
    )
    got = {
        "1": _ev("1", "2026-12-09T17:45Z", "post", hs="2", as_="1"),
        "2": _ev("2", "2026-12-09T18:00Z", "in"),
    }
    assert fw.settle(got, NOW) == [
        {"id": "1", "what": f"{fw.TOLD_AS}12/10（木）02:45 試合終了 チームA 2-1 チームB"}
    ]


def test_a_postponed_match_is_told_differently_and_a_stale_one_is_dropped(monkeypatch):
    box = _store(
        monkeypatch,
        [
            {"id": "1", "kickoff": "2026-12-09T17:45:00+00:00"},
            {"id": "3", "kickoff": "2026-12-09T08:00:00+00:00"},  # 始まって 10 時間半：古い
        ],
    )
    got = {"1": _ev("1", "2026-12-09T17:45Z", "post", name="STATUS_POSTPONED")}
    assert fw.settle(got, NOW) == [
        {"id": "1", "what": f"{fw.CALLED_OFF_AS}12/10（木）02:45 延期 チームA 対 チームB"}
    ]
    assert [x["id"] for x in box["v"]] == ["1"]  # 古いものだけ捨て、知らせるものは載せてから外す


def test_a_match_without_a_date_is_still_told(monkeypatch):
    """**見直しの指摘**：日時が読めなくても、黙って消さずに名前と得点で知らせる。"""
    _store(monkeypatch, [{"id": "1", "kickoff": "2026-12-09T17:45:00+00:00"}])
    ev = _ev("1", "", "post", hs="1", as_="1")
    ((n),) = fw.settle({"1": ev}, NOW)
    assert n["what"] == f"{fw.TOLD_AS}試合終了 チームA 1-1 チームB"


def test_every_remembered_match_is_polled(monkeypatch):
    """始まる前の試合も引く（延期や中止が早く分かる）。"""
    _store(
        monkeypatch,
        [
            {"id": "1", "kickoff": "2026-12-09T17:45:00+00:00"},
            {"id": "2", "kickoff": "2026-12-09T20:00:00+00:00"},
        ],
    )
    assert fw.watched(NOW) == ["1", "2"]


# ── 約束の見張り：覚えたときだけ「終わったら知らせる」を通す ───────────────


def test_the_promise_is_allowed_only_when_a_match_was_remembered(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    from familiar_agent.backends.jev import JevAnswer
    from familiar_agent.loop.arbiter import Arbiter, ArbiterInput
    from tests._arbiter_fakes import writer_says

    monkeypatch.setattr(
        "familiar_agent.core.completion_kind.kind_of",
        lambda *a, **k: ("頼まれた調べものの答えが届いた", ("reply_light",)),
    )

    def run(result):
        jev = MagicMock()
        jev.available = True
        jev.ask = AsyncMock(return_value=JevAnswer(ok=True, answers={"promise": {"noul": 0.95}}))
        writer = writer_says({"text": "いま 0-0 だよ。終わったら知らせるね"})
        i = ArbiterInput(
            utterance="試合の結果は？",
            workspace_ctx="",
            returned=[("get_football", False, result)],
        )
        return asyncio.run(Arbiter(jev=jev, writer=writer, timeout=2.0)._completion_by_rule(i, 0.0))

    kept = run(f"試合中 63' チームA 0-0 チームB\n{fw.WATCH_MARK}終わっていない 1 試合を覚えた")
    assert (kept.branch, kept.text) == ("light", "いま 0-0 だよ。終わったら知らせるね")
    told = run("試合中 63' チームA 0-0 チームB")  # **反証の側**：覚えていなければ主LLM へ
    assert told.branch == "full"


# ── T の輪：始まった試合を引き、終わったら先回りの知らせ待ちに載せる ────────────


def test_the_t_loop_puts_a_finished_match_on_the_notice_list(monkeypatch):
    from types import SimpleNamespace

    from familiar_agent.config import DriveConfig
    from familiar_agent.core import state_json
    from familiar_agent.loop import prefetch
    from familiar_agent.loop.tonic import Tonic

    box: dict = {fw.STATE_KEY: [{"id": "1", "kickoff": "2026-12-09T17:45:00+00:00"}]}
    monkeypatch.setattr(state_json, "read_checked", lambda k: (True, box.get(k)))
    monkeypatch.setattr(state_json, "write", lambda k, v: box.__setitem__(k, v) or True)
    monkeypatch.setattr("familiar_agent.store.clock.now_utc", lambda: NOW.astimezone(timezone.utc))
    asked: list = []

    async def events_by_id(ids):
        asked.append(ids)
        return {"1": _ev("1", "2026-12-09T17:45Z", "post", hs="2", as_="1")}

    t = Tonic.__new__(Tonic)
    t._cfg = DriveConfig()
    t._agent = SimpleNamespace(_football_tool=SimpleNamespace(events_by_id=events_by_id))
    asyncio.run(t._maybe_poll_football(1000.0))
    assert asked == [["1"]] and box[fw.STATE_KEY] == []
    (item,) = box[prefetch.STATE_KEY]
    assert item["what"] == f"{fw.TOLD_AS}12/10（木）02:45 試合終了 チームA 2-1 チームB"
    asyncio.run(t._maybe_poll_football(1010.0))  # **反証の側**：間を空けずには引かない
    assert len(asked) == 1


def test_a_notice_that_cannot_be_queued_keeps_the_match(monkeypatch):
    """**見直しの指摘**：知らせ待ちに載せられなければ、見守りから外さない（次の回にまた知らせる）。"""
    from types import SimpleNamespace

    from familiar_agent.config import DriveConfig
    from familiar_agent.loop import prefetch
    from familiar_agent.loop.tonic import Tonic

    box = _store(monkeypatch, [{"id": "1", "kickoff": "2026-12-09T17:45:00+00:00"}])
    monkeypatch.setattr("familiar_agent.store.clock.now_utc", lambda: NOW.astimezone(timezone.utc))
    monkeypatch.setattr(prefetch, "put", lambda item, now: False)

    async def events_by_id(ids):
        return {"1": _ev("1", "2026-12-09T17:45Z", "post", hs="2", as_="1")}

    t = Tonic.__new__(Tonic)
    t._cfg = DriveConfig()
    t._agent = SimpleNamespace(_football_tool=SimpleNamespace(events_by_id=events_by_id))
    asyncio.run(t._maybe_poll_football(1000.0))
    assert [x["id"] for x in box["v"]] == ["1"]


def test_a_schedule_question_does_not_remember(monkeypatch):
    """**見直しの指摘**：日程を聞かれただけでは覚えない（結果を知らせる約束にしない）。"""
    tool = _tool(monkeypatch, [_ev("1", "2026-12-09T20:00Z", "pre")])
    text, _ = asyncio.run(tool.call({"kind": "日程"}, watch=True))
    assert fw.WATCH_MARK not in text and fw._read() == []


def test_a_delayed_kickoff_is_not_dropped(monkeypatch):
    """**見直しの指摘**：始まる時刻が後へずれた試合は、新しい時刻から数える（古い時刻から 4 時間で捨てない）。"""
    box = _store(
        monkeypatch, [{"id": "1", "kickoff": "2026-12-09T13:00:00+00:00"}]
    )  # 古い時刻なら 5 時間半前
    assert fw.settle({"1": _ev("1", "2026-12-09T17:00Z", "in")}, NOW) == []
    (x,) = box["v"]
    assert datetime.fromisoformat(x["kickoff"]) == datetime(2026, 12, 9, 17, tzinfo=timezone.utc)


def test_the_same_notice_is_queued_once(monkeypatch):
    """**見直しの指摘**：見守りから外せず次の回にまた載せても、同じ文は 2 度載らない。知らせ済みを先に捨てる。"""
    from familiar_agent.core import state_json
    from familiar_agent.loop import prefetch

    box: dict = {}
    monkeypatch.setattr(state_json, "read_checked", lambda k: (True, box.get(k)))
    monkeypatch.setattr(state_json, "write", lambda k, v: box.__setitem__(k, v) or True)
    until = "2999-01-01T00:00:00+00:00"
    box[prefetch.STATE_KEY] = [
        {"what": "知らせた", "at": NOW.isoformat(), "until": until, "told": True}
    ] + [{"what": f"待ち{i}", "at": NOW.isoformat(), "until": until} for i in range(9)]
    item = {"what": "試合終了", "at": NOW.isoformat(), "until": until}
    assert prefetch.put(item, NOW) and prefetch.put(dict(item), NOW)
    whats = [x["what"] for x in box[prefetch.STATE_KEY]]
    assert whats.count("試合終了") == 1 and "知らせた" not in whats and "待ち0" in whats
