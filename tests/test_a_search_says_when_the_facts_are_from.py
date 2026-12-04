"""検索に「いつの事実か」を既定で付け、疑われた答えは調べ直す（出-ef・2026-12-04・本人の決定）。

12/03 07:32、自分から「（チーム名） 試合結果 2026年12月3日」を Tavily で調べ、返りの多くが去年の同じ日の同じ組み合わせ
（1 対 1）だった。その記録を 07:43 に記憶の答えとして使い、「本当に引き分け?」と聞き直されても同じ記録で答えた。正しくは
日本時間 04:30 開始の試合で 2 対 1 の勝ちだった。同じ問いを Tavily に期間つき（11/30〜12/03）で投げると、去年のページが消え
2 対 1 が返った（scratchpad の試し）。

- 本人の決定：言葉が出た時刻（年〜分）を問いを書く側に渡し、検索ではいつの事実を調べるかを既定で指定する。指定なしで
  調べるべきと判断したときだけ外す。
- 本人の決定 B（直前に記憶の答えで答えていたら、次は調べる）は、同じ日に、聞き直しの文脈（同じ人の確かめ直し・違う人の
  同じ問い・前の答えへの疑い・新しい問い）の推論に置き換えた。疑いなら調べ直し、ほかは前の答えを使える。
"""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from familiar_agent.mcp_client import CallResult
from familiar_agent.tools import deferred_search as ds
from familiar_agent.tools.deferred_search import DeferredSearchTool

TODAY = date(2026, 12, 3)


# ── 期間の決め方 ─────────────────────────────────────────────


def test_a_written_period_is_used():
    assert ds.period_of(
        {"when": "2026-11-30〜2026-12-03"}, "tavily", today=TODAY, default_days=7
    ) == (
        date(2026, 11, 30),
        date(2026, 12, 3),
    )


def test_none_means_no_period():
    """**反証の側**：「なし」と書いたときだけ、期間を付けない（変わらない事実）。書き方の揺れも読む（見直しの指摘）。"""
    for when in ("なし", "指定なし", "なし。", "なし（変わらない事実）", "none"):
        assert ds.period_of({"when": when}, "tavily", today=TODAY, default_days=7) is None, when


def test_a_single_day_and_a_future_day_are_read():
    """日 1 つは、その日だけ。期間は調べる事実（出来事・予報の対象）の日なので、明日の予報なら先の日のまま（本人：ページが出た日と
    出来事の日は違う）。"""
    one = ds.period_of({"when": "2026-11-20"}, "tavily", today=TODAY, default_days=7)
    assert one == (date(2026, 11, 20), date(2026, 11, 20))
    future = ds.period_of({"when": "2026-12-04〜2026-12-05"}, "tavily", today=TODAY, default_days=7)
    assert future == (date(2026, 12, 4), date(2026, 12, 5))


def test_a_missing_or_broken_period_falls_back_to_the_default_for_tavily():
    want = (date(2026, 11, 26), date(2026, 12, 3))
    for when in (None, "", "そのうち", "2026-12-05〜2026-12-01"):
        inp = {} if when is None else {"when": when}
        assert ds.period_of(inp, "tavily", today=TODAY, default_days=7) == want, when


def test_brave_is_not_given_a_default_but_keeps_a_written_period():
    """**反証の側**：Brave（変わらない事実）には既定の幅を付けない。書かれた期間は持つ（Brave で外れて Tavily へ移ったときに使う・
    見直しの指摘）。Brave へ渡す引数は問いだけ（`test_brave_named_with_a_period_stays_brave`）。"""
    assert ds.period_of({}, "brave", today=TODAY, default_days=7) is None
    assert ds.period_of(
        {"when": "2026-12-01〜2026-12-03"}, "brave", today=TODAY, default_days=7
    ) == (date(2026, 12, 1), date(2026, 12, 3))


@pytest.mark.asyncio
async def test_a_default_period_is_not_told_to_the_judge():
    """「いつの事実か」を書かなかったときは、照らしに既定の幅を添えない（明日の予報を違う日として捨てないため・見直しの指摘）。"""
    from familiar_agent.core.search_relevance import Checked

    seen: list = []

    async def judge(query, text, tool):
        seen.append(query)
        return Checked(text)

    fn = AsyncMock(return_value=CallResult("結果", None, True))
    tool = DeferredSearchTool(fn, judge=judge, today=lambda: TODAY)
    delivered: list = []
    tool.set_completion_sink(lambda q, r, **kw: delivered.append((q, r, kw)))
    await tool.call("search_deferred", {"query": "明日の天気", "source": "tavily"})
    await _settle(delivered)
    assert seen == ["明日の天気"]
    assert fn.call_args_list[0].args[1]["start_date"] == "2026-11-19"  # Tavily の粗い下限は付ける


@pytest.mark.asyncio
async def test_a_brave_search_that_moves_to_tavily_keeps_the_written_period():
    """Brave と書いて期間も書き、Brave が使えずに Tavily へ移ったら、Tavily には期間を渡す（見直しの指摘）。"""
    bad = CallResult("MCP tool 'brave_web_search' error: 401", None, False)
    tool, fn, delivered = _tool(bad, CallResult("tavily の結果", None, True))
    await tool.call(
        "search_deferred",
        {"query": "試合結果", "source": "brave", "when": "2026-12-01〜2026-12-03"},
    )
    await _settle(delivered)
    assert fn.call_args_list[0].args == ("brave_web_search", {"query": "試合結果"})
    assert fn.call_args_list[1].args[1]["start_date"] == "2026-11-24"


# ── 期間を検索の引数として渡す ─────────────────────────────────


def _tool(*results):
    fn = AsyncMock(side_effect=list(results) or None, return_value=CallResult("結果", None, True))
    tool = DeferredSearchTool(fn, today=lambda: TODAY)
    delivered: list = []
    tool.set_completion_sink(lambda q, r, **kw: delivered.append((q, r, kw)))
    return tool, fn, delivered


async def _settle(delivered):
    for _ in range(50):
        if delivered:
            return
        await asyncio.sleep(0.005)


@pytest.mark.asyncio
async def test_tavily_gets_the_period_as_dates():
    tool, fn, delivered = _tool()
    await tool.call(
        "search_deferred",
        {"query": "試合結果", "source": "tavily", "when": "2026-11-30〜2026-12-03"},
    )
    await _settle(delivered)
    name, args = fn.call_args_list[0].args
    assert name == "tavily_search"
    # はじめは出来事の日の 7 日前、終わりはいまの次の日。
    assert args == {"query": "試合結果", "start_date": "2026-11-23", "end_date": "2026-12-04"}


@pytest.mark.asyncio
async def test_tavily_gets_a_loose_page_date_floor():
    """ページの日付（メタデータ）は結果の日の手がかりのいちばん下なので、粗い下限にだけ使う：はじめは出来事の日の 7 日前、終わりは
    いまの次の日。Tavily ははじめの日を世界時で見て、日本の今日を「先」として 400 で断ったので、はじめは昨日までにする。"""
    tool, fn, delivered = _tool()
    await tool.call(
        "search_deferred",
        {"query": "明日の天気", "source": "tavily", "when": "2026-12-04〜2026-12-04"},
    )
    await _settle(delivered)
    assert fn.call_args_list[0].args[1] == {
        "query": "明日の天気",
        "start_date": "2026-11-27",
        "end_date": "2026-12-04",
    }


@pytest.mark.asyncio
async def test_the_judge_is_told_which_days_the_facts_are_from():
    """照らしの判定に、調べる事実の日を添えて渡す（前の年の同じ組み合わせのページを本文の日付で外す）。"""
    from familiar_agent.core.search_relevance import Checked

    fn = AsyncMock(return_value=CallResult("結果", None, True))
    seen: list = []

    async def judge(query, text, tool):
        seen.append(query)
        return Checked(text)

    tool = DeferredSearchTool(fn, judge=judge, today=lambda: TODAY)
    delivered: list = []
    tool.set_completion_sink(lambda q, r, **kw: delivered.append((q, r, kw)))
    await tool.call(
        "search_deferred",
        {"query": "試合結果", "source": "tavily", "when": "2026-12-01〜2026-12-03"},
    )
    await _settle(delivered)
    assert seen == ["試合結果（調べる事実の日：2026-12-01〜2026-12-03）"]
    assert delivered[0][0] == "試合結果"  # 完了の鍵は元の問い
    # **反証の側**：期間が無ければ問いのまま。
    assert ds.asked_with_period("大阪城の由来", None) == "大阪城の由来"


def test_the_judge_reads_the_day_of_the_facts_in_order():
    """本人：結果の日は、本文に出てくる試合の日付 → 本文の最終更新日 → メタデータの更新日の順で見る。jev-1.14.0 で 12/03 の問いに
    去年 6 件・今季 6 件を混ぜて 2 回ずつ聞くと、いままでの説明では去年を 3〜4 件、日を添えるだけでは 5 件残し、この説明では 0 件。"""
    from familiar_agent.core import search_relevance as sr

    for crit in (sr._CRITERIA, sr._CRITERIA_3):
        text = crit[sr.UNRELATED]
        assert "問いの日と違う日の出来事" in text
        assert (
            text.index("本文に出てくる試合")
            < text.index("最終更新日")
            < text.index("ページの更新日")
        )


@pytest.mark.asyncio
async def test_no_period_sends_only_the_query():
    """**反証の側**：「なし」なら、いままでどおり問いだけを渡す。"""
    tool, fn, delivered = _tool()
    await tool.call(
        "search_deferred", {"query": "大阪城の由来", "source": "tavily", "when": "なし"}
    )
    await _settle(delivered)
    assert fn.call_args_list[0].args == ("tavily_search", {"query": "大阪城の由来"})


@pytest.mark.asyncio
async def test_a_written_period_goes_to_tavily_even_if_brave_was_named():
    """期間で絞れるのは Tavily だけ（入っている Brave の MCP は query・count・offset しか受けない）。"""
    tool, fn, delivered = _tool()
    await tool.call("search_deferred", {"query": "ニュース", "when": "2026-12-01〜2026-12-03"})
    await _settle(delivered)
    name, args = fn.call_args_list[0].args
    assert name == "tavily_search" and args["start_date"] == "2026-11-24"


@pytest.mark.asyncio
async def test_brave_named_with_a_period_stays_brave():
    """**反証の側**：Brave と書いたなら、期間を書いても Brave のまま（変わらない事実の説明ページを日で落とさない・見直しの指摘）。"""
    tool, fn, delivered = _tool()
    await tool.call(
        "search_deferred",
        {"query": "言葉の意味", "source": "brave", "when": "2026-11-26〜2026-12-03"},
    )
    await _settle(delivered)
    assert fn.call_args_list[0].args == ("brave_web_search", {"query": "言葉の意味"})


@pytest.mark.asyncio
async def test_falling_back_to_brave_sends_only_the_words():
    bad = CallResult("MCP tool 'tavily_search' error: 500", None, False)
    tool, fn, delivered = _tool(bad, CallResult("brave の結果", None, True))
    await tool.call(
        "search_deferred",
        {"query": "試合結果", "source": "tavily", "when": "2026-11-30〜2026-12-03"},
    )
    await _settle(delivered)
    name, args = fn.call_args_list[1].args
    assert name == "brave_web_search"
    assert args == {"query": "試合結果"}  # 問いの文の日付は 12/03 に効かなかったので足さない
    # 完了の鍵は元の問いのまま（意図の uuid・同じ意図の判定は問いの文で引く）。
    assert delivered[0][0] == "試合結果"


def test_the_tool_definition_asks_for_the_period():
    props = DeferredSearchTool(AsyncMock()).get_tool_definitions()[0]["input_schema"]["properties"]
    assert "when" in props and "なし" in props["when"]["description"]


# ── 調停の書き手が期間を書く ──────────────────────────────────


def test_the_writer_is_asked_when_and_it_reaches_the_tool():
    from familiar_agent.loop import arbiter as ab

    inp = MagicMock()
    needs = ab._writer_needs(inp, {"branch": "action", "action": "search_deferred"})
    assert "when" in needs and "when" in ab._FIELD_TEXT
    d = ab.assemble(
        {
            "branch": "action",
            "action": "search_deferred",
            "query": "試合結果",
            "source": "tavily",
            "when": "2026-11-30〜2026-12-03",
        },
        can_see=False,
    )
    assert d.tool_input == {
        "query": "試合結果",
        "source": "tavily",
        "when": "2026-11-30〜2026-12-03",
    }
    # **反証の側**：担い手も期間も書かなければ、いままでどおり入力を作らない。
    d = ab.assemble(
        {"branch": "action", "action": "search_deferred", "query": "試合結果"}, can_see=False
    )
    assert not d.tool_input


# ── 言葉が出た時刻 ────────────────────────────────────────


def test_the_heard_time_is_written_down_to_the_minute():
    from familiar_agent.loop import event_loop as el

    at = datetime(2026, 12, 2, 22, 42, 59, tzinfo=timezone.utc)  # 日本時間 12/03 07:42
    note = el.heard_note("発話", at)
    assert "heard" in note and "2026-12-03" in note and "07:42" in note
    assert el.heard_note("情動", at) == ""  # **反証の側**：人の言葉でなければ書かない
    assert el.heard_note("発話", None) == ""


# ── 聞き直しの文脈で、記憶の答えを使うか決める（B を置き換え・12/04 本人） ─────────────


_NOW = datetime(2026, 12, 2, 22, 43, 21, tzinfo=timezone.utc)
_RECORD = "〔最終版 2026-12-03 07:34:26〜07:34:40〕今日の試合は 1-1 の引き分けで終わった"


def _agent(recent, context="again"):
    from familiar_agent.backends.jev import JevAnswer

    a = MagicMock()
    a._oif.recent_finals = MagicMock(return_value=list(recent))
    a._oif.bodies = MagicMock(
        side_effect=lambda ids: {i: r["content"] for r in recent for i in ids if str(r["id"]) == i}
    )
    a._jev = MagicMock(available=True)
    a._jev.ask = AsyncMock(
        side_effect=[
            JevAnswer(
                ok=True,
                answers={
                    "answers": {"choice": "rec", "confidence": 0.9},
                    "context": {"choice": context, "confidence": 0.9},
                },
            ),
            JevAnswer(
                ok=True,
                answers={
                    "kind": {"choice": "result", "confidence": 0.9},
                    "remain": {"choice": "passed", "confidence": 0.9},
                },
            ),
        ]
    )
    a.config.jev_confidence_min = 0.6
    a.config.jev_state_max_chars = 28_000
    a.config.memory.answer_recent_hours = 6.0
    a.config.memory.answer_candidates_max = 8
    a.config.memory.answer_remain_hours = {"passed": 0}
    return a


def _ask(a, speaker="パパ"):
    from familiar_agent.loop import finals

    return asyncio.run(
        finals.recent_answer(
            a, question="本当に引き分け?", query="試合結果", now=_NOW, speaker=speaker
        )
    )


_SEARCHED = {"id": "rec", "content": _RECORD, "timestamp": _NOW - timedelta(minutes=9)}


def test_a_doubted_answer_is_looked_up_again_even_after_a_real_search():
    """前の答えが本当に調べた答え（記憶の答えの印が無い）でも、納得していなければ調べ直す。"""
    a = _agent([_SEARCHED], context="doubt")
    assert _ask(a) is None
    assert a._jev.ask.await_count == 1  # 種類と残りは聞かない


def test_asking_to_look_again_is_looked_up_again():
    a = _agent([_SEARCHED], context="look_again")
    assert _ask(a) is None


def test_asking_again_or_another_person_asking_uses_the_answer():
    """**反証の側**：同じ人の確かめ直しと、違う人の同じ問いは、前の答えで答える（出-dv のまま）。"""
    for context in ("again", "other", "new"):
        assert _ask(_agent([_SEARCHED], context=context)) == _RECORD, context


def test_a_memory_answer_just_before_no_longer_forces_a_search():
    """B（直前に記憶で答えたら必ず調べる）は、文脈の推論に置き換えた。"""
    from familiar_agent.loop import finals

    reused = {
        "id": "used",
        "content": f"「試合の結果は」と聞かれ…{finals.REUSED_MARK}前に調べて答えた記録：{_RECORD}",
        "timestamp": _NOW - timedelta(seconds=22),
    }
    assert _ask(_agent([reused, _SEARCHED], context="again")) == _RECORD


def test_jev_is_asked_the_context_with_who_is_speaking_now():
    a = _agent([_SEARCHED], context="again")
    _ask(a, speaker="ママ")
    state, questions = a._jev.ask.await_args_list[0].args
    assert "[いま話している人]\nママ" in state
    assert set(questions["context"]["criteria"]) == {"again", "other", "doubt", "look_again", "new"}
    _ask(b := _agent([_SEARCHED]), speaker="")
    assert "[いま話している人]\n分からない" in b._jev.ask.await_args_list[0].args[0]


def test_the_doubted_answer_is_shown_even_when_it_came_from_memory():
    """疑われるのは直前の答え。記憶で答えた回は候補から落ちるので、いちばん新しいやり取りとして別に見せる（見直しの指摘）。"""
    from familiar_agent.loop import finals

    reused = {
        "id": "used",
        "content": f"「試合の結果は」とパパに聞かれ、{finals.REUSED_MARK}前に調べて答えた記録：1-1",
        "timestamp": _NOW - timedelta(seconds=22),
    }
    a = _agent([reused, _SEARCHED], context="doubt")
    assert _ask(a) is None
    state = a._jev.ask.await_args_list[0].args[0]
    assert "[いちばん新しいやり取り]\n「試合の結果は」とパパに聞かれ、" in state


def test_the_newest_exchange_is_shown_without_its_course():
    """経緯（調べた結果）は答えのあとに付くので、外してから見せる（末尾で切ると経緯だけが残る・見直しの指摘）。"""
    long_course = "。経緯：" + "調べた結果の抜粋。" * 400
    rec = {
        "id": "rec",
        "content": "〔最終版〕「試合の結果は」とパパに聞かれ、「引き分けだよ」と答えた"
        + long_course,
        "timestamp": _NOW - timedelta(minutes=1),
    }
    a = _agent([rec], context="doubt")
    _ask(a)
    state = a._jev.ask.await_args_list[0].args[0]
    assert "「引き分けだよ」と答えた\n[いま話している人]" in state


def test_the_window_lines_are_shown_before_the_saved_final():
    """窓の会話の最終版は裏で書くので、手元の窓の会話の行を渡されたらそれを見せる（見直しの指摘）。"""
    from familiar_agent.loop import finals

    a = _agent([_SEARCHED], context="doubt")
    asyncio.run(
        finals.recent_answer(
            a, question="本当に?", query="試合結果", now=_NOW, speaker="パパ",
            latest="- 07:43:11 パジュ：引き分けだったよ\n- 07:43:20 パパ：本当に?",
        )
    )  # fmt: skip
    state = a._jev.ask.await_args_list[0].args[0]
    assert "[いちばん新しいやり取り]\n- 07:43:11 パジュ：引き分けだったよ" in state


def test_the_asker_is_taken_once_when_the_request_begins(monkeypatch):
    """言った人は求めの始めに 1 回だけ引く（調べる間・閉じる時に別の家族が話しても変わらない・見直しの指摘）。"""
    from familiar_agent.loop.event_loop import InformationProcessing
    from tests.test_event_loop import _agent as loop_agent

    ip = InformationProcessing(loop_agent(stream_returns=[]))
    monkeypatch.setattr(ip, "_current_speaker_name", lambda: "パパ")
    asyncio.run(ip._begin_request(kind="発話", text="試合の結果は", utterance="試合の結果は"))
    assert ip._req.asker == "パパ"
    asyncio.run(ip._begin_request(kind="情動", text="x"))
    assert ip._req.asker == ""  # **反証の側**：人の言葉でなければ空


def test_the_final_says_who_asked():
    from familiar_agent.core import final_version

    said = final_version.body(
        trigger_kind="発話", asked="試合の結果は", added=[], outcome="発話", answer="勝ったよ",
        block_reason="", who="パパ",
    )  # fmt: skip
    # 名前は問いの後ろ（前に置くと、想起の語の頭を名前が取る）。
    assert said.startswith("「試合の結果は」とパパに聞かれ、")
    # **反証の側**：誰か分からなければ、いままでの形。
    bare = final_version.body(
        trigger_kind="発話", asked="試合の結果は", added=[], outcome="発話", answer="勝ったよ",
        block_reason="",
    )  # fmt: skip
    assert bare.startswith("「試合の結果は」と聞かれ、")


def test_closing_a_request_writes_who_asked(monkeypatch):
    from familiar_agent.loop import finals
    from familiar_agent.loop.event_loop import InformationProcessing
    from tests.test_event_loop import _agent as loop_agent

    ip = InformationProcessing(loop_agent(stream_returns=[]))
    ip._req.trigger_kind = "発話"
    ip._req.request_text = "試合の結果は"
    ip._req.asker = "パパ"
    monkeypatch.setattr(
        ip, "_current_speaker_name", lambda: "ママ"
    )  # 閉じる時には別の人が話している
    monkeypatch.setattr(ip, "_talk_of", lambda _s: None)
    written: list = []

    async def write(_agent, text, **kw):
        written.append(text)
        return "final-1"

    monkeypatch.setattr(finals, "write_final", write)
    asyncio.run(ip._close_final("発話", "勝ったよ"))
    assert written and "「試合の結果は」とパパに聞かれ、「勝ったよ」と答えた" in written[0]


# ── 先回りの知らせ：前の年の同じ日の出来事は置かない（A） ──────────────


def test_a_prefetched_event_from_last_year_is_not_kept():
    """去年のページだけの返り（2025-11-28〜12-10 に絞って再現）では、頼みの言葉だけだと 3 回とも置いた（claude-haiku-5-5）。
    出来事の日を書かせると 3 回とも 2025-12-03 と書いたので、古い日を機械で捨てる。"""
    from familiar_agent.loop import prefetch

    raw = (
        '{"tell": true, "what": "12月3日の試合は1-1の引き分け", "date": "2025-12-03", "hours": 12}'
    )
    assert prefetch._parse(raw, today=TODAY) is None


def test_a_recent_or_undated_event_is_still_kept():
    """**反証の側**：今季の返りでは 3 回とも 2026-12-03 と書いて置いた。日が無いもの（天気の変わり目など）も置く。"""
    from familiar_agent.loop import prefetch

    for d in ("2026-12-03", "2026-11-30", "", "そのうち"):
        raw = f'{{"tell": true, "what": "試合は2-1の勝ち", "date": "{d}", "hours": 12}}'
        assert prefetch._parse(raw, today=TODAY) == ("試合は2-1の勝ち", 12.0), d


# ── ほかの道具（12/04 本人「Tavily 以外のツールの検討は」→ すすめて） ─────────────


def test_deep_research_is_told_when_the_words_were_said_and_how_to_date_results():
    """深く調べる道具（Anthropic の Web 検索・日で絞る引数は無い）には頼みの言葉で渡す：言葉が出た時刻（年〜分）、いつの事実かを
    先に決めること、結果の日を見る順。"""
    from familiar_agent.tools import deep_research as dr

    user = dr.user_message(
        today="2026-12-03",
        heard="2026-12-03（木）07:42 JST(+0900)",
        request="試合の結果は",
        recent="",
        results="",
    )
    assert "言葉が出た時刻：2026-12-03（木）07:42" in user
    system = dr.system_prompt("名前：パジュ\n", self_text="", target=400, limit=800, adult=True)
    assert "いつの事実" in system
    assert (
        system.index("本文に出てくる試合")
        < system.index("最終更新日")
        < system.index("ページの更新日")
    )
    # **反証の側**：時刻が無ければ行を足さない（自分から深く調べることは無いが、呼び手が時刻を持たないとき）。
    bare = dr.user_message(today="2026-12-03", heard="", request="x", recent="", results="")
    assert "言葉が出た時刻" not in bare


def test_the_page_reader_reads_dates_in_order():
    from familiar_agent.tools.deferred_fetch import DeferredFetchTool

    text = DeferredFetchTool(AsyncMock()).get_tool_definitions()[0]["description"]
    assert (
        text.index("本文に出てくる試合") < text.index("最終更新日") < text.index("ページの更新日")
    )
