"""調べながら話すあいだの合間の反応が、設計文書の約束を守るか（出-eo 第 30 段・`設計方針_守るべき振る舞いの検証` §4.33）。

law は `設計方針_調べながら話す` §4.1 から起こす。本物の `InformationProcessing` と本物の検索の道具をつなぎ、偽物にするのは
検索の相手、声、Jev、軽量LLM、O だけ。「投げた」は、検索の相手に届いた問いで数える（12 月までの試験は投げる口を偽物にして
いて、「調べ直すね」と言って何も調べていないのに気づけなかった）。

範囲の外：深く調べる、マイクが聞くか（段 3）、発話前の検査の中身。
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from familiar_agent.core import jev_judges as jj
from familiar_agent.core.completion_kind import SEARCH_SPENT
from familiar_agent.loop import event_loop
from familiar_agent.loop.event_loop import (
    REPLACED_BY_REACTION,
    SEARCH_LIMIT,
    InformationProcessing,
    Trigger,
)
from familiar_agent.store import intents
from familiar_agent.tools.deferred_fetch import DeferredFetchTool
from familiar_agent.tools.deferred_search import DeferredSearchTool

from tests.test_event_loop import _agent

LAWFUL = settings(max_examples=250, deadline=None, derandomize=True, database=None)
WORDS = ("一", "二", "三", "四")
STEP = st.one_of(
    st.tuples(
        st.just("反応"),
        st.sampled_from((jj.REACT_RESEARCH, jj.REACT_RESEARCH, jj.REACT_LIGHT, jj.REACT_WAIT)),
        st.sampled_from(("", *WORDS)),
        st.booleans(),
    ),
    st.tuples(
        st.just("調べる"),
        st.sampled_from(("search_deferred", "fetch_deferred")),
        st.sampled_from(WORDS),
    ),
    st.tuples(st.just("届く"), st.integers(0, 3)),
)


class Rig:
    """検索の相手は、こちらが届けるまで待つ。`sent` は相手に届いた問い、`said` は声になった文。"""

    def __init__(self) -> None:
        self.sent: "list[str]" = []
        self.waiting: "list[tuple[str, asyncio.Future]]" = []
        self.said: "list[str]" = []

        async def ask(_tool, args):
            self.sent.append(args["query"])
            fut = asyncio.get_running_loop().create_future()
            self.waiting.append((args["query"], fut))
            return SimpleNamespace(ok=True, text=await fut, images=[])

        self.tool = DeferredSearchTool(ask)
        # 言い直した問いは前の問いと似ている。道具の「同じ意図か」は、いちばん断りやすい側（いつも同じ）に倒す。
        self.tool._is_same_intent = AsyncMock(return_value=True)
        agent = _agent(stream_returns=[])
        agent._deferred_search = self.tool
        self.ip = ip = InformationProcessing(agent)
        self.tool.set_completion_sink(ip.push_completion)
        ip._dif._fetch = SimpleNamespace(dispatch=AsyncMock(return_value=("取得中", True)))
        ip._attach_to_request, ip._to_state = AsyncMock(), AsyncMock()
        ip._speech_check_violation = AsyncMock(return_value=(None, None))

        async def speak(text, **_kw):
            self.said.append(text)
            return text, "発話"

        ip._speak = speak
        ip._req.request_id, ip._req.trigger_kind = "起点", "発話"
        ip._window_lines = lambda *_a, **_kw: ""

    async def settle(self) -> None:
        for _ in range(25):
            await asyncio.sleep(0)

    async def look(self, action: str, word: str) -> None:
        key = "url" if action == "fetch_deferred" else "query"
        self.ip._start_lookup("", {key: word}, action=action)
        await self.settle()

    async def take_in(self) -> None:
        while not self.ip._triggers.empty():
            self.ip._drained_completions.append(self.ip._triggers.get_nowait())
        self.ip._drop_orphan_completions()
        if self.ip._drained_completions:
            await self.ip._intake()

    async def arrive(self, i: int = 0) -> None:
        live = [(q, f) for q, f in self.waiting if not f.done()]
        if i < len(live):
            live[i][1].set_result(f"{live[i][0]}の本当の結果")
        await self.settle()
        await self.take_in()

    async def react(self, kind: str, query: str = "", say: str = "ひとこと") -> None:
        self.ip._req.said_on_the_way = self.ip._req.said_on_the_way or ["途中"]
        self.ip._judge_reaction = AsyncMock(return_value=kind)
        self.ip._write_gap_reply = AsyncMock(return_value=(say, query))
        await self.ip._join_request(
            Trigger(kind="会話入力", query="そうじゃなくて", source="voice")
        )
        await self.settle()

    async def stop(self) -> None:
        for t in list(self.ip._background_tasks):
            t.cancel()
        await self.ip.close()


@LAWFUL
@given(
    done=st.lists(st.sampled_from(WORDS), min_size=1, max_size=SEARCH_LIMIT, unique=True),
    first=st.tuples(st.sampled_from(("search_deferred", "fetch_deferred")), st.sampled_from(WORDS)),
    steps=st.lists(STEP, min_size=1, max_size=7),
)
@example(  # いったん捨てた問いに戻る（偶然には出にくい）
    done=["一"],
    first=("search_deferred", "二"),
    steps=[("反応", jj.REACT_RESEARCH, "三", True), ("反応", jj.REACT_RESEARCH, "二", True)],
)
def test_she_says_she_looks_again_only_when_a_new_search_goes_out(done, first, steps):
    """「調べ直すね」が声になるのは、新しい問いが検索の相手に届いたときだけ。届かないなら、いまの調べものを捨てない。"""

    async def run() -> None:
        rig = Rig()
        for word in done:
            await rig.look("search_deferred", word)
            await rig.arrive()
        for step in [("調べる", *first), *steps]:
            lookups = rig.ip._req.lookups
            flying = [lk for lk in lookups if lk.in_flight]
            asked = {lk.query for lk in lookups if lk.net and lk.result != REPLACED_BY_REACTION}
            n_sent, n_said = len(rig.sent), len(rig.said)
            if step[0] == "調べる":
                # 主LLM は、前の返りを待たずに次を頼まない
                if not flying:
                    await rig.look(step[1], step[2])
                    await rig.take_in()
            elif step[0] == "届く":
                await rig.arrive(step[1])
            else:
                _, kind, query, can_say = step
                await rig.react(kind, query, "調べ直すね" if can_say else "")
                went = rig.sent[n_sent:]
                replaced = [lk for lk in flying if not lk.in_flight]
                if kind == jj.REACT_RESEARCH:
                    assert (went == [query]) == bool(replaced)  # 投げたときだけ、前のを捨てる
                    assert went in ([], [query])
                    assert rig.said[n_said:] == (["調べ直すね"] if went and can_say else [])
                    if went:
                        assert query not in asked  # いま調べている問いを、はじめからやり直さない
                        assert all(lk.result == REPLACED_BY_REACTION for lk in flying)
                        assert lookups[-1].in_flight and lookups[-1].query == query
                    elif query and flying:  # 投げないのは、もう調べた語か、2 回を使い切ったときだけ
                        arrived = [lk for lk in lookups if lk.net and not lk.in_flight]
                        arrived = [lk for lk in arrived if lk.result != REPLACED_BY_REACTION]
                        assert query in asked or len(arrived) >= SEARCH_LIMIT
                else:
                    assert not went and not replaced  # 軽く返す・待つは、調べものに触らない
                    light = kind == jj.REACT_LIGHT and can_say
                    assert len(rig.said) - n_said == light  # 待つなら黙る
            for lk in lookups:
                if lk.net and lk.result and lk.result != REPLACED_BY_REACTION:
                    # 本物の結果が入る（同じ語と使い切りの完了を除く）。「進行中」と断られた文を結果にしない
                    assert f"{lk.query}の本当の結果" in lk.result or SEARCH_SPENT in lk.result
            real = [lk for lk in lookups if lk.net and "本当の結果" in (lk.result or "")]
            assert len(real) <= SEARCH_LIMIT  # 結果を受け取る検索は 2 回まで
            assert [lk.index for lk in lookups] == list(range(1, len(lookups) + 1))
        await rig.stop()

    asyncio.run(run())


@pytest.mark.parametrize("late_first", [True, False])
def test_stop_closes_the_request_and_the_late_result_is_dropped(late_first):
    """止めてと言われたら閉じる。遅れて届いた返りは何も起こさず、すぐ同じことを聞き直しても本物の結果が届く。"""

    async def run():
        rig = Rig()
        await rig.look("search_deferred", "はじめ")
        await rig.arrive()
        await rig.look("search_deferred", "二")
        await rig.react(jj.REACT_STOP, say="")
        closed = rig.ip._req.request_id is None and not rig.ip._req.lookups
        if late_first:
            await rig.arrive()
        quiet = rig.ip._triggers.empty() and not rig.ip._req.lookups
        rig.ip._req.request_id = "次の起点"
        await rig.look("search_deferred", "二")
        for _ in rig.sent:  # 捨てた検索の返りも、新しい検索の返りも届く
            await rig.arrive()
        got = [lk.result for lk in rig.ip._req.lookups]
        await rig.stop()
        return closed, quiet, got

    assert asyncio.run(run()) == (True, True, ["二の本当の結果"])


def test_a_dropped_search_frees_its_seat_in_the_tool():
    """捨てた検索は、同時に 3 件までの席を空ける。遅れて届いても、数は狂わず、完了も出さない。"""

    async def run():
        rig = Rig()
        for i, word in enumerate(("一", "二", "三", "四", "五")):
            await rig.look("search_deferred", word)
            rig.ip._close_open_lookups(rig.ip._req.lookups, state=intents.CLOSED)
            rig.ip._req.lookups.clear()
            await rig.settle()
        for _ in rig.sent:
            await rig.arrive()
        got = list(rig.sent), rig.tool._running, rig.tool._running_queries, rig.ip._triggers.empty()
        await rig.stop()
        return got

    assert asyncio.run(run()) == (["一", "二", "三", "四", "五"], 0, set(), True)


def test_a_search_dropped_before_it_goes_out_never_goes_out():
    """投げる前（似た問いを比べている・記憶の答えを探しているあいだ）に捨てた検索は、あとから投げない。"""

    async def run():
        rig = Rig()
        gate = asyncio.Event()

        async def compare(_new, _old):
            await gate.wait()
            return False

        rig.tool._is_same_intent = compare
        await rig.look("search_deferred", "一")
        await rig.look("search_deferred", "二")  # 「一」と比べているところで待つ
        rig.ip._close_open_lookups(rig.ip._req.lookups[1:], state=intents.CLOSED)
        gate.set()
        await rig.settle()
        await rig.stop()
        return rig.sent

    assert asyncio.run(run()) == ["一"]


def test_a_result_that_lands_as_the_search_is_dropped_is_not_taken():
    """返りが届くのと同時に言い直されても、捨てた検索の結果は取り込まない（言い直す前の答えを言わない）。"""

    async def run():
        rig = Rig()
        await rig.look("search_deferred", "はじめ")
        await rig.arrive()
        await rig.look("search_deferred", "二")
        rig.waiting[-1][1].set_result("二の本当の結果")  # 届いたが、まだ道具が読んでいない
        rig.ip._req.said_on_the_way = ["途中"]
        await rig.react(jj.REACT_RESEARCH, "三")
        await rig.take_in()
        got = [lk.result for lk in rig.ip._req.lookups[1:]]
        await rig.stop()
        return got

    assert asyncio.run(run()) == [REPLACED_BY_REACTION, None]


def test_dropping_a_search_does_not_cut_the_shared_connection():
    """捨てた検索の通信は、途中で切らずに終わらせる（道具の起動を待っているところで切ると、起動ごと止まる）。"""

    async def run():
        rig = Rig()
        await rig.look("search_deferred", "一")
        rig.ip._close_open_lookups(rig.ip._req.lookups, state=intents.CLOSED)
        await rig.settle()
        cut = rig.waiting[0][1].cancelled()
        await rig.stop()
        return cut

    assert asyncio.run(run()) is False


def test_a_rephrased_search_is_not_answered_from_memory(monkeypatch):
    """記憶に似た答えがあっても、言い直された検索は投げる（「調べ直すね」と言って、前の答えで済まさない）。"""

    async def run():
        rig = Rig()
        await rig.look("search_deferred", "はじめ")
        await rig.arrive()
        await rig.look("search_deferred", "二")

        async def known(*_a, **_kw):
            return "前の答え"

        monkeypatch.setattr(event_loop.finals, "recent_answer", known)
        await rig.react(jj.REACT_RESEARCH, "三")
        await rig.stop()
        return rig.sent

    assert asyncio.run(run()) == ["はじめ", "二", "三"]


def test_a_page_asked_again_gets_its_own_result():
    """捨てたページ読みと同じページをもう一度読んでも、遅れて届いた古い返りは、捨てたほうの番号で戻る。"""

    async def run():
        waiting, got = [], []

        async def read(_tool, _args):
            waiting.append(asyncio.get_running_loop().create_future())
            return SimpleNamespace(ok=True, text=await waiting[-1], images=[])

        tool = DeferredFetchTool(read)
        tool.set_completion_sink(
            lambda _u, text, *, failed=False, intent_id="": got.append(
                (intent_id, text.split("\n")[0])
            )
        )
        for name in ("前", "後"):
            await tool.dispatch({"url": "https://example.com/", "_intent_id": name})
            await asyncio.sleep(0)
        for fut, text in zip(waiting, ("古い", "新しい")):
            fut.set_result(text)
            for _ in range(5):
                await asyncio.sleep(0)
        return got

    assert asyncio.run(run()) == [("前", "古い"), ("後", "新しい")]
