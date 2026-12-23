"""1 つの求めの調べものと版の鎖が、設計文書の約束を守るか（出-eo 第 29 段・`設計方針_守るべき振る舞いの検証` §4.32）。

law は `設計方針_求めの版チェーン`（並行する調査、同じ語は二度と調べない、V1〜V3）から起こす。本物の `InformationProcessing` に、
頼む、届く、取り込むの順をばらばらに流す。道具の中身と O は偽物にする。

範囲の外：調べものの回数の上限、深く調べる、カメラ（結果を版に載せない）、打ち切り、最終版。
"""

from __future__ import annotations

import asyncio
import itertools

from hypothesis import given, settings
from hypothesis import strategies as st

from familiar_agent.core.completion_kind import ALREADY_TRIED
from familiar_agent.loop import event_loop
from familiar_agent.loop.event_loop import InformationProcessing

from tests.test_event_loop import _agent

LAWFUL = settings(max_examples=200, deadline=None, derandomize=True, database=None)
TOOLS, WORDS = ("recall", "search_deferred"), ("昨日の天気", "夏の旅行")
STEP = st.one_of(
    st.tuples(st.just("頼む"), st.sampled_from(TOOLS), st.sampled_from(WORDS)),
    st.tuples(st.just("届く"), st.integers(0, 3)),
    st.tuples(st.just("取り込む")),
    st.tuples(st.just("聞き直す"), st.integers(0, 3)),
)


class Rig:
    """調べものを投げても走らせず、結果はこちらから届ける。O に書いた版と、畳んだ組を控える。"""

    def __init__(self) -> None:
        self.agent = _agent(stream_returns=[])
        self.ip = InformationProcessing(self.agent)
        self.ip._req.request_id, self.ip._req.request_text = "起点", "いつだった？"
        self.versions: "list[str]" = []
        self.folded: "list[tuple[str, str]]" = []
        ids = itertools.count(1)

        async def forever(*_a, **_kw):
            await asyncio.sleep(3600)

        async def write(mi, **_kw):
            self.versions.append(mi.content)
            return f"版{next(ids)}"

        self.ip._run_lookup = forever
        self.agent._oif.write = write
        self.agent._oif.supersede = lambda old, new, **_kw: self.folded.append((old, new)) or True

    def ask(self, tool: str, word: str) -> None:
        self.ip._dispatch_lookup(tool, {"query": word}, word, None)

    def arrive(self, lk) -> str:
        text = f"{lk.action}の本当の結果{lk.index}"
        self.ip.push_completion(lk.query, text, index=lk.index, intent_id=lk.intent_id)
        return text

    async def take_in(self) -> None:
        while not self.ip._triggers.empty():
            self.ip._drained_completions.append(self.ip._triggers.get_nowait())
        self.ip._drop_orphan_completions()
        if self.ip._drained_completions:
            await self.ip._intake()

    async def stop(self) -> None:
        for t in list(self.ip._background_tasks):
            t.cancel()
        await self.ip.close()


@LAWFUL
@given(steps=st.lists(STEP, max_size=14))
def test_every_result_reaches_its_lookup_and_the_versions_stay_one_chain(steps):
    """届いた結果は必ずその調べものに入る。同じ道具と同じ語は 1 度だけ。番号は 1 から続く。版は 1 本の鎖で進む。"""

    async def run() -> None:
        rig = Rig()
        asked: "list[tuple[str, str]]" = []
        real: "dict[int, str]" = {}
        for step in [*steps, ("取り込む",)]:
            lookups = rig.ip._req.lookups
            if step[0] == "頼む":
                if step[1:] not in asked:
                    asked.append(step[1:])
                rig.ask(*step[1:])
            elif step[0] == "届く" and step[1] < len(lookups) and step[1] + 1 not in real:
                real[step[1] + 1] = rig.arrive(lookups[step[1]])
            elif step[0] == "聞き直す" and step[1] < len(lookups):
                await rig.take_in()
                again, n = lookups[step[1]], len(rig.versions)
                done = not again.in_flight
                rig.ask(again.action, again.query)
                await rig.take_in()
                # 返っていれば前の結果を返して反復を起こす。まだなら、何も起こさずに本物を待つ
                assert len(rig.versions) == n + done and again.in_flight == (not done)
            if step[0] in ("取り込む", "聞き直す"):
                await rig.take_in()
                assert {lk.index for lk in lookups if not lk.in_flight} == set(real)
                for lk in lookups:
                    if lk.index in real:
                        assert real[lk.index] in lk.result  # 本物の結果が残る
                        assert lk.result.count(ALREADY_TRIED) <= 1  # 前の結果を重ねない
            assert [(lk.action, lk.query) for lk in lookups] == asked
            assert [lk.index for lk in lookups] == list(range(1, len(lookups) + 1))
        for text in rig.versions:  # どの版も、何を聞かれたかを単独で持つ
            assert text.startswith("「いつだった？」と聞かれ")
        if rig.versions:
            assert all(f"{i}番：" in rig.versions[-1] for i in real)
        n = len(rig.versions)
        assert rig.folded == [(f"版{i}", f"版{i + 1}") for i in range(1, n)]  # 直前の版だけを畳む
        await rig.stop()

    asyncio.run(run())


def test_the_net_is_searched_even_if_the_memory_was_asked_with_the_same_word():
    """記憶を引いた語でネットも調べられる。同じ語でも、道具が違えば返るものが違う。"""

    async def run():
        rig = Rig()
        rig.ask("recall", "昨日の天気")
        rig.arrive(rig.ip._req.lookups[0])
        await rig.take_in()
        rig.ask("search_deferred", "昨日の天気")
        got = [(lk.action, lk.in_flight) for lk in rig.ip._req.lookups]
        await rig.stop()
        return got

    assert asyncio.run(run()) == [("recall", False), ("search_deferred", True)]


def test_one_house_tool_with_two_names_is_asked_once():
    """予定の道具は、調停と主LLM で名前が違う。中身は同じなので、もう 1 度は呼ばない。"""

    async def run():
        rig = Rig()
        rig.ask("family_schedule", "予定を見る")
        rig.arrive(rig.ip._req.lookups[0])
        await rig.take_in()
        rig.ask("get_family_schedule", "予定を見る")
        got = [lk.action for lk in rig.ip._req.lookups]
        await rig.stop()
        return got

    assert asyncio.run(run()) == ["family_schedule"]


def test_a_search_answered_from_memory_is_not_counted_and_not_repeated(monkeypatch):
    """記憶の答えで済ませたネットの調べものは、回数に数えない。先に記憶を引いていても取り違えず、もう 1 度頼めば止まる。"""
    asked = []

    async def known(*_a, **_kw):
        asked.append(1)
        return "晴れと答えた"

    monkeypatch.setattr(event_loop.finals, "recent_answer", known)

    async def run():
        rig = Rig()
        rig.ip._req.trigger_kind = "発話"
        rig.ask("recall", "昨日の天気")
        rig.arrive(rig.ip._req.lookups[0])
        await rig.take_in()
        del rig.ip._run_lookup  # ここからは本物の道
        for _ in range(2):
            rig.ask("search_deferred", "昨日の天気")
            for _ in range(20):
                await asyncio.sleep(0)
            await rig.take_in()
        got = event_loop._searches(rig.ip._req, arrived=False), len(rig.ip._req.lookups)
        await rig.stop()
        return got

    assert asyncio.run(run()) == (0, 2)
    assert len(asked) == 1
