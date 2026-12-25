"""主LLM の返りの受け方が、設計文書の約束を守るか（出-eo 第 31 段・`設計方針_守るべき振る舞いの検証` §4.34）。

law は `設計方針_主LLMを投げっぱなしにする` から起こす。本物の `InformationProcessing` の反復を回し、偽物にするのは主LLM、
調停の答え、発話前の検査、Jev、軽量LLM、声、O だけ。検査に止まる文は「違反」で始まる文とする。

範囲の外：言い足しで考え直すかの Jev の判定、ネットの調べもの（§4.32、§4.33）、時間切れの答えの中身、検査の中身。
"""

from __future__ import annotations

import asyncio
import itertools
from unittest.mock import AsyncMock

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from familiar_agent.backends import ToolCall
from familiar_agent.backends.types import TurnResult
from familiar_agent.core import jev_judges
from familiar_agent.loop import event_loop
from familiar_agent.loop.event_loop import ArbiterDecision
from familiar_agent.loop.event_loop import (
    CHECK_FAILED_WORDS,
    LOOK_AGAIN_TEXT,
    InformationProcessing,
    Trigger,
)
from familiar_agent.loop.generator import SILENCE_MARK

from tests.test_event_loop import _agent

LAWFUL = settings(max_examples=150, deadline=None, derandomize=True, database=None)
ROUNDS, RETRIES = 5, 2
#: うまくいかなかった説明（軽量LLM は空を返すので決まった一言）と、もう一度調べてよいかの問い。
EXPLAINED = CHECK_FAILED_WORDS + LOOK_AGAIN_TEXT
TIMED_OUT = "時間切れの答え"
KINDS = (
    "話す", "違反を話す", "調べる", "話して調べる", "文だけ", "空", "空のsay", "黙る印", "sayで黙る印", "時間切れ", "例外",
)  # fmt: skip
RETURN = st.sampled_from(KINDS + ("違反を話す", "違反を話す", "調べる", "調べる"))
_calls = itertools.count(1)


def _say(text: str) -> ToolCall:
    return ToolCall(f"t{next(_calls)}", "say", {"text": text})


def _returned(kind: str, n: int) -> TurnResult:
    """主LLM の `n` 回目の返り。文に `n` を入れ、どの返りの文が声になったかを見分ける。"""
    recall = ToolCall(f"t{next(_calls)}", "recall", {"query": f"語{n}"})
    calls, text = {
        "話す": ([_say(f"答え{n}")], ""),
        "違反を話す": ([_say(f"違反{n}")], ""),
        "調べる": ([recall], ""),
        "話して調べる": ([_say(f"途中{n}"), recall], ""),
        "文だけ": ([], f"地の文{n}"),
        "空": ([], ""),
        "空のsay": ([_say("")], ""),
        "黙る印": ([], SILENCE_MARK),
        "sayで黙る印": ([_say(SILENCE_MARK)], ""),
    }[kind]
    return TurnResult("tool_use" if calls else "end_turn", text, calls)


class Rig:
    """`kinds` の順に主LLM が返る。使い切ったら最後の返り方を続ける（同じことを言い続ける主LLM）。"""

    def __init__(self, kinds: "list[str]", *, bare_is_reply: bool = False) -> None:
        self.kinds, self.bare = kinds, bare_is_reply
        self.said: "list[str]" = []
        self.shown: "list[str]" = []
        self.closed: "list[str]" = []
        self.thrown: "list[tuple[bool, bool]]" = []  # (決める反復からか, 絞ったか)
        self.decides = self.n = self.fresh = 0
        self.held: "list[Trigger]" = []  # 閉じるときに待たせてあった言葉
        a = _agent(stream_returns=[], max_iters=2)
        ids = itertools.count(1)
        a._memory.save_async_with_id = AsyncMock(
            side_effect=lambda *_a, **_k: (f"obs{next(ids)}", True)
        )
        a.config.speech_check_max_retries = RETRIES
        a.config.max_thinking_rounds = ROUNDS
        a.config.timeout_answer_wait_sec = 5.0
        a.backend.stream_turn = self._stream
        self.ip = ip = InformationProcessing(a)
        ip._to_state = AsyncMock()
        ip._decide = self._decide
        ip._recall_at = AsyncMock(side_effect=lambda _d, ws, **_kw: ws)
        ip._apply_requests = AsyncMock(side_effect=lambda d, **_kw: d)
        ip._judge_companion = AsyncMock(return_value=None)
        ip._speech_check_violation = AsyncMock(
            side_effect=lambda text, *_a, **_k: (
                ("決まりに反する", None) if text.startswith("違反") else (None, None)
            )
        )
        ip._write_timeout_answer = AsyncMock(return_value=TIMED_OUT)
        a._utility_backend.complete = AsyncMock(return_value="")  # 説明は決まった一言になる
        ip._speak, ip._emit = self._speak, self.shown.append
        finish, dispatch = ip._finish, ip._dispatch_main_llm

        async def closing(text, memories, outcome, **kw):
            self.closed.append(outcome)
            self.held = list(self.ip._held)
            await finish(text, memories, outcome, **kw)

        def throwing(**kw):
            fresh = not kw.get("retries") and not kw.get("say_asked")
            self.thrown.append((fresh, kw["capped"]))
            self.fresh += fresh
            dispatch(**kw)

        ip._finish, ip._dispatch_main_llm = closing, throwing

    async def _stream(self, **_kw):
        self.n += 1
        kind = self.kinds[min(self.n, len(self.kinds)) - 1]
        if kind == "時間切れ":
            raise asyncio.TimeoutError
        if kind == "例外":
            raise RuntimeError("落ちた")
        return _returned(kind, self.n), None

    async def _decide(self, **_kw):
        self.decides += 1
        return ArbiterDecision(branch="full", effort="low")

    async def _speak(self, text, **_kw):
        if not text:
            return "", "沈黙"
        self.said.append(text)
        return text, "発話"

    def begin(self, words: str = "教えて") -> None:
        req = self.ip._req
        req.request_id, req.trigger_kind, req.source = "起点", "発話", "voice"
        req.utterance = req.cue = req.request_text = words

    async def turn(self) -> None:
        """駆動体の 1 周ぶん。届いた完了を箱へ移し、意図の無いものを捨てて、反復を 1 回起こす。"""
        ip = self.ip
        for _ in range(400):
            await asyncio.sleep(0)
            if not ip._triggers.empty():
                break
        while not ip._triggers.empty():
            ip._drained_completions.append(ip._triggers.get_nowait())
        if not ip._drop_orphan_completions() and ip._drained_completions:
            await ip._iterate()

    async def run(self) -> None:
        self.begin()
        await self.ip._iterate()
        for _ in range(4 * (ROUNDS + RETRIES + 1)):
            if self.ip._req.request_id is None:
                return
            await self.turn()

    async def stop(self) -> None:
        for t in list(self.ip._background_tasks):
            t.cancel()
        await self.ip.close()


def _play(rig: Rig) -> Rig:
    async def bare(*_a, **_kw):
        return rig.bare

    async def go():
        try:
            await rig.run()
        finally:
            await rig.stop()

    before, jev_judges.judge_bare_reply = jev_judges.judge_bare_reply, bare
    try:
        asyncio.run(go())
    finally:
        jev_judges.judge_bare_reply = before
    return rig


@LAWFUL
@given(kinds=st.lists(RETURN, min_size=1, max_size=9), bare=st.booleans())
@example(kinds=["調べる"], bare=False)
@example(kinds=["違反を話す"], bare=False)
@example(kinds=["違反を話す", "空のsay"], bare=False)
@example(kinds=["違反を話す", "sayで黙る印"], bare=False)
@example(kinds=["文だけ", "sayで黙る印"], bare=True)
@example(kinds=["調べる", "調べる", "調べる", "調べる", "違反を話す"], bare=False)
def test_however_the_main_llm_returns_the_request_closes_once(kinds, bare):
    """どう返っても、求めは 1 度だけ閉じ、答えは多くて 1 つ。呼ぶ回数にも終わりがある。"""
    rig = _play(Rig(kinds, bare_is_reply=bare))
    assert rig.ip._req.request_id is None and len(rig.closed) == 1
    assert len(rig.said) <= 1
    assert rig.fresh <= ROUNDS and rig.n <= ROUNDS + RETRIES + 1
    # 決める反復だけが調停を回し、出す反復は主LLM の決定をそのまま実行する
    assert rig.decides == rig.fresh
    for i, (fresh, capped) in enumerate(rig.thrown, 1):
        # 主LLM の返りで反復の数が 0 へ戻るので、絞るのは考えた回数が上限に達したときだけ
        assert not fresh or capped == (i >= ROUNDS)
    for text in rig.said:
        # 声になるのは、検査を通った say、時間切れの答え、うまくいかなかった説明だけ。調べものと一緒の say は、もう調べない
        # 上限の回だけ答えになる
        last = text.startswith("途中") and rig.thrown[int(text[2:]) - 1][1]
        assert text.startswith("答え") or last or text in (TIMED_OUT, EXPLAINED)
    if kinds[min(rig.n, len(kinds)) - 1] == "時間切れ":
        assert rig.said, "主LLM が時間切れなのに黙って閉じた"
    # 止められた答えと黙る印は、画面にも出さない
    assert not [s for s in rig.shown if "違反" in s or SILENCE_MARK in s]


@LAWFUL
@given(before=st.integers(0, 3), after=st.lists(RETURN, min_size=1, max_size=4))
@example(before=0, after=["空のsay"])
@example(before=0, after=["sayで黙る印"])
def test_an_answer_that_was_stopped_always_ends_in_words(before, after):
    """検査が答えを止めたら、直した答えか、うまくいかなかった説明が必ず声になる（黙って終わらない）。"""
    if after[0] in ("調べる", "話して調べる"):
        return  # 言い直しが調べ直しを選んだら、新しい一巡になる（上の law が見る）
    rig = _play(Rig(["調べる"] * before + ["違反を話す"] + after))
    if after[:2] == ["違反を話す", "調べる"] or after[:2] == ["違反を話す", "話して調べる"]:
        return
    assert len(rig.said) == 1


@LAWFUL
@given(
    late=st.sampled_from(("話す", "違反を話す", "調べる", "文だけ", "黙る印")),
    now=st.sampled_from(("話す", "調べる")),
    first=st.booleans(),
)
def test_an_answer_of_a_closed_request_does_nothing(late, now, first):
    """閉じた求めの主LLM の返りが、次の求めの言葉や返りと同時に届いても、次の求めは自分の返りだけで答える。"""

    async def go() -> Rig:
        rig = Rig([now, "話す"])
        ip = rig.ip
        rig.begin("前の頼み")
        rig.kinds = [late]
        held: "list[Trigger]" = []
        await ip._iterate()
        for _ in range(400):
            await asyncio.sleep(0)
            if not ip._triggers.empty():
                break
        held.append(ip._triggers.get_nowait())
        await ip._finish("", [], "沈黙")
        rig.closed.clear()
        rig.kinds, rig.n, rig.decides, rig.fresh = [now, "話す"], 0, 0, 0
        rig.begin("次の頼み")
        ip._drained_completions.extend(held)
        if first:
            await ip._iterate()  # 言葉を受けた反復（駆動体は、この道では先に捨てない）
        else:
            ip._drained_completions.clear()
            await ip._iterate()
            ip._triggers.put_nowait(held[0])
        for _ in range(20):
            if ip._req.request_id is None:
                break
            await rig.turn()
        await rig.stop()
        return rig

    rig = asyncio.run(go())
    assert rig.decides >= 1, "次の求めを考えずに、前の返りを実行した"
    assert rig.said == [f"答え{rig.n}"] and len(rig.closed) == 1


NO_REWORD = ("空", "空のsay", "黙る印", "sayで黙る印", "文だけ", "時間切れ", "違反を話す")


@pytest.mark.parametrize("axis", ["bond", "safety", "seeking"])
@pytest.mark.parametrize("last", NO_REWORD)
def test_a_remark_nobody_asked_for_ends_quietly_when_it_was_stopped(axis, last, monkeypatch):
    """情動から始まった求めで、言おうとしたことが検査に止まったら、謝らずに閉じ、記憶にも残さない（誰にも聞かれていない）。

    話しかけたい気持ち（bond）なら、言えなかった 1 回を数えず、次までの間隔を延ばさない（2026-12-25 本人「はい」）。
    """
    taken: "list[str]" = []
    monkeypatch.setattr("familiar_agent.drive_register.take_back_firing", taken.append)
    rig = Rig(["違反を話す", last])
    begin = rig.begin

    def drive() -> None:
        begin("いま湧いたこと")
        rig.ip._req.trigger_kind, rig.ip._req.fired_axis, rig.ip._req.utterance = "情動", axis, ""

    rig.begin = drive
    _play(rig)
    assert rig.said == [] and rig.closed == ["沈黙"]
    kept = [str(c) for c in rig.ip._agent._memory.save_async_with_id.call_args_list]
    assert not [c for c in kept if "考えたが言わなかった" in c or "言いたかった" in c]
    assert taken == (["bond"] if axis == "bond" else [])


@pytest.mark.parametrize(
    "kind,kinds", [("情動", ["話す"]), ("情動", ["黙る印"]), ("発話", ["違反を話す", "空"])]
)
def test_only_a_remark_that_could_not_be_said_is_not_counted(kind, kinds, monkeypatch):
    """話せた・自分で黙ると選んだ・家族に聞かれた求めでは、発火の数を戻さない。"""
    taken: "list[str]" = []
    monkeypatch.setattr("familiar_agent.drive_register.take_back_firing", taken.append)
    rig = Rig(kinds)
    begin = rig.begin

    def drive() -> None:
        begin("いま湧いたこと")
        if kind == "情動":
            rig.ip._req.trigger_kind, rig.ip._req.fired_axis = "情動", "bond"

    rig.begin = drive
    _play(rig)
    assert len(rig.closed) == 1 and taken == []


def test_a_remark_said_on_the_way_is_counted(monkeypatch):
    """調べながら話したひとことが声になっていれば、最後の答えが止まっても、話しかけた 1 回として数える。"""
    taken: "list[str]" = []
    monkeypatch.setattr("familiar_agent.drive_register.take_back_firing", taken.append)
    rig = Rig(["違反を話す", "空"])
    begin = rig.begin

    def drive() -> None:
        begin("いま湧いたこと")
        req = rig.ip._req
        req.trigger_kind, req.fired_axis = "情動", "bond"
        req.said_on_the_way = ["ちょっと調べるね"]

    rig.begin = drive
    _play(rig)
    assert rig.closed == ["沈黙"] and taken == []


def test_the_request_closes_even_if_the_count_cannot_be_taken_back(monkeypatch):
    """数を戻せなくても（DB の失敗）、求めは静かに閉じる。"""

    def broken(_axis):
        raise RuntimeError("DB")

    monkeypatch.setattr("familiar_agent.drive_register.take_back_firing", broken)
    rig = Rig(["違反を話す", "空"])
    begin = rig.begin

    def drive() -> None:
        begin("いま湧いたこと")
        rig.ip._req.trigger_kind, rig.ip._req.fired_axis = "情動", "bond"

    rig.begin = drive
    _play(rig)
    assert rig.said == [] and rig.closed == ["沈黙"]


@pytest.mark.parametrize("last", ["空", "空のsay", "黙る印", "sayで黙る印", "文だけ"])
def test_words_added_while_rewording_wait_for_the_explanation(last):
    """言い直しを待つあいだに家族が言い足し、言い直しに言葉が無ければ、先に説明を話す。言い足しは次の求めのために残る。"""
    rig = Rig(["違反を話す", last])
    stream, ip = rig.ip._agent.backend.stream_turn, rig.ip
    more = Trigger(kind="会話入力", query="やっぱり明日のほう", source="voice")

    async def adding(**kw):
        if rig.n == 1:
            ip._held.append(more)
        return await stream(**kw)

    ip._agent.backend.stream_turn = adding
    _play(rig)
    assert rig.said == [CHECK_FAILED_WORDS] and rig.held == [more]


def test_every_tool_she_is_given_is_picked_up_when_she_calls_it():
    """主LLM に渡す道具は、say のほかは全部、返りから調べものとして拾う（拾わないと、呼んだのに黙って閉じる）。"""
    assert set(event_loop._FULL_ACTIONS) - {"say"} <= set(event_loop._LOOKUP_ACTIONS)
