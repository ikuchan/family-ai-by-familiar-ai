"""話しかけない発火の求めでは、耳を聞かないにしない（環-aw 決定ザ・2026-11-15・本人の決定ア）。

safety の発火は人が居ても話しかけないのに、見回しの 14〜23 秒のあいだ耳が聞かないにいて、声を 11 件捨てていた
（11/15 12:34 など）。話しかけない発火（seeking・safety）の求めは、頭は考えているへ移るが、耳は聞いているのまま。
届いた声は捨てず、この求めを打ち切って閉じ、新しい求めとして答える（§3.3・決定ジ・本人の決定イ）。
"""

from __future__ import annotations

import asyncio
import contextlib
from unittest.mock import AsyncMock

import pytest

from familiar_agent.loop.event_loop import InformationProcessing, Trigger

from tests.test_event_loop import _agent


def _opened(axis: str) -> InformationProcessing:
    ip = InformationProcessing(_agent(stream_returns=[]))
    ip._write_origin = AsyncMock(return_value=1)  # type: ignore[method-assign]
    ip._iterate = AsyncMock(return_value="")  # type: ignore[method-assign]
    ip._start_beeps = lambda: None  # type: ignore[method-assign]

    async def go():
        await ip._begin_affect(axis, "促し")
        await ip.close()  # 数える仕事を残さない（状態はそのまま）

    asyncio.run(go())
    return ip


@pytest.mark.parametrize("axis", ["safety", "seeking", "rest"])
def test_a_firing_that_never_speaks_keeps_hearing(axis):
    ip = _opened(axis)
    assert ip._paju().head_state() == "thinking"
    assert not ip._paju().is_deaf()
    assert not ip._deaf_to(Trigger(kind="会話入力", query="パジュ、いま何時？"))


@pytest.mark.parametrize("axis", ["bond"])
def test_a_talking_firing_still_stops_hearing(axis):
    """**反証の側**：話しかける発火は、今までどおり考えているあいだ聞かない。"""
    ip = _opened(axis)
    assert ip._paju().head_state() == "thinking"
    assert ip._paju().is_deaf()


# ── 届いた声で、話しかけない求めを打ち切って答える（決定ジ・2026-11-15・本人の決定イ） ──────────────


def _voice():
    fut = asyncio.get_running_loop().create_future()
    return Trigger(kind="会話入力", query="パジュ、いま何時？", source="voice", future=fut)


def _open_with(kind: str, axis: str, action: str) -> InformationProcessing:
    from familiar_agent.loop.request import Lookup

    ip = InformationProcessing(_agent(stream_returns=[]))
    ip._req.request_id = "req-1"
    ip._req.trigger_kind = kind
    ip._req.fired_axis = axis
    ip._req.lookups = [Lookup(index=1, action=action, query="見回す", generation=0)]
    return ip


@pytest.mark.parametrize("action", ["look", "主LLM"])
def test_words_during_a_quiet_firing_are_taken_at_once(action):
    """カメラや主LLM が飛んでいても、話しかけない求めのあいだの言葉は待たせずに取り出す。"""
    ip = _open_with("情動", "safety", action)

    async def go():
        voice = _voice()
        ip._triggers.put_nowait(voice)
        got = await asyncio.wait_for(ip._take_trigger(), timeout=1.0)
        await ip.close()
        return voice, got

    voice, got = asyncio.run(go())
    assert got is voice
    assert ip._held == []


@pytest.mark.parametrize(("kind", "axis"), [("情動", "bond"), ("機器", "")])
def test_words_during_a_talking_or_device_request_still_wait(kind, axis):
    """**反証の側**：話しかける発火と機器の求めのあいだは、いままでどおり閉じるまで待たせる（決定リ）。"""
    ip = _open_with(kind, axis, "look")

    async def go():
        ip._triggers.put_nowait(_voice())
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(ip._take_trigger(), timeout=0.1)
        await ip.close()

    asyncio.run(go())
    assert [t.query for t in ip._held] == ["パジュ、いま何時？"]


def _drive_once(ip: InformationProcessing, voice_of) -> list:
    """駆動体に言葉を 1 つ渡して回し、答え始めに渡った言葉を返す。"""
    begun: list = []

    async def go():
        voice = voice_of()
        sent = [voice]
        handled = asyncio.Event()

        async def take():
            if sent:
                return sent.pop()
            handled.set()  # 次を取りに来た＝1 つ目は扱い終わった（秒で待つと、機械が重いときに揺れる）
            await asyncio.Event().wait()

        async def begin(trigger):
            # 答え始めた時点の、前の求めの様子も残す
            begun.append(
                (trigger, ip._req.request_id, ip._paju().head_state(), ip._in_flight_count)
            )

        ip._take_trigger = take  # type: ignore[method-assign]
        ip._begin_utterance = begin  # type: ignore[method-assign]
        ip._attach_to_request = AsyncMock()  # type: ignore[method-assign]
        task = asyncio.create_task(ip._drive())
        await asyncio.wait_for(handled.wait(), 10)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        await ip.close()

    asyncio.run(go())
    return begun


def test_the_driver_closes_the_quiet_firing_before_answering():
    """駆動体は、届いた言葉を見回しに添えず、見回しの求めを打ち切って閉じてから新しい求めとして答える。"""
    from familiar_agent.loop.request import Lookup

    ip = _opened("safety")
    ip._req.lookups = [Lookup(index=1, action="look", query="見回す", generation=0)]
    begun = _drive_once(ip, _voice)
    ip._attach_to_request.assert_not_awaited()
    assert [rest for _, *rest in begun] == [[None, "idle", 0]]


def test_a_failed_close_still_answers_the_waiting_caller():
    """打ち切りが落ちても、言葉の待ち手を待たせたままにしない（例外を渡す）。"""
    ip = _open_with("情動", "safety", "look")
    ip.abort_current = AsyncMock(side_effect=RuntimeError("閉じられない"))  # type: ignore[method-assign]
    held: list = []

    def keep():
        voice = _voice()
        held.append(voice)
        return voice

    assert _drive_once(ip, keep) == []
    assert isinstance(held[0].future.exception(), RuntimeError)


def test_closing_the_quiet_firing_tells_the_screen():
    """打ち切って閉じたことを、停止ボタンと同じく画面に知らせる（`_notify_request_state(False)`）。"""
    ip = _open_with("情動", "safety", "look")
    told: list[bool] = []
    ip._notify_request_state = told.append  # type: ignore[method-assign]
    assert len(_drive_once(ip, _voice)) == 1
    assert told == [False]


def test_a_word_nobody_waits_for_does_not_stop_the_quiet_firing():
    """**反証の側**：待ち手がもう居ない言葉（取り消された入力）では、見回しを打ち切らない。"""
    ip = _open_with("情動", "safety", "look")

    def gone():
        voice = _voice()
        voice.future.cancel()
        return voice

    _drive_once(ip, gone)
    assert ip._req.request_id == "req-1"
    assert ip._in_flight_count == 1
    ip._attach_to_request.assert_not_awaited()


# ── 投げた調べものは、反復が戻る前に飛行中になる（出-eq・2026-12-10） ──────────────────────────────


def test_a_dispatched_look_is_in_flight_before_the_step_returns():
    """ふだんのログで、見回りの反復が look を投げた直後に、先回りの知らせ（9 回）と bond の発火（1 回）が取り出されて見回りに
    合流し、頭は見回りのまま耳だけが聞かないへ移っていた（`設計方針_守るべき振る舞いの検証` §4.3）。器を開くのが別の仕事の
    中だったので、反復が戻ってから器が開くまでのあいだ、駆動体は「何も飛んでいない」と見て列の求めを取り出していた。
    器は反復が戻る前に開き、そのあいだに届いた求めは、いままでどおり閉じるまで待たせる。"""
    ip = InformationProcessing(_agent(stream_returns=[]))
    ip._req.request_id = "req-1"
    ip._req.trigger_kind = "情動"
    ip._req.fired_axis = "safety"
    ip._write_version_body = AsyncMock(return_value="v-1")  # type: ignore[method-assign]

    async def slow_look(*_a, **_k):
        await asyncio.sleep(10)  # 見回しの首はまだ動いている

    ip._run_lookup = slow_look  # type: ignore[method-assign]

    async def go():
        ip._start_lookup("", {"direction": "前"}, action="look")
        flying = ip._in_flight_count  # 戻った直後（まだ一度も譲っていない）
        ip._triggers.put_nowait(Trigger(kind="機器", query="調べておいたこと", result="中身"))
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(ip._take_trigger(), timeout=0.1)
        held = [t.kind for t in ip._held]
        await ip.close()
        return flying, held

    flying, held = asyncio.run(go())
    assert flying == 1
    assert held == ["機器"]


def test_the_version_is_queued_before_the_recall_runs():
    """**反証の側**：投げるのを前に出しても、版は想起が走る前に列へ並ぶ（想起が、いま書く版そのものを拾わないように・出-bz-ろ）。"""
    ip = InformationProcessing(_agent(stream_returns=[]))
    ip._req.request_id = "req-1"
    ip._write_version_body = AsyncMock(return_value="v-1")  # type: ignore[method-assign]
    seen = []

    async def look(*_a, **_k):
        seen.append(ip.__dict__.get("_version_tail"))  # 想起は、走り出したときに版の列の末尾を見る

    ip._run_lookup = look  # type: ignore[method-assign]

    async def go():
        ip._start_lookup("", {"query": "x"}, action="recall")
        await asyncio.sleep(0.05)
        await ip.close()

    asyncio.run(go())
    assert seen and seen[0] is not None


# ── 同じ語を投げずに戻した器の完了も、取り込むまで新しい求めを待たせる（出-eq・2026-12-20） ─────────


def _patrol_that_looked() -> InformationProcessing:
    """見回り（話しかけない求め）が look を 1 回投げ終えた装置。首は動かさず、返りは試験が積む。"""
    ip = InformationProcessing(_agent(stream_returns=[]))
    ip._req.request_id = "req-1"
    ip._req.trigger_kind = "情動"
    ip._req.fired_axis = "safety"
    ip._write_version_body = AsyncMock(return_value="v-1")  # type: ignore[method-assign]
    ip._run_lookup = AsyncMock()  # type: ignore[method-assign]
    return ip


async def _look_returns_then_is_asked_again(ip: InformationProcessing):
    """look が返って取り込まれたあと、調停が同じ向きをもう一度選ぶ（投げずに前の器を戻し、完了だけを積む）。"""
    ip._start_lookup("", {"direction": "前"}, action="look")
    lk = ip._req.lookups[0]
    ip._drained_completions.append(
        Trigger(kind="完了", query=lk.query, result="見えた", intent_id=lk.intent_id, index=1)
    )
    assert (await ip._intake())[0] == 1
    ip._start_lookup("", {"direction": "前"}, action="look")  # すでに調べた語
    return lk


def _notice() -> Trigger:
    return Trigger(kind="機器", query="調べておいたこと", result="中身")


@pytest.mark.parametrize("waiting", ["保留箱で待っていた", "いま列に届いた"])
def test_a_look_asked_again_is_taken_in_before_a_notice_opens(waiting):
    """12/20 13:01:56 に、見回りの 3 回目の反復が 1 回目と同じ向きの look を選んだ。同じ語は投げずに前の器を台帳へ戻し、完了だけを
    積む。前の器は結果を持ったままで飛行中に数わらないので、駆動体は「何も飛んでいない」と見て、保留箱で待っていた先回りの
    知らせを取り出した。知らせは見回りを閉じずに開き（頭は見回りのまま耳だけが聞かないへ移った）、戻した器を台帳から外し、
    積んだ完了は「対応する意図が無い完了」として捨てられた。戻した器の完了が受け箱にあるあいだは、取り込む反復を先に回す。"""
    ip = _patrol_that_looked()

    async def go():
        lk = await _look_returns_then_is_asked_again(ip)
        if waiting == "保留箱で待っていた":
            ip._held.append(_notice())  # 2 回目の look が飛んでいるあいだに届いて、待たされていた
        else:
            ip._triggers.put_nowait(_notice())
        got = await asyncio.wait_for(ip._take_trigger(), timeout=1.0)
        held = [t.kind for t in ip._held]
        still_open = ip._ledger.get(lk.intent_id) is lk
        taken, _ = await ip._intake()
        # **反証の側**：取り込んだあとは待たせない。知らせは次に取り出される（保留箱に詰まらない）。
        after = await asyncio.wait_for(ip._take_trigger(), timeout=1.0) if got is None else None
        await ip.close()
        return got, held, still_open, taken, after

    got, held, still_open, taken, after = asyncio.run(go())
    assert got is None  # 取り込む反復が先（知らせが先に出てこない）
    assert held == ["機器"]
    assert still_open and taken == 1  # 戻した器は台帳に残り、完了は捨てられずに取り込まれる
    assert after is not None and after.kind == "機器"


def test_the_patrol_takes_its_look_in_before_the_notice_opens_in_the_driver():
    """駆動体を通して見る。最初に回る反復は見回りのもので、戻した器はまだ台帳にある。知らせの求めはそのあとに開く。"""
    ip = _patrol_that_looked()
    ip._write_origin = AsyncMock(return_value=1)  # type: ignore[method-assign]
    ip._start_beeps = lambda: None  # type: ignore[method-assign]
    steps: list = []

    async def go():
        lk = await _look_returns_then_is_asked_again(ip)
        ip._held.append(_notice())

        async def step():
            steps.append((ip._req.trigger_kind, ip._ledger.get(lk.intent_id) is lk))
            await ip._intake()
            return ""

        ip._iterate = step  # type: ignore[method-assign]
        task = asyncio.create_task(ip._drive())
        await asyncio.sleep(0.05)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        await ip.close()

    asyncio.run(go())
    assert steps[0] == ("情動", True)
    assert [kind for kind, _ in steps] == ["情動", "機器"]


def test_a_completion_without_an_intent_does_not_hold_a_notice():
    """**反証の側**：意図の無い完了（閉じた後に遅れて届いたもの）は、待たせる理由にならない。知らせは、いままでどおり取り出す。"""
    ip = _patrol_that_looked()

    async def go():
        ip._triggers.put_nowait(
            Trigger(kind="完了", query="前を見る", result="遅れて届いた", intent_id="gone", index=1)
        )
        ip._triggers.put_nowait(_notice())
        got = await asyncio.wait_for(ip._take_trigger(), timeout=1.0)
        await ip.close()
        return got

    got = asyncio.run(go())
    assert got is not None and got.kind == "機器"


def test_words_still_come_out_while_a_look_asked_again_returns():
    """戻した器の完了を待つあいだに届いた言葉は、話しかけない求めでは、いままでどおりすぐ取り出す（決定ジ・**反証の側**）。
    この直しは保留箱と新しい求めだけを待たせ、言葉の扱いは変えない（機器の求めの言葉に同じ穴が残るのは、課題8 の出-eq）。"""
    taken_at_once = True
    ip = _patrol_that_looked()
    ip._req.trigger_kind, ip._req.fired_axis = "情動", "safety"

    async def go():
        await _look_returns_then_is_asked_again(ip)
        voice = _voice()
        ip._triggers.put_nowait(voice)
        got = await asyncio.wait_for(ip._take_trigger(), timeout=1.0)
        await ip.close()
        return voice, got

    voice, got = asyncio.run(go())
    assert (got is voice) if taken_at_once else (got is None and ip._held == [voice])


def test_the_events_of_a_patrol_that_looks_the_same_way_twice_keep_the_laws(monkeypatch, caplog):
    """本物の反復で回し、ログに残った状態図の事象の列を、ふだんのログと同じ law に当てる（`scripts/check_state_log.py` の見方）。

    見回りが同じ向きを選び続け、1 回目の首が動いているあいだに先回りの知らせが届く。知らせの求めは、見回りが閉じてから開く。"""
    import logging
    import re

    from familiar_agent.loop import iteration
    from familiar_agent.loop.arbiter import Decision as ArbiterDecision

    from tests.test_laws_of_the_state_chart import _check

    monkeypatch.setattr(
        iteration, "max_chain_now", lambda req, base, returned: 4
    )  # 見回りの上限は 4 回（12/20 と同じ）
    ip = _patrol_that_looked()
    ip._req.request_id = None  # 求めは駆動体が開く
    ip._write_origin = AsyncMock(return_value=1)  # type: ignore[method-assign]
    ip._start_beeps = lambda: None  # type: ignore[method-assign]
    kinds: list[str] = []

    async def decide(**_k):
        kinds.append(ip._req.trigger_kind)
        if ip._req.trigger_kind == "情動":  # 見回りは、いつも同じ向きをもう一度見ると決める
            return ArbiterDecision(
                branch="action", action="look", query="首を向ける", tool_input={"direction": "前"}
            )
        return ArbiterDecision(branch="light", text="")  # 知らせは黙って閉じる

    async def look(action, tool_input, query, intent_id, index, **_k):
        ip._triggers.put_nowait(_notice())  # 首が動いているあいだに、先回りの知らせが届く
        await asyncio.sleep(0.01)
        ip._triggers.put_nowait(
            Trigger(kind="完了", query=query, result="見えた", intent_id=intent_id, index=index)
        )

    ip._decide = decide  # type: ignore[method-assign]
    ip._run_lookup = look  # type: ignore[method-assign]

    def sent() -> "list[str]":
        """ログの「状態図 <事象> で移った」の行の事象（道具と同じ読み方。動いた領域の数だけ行が出る）。"""
        lines = (r.getMessage() for r in caplog.records if r.name.endswith("paju_state"))
        return [m.group(1) for m in map(re.compile(r"状態図 ([a-z_]+) で移った").match, lines) if m]

    async def go():
        ip._triggers.put_nowait(Trigger(kind="情動", query="safety", result="促し"))
        task = asyncio.create_task(ip._drive())
        for _ in range(400):
            if len(kinds) >= 5 and sent()[-1:] == ["request_closed"]:
                break
            await asyncio.sleep(0.005)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        await ip.close()

    with caplog.at_level(logging.INFO, logger="familiar_agent.loop.paju_state"):
        asyncio.run(go())
    events = sent()
    marks = ("quiet_request_opened", "request_opened", "request_closed")
    opened = [e for n, e in enumerate(events) if e in marks and events[n - 1 : n] != [e]]
    assert _check(events, real=True) is None  # 12/20 は「耳が聞かない（頭は thinking）」が破れた
    assert opened == ["quiet_request_opened", "request_closed", "request_opened", "request_closed"]
    # 見回りは 2 回目と 3 回目で同じ向きを選び（投げずに前の器を戻す）、4 回目の上限で閉じる。知らせはそのあと。
    assert kinds == ["情動", "情動", "情動", "情動", "機器"]
