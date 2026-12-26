"""パジュの状態図の、重なりと境目の振る舞い（`設計方針_パジュの状態`・出-ep 第 5 段）。

本物のコードにわざと間違いを入れて（変異）、どの試験も気づかなかった所を集めた。多くは、事象を送っているあいだや
順番を待つあいだに、別の事象が届く場面である。
"""

from __future__ import annotations

import asyncio
import logging
import time

import pytest

from familiar_agent.core.confirm_state import PendingConfirm
from familiar_agent.core.wake_window import WAKE_WINDOW_SEC
from familiar_agent.loop.paju_state import EAR_MUSIC, HOLD_CAP_SEC, PajuState, song_of
from familiar_agent.silence_state import SilenceRequest

LOGGER = "familiar_agent.loop.paju_state"


def _ids(sm: PajuState) -> set[str]:
    return {s.id for s in sm.configuration}


def _run(go, **kw) -> None:
    async def run():
        sm = PajuState(**kw)
        await sm.start()
        try:
            await go(sm)
        finally:
            sm.end_timers()
            sm.end_counting()

    asyncio.run(asyncio.wait_for(run(), timeout=5.0))


async def _until(true, sec: float = 3.0) -> None:
    """条件が成り立つまで待つ（混んだ機械でも揺れないように、短く何度も見る）。"""
    end = time.monotonic() + sec
    while not true() and time.monotonic() < end:
        await asyncio.sleep(0.01)
    assert true()


def _sent(sm: PajuState, *, broken: str = "") -> list[str]:
    """送った事象を覚える。`broken` の事象は、送るときに落とす。"""
    real = sm._fire
    sent: list[str] = []

    async def fire(event: str, **data) -> None:
        sent.append(event)
        if event == broken:
            raise RuntimeError("移りを落とす")
        await real(event, **data)

    sm._fire = fire  # type: ignore[method-assign]
    return sent


def _while_sending(sm: PajuState, event: str, late) -> list:
    """`event` を送っている最中に、`late` を 1 回だけ始める。"""
    real = sm._fire
    tasks: list = []

    async def fire(e: str, **data) -> None:
        if e == event and not tasks:
            tasks.append(asyncio.ensure_future(late()))
            await asyncio.sleep(0)
            await asyncio.sleep(0)
        await real(e, **data)

    sm._fire = fire  # type: ignore[method-assign]
    return tasks


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


def _counting(task) -> bool:
    """時間を数える仕事が動いているか。"""
    return task is not None and not task.done()


def _req(left: float, person: str = "パパ") -> SilenceRequest:
    return SilenceRequest(person=person, until=time.time() + left, reason="")


def _pc() -> PendingConfirm:
    return PendingConfirm(
        action="set_timer",
        tool_input={"after_minutes": 3},
        asked_at=time.time(),
        text="3 分のタイマーでいい？",
        what="3 分のタイマー",
    )


def _almost(left: float) -> float:
    """あと `left` 秒で切れる窓（仮の呼びかけ）の、届いた時刻。"""
    return time.monotonic() - WAKE_WINDOW_SEC + left


# ---- 黙っている ----


def test_a_longer_silence_asked_while_the_lapse_waits_its_turn_is_kept():
    """期限が来て順番を待つあいだに「もう 10 分黙って」が届いたら、解かずに新しい期限まで黙る。"""

    async def go(sm):
        await sm.hush_with(_req(0.05))
        sent = _sent(sm)
        async with sm._turn():
            await asyncio.sleep(0.15)  # 期限が過ぎた。数える仕事は順番を待っている
            longer = _req(600)
            sm.silence = longer
        await asyncio.sleep(0.05)
        assert sm.silence_request() is longer
        assert sm.is_silent() and "silence_ended" not in sent
        assert sm._silence_task is not None and not sm._silence_task.done()

    _run(go)


def test_a_short_extension_while_the_lapse_waits_its_turn_still_lapses():
    """順番を待つあいだに 1 秒より短く延ばされても、その期限まで待ってから解く。"""

    async def go(sm):
        await sm.hush_with(_req(0.05))
        async with sm._turn():
            await asyncio.sleep(0.15)
            sm.silence = _req(0.4)
        await asyncio.sleep(0.05)
        assert sm.is_silent()
        await _until(lambda: not sm.is_silent())
        assert sm.silence_request() is None

    _run(go)


def test_a_silence_asked_while_the_lapse_is_sent_goes_back_to_silent():
    """黙るのが解けたことを送っている最中に「黙って」が届いたら、黙っているへ戻り、期限も数える。"""

    async def go(sm):
        new = _req(600)
        late = _while_sending(sm, "silence_ended", lambda: sm.hush_with(new))
        await sm.hush_with(_req(0.05))
        await _until(lambda: bool(late))
        await asyncio.gather(*late)
        await _until(lambda: sm.is_silent() and _counting(sm._silence_task))
        assert sm.silence_request() is new

    _run(go)


def test_a_silence_placed_while_the_lapse_is_sent_is_not_lost():
    """送っている最中に依頼のデータだけが置かれても（置いた口が順番を待つ前）、数える仕事が黙っているへ戻す。"""

    async def go(sm):
        async def place():
            sm.silence = _req(600)

        late = _while_sending(sm, "silence_ended", place)
        await sm.hush_with(_req(0.05))
        await _until(lambda: not sm._silence_sending and sm.is_silent() and bool(late))
        await _until(lambda: _counting(sm._silence_task))

    _run(go)


def test_the_silence_can_lapse_twice():
    """1 度解けたあとの「黙って」も、期限で解ける（送っている印を残さない）。"""

    async def go(sm):
        for _ in range(2):
            await sm.hush_with(_req(0.05))
            assert sm.is_silent()
            await _until(lambda: not sm.is_silent())
            await _until(lambda: sm._silence_task is None)

    _run(go)


def test_stopping_while_the_silence_lapse_is_sent_finishes_it():
    """解けたことを送っている最中に数える仕事を止めても、送り終える（黙ったまま残らない）。"""

    async def go(sm):
        async def stop():
            sm._stop_silence_task()

        late = _while_sending(sm, "silence_ended", stop)
        await sm.hush_with(_req(0.05))
        await _until(lambda: bool(late))
        await _until(lambda: not sm.is_silent())

    _run(go)


def test_no_silence_is_counted_after_the_timers_are_ended():
    async def go(sm):
        sm.end_timers()
        await sm.hush_with(_req(600))
        assert sm.is_silent() and sm._silence_task is None

    _run(go)


def test_a_silence_placed_while_sending_after_the_timers_ended_is_left_alone():
    """ループを閉じたあとは、送り終えても黙っているへ戻さない（新しい仕事を立てない）。"""

    async def go(sm):
        async def close():
            sm.end_timers()
            sm.silence = _req(600)

        late = _while_sending(sm, "silence_ended", close)
        await sm.hush_with(_req(0.05))
        await _until(lambda: bool(late) and not sm.is_silent())
        await asyncio.sleep(0.05)
        assert not sm.is_silent() and sm._silence_task is None

    _run(go)


def test_settling_an_already_silent_mouth_sends_nothing():
    """もう黙っているときの新しい「黙って」は、移りの無い事象を送らない。"""

    async def go(sm):
        await sm.hush_with(_req(600))
        sent = _sent(sm)
        await sm.hush_with(_req(900))
        assert sent == [] and sm.is_silent()

    _run(go)


# ---- 仮の呼びかけ ----


def test_a_call_while_the_tentative_lapse_waits_its_turn_is_kept():
    """切れて順番を待つあいだに新しく呼ばれたら、切らずに、その 10 秒を待つ。"""

    async def go(sm):
        await sm.call_tentatively(_almost(0.05))
        sent = _sent(sm)
        async with sm._turn():
            await asyncio.sleep(0.15)
            sm.tentative_at = time.monotonic()
        await asyncio.sleep(0.05)
        assert "tentative" in _ids(sm) and "tentative_lapsed" not in sent
        assert sm._tentative_task is not None and not sm._tentative_task.done()

    _run(go)


def test_a_call_placed_while_the_tentative_lapse_is_sent_goes_back():
    """送っている最中に届いた時刻だけが置かれても、数える仕事が仮の呼びかけへ戻して数え直す。"""

    async def go(sm):
        async def place():
            sm.tentative_at = time.monotonic()

        late = _while_sending(sm, "tentative_lapsed", place)
        await sm.call_tentatively(_almost(0.05))
        await _until(lambda: bool(late))
        await _until(lambda: "shut" in _ids(sm) or not sm._tentative_sending)
        await _until(lambda: "tentative" in _ids(sm) and _counting(sm._tentative_task))

    _run(go)


def test_a_call_placed_after_the_timers_ended_is_left_alone():
    async def go(sm):
        async def close():
            sm.end_timers()
            sm.tentative_at = time.monotonic()

        late = _while_sending(sm, "tentative_lapsed", close)
        await sm.call_tentatively(_almost(0.05))
        await _until(lambda: bool(late) and "shut" in _ids(sm))
        await asyncio.sleep(0.05)
        assert "shut" in _ids(sm) and sm._tentative_task is None

    _run(go)


def test_the_owner_is_told_once_when_a_tentative_call_lapses():
    """仮の呼びかけが切れたら、窓の持ち主を 1 回だけ知らせる。"""
    told: list = []

    async def go(sm):
        await sm.call_tentatively(_almost(0.05))
        told.clear()
        await _until(lambda: "shut" in _ids(sm) and sm._tentative_task is None)
        assert told == [None]

    _run(go, on_window_owner=told.append)


def test_the_owner_is_told_once_even_when_the_tentative_lapse_fails():
    """切れたことを送れなくても、持ち主は 1 回知らせる（知らせたあとに落ちたときは、2 回知らせない）。"""
    told: list = []

    async def go(sm):
        await sm.call_tentatively(_almost(0.05))
        told.clear()
        _sent(sm, broken="tentative_lapsed")
        await _until(lambda: sm._tentative_task is None)
        assert told == [None]

    _run(go, on_window_owner=told.append)


def test_a_failure_after_telling_the_owner_does_not_tell_again():
    told: list = []

    async def go(sm):
        async def place():
            sm.tentative_at = time.monotonic()

        async def broken():
            raise RuntimeError("戻せない")

        late = _while_sending(sm, "tentative_lapsed", place)
        await sm.call_tentatively(_almost(0.05))
        told.clear()
        sm._to_tentative = broken
        await _until(lambda: bool(late) and "shut" in _ids(sm))
        await asyncio.sleep(0.05)
        assert told == [None]

    _run(go, on_window_owner=told.append)


# ---- 窓 ----


def test_a_window_extended_while_the_lapse_waits_its_turn_stays_open():
    """窓が切れて順番を待つあいだに延ばされたら、閉じずに、新しい時刻まで開けておく。"""

    async def go(sm):
        await sm.open_window(_almost(0.05))
        sent = _sent(sm)
        async with sm._turn():
            await asyncio.sleep(0.15)
            sm.wake.until = time.monotonic() + 0.4  # 1 秒より短い延びでも待つ
        await asyncio.sleep(0.05)
        assert "open" in _ids(sm) and "window_lapsed" not in sent
        await _until(lambda: "shut" in _ids(sm))

    _run(go)


def test_stopping_while_the_window_lapse_is_sent_finishes_it():
    async def go(sm):
        async def stop():
            sm._stop_window_task()

        late = _while_sending(sm, "window_lapsed", stop)
        await sm.open_window(_almost(0.05))
        await _until(lambda: bool(late))
        await _until(lambda: "shut" in _ids(sm))

    _run(go)


def test_reopening_an_open_window_sends_nothing_and_keeps_its_counter():
    """開いている窓を開け直しても、移りの無い事象を送らず、数える仕事も立て直さない（切れる時刻は読み直す）。"""

    async def go(sm):
        await sm.open_window(time.monotonic())
        await asyncio.sleep(0)
        task = sm._window_task
        sent = _sent(sm)
        await sm.open_window(time.monotonic())
        assert sent == [] and sm._window_task is task and not task.done()

    _run(go)


def test_a_window_lapses_quietly_when_nobody_called(caplog):
    """仮の呼びかけが 1 度も無いまま窓が切れても、警告を出さずに閉じる。"""

    async def go(sm):
        assert sm.tentative_since() is None
        await sm.open_window(_almost(0.05))
        await _until(lambda: "shut" in _ids(sm) and sm._window_task is None)
        assert not _warnings(caplog)

    _run(go)


def test_resuming_continues_the_same_talk():
    """話し終わりに開け直した窓は、同じ会話の続き（番号を変えない）。ふつうに開けた窓は、新しい会話。"""

    async def go(sm):
        now = time.monotonic()
        await sm.open_window(now - 100)
        first = sm.wake.session
        await sm.open_window(now - 50, resume=True)
        assert sm.wake.session == first
        await sm.open_window(now)
        assert sm.wake.session == first + 1

    _run(go)


def test_a_device_window_is_opened_and_extended_by_its_own_mouth():
    """端末が開けた窓の持ち主は端末で、延ばせるのも、その端末だけ。"""

    async def go(sm):
        now = time.monotonic()
        await sm.open_window(now - 5, owner="phone")
        assert sm.window_owner_at(now) == "phone"
        until = sm.wake.until
        await sm.extend_window(now)  # 家の口では延びない
        assert sm.wake.until == until
        await sm.extend_window(now, owner="phone")
        assert sm.wake.until == pytest.approx(now + WAKE_WINDOW_SEC)

    _run(go)


# ---- 待っている答え ----


def test_a_question_taken_before_its_turn_sends_nothing():
    """置いた問いが、状態を合わせる順番の前に取り出されたら、何も送らない（移りの無い事象を捨てた行も出ない）。"""

    async def go(sm):
        sent = _sent(sm)
        async with sm._turn():
            ask = asyncio.ensure_future(sm.ask_confirm(_pc()))
            await asyncio.sleep(0)
            take = asyncio.ensure_future(sm.take_confirm())
            await asyncio.sleep(0)
        await asyncio.gather(ask, take)
        assert sent == [] and "no_answer" in _ids(sm)

    _run(go)


def test_a_question_that_never_reached_the_chart_lapses_without_an_event():
    """問いの状態へ移れなかったら、時間が来てデータだけを消す（移りの無い事象を送らない）。"""

    async def go(sm):
        sent = _sent(sm, broken="confirm_asked")
        await sm.ask_confirm(_pc())
        await _until(lambda: sm.question is None)
        await asyncio.sleep(0.02)
        assert sent == ["confirm_asked"]

    _run(go, confirm_ttl_sec=0.05)


def test_an_offer_that_never_reached_the_chart_is_dropped_without_an_event():
    async def go(sm):
        sent = _sent(sm, broken="offer_made")
        await sm.make_offer("調べてみる？", session=1)
        async with sm._turn():
            await sm._drop_stale_offer("window_lapsed")
        assert sm.question is None and sent == ["offer_made"]

    _run(go)


def test_an_offer_survives_a_window_that_lapses_while_answering():
    """答えを言っているあいだに窓が閉じても、申し出は残す（答えている求めの返事が使う）。"""

    async def go(sm):
        await sm.fire("request_opened")
        await sm.fire("speech_began")
        assert sm.head_state() == "answering"
        await sm.make_offer("調べてみる？", session=1)
        async with sm._turn():
            await sm._drop_stale_offer("window_lapsed")
        assert sm.offer_waiting()

    _run(go)


def test_the_confirm_readers_ignore_other_questions():
    """確認の促しの時刻は、確認のものだけを読み書きする。ほかの問いでも、問いが無くても、落ちない。"""

    async def go(sm):
        sm.note_confirm_prompt(1.0)
        assert sm.confirm_prompted_at() is None
        await sm.make_offer("調べてみる？", session=1)
        sm.note_confirm_prompt(2.0)
        assert sm.question.prompted_at is None
        sm.question.prompted_at = 3.0
        assert sm.confirm_prompted_at() is None

    _run(go)


def test_a_confirm_past_its_time_is_not_alive_even_before_it_is_cleared():
    """確認は、消す仕事がまだ走っていなくても、時間を過ぎていれば読ませない。"""

    async def go(sm):
        pc = _pc()
        pc.asked_at = time.time() - 1000
        await sm.ask_confirm(pc)
        assert sm.confirm() is None

    _run(go)


def test_an_offer_remembers_when_it_was_placed():
    async def go(sm):
        before = time.monotonic()
        await sm.make_offer("調べてみる？", session=1)
        assert before <= sm.question.placed_at <= time.monotonic()

    _run(go)


def test_an_offer_without_words_is_empty_text():
    async def go(sm):
        await sm.make_offer("", session=1, deep={"query": "x"})
        assert await sm.take_offer(session=1) == ("", {"query": "x"})

    _run(go)


def test_speaking_in_another_request_drops_the_heard_check():
    """聞き返したあと別の求めで話したら、見立てを消す。聞き返した求めの中の声と、ほかの問いには触らない。"""

    async def go(sm):
        await sm.drop_heard_outside("r1")  # 問いが無いとき
        await sm.ask_heard({"request": "r1"})
        await sm.drop_heard_outside("r1")
        assert "heard_answer" in _ids(sm)
        await sm.drop_heard_outside("r2")
        assert "no_answer" in _ids(sm) and sm.question is None
        await sm.make_offer("調べてみる？", session=1)
        await sm.drop_heard_outside("r2")
        assert sm.offer_waiting()

    _run(go)


# ---- 写し（入口・知らせの音） ----


def test_a_gate_that_cannot_move_keeps_its_old_name():
    """入口が移れなかったら、名前も前のままにする（落ちたときも、捨てられたときも）。"""

    async def go(sm):
        await sm.copy_gate("タイマー「パスタ」")
        _sent(sm, broken="gate_opened")
        real = sm._fire

        async def lost(event, **data):
            return None

        for fire in (real, lost):
            sm._fire = fire
            before = (sm.gate(), sm.gate_timer)
            await sm.copy_gate("")
            assert (sm.gate(), sm.gate_timer) == before == (sm.gate(), "タイマー「パスタ」")

    _run(go)


def test_the_ringing_copy_follows_its_owner_and_reads_it_at_its_turn():
    async def go(sm):
        sent = _sent(sm)
        await sm.copy_ring(lambda: False)
        assert sent == []
        await sm.copy_ring(lambda: True)
        assert sm.is_ringing() and sent == ["ring_began"]
        await sm.copy_ring(lambda: False)
        assert not sm.is_ringing() and sent == ["ring_began", "ring_ended"]
        # 順番を待つあいだに持ち主が止まったら、何も送らない
        reads = iter([True, False])
        await sm.copy_ring(lambda: next(reads))
        assert not sm.is_ringing() and len(sent) == 2

    _run(go)


def test_a_broken_ringing_owner_does_not_raise():
    async def go(sm):
        reads = iter([True])  # 2 回目に読むと落ちる

        def read():
            for v in reads:
                return v
            raise RuntimeError("読めない")

        await sm.copy_ring(read)
        assert not sm.is_ringing()

    _run(go)


# ---- 求めと眠り ----


def test_a_sleep_that_is_dropped_keeps_the_head_sleepy():
    """眠る事象が捨てられたら、寝たと答えず、眠いも残す（次の輪で見直す）。"""

    async def go(sm):
        async def lost(event, **data):
            return None

        real, sm._fire = sm._fire, lost
        sm.feel_sleepy()
        assert await sm.fall_asleep() is False and sm.sleepy is True
        sm._fire = real
        assert await sm.fall_asleep() is True and sm.sleepy is False

    _run(go)


def test_a_request_keeps_its_mouth_and_says_it_waits_only_once(caplog, monkeypatch):
    """求めの口を覚える。寝ているあいだに待つときは、待っていることを 1 回だけ残す。"""
    monkeypatch.setattr("familiar_agent.loop.paju_state.WAKE_POLL_SEC", 0.01)

    async def go(sm):
        await sm.open_request("request_opened", mouth="phone")
        assert sm.request_mouth == "phone"
        await sm.fire("request_closed")
        sm.feel_sleepy()
        assert await sm.fall_asleep()
        with caplog.at_level(logging.INFO, logger=LOGGER):
            waiting = asyncio.ensure_future(sm.open_request("request_opened"))
            await asyncio.sleep(0.1)
            assert not waiting.done()
            assert sum("起きるまで" in r.getMessage() for r in caplog.records) == 1
            await sm.wake_up()
            await waiting
        assert sm.request_mouth == "" and sm.head_state() == "thinking"

    _run(go)


# ---- 読み手とログの行 ----


def test_an_unstarted_chart_reads_as_still_and_quiet():
    """始める前に読んでも、止まっている・声なし・子なしと読む。1 行の説明も、空のまま出せる。"""
    sm = PajuState()
    assert sm.voice_state() == "no_voice"
    assert sm.body_state() == "body_still"
    assert sm.thinking_child() == ""
    assert sm.describe() == (
        "頭= 耳=/窓=/答え=/入口= 口=/声=/知らせの音=止まっている/歌=止まっている 体=止まっている"
    )


def test_the_line_names_every_region():
    async def go(sm):
        await sm.fire("request_opened")
        await sm.fire("speech_began")
        from familiar_agent.agent import MUSIC_GATE_REASON

        await sm.copy_gate(MUSIC_GATE_REASON)
        assert sm.gate() == EAR_MUSIC
        line = sm.describe()
        assert line.startswith("頭=答えを言っている 耳=")
        assert "/入口=音楽の言葉だけ通す " in line

    _run(go)


def test_the_voice_lock_is_one_per_event_loop():
    """声の鍵は、同じループでは 1 つ、ループが変わったら新しく作る。"""
    sm = PajuState()

    async def twice():
        a, b = sm.voice_turn(), sm.voice_turn()
        assert isinstance(a, asyncio.Lock) and a is b
        async with a:
            assert sm.voice_turn().locked()
        return a

    assert asyncio.run(twice()) is not asyncio.run(twice())


# ---- 考えているの上限 ----


def test_the_limit_is_told_once_and_leaves_no_counter():
    """上限に届いたら 1 回だけ知らせ、数える仕事も残りも片付ける。"""
    told: list[int] = []

    async def go(sm):
        await sm.fire("request_opened")
        await _until(lambda: bool(told))
        await _until(lambda: sm._limit_task is None)
        assert sm._limit_left is None and told == [1]

    _run(go, thinking_limit_sec=0.05, on_limit=lambda: told.append(1))


def test_thinking_again_after_the_answer_is_not_counted(caplog):
    """答えたあとの書き留めは、同じ求めの中ではもう数えない。次の求めでは、初めから数える。"""

    async def go(sm):
        await sm.fire("request_opened")
        assert _counting(sm._limit_task)
        await sm.fire("speech_began")
        await sm.fire("speech_ended")
        assert sm.head_state() == "thinking" and sm._limit_task is None
        await asyncio.sleep(0.02)
        assert not _warnings(caplog)  # 数え始めて落ちてもいない
        await sm.fire("request_closed")
        await sm.fire("request_opened")
        assert _counting(sm._limit_task)

    _run(go, thinking_limit_sec=60.0)


def test_nothing_is_counted_after_the_counting_is_ended(caplog):
    async def go(sm):
        await sm.fire("request_opened")
        sm.end_counting()
        await sm.fire("request_closed")
        await sm.fire("request_opened")
        await asyncio.sleep(0.02)
        assert sm._limit_task is None and not _warnings(caplog)

    _run(go, thinking_limit_sec=60.0)


# ---- 声と見張り ----


def test_the_watcher_hears_the_voice_begin_and_end():
    """話し始めと話し終わりを見張りへ知らせる。鳴ったと言われなければ、鳴っていないと知らせる。"""
    told: list = []

    async def go(sm):
        for data in ({"played": True}, {}):
            await sm.fire("voice_began")
            await sm.fire("voice_ended", **data)
        assert told == ["began", True, "began", False]

    _run(go, on_speech_began=lambda: told.append("began"), on_speech_ended=told.append)


def test_a_long_window_that_is_not_held_is_not_shortened():
    """保っていない長めの窓（上限の半分より手前）は、話し終えても 10 秒へ縮めない。"""

    async def go(sm):
        await sm.open_window(time.monotonic())
        sm.wake.until = until = time.monotonic() + HOLD_CAP_SEC * 0.4
        sm._release_window(voice_ends=True)
        assert sm.wake.until == until

    _run(go)


def test_a_voice_outside_a_request_is_held_back_only_while_silent():
    async def go(sm):
        assert not sm.silenced_outside()
        await sm.hush_with(_req(600))
        assert sm.silenced_outside() and not sm.silenced_outside(through_silence=True)

    _run(go)


# ---- そのほかの境目 ----


def test_the_last_second_of_a_tentative_call_does_not_block_the_loop():
    """仮の呼びかけが残り 1 秒を切っても、眠って待つ（回り続けて、ほかの仕事を止めない）。"""

    async def go(sm):
        await sm.call_tentatively(_almost(0.8))
        began = time.monotonic()
        await asyncio.sleep(0.01)
        assert time.monotonic() - began < 0.5
        assert "tentative" in _ids(sm)

    _run(go)


def test_an_answered_question_leaves_no_counter():
    async def go(sm):
        await sm.ask_confirm(_pc())
        await _until(lambda: sm.question is None and sm._answer_task is None)

    _run(go, confirm_ttl_sec=0.05)


def test_an_open_gate_has_no_name():
    async def go(sm):
        await sm.copy_gate("タイマー「パスタ」")
        await sm.copy_gate("")
        assert sm.gate_timer == ""

    _run(go)


def test_the_answers_are_awaited_five_minutes_and_half_a_minute_by_default():
    """確認は 300 秒、聞き返しは 30 秒（決定ゲ）。"""
    sm = PajuState()
    assert (sm._confirm_ttl, sm._heard_ttl) == (300.0, 30.0)


def test_a_music_state_without_a_duck_mark_is_playing(monkeypatch):
    monkeypatch.setattr("familiar_agent.core.music_state.is_playing", lambda music: True)
    assert song_of(object()) == "song_playing"


def test_the_log_names_both_the_sent_and_the_dropped_event(caplog):
    """別の送り手の事象と一緒に捨てられたら、送った事象と捨てられた事象の両方を残す。"""
    from types import SimpleNamespace

    from statemachine.exceptions import TransitionNotAllowed

    async def go(sm):
        async def send(event, **data):
            raise TransitionNotAllowed(SimpleNamespace(id="other_event", name="x"), set())

        sm.send = send
        with caplog.at_level(logging.INFO, logger=LOGGER):
            await sm.fire("request_opened")

    _run(go)
    line = next(r.getMessage() for r in caplog.records if "捨て" in r.getMessage())
    assert "request_opened" in line and "other_event" in line


@pytest.mark.filterwarnings("ignore:coroutine .* was never awaited:RuntimeWarning")
def test_arming_without_a_running_loop_counts_nothing():
    """ループが止まったあとに数え直しを頼まれても、落ちずに、何も数えない。"""
    sm = PajuState()

    async def go():
        await sm.start()
        await sm.open_window(time.monotonic())
        await sm.hush_with(_req(600))
        await sm.ask_confirm(_pc())

    asyncio.run(go())
    for arm in (sm._arm_window, sm._arm_silence, sm._arm_answer):
        arm()
    assert sm._silence_task is None and sm._answer_task is None

    other = PajuState(thinking_limit_sec=60.0)

    async def call():
        await other.start()
        await other.call_tentatively(time.monotonic())

    asyncio.run(call())
    other._arm_tentative()
    other._count_limit("thinking")
    assert other._tentative_task is None and other._limit_task is None
