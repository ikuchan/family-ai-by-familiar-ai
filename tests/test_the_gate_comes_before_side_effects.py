"""声は門を通ってから、初めて何かを起こす（出-au 段 1-2・1-3・2026-09-26・`設計方針_判定の段` §2.1・§2.4）。

以前は `push_utterance` が入口の門より前に打ち切り（`_abort_lookups`）と話しかけられた時刻の印を付けて
いたので、窓の外で捨てる声（テレビ・家族の話）でも、調べもの・考えている途中の主LLM・情動の求め・
タイマーの知らせの求めが取り消され、「ひとりの回数」が 0 に戻った。

- 門は `push_utterance` の中で、**届いた時刻**で判定する（駆動体が取り出した時刻ではない）。
- 窓は **30 秒**。**声もキーボードも**名前で開く。窓の外の入力は捨て、副作用を起こさない。
- **名前で呼ばれても、門では打ち切らない**（環-aw 決定ホ・第 1 段 項目 9）。タイマーの操作も名前が要る（「パジュ、止めて」）。
- 入力は、名前があってもなくても（環-aw 決定ホ）、飛行中の調べもの（主LLM を含む）がある間は待たせ、前の求めの答えが出てから別の求めに
  する（段 3 で「前の求めに添える」を入れるまでの既定・Jev が使えないときの「そのまま出す」と同じ）。
"""

from __future__ import annotations

import pytest

import asyncio
import contextlib
import time
from unittest.mock import AsyncMock, MagicMock

from familiar_agent.core.silence_hold import lifts
from familiar_agent.loop.event_loop import InformationProcessing, Trigger
from familiar_agent.loop.request import Lookup

from tests._gate_wait import settled
from tests.test_event_loop import _agent

pytestmark = pytest.mark.real_window  # 門そのものを確かめる（conftest の窓の開き口を使わない）


def _ip(*, timer: bool = False):
    # 耳の入口（`_ear`）は関数の中で `familiar_agent.agent` を読み込む。本番は起動で読み込み済みなので、ここでも先に読む
    # （以前は `_push` が 0.01 秒で打ち切っていて、初めての読み込みが間に合わずに落ちた・2026-11-16）。
    import familiar_agent.agent  # noqa: F401

    a = _agent(stream_returns=[])
    a.config.agent_names = ["パジュ"]
    a._occupancy = MagicMock(return_value=1.0)
    a._nudge_drive = AsyncMock()
    a._last_human_at = None
    ip = InformationProcessing(a)
    ip._ensure_driver = lambda: None  # 駆動体を起こさず、積んだものだけを見る
    ip._abort_lookups = AsyncMock()
    ip._timer_active = lambda frame=None: timer
    asyncio.run(
        ip._paju().start()
    )  # 控えを先に戻しておく（門の初めの 1 回だけ DB を読むので、0.01 秒の待ちに入れない）
    return ip, a


def _push(ip, text, *, source="voice", arrived=None):
    """積まれたら True（返事を待っている）、捨てられたら False。"""

    async def go():
        task = asyncio.ensure_future(ip.push_utterance(text, source=source, arrived=arrived))
        queued = await settled(ip, task)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        return queued

    return asyncio.run(go())


def test_push_waits_for_a_slow_gate_instead_of_timing_out():
    """門の判断が遅くても（全体テストで機械が混んでいるとき）、捨てた声を「積まれた」と読み違えない（環-bn・2026-12-19）。

    `_push` は以前 0.01 秒だけ待ち、そのとき終わっていなければ積まれたとみなしていた。門が 0.01 秒より遅いと、捨てる声を
    確かめる試験だけが落ちた（単独では緑、全体テストの中で 12/17〜18 に 2 回）。**反証の側**：遅い門が声を通したときは積まれる。
    """
    ip, _ = _ip()
    real = ip._swallow_if_unheard

    async def slow(trigger):
        await asyncio.sleep(0.05)
        return await real(trigger)

    ip._swallow_if_unheard = slow
    assert _push(ip, "ごちそうさまでした") is False  # 窓の外：捨てる
    ip._wake_window().open(time.monotonic())
    assert _push(ip, "うん") is True  # 窓の中：積む


# ── 窓の外の入力は、何も起こさない ─────────────────────────────────────────


def test_a_voice_outside_the_window_changes_nothing():
    ip, a = _ip()
    assert _push(ip, "ごちそうさまでした") is False
    ip._abort_lookups.assert_not_awaited()  # 調べものも主LLM も止めない
    assert a._last_human_at is None  # ひとりの回数を戻さない
    assert ip._triggers.empty()


def test_the_keyboard_also_needs_the_name():
    ip, a = _ip()
    assert _push(ip, "明日の天気は？", source="keyboard") is False
    assert _push(ip, "パジュ、明日の天気は？", source="keyboard") is True


# ── 名前がある入力も、門では打ち切らない ─────────────────────────────────────


def test_a_named_input_is_heard_without_interrupting():
    """名前つきでも打ち切らない（環-aw 決定ホ・第 1 段 項目 9。以前は打ち切っていた）。"""
    ip, a = _ip()
    assert _push(ip, "パジュ、いや明後日の天気") is True
    ip._abort_lookups.assert_not_awaited()
    assert a._last_human_at is not None


def test_an_unnamed_input_inside_the_window_is_heard_without_interrupting():
    ip, a = _ip()
    ip._wake_window().open(time.monotonic())
    assert _push(ip, "うん") is True
    ip._abort_lookups.assert_not_awaited()
    assert a._last_human_at is not None


# ── 窓は 30 秒・届いた時刻で ─────────────────────────────────────────────


def test_the_window_is_ten_seconds():
    """30 秒から 10 秒へ（2026-10-07 本人の決定）。"""
    ip, _ = _ip()
    ip._wake_window().open(100.0)
    assert _push(ip, "うん", arrived=109.0) is True
    ip2, _ = _ip()
    ip2._wake_window().open(100.0)
    assert _push(ip2, "うん", arrived=111.0) is False


def test_the_window_is_judged_by_when_it_arrived_not_when_it_is_taken():
    """画面が前の `run()` を待っていて遅れて渡しても、届いた時刻が窓の中なら受ける。"""
    ip, _ = _ip()
    ip._wake_window().open(100.0)  # 窓は 110 まで。いまの時計はそれよりずっと後
    assert _push(ip, "うん", arrived=105.0) is True


# ── タイマーの操作も名前が要る ───────────────────────────────────────────


def test_a_timer_control_word_needs_the_name():
    ip, _ = _ip(timer=True)
    assert _push(ip, "止めて") is False
    assert _push(ip, "パジュ、止めて") is True
    ip._abort_lookups.assert_not_awaited()  # 名前があっても打ち切らない（環-aw 決定ホ）。言葉は列に積み、求めとして読む


def test_a_music_word_while_playing_passes_without_the_name():
    # 鳴っているあいだの音楽の言葉は、名前が無くても受ける（出-cp・2026-10-15・本人の決定ア）。9/30 の決定（知-aa）
    # では名前が要ったが、名前の無い「ストップ」を捨てて止まらなかった（10/14 23:21）。音楽でない言葉は捨てる。
    ip, a = _ip()
    a._music_state = MagicMock(playing=True)
    a._music_table = lambda: ()
    assert _push(ip, "次の曲") is True
    assert _push(ip, "今日の天気は？") is False  # 窓は開けていないので、音楽でない言葉は捨てる
    assert _push(ip, "パジュ、次の曲") is True


def test_a_timer_silence_is_lifted_only_by_the_named_control_word():
    names = ["パジュ"]
    assert lifts("会話入力", "止めて", names=names, reason="timer:1") is False
    assert lifts("会話入力", "パジュ、止めて", names=names, reason="timer:1") is True


# ── 名前の無い入力は、飛行中の調べものがある間は待つ ─────────────────────


def _convo(text, *, named):
    return Trigger(kind="会話入力", query=text, source="voice", named=named)


def test_an_unnamed_input_waits_while_something_is_in_flight():
    ip, _ = _ip()
    ip._req.request_id = "req-1"
    ip._req.lookups.append(Lookup(index=1, action="主LLM", query="主LLM1", generation=0))
    ip._triggers.put_nowait(_convo("うん", named=False))
    ip._triggers.put_nowait(Trigger(kind="完了", query="主LLM1", result="{}"))
    got = asyncio.run(ip._take_trigger())
    assert got is None  # 先に前の求めの完了を取り込む
    assert [t.query for t in ip._held] == ["うん"]


def test_the_waiting_input_goes_first_once_nothing_is_in_flight():
    ip, _ = _ip()
    ip._held.append(_convo("うん", named=False))
    ip._held.append(Trigger(kind="情動", query="bond"))
    got = asyncio.run(ip._take_trigger())
    assert got is not None and got.query == "うん"


def test_a_named_input_also_waits():
    """名前つきでも、主LLM が考えている最中は待たせる（環-aw 決定ホ・第 1 段 項目 9。以前は待たせなかった）。"""
    ip, _ = _ip()
    ip._req.request_id = "req-1"
    ip._req.lookups.append(Lookup(index=1, action="主LLM", query="主LLM1", generation=0))
    ip._triggers.put_nowait(_convo("パジュ、いや明後日", named=True))
    ip._triggers.put_nowait(Trigger(kind="完了", query="主LLM1", result="{}"))
    assert asyncio.run(ip._take_trigger()) is None  # 先に主LLM の返りを取り込む
    assert [t.query for t in ip._held] == ["パジュ、いや明後日"]


# ── 名前で呼ばれても割り込まない（環-aw 決定ホ・第 1 段 項目 9）────────────────


def test_a_named_voice_while_noting_does_not_stop_the_version_save():
    """答えのあとの書き留めのあいだも、求めは開いている。名前つきの声が届いても、版を書く仕事を止めない。

    以前は `push_utterance` が名前つきの入力で `_abort_lookups` を呼び、動いている仕事（版の保存を含む）を
    取り消し、求めの世代を進めていた。答えより前の考えているあいだは門が捨て、何もしていないときは止めるものが無い。
    """
    a = _agent(stream_returns=[])
    a.config.agent_names = ["パジュ"]
    a._occupancy = MagicMock(return_value=1.0)
    a._nudge_drive = AsyncMock()
    a._last_human_at = None
    ip = InformationProcessing(a)
    ip._ensure_driver = lambda: None
    ip._timer_active = lambda frame=None: False
    asyncio.run(ip._paju().start())  # 控えを先に戻しておく（上の `_ip` と同じ）

    async def go():
        ip._req.request_id = "書き留めている求め"
        saving = asyncio.ensure_future(asyncio.sleep(10))  # 版を書いている仕事の代わり
        ip._background_tasks.add(saving)
        gen = ip._request_generation
        task = asyncio.ensure_future(ip.push_utterance("パジュ、ありがとう", source="voice"))
        queued = await settled(ip, task)
        # 止める指示（`cancel()`）は、仕事が次に回るまで `cancelled()` に出ない。一度譲ってから見る（見直しの指摘）。
        await asyncio.sleep(0)
        cancelled = saving.cancelled() or saving.done()
        task.cancel()
        saving.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        with contextlib.suppress(asyncio.CancelledError):
            await saving
        return queued, cancelled, gen, ip._request_generation

    queued, cancelled, gen_before, gen_after = asyncio.run(go())
    assert queued is True  # 声は受けて、列に積む
    assert cancelled is False  # 版を書く仕事は止めない
    assert gen_after == gen_before  # 求めの世代を進めない（書き留めの後始末を打ち切りにしない）
    assert ip._req.request_id == "書き留めている求め"
