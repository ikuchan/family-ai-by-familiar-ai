"""家族が話している最中は、自分から話しかけない（出-ff・2027-01-01・本人の決定 A「話の切れ目を待つ」）。

家族の声ひとつごとに BOND が上がるので、発火の線を越えるのは、いつも家族が話している最中だった（残っていたログの 9 回が
9 回とも、声から 1 秒以内）。BOND は溜めたまま持ち越し、声がやんで `talk_pause_sec` たったら発火する。
"""

from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import psycopg2
import pytest

from familiar_agent import voice_guard
from familiar_agent.config import DriveConfig, STTConfig
from familiar_agent.core.drive_dynamics import DriveFiring
from familiar_agent.core.solitude import Solitude
from familiar_agent.drive_register import AiDrivers, load_drives, save_drives
from familiar_agent.loop import tonic as tonic_module
from familiar_agent.loop.tonic import Tonic, load_solitude, save_solitude
from familiar_agent.tools.local_stt import FRAME_SAMPLES, LocalSttEngine
from familiar_agent.voice_guard import VoiceLoopGuard

FRAME = b"\x00\x40" * FRAME_SAMPLES


@pytest.fixture
def clock(monkeypatch):
    now = SimpleNamespace(t=1000.0)
    monkeypatch.setattr(voice_guard, "_guard_now", lambda: now.t)
    return now


# ── 声の見張り：いま話しているか、やんでから何秒か ────────────────────────────


def test_the_talk_goes_on_until_the_voices_have_stopped_for_a_while(clock):
    guard = VoiceLoopGuard()
    assert not guard.others_talking(30)  # まだ何も聞いていない
    guard.hearing_began()
    clock.t += 5
    assert guard.others_talking(30)  # 話している最中（書き起こしの最中も含む）
    guard.hearing_ended(words=True)
    clock.t += 29
    assert guard.others_talking(30)
    clock.t += 1
    assert not guard.others_talking(30)


def test_a_noise_does_not_count_as_talk(clock):
    guard = VoiceLoopGuard()
    guard.hearing_began()
    guard.hearing_ended(words=False)  # 書き起こしが空（物音・音声でない）
    assert not guard.others_talking(30)


def test_a_voice_whose_end_never_came_does_not_hold_forever(clock):
    """話の途中で耳が閉じると、終わりが届かない。そのまま話しかけられなくならない。"""
    guard = VoiceLoopGuard()
    guard.hearing_began()
    clock.t += 61
    assert not guard.others_talking(30)


# ── 書き起こしの部品が、見張りへ知らせる ───────────────────────────────────


def _hear(says, text, *, cfg=None, at_transcribe=None):
    engine = LocalSttEngine(cfg or STTConfig(min_segment_sec=0.0))
    calls = iter(says)
    engine._vad_step = MagicMock(side_effect=lambda frame: next(calls, None))

    def transcribe(audio):
        if at_transcribe is not None:
            at_transcribe()
        return text

    engine._transcribe = MagicMock(side_effect=transcribe)
    engine._embed = MagicMock(return_value=None)
    engine.on_committed = asyncio.Queue()

    async def run():
        for _ in says:
            await engine.feed(FRAME)

    asyncio.run(run())
    return engine


def test_the_ear_tells_the_guard_while_someone_speaks_and_after():
    guard = voice_guard.get_shared_voice_guard()
    _hear(["start", None], "おはよう")
    assert guard.others_talking(0)  # まだ話し終えていない
    during: list[bool] = []
    _hear(
        ["start", None, "end"],
        "おはよう",
        at_transcribe=lambda: during.append(guard.others_talking(0)),
    )
    assert during == [True]  # 書き起こしているあいだも、話している扱い
    assert not guard.others_talking(0)
    assert guard.others_talking(30)


def test_the_ear_tells_the_guard_that_it_was_only_a_noise():
    _hear(["start", None, "end"], "")
    assert not voice_guard.get_shared_voice_guard().others_talking(30)


def test_a_short_word_kept_for_later_still_counts():
    """「ねえ」のような短い声は、書き起こすまで数秒持ち越す。そのあいだに静かとみなすと、声のすぐあとに話しかける。"""
    guard = voice_guard.get_shared_voice_guard()
    engine = _hear(["start", "end"], "ねえ", cfg=STTConfig(min_segment_sec=1.5))
    assert guard.others_talking(0)
    asyncio.run(engine._flush_held())
    assert not guard.others_talking(0)
    assert guard.others_talking(30)


def test_the_end_of_an_earlier_noise_does_not_silence_who_speaks_now():
    """前の区切りの書き起こしが済む前に、次の人が話し始めることがある（音の塊ごとに別の仕事で届く）。"""
    guard = voice_guard.get_shared_voice_guard()
    engine: list[LocalSttEngine] = []

    async def run():
        e = LocalSttEngine(STTConfig(min_segment_sec=0.0))
        engine.append(e)
        e._embed = MagicMock(return_value=None)
        e._transcribe = MagicMock(side_effect=lambda audio: e._begin_speech() or "")
        await e._write(FRAME)

    asyncio.run(run())
    assert guard.others_talking(0)


def test_a_noise_does_not_silence_a_voice_still_being_written_or_kept():
    """前の物音の書き起こしが長引き、そのあいだに次の声が書き起こし中か持ち越し中（見直しの指摘）。"""
    guard = voice_guard.get_shared_voice_guard()
    for kept in (False, True):
        e = LocalSttEngine(STTConfig(min_segment_sec=0.0))
        e._embed = MagicMock(return_value=None)
        e._begin_speech()
        e._speaking = False
        if kept:
            e._held = bytearray(FRAME)
        else:
            e._writing = 1
        e._transcribe = MagicMock(return_value="")
        asyncio.run(e._write(FRAME))
        assert guard.others_talking(0), kept


# ── 発火の一歩：BOND だけを、溜めたまま持ち越す ───────────────────────────────


@pytest.fixture
def conn():
    c = psycopg2.connect(os.environ["DATABASE_URL"])
    c.autocommit = True
    yield c
    c.close()


def test_bond_is_kept_full_and_fires_after_the_pause(conn, monkeypatch):
    monkeypatch.setattr(tonic_module, "effective_drive_cfg", lambda cfg, now=None: cfg)
    save_drives(conn, AiDrivers(bond=0.9995))
    save_solitude(conn, Solitude(reset_at=1000.0))

    firing, accumulated = asyncio.run(tonic_module.step_drives(0.5, hold_bond=True))
    assert not firing.any
    assert accumulated.bond >= DriveConfig().theta_fire
    assert load_drives(conn).bond >= DriveConfig().theta_fire  # 放電しない
    assert load_solitude(conn).bond == 0  # 話しかけた回数にも数えない

    firing, _ = asyncio.run(tonic_module.step_drives(0.5))
    assert firing.bond
    assert load_solitude(conn).bond == 1


def test_the_other_urges_do_not_wait(conn, monkeypatch):
    monkeypatch.setattr(tonic_module, "effective_drive_cfg", lambda cfg, now=None: cfg)
    save_drives(conn, AiDrivers(bond=0.9995, safety=0.9995))
    save_solitude(conn, Solitude(reset_at=1000.0))
    firing, _ = asyncio.run(tonic_module.step_drives(0.5, hold_bond=True))
    assert firing == DriveFiring(safety=True)


@pytest.mark.parametrize("talking", [True, False])
def test_the_tick_asks_the_guard(talking, caplog):
    guard = voice_guard.get_shared_voice_guard()
    if talking:
        guard.hearing_began()
    step = AsyncMock(return_value=(DriveFiring(), AiDrivers(bond=1.0 if talking else 0.0)))

    async def scenario():
        with patch("familiar_agent.loop.tonic.step_drives", new=step):
            t = Tonic(MagicMock(), period=0.01, agent=SimpleNamespace())
            t.start()
            for _ in range(200):
                if step.await_count >= 3:
                    break
                await asyncio.sleep(0.005)
            await t.close()

    with caplog.at_level("INFO"):
        asyncio.run(scenario())
    assert step.await_count >= 3
    assert all(c.kwargs["hold_bond"] is talking for c in step.await_args_list)
    assert caplog.text.count("話の切れ目を待つ") == (1 if talking else 0)  # 毎周は書かない


def test_the_pause_is_thirty_seconds():
    assert DriveConfig().talk_pause_sec == 30.0
