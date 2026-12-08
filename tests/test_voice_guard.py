"""Tests for TTS/STT self-loop guard logic.

声が出ているか（話している）は、つないだ読み口（状態図の声の話している・環-aw 第 5 段）から読む。見張りが持つのは、
言った文の印（`remember`）と、話し終えてからの 1.2 秒（`after_speech`）と、こだまの数えだけ。
"""

from __future__ import annotations

from familiar_agent.voice_guard import VoiceLoopGuard


def test_voice_guard_blocks_self_echo_during_speaking(monkeypatch) -> None:
    ts = iter([10.0, 10.1])
    monkeypatch.setattr("familiar_agent.voice_guard._guard_now", lambda: next(ts))

    guard = VoiceLoopGuard()
    guard.attach(lambda: True)  # 状態図の声が話している
    guard.remember("[cheerful] こんにちは")

    decision = guard.check_transcript("こんにちは")

    assert decision.blocked is True
    assert decision.reason == "tts_active"
    assert decision.should_restart is False


def test_voice_guard_blocks_recent_self_echo_after_tts(monkeypatch) -> None:
    ts = iter([20.0, 20.2, 20.4, 22.0])
    monkeypatch.setattr("familiar_agent.voice_guard._guard_now", lambda: next(ts))

    guard = VoiceLoopGuard(suppression_window_secs=1.0)
    guard.remember("今日はいい天気だね")
    guard.after_speech(played=True)

    blocked = guard.check_transcript("今日はいい天気だね。")
    allowed = guard.check_transcript("窓を開ける？")

    assert blocked.blocked is True
    assert blocked.reason == "tts_suppression"
    assert allowed.blocked is False


def test_voice_guard_requests_watchdog_restart_after_repeated_echo(monkeypatch) -> None:
    ts = iter([30.0, 30.1, 30.3, 30.6, 30.9])
    monkeypatch.setattr("familiar_agent.voice_guard._guard_now", lambda: next(ts))

    guard = VoiceLoopGuard(suppression_window_secs=2.0, loop_trigger_count=3)
    guard.remember("おはよう")
    guard.after_speech(played=True)

    first = guard.check_transcript("おはよう")
    second = guard.check_transcript("おはよう")
    third = guard.check_transcript("おはよう")

    assert first.should_restart is False
    assert second.should_restart is False
    assert third.should_restart is True
    assert guard.loop_counter == 3


def test_voice_guard_reads_speaking_from_the_attached_reader() -> None:
    """話しているかは読み口から読む。つないでいなければ、出ていないと読む。"""
    guard = VoiceLoopGuard()
    assert guard.speaking is False and guard.gated is False
    voice = {"speaking": True}
    guard.attach(lambda: voice["speaking"])
    assert guard.speaking is True and guard.gated is True
    voice["speaking"] = False
    assert guard.speaking is False


def test_voice_guard_waits_only_after_a_voice_that_played(monkeypatch) -> None:
    """**反証の側**：鳴らなかった声のあとは 1.2 秒を数えない（こだまは出ていない）。"""
    monkeypatch.setattr("familiar_agent.voice_guard._guard_now", lambda: 50.0)
    guard = VoiceLoopGuard(suppression_window_secs=1.0)
    guard.remember("おやすみ")
    guard.after_speech(played=False)
    assert guard.gated is False
    assert guard.check_transcript("おやすみ").blocked is False
    guard.after_speech(played=True)
    assert guard.gated is True


# ── 調べながら話しているあいだも聞く（環-bd 段 3・2026-12-08 本人「話し終えてから応じる」）──────────────────
# YAMAHA の中で自分の声はほぼ消え、話している最中の人の声は取れた（12/08 の試し）。途中のひとことと合間の返事を話して
# いるあいだ（外への調べものが飛んでいる）だけ、マイクの音を送り、書き起こしも通す。応じるのは話し終えてから（ループは
# 話しているあいだ列を取り出さないので、話し終えて途中のひとことの記録が足されてから、段 2 の合間の反応になる）。


def _hearing(speaking=lambda: True, *, hear=True, home=True) -> VoiceLoopGuard:
    guard = VoiceLoopGuard()
    guard.attach(speaking)
    guard.hear_this_voice(hear)  # 呼び手（途中のひとこと・合間の返事）が言い始めに告げる
    guard.voice_to_home(home)  # tts が、声が家の機器へ出たと告げる
    return guard


def test_while_looking_a_person_heard_during_speech_is_let_through() -> None:
    guard = _hearing()
    guard.remember("いま調べているところだよ。もう少し待ってね")
    assert guard.hears is True
    assert guard.check_transcript("りんごを三つください").blocked is False
    # **反証の側**：言っている文の跳ね返りは、聞いているあいだも捨てる（こだまの数えにも入る）。
    echo = guard.check_transcript("いま調べているところだよ")
    assert echo.blocked is True and echo.reason == "tts_active"


def test_other_speech_still_drops_what_is_heard() -> None:
    """**反証の側**：呼び手が聞くと告げない声（最後の答えなど）は、いままでどおり話しているあいだの声を捨てる。"""
    guard = _hearing(hear=False)
    assert guard.hears is False
    assert guard.check_transcript("りんごを三つください").blocked is True
    assert _hearing(lambda: False).hears is False  # 話していなければ、聞いているとは言わない


def test_a_voice_not_going_to_the_home_device_is_not_heard() -> None:
    """**反証の側（見直しの指摘 3 回目）**：声が家の機器へ出ていない（既定の出口へ落ちた）なら、自分の声が消えないので聞かない。"""
    guard = _hearing(home=False)
    assert guard.hears is False
    assert guard.check_transcript("りんごを三つください").blocked is True


def test_a_fragment_of_what_is_being_said_is_dropped_even_while_hearing() -> None:
    """**見直しの指摘**：言っている文の短い切れ端や少し崩れた切れ端は、聞いているあいだも跳ね返りとして捨てる。"""
    guard = _hearing()
    guard.remember("いま調べているところだよ。もう少し待ってね")
    # 「だよもう少」は文の境目（。）をまたいだ切れ端（見直しの指摘 3 回目）。
    for echo in ("待ってね", "もう少しまってね", "調べているところ", "だよもう少"):
        assert guard.check_transcript(echo).blocked is True, echo
    assert guard.check_transcript("やっぱりいいよ").blocked is False


def test_a_short_reply_that_repeats_words_is_not_taken_for_an_echo() -> None:
    """**反証の側（見直しの指摘 2 回目）**：家族の短い返事（3 字まで）と、前に言った文を繰り返した短い言葉は捨てない。"""
    guard = _hearing()
    guard.remember("前の天気の話だよ")
    guard.remember("明日は雨みたい。もう少し待ってね")
    for reply in ("待って", "明日は？", "前の天気の話"):
        assert guard.check_transcript(reply).blocked is False, reply


def test_an_echo_just_after_a_heard_voice_is_dropped(monkeypatch) -> None:
    """**見直しの指摘（2 回目）**：聞いていた声を話し終えてからの 1.2 秒も、切れ端の跳ね返りを捨てる。"""
    now = {"t": 100.0}
    monkeypatch.setattr("familiar_agent.voice_guard._guard_now", lambda: now["t"])
    voice = {"speaking": True}
    guard = _hearing(lambda: voice["speaking"])
    guard.remember("いま調べているところだよ。もう少し待ってね")
    assert guard.hears is True
    voice["speaking"] = False
    guard.after_speech(played=True)
    now["t"] = 100.5
    assert guard.check_transcript("待ってね").blocked is True
    assert guard.check_transcript("やっぱりいいよ").blocked is False
    now["t"] = 102.0  # 1.2 秒を過ぎたら、いままでどおり
    assert guard.check_transcript("待ってね").blocked is False


def test_what_was_told_ends_with_the_voice() -> None:
    """聞くと告げたことと、家の機器へ出たことは、話し終えたら消える（次の声へ持ち越さない）。"""
    guard = _hearing()
    assert guard.hears is True
    guard.after_speech(played=True)
    assert guard.hears is False  # 次の声（最後の答え）は、告げられなければ聞かない
