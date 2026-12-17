"""パジュが声を出していたあいだに始まった、家族でない声は自分の声として捨てる（出-ev・2026-12-17 本人の決定）。

実機 12/16 17:46：話し終える 1.3 秒ほど前から始まった 1.4 秒の録音を 5 字に書き起こし、声はどの家族にも当たらない（0.20）のに
宛先を「パジュ宛て」とし、聞き返した。書き起こしが届いたときには耳が開いていたので、考えているあいだの門を通っていた。
家族の声なら、話し終わりに重ねた返事でも捨てない（出-et・17:15 は家族に 0.66）。
"""

from __future__ import annotations

import time

import pytest

from familiar_agent.loop.event_loop import Trigger
from familiar_agent.voice_guard import VoiceLoopGuard


LENGTH = 8.0  # 鳴った声の長さ（実機 17:46 は 8.1 秒）


def _guard(*, ended_ago: float, heard: bool = False) -> VoiceLoopGuard:
    """`ended_ago` 秒前に話し終えた、長さ `LENGTH` の声を鳴らした番人。"""
    g = VoiceLoopGuard()
    g.hear_this_voice(heard)
    g.voice_to_home(True)
    g.before_speech()
    g._voice_from -= ended_ago + LENGTH
    g.after_speech(played=True)
    g._spoke_until -= ended_ago
    g._own_voices = type(g._own_voices)(
        [(a - ended_ago, b - ended_ago) for a, b in g._own_voices], maxlen=8
    )
    return g


def test_the_guard_remembers_when_its_voice_played():
    g = _guard(ended_ago=0.0)
    assert g.own_voice_at(g.spoke_until - 1.0) is True
    assert g.own_voice_at(g.spoke_until + 0.1) is False  # 話し終えたあと
    assert g.own_voice_at(g.spoke_until - LENGTH - 0.5) is False  # 鳴り始める前


def test_a_voice_that_did_not_play_is_not_remembered():
    """**反証の側**：鳴らなかった声（止めた・出口が無い）は、話していたことにしない。"""
    g = VoiceLoopGuard()
    g.before_speech()
    g.after_speech(played=False)
    assert g.own_voice_at(time.monotonic() - 0.01) is False


def test_a_voice_spoken_while_listening_is_not_remembered():
    """**反証の側**：聞きながら話した声（調べながらのひとこと・環-bd 段 3）に重ねた家族の声は、自分の声にしない。"""
    g = _guard(ended_ago=0.0, heard=True)
    assert g.own_voice_at(g.spoke_until - 1.0) is False


def test_a_recording_started_before_a_later_short_voice_is_not_own_voice():
    """**反証の側**：前の声のあとで始まり、次の短い声より前に始まった録音は、どちらの声とも重ならない（見直しの指摘）。"""
    g = _guard(ended_ago=3.0)
    started = g.spoke_until + 1.0
    g.before_speech()
    g._voice_from = started + 1.6  # 次の声は録音のあとで鳴り始めた
    g.after_speech(played=True)
    assert g.own_voice_at(started) is False


def _ip(monkeypatch, *, scores, ended_ago=0.5):
    from tests.test_absent_hears_but_does_not_answer import _ip as make

    ip, a = make(present=1.0)
    a.config.recognition.voice_switch_threshold = 0.35  # config.py の既定
    a.config.recognition.voice_stranger_threshold = None  # 知らない声の門はここでは見ない
    ip._voice_scores = lambda v: scores
    g = _guard(ended_ago=ended_ago)
    monkeypatch.setattr("familiar_agent.loop.event_loop.get_shared_voice_guard", lambda: g)
    return ip, g


def _voice(g, *, started_before_end: float):
    return Trigger(
        kind="会話入力",
        query="はいはい",
        source="voice",
        voice=object(),
        arrived=g.spoke_until - started_before_end,
    )


def test_a_non_family_voice_that_started_while_paju_spoke_is_own_voice(monkeypatch):
    ip, g = _ip(monkeypatch, scores={"p1": 0.20, "p2": 0.16})
    assert ip._own_voice_overlap(_voice(g, started_before_end=1.3)) is True


def test_a_family_voice_that_started_while_paju_spoke_is_heard(monkeypatch):
    """**反証の側**：家族の声なら、話し終わりに重ねた返事でも捨てない（出-et・17:15）。"""
    ip, g = _ip(monkeypatch, scores={"p1": 0.66, "p2": 0.12})
    assert ip._own_voice_overlap(_voice(g, started_before_end=3.0)) is False


def test_a_non_family_voice_that_started_after_paju_spoke_is_heard(monkeypatch):
    """**反証の側**：話し終えたあとに始まった声は、家族でなくても、ここでは捨てない（ほかの門が決める）。"""
    ip, g = _ip(monkeypatch, scores={"p1": 0.20})
    assert ip._own_voice_overlap(_voice(g, started_before_end=-0.5)) is False


def test_a_short_voice_without_features_is_heard(monkeypatch):
    """**反証の側**：声の特徴の無い短い声（1.5 秒未満の「うん」）は、家族か比べられないので捨てない（見直しの指摘）。"""
    ip, g = _ip(monkeypatch, scores={"p1": 0.20})
    t = _voice(g, started_before_end=0.8)
    t.voice = None
    assert ip._own_voice_overlap(t) is False


def test_without_any_registered_voice_nothing_is_dropped(monkeypatch):
    """**反証の側**：登録した家族の声が無ければ、家族でないとは言えないので捨てない。"""
    ip, g = _ip(monkeypatch, scores={})
    assert ip._own_voice_overlap(_voice(g, started_before_end=0.8)) is False


def test_an_answer_to_a_confirmation_is_heard(monkeypatch):
    """**反証の側**：確認の問いを言い終える前に始めた答えは、考えているあいだの門と同じく受ける（決定ト）。"""
    ip, g = _ip(monkeypatch, scores={"p1": 0.20})
    ip._confirming = lambda: True
    assert ip._own_voice_overlap(_voice(g, started_before_end=0.5)) is False


def test_a_held_fragment_from_paju_voice_does_not_date_the_next_words(monkeypatch):
    """**反証の側**：パジュの声の最中に始まった短い断片を持ち越し、話し終えたあとに家族が話し始めたら、話し始めはいま。"""
    from familiar_agent.tools.local_stt import LocalSttEngine

    g = _guard(ended_ago=1.0)
    monkeypatch.setattr("familiar_agent.voice_guard._SHARED_VOICE_GUARD", g)
    s = LocalSttEngine.__new__(LocalSttEngine)
    s._held = bytearray(b"x" * 10)
    s._started_at = g.spoke_until - 0.5
    assert s._held_from_own_voice(time.monotonic()) is True
    s._started_at = g.spoke_until + 0.1  # 話し終えたあとに始まった断片は、そのまま
    assert s._held_from_own_voice(time.monotonic()) is False


def test_a_held_own_voice_fragment_is_joined_but_redated(monkeypatch):
    """パジュの声の最中に始まった持ち越しの断片は、捨てずにつなぎ、話し始めは次の言葉のものにする（相談役の指摘・決定ト）。"""
    from familiar_agent.tools.local_stt import LocalSttEngine

    g = _guard(ended_ago=1.0)
    monkeypatch.setattr("familiar_agent.voice_guard._SHARED_VOICE_GUARD", g)
    s = LocalSttEngine.__new__(LocalSttEngine)
    s._held = bytearray(b"own")
    s._held_since = time.monotonic()
    s._started_at = g.spoke_until - 0.5
    s._preroll = __import__("collections").deque()
    s.on_speech_start = None
    before = time.monotonic()
    s._begin_speech()
    assert bytes(s._segment) == b"own"
    assert s._started_at >= before


@pytest.mark.parametrize("kind_source", [("会話入力", "keyboard"), ("機器", "")])
def test_only_voices_are_checked(monkeypatch, kind_source):
    """**反証の側**：キーボードの言葉や機器の知らせは見ない。"""
    ip, g = _ip(monkeypatch, scores={})
    kind, source = kind_source
    t = Trigger(kind=kind, query="はい", source=source, arrived=g.spoke_until - 1.0)
    assert ip._own_voice_overlap(t) is False


def test_the_gate_swallows_the_overlapping_own_voice(monkeypatch):
    import asyncio

    ip, g = _ip(monkeypatch, scores={"p1": 0.20})
    assert asyncio.run(ip._swallow_if_unheard(_voice(g, started_before_end=1.3))) is True


def test_playing_a_beep_does_not_start_an_own_voice():
    """**反証の側**：電子音やアラームを鳴らしても（家の機器へ出ると告げても）、声の鳴り始めにしない（見直しの指摘）。"""
    g = VoiceLoopGuard()
    g.voice_to_home(True)
    assert g._voice_from is None


def test_the_chart_tells_the_guard_when_speech_begins():
    """状態図の話しているに入ると、どの出口の声でも見張りへ鳴り始めを知らせる。"""
    from familiar_agent.loop.paju_state import PajuState

    seen = []
    sm = PajuState.__new__(PajuState)
    sm._on_speech_began = lambda: seen.append(1)
    sm._hold_window = lambda: None
    sm.on_enter_speaking()
    assert seen == [1]


def test_a_short_answer_over_a_confirmation_is_still_delivered(monkeypatch):
    """**反証の側**：確認の問いの言い終わりに重ねた短い「はい」は、次の言葉が来ずに単独で出しても配る（決定ト・相談役の指摘）。
    声の特徴が無いので、ループの門でも捨てない。"""
    import asyncio

    from familiar_agent.tools.local_stt import LocalSttEngine

    g = _guard(ended_ago=4.0)
    monkeypatch.setattr("familiar_agent.voice_guard._SHARED_VOICE_GUARD", g)
    s = LocalSttEngine.__new__(LocalSttEngine)
    s._held = bytearray(b"hai")
    s._held_since = time.monotonic()
    s._started_at = g.spoke_until - 0.5
    written = []

    async def write(audio, *, identify=False):
        written.append(audio)

    s._write = write
    asyncio.run(s._flush_held())
    assert written == [b"hai"]


def test_a_failing_chart_read_falls_back_to_hearing(monkeypatch):
    """**反証の側**：確認待ちを読めなければ、聞くほうへ倒す（`_deaf_to` と同じ）。"""
    ip, g = _ip(monkeypatch, scores={"p1": 0.20})

    def boom():
        raise RuntimeError("chart")

    ip._confirming = boom
    assert ip._own_voice_overlap(_voice(g, started_before_end=1.3)) is False
