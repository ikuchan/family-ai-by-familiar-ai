"""Tests for realtime STT session filtering and deduplication."""

from __future__ import annotations

import asyncio
import contextlib
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from familiar_agent.realtime_stt_session import (
    RealtimeSttController,
    RealtimeSttSession,
    _normalize_for_dedupe,
    create_realtime_stt_controller,
    create_realtime_stt_session,
    should_skip_stt,
)
from familiar_agent.voice_guard import VoiceLoopGuard


def test_normalize_for_dedupe_collapses_spacing_and_trailing_punctuation() -> None:
    assert _normalize_for_dedupe("  こんにちは。 ") == "こんにちは"
    assert _normalize_for_dedupe("Hello   world!!") == "hello world"
    assert _normalize_for_dedupe("「テスト」") == "テスト"


def test_should_skip_stt_drops_bracketed_audio_events() -> None:
    assert should_skip_stt("（水の音）") is True
    assert should_skip_stt("（ドアの閉まる音）") is True
    assert should_skip_stt("（水の音）（水の音）（水の音）") is True
    assert should_skip_stt("こんにちは") is False


@pytest.mark.asyncio
async def test_committed_relay_drops_same_text_within_dedupe_window(monkeypatch) -> None:
    session = RealtimeSttSession("dummy")
    committed_q: asyncio.Queue[str] = asyncio.Queue()
    input_q: asyncio.Queue[str | None] = asyncio.Queue()
    session._incoming_committed = committed_q
    session._committed_queue = input_q

    forwarded: list[str] = []
    session.on_committed = forwarded.append

    ts = iter([100.0, 101.0, 104.5])
    monkeypatch.setattr("familiar_agent.realtime_stt_session._dedupe_now", lambda: next(ts))

    task = asyncio.create_task(session._committed_relay())
    await committed_q.put("こんにちは")
    await committed_q.put(" こんにちは。 ")
    await committed_q.put("こんにちは")
    await asyncio.sleep(0.05)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task

    queued: list[str] = []
    while not input_q.empty():
        item = input_q.get_nowait()
        assert isinstance(item, str)
        queued.append(item)

    assert forwarded == ["こんにちは", "こんにちは"]
    assert queued == ["こんにちは", "こんにちは"]


@pytest.mark.asyncio
async def test_committed_relay_keeps_different_texts(monkeypatch) -> None:
    session = RealtimeSttSession("dummy")
    committed_q: asyncio.Queue[str] = asyncio.Queue()
    input_q: asyncio.Queue[str | None] = asyncio.Queue()
    session._incoming_committed = committed_q
    session._committed_queue = input_q

    ts = iter([200.0, 200.5])
    monkeypatch.setattr("familiar_agent.realtime_stt_session._dedupe_now", lambda: next(ts))

    task = asyncio.create_task(session._committed_relay())
    await committed_q.put("こんにちは")
    await committed_q.put("こんばんは")
    await asyncio.sleep(0.05)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task

    queued: list[str] = []
    while not input_q.empty():
        item = input_q.get_nowait()
        assert isinstance(item, str)
        queued.append(item)

    assert queued == ["こんにちは", "こんばんは"]


@pytest.mark.asyncio
async def test_ensure_connected_replaces_disconnected_client(monkeypatch) -> None:
    class _StaleClient:
        def __init__(self) -> None:
            self.connected = False
            self.closed = False

        async def close(self) -> None:
            self.closed = True

    class _FreshClient:
        instances: list["_FreshClient"] = []

        def __init__(self, api_key: str, language_code: str = "") -> None:
            self.api_key = api_key
            self.language_code = language_code
            self.connected = False
            self.closed = False
            self.on_committed = None
            self.on_partial = None
            _FreshClient.instances.append(self)

        async def connect(self) -> None:
            self.connected = True

        async def close(self) -> None:
            self.closed = True
            self.connected = False

    monkeypatch.setattr("familiar_agent.tools.realtime_stt.RealtimeSttClient", _FreshClient)

    # このテストが見るのは「接続が切れたら担い手を差し替える」ことなので、WebSocket 版を
    # 明示する（既定はローカル＝silero-vad ＋ faster-whisper で、繋ぐ相手がいない）。
    monkeypatch.setenv("STT_ENGINE", "elevenlabs")
    session = RealtimeSttSession("dummy")
    stale = _StaleClient()
    session._stt_client = stale  # type: ignore[assignment]

    reconnected = await session._ensure_connected()

    assert reconnected is True
    assert stale.closed is True
    assert len(_FreshClient.instances) == 1
    fresh = _FreshClient.instances[0]
    assert session._stt_client is fresh
    assert fresh.language_code == "ja"
    assert fresh.on_committed is session._incoming_committed
    assert fresh.on_partial is session._incoming_partial


@pytest.mark.asyncio
async def test_ensure_connected_noop_when_client_is_alive(monkeypatch) -> None:
    session = RealtimeSttSession("dummy")
    session._stt_client = SimpleNamespace(connected=True)

    called = False

    async def _unexpected_connect() -> None:
        nonlocal called
        called = True

    monkeypatch.setattr(session, "_connect_client", _unexpected_connect)

    reconnected = await session._ensure_connected()

    assert reconnected is False
    assert called is False


@pytest.mark.asyncio
async def test_send_audio_uses_latest_client_reference() -> None:
    class _Client:
        def __init__(self) -> None:
            self.sent: list[bytes] = []

        async def send_audio(self, data: bytes) -> None:
            self.sent.append(data)

    session = RealtimeSttSession("dummy")
    first = _Client()
    second = _Client()

    session._stt_client = first  # type: ignore[assignment]
    await session._send_audio(b"first")
    session._stt_client = second  # type: ignore[assignment]
    await session._send_audio(b"second")

    assert first.sent == [b"first"]
    assert second.sent == [b"second"]


@pytest.mark.asyncio
async def test_partial_relay_drops_audio_event_tags() -> None:
    session = RealtimeSttSession("dummy")
    partial_q: asyncio.Queue[str] = asyncio.Queue()
    session._incoming_partial = partial_q

    shown: list[str] = []
    session.on_partial = shown.append

    task = asyncio.create_task(session._partial_relay())
    await partial_q.put("（ドアの閉まる音）")
    await partial_q.put("こんにちは")
    await asyncio.sleep(0.05)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task

    assert shown == ["こんにちは"]


@pytest.mark.asyncio
async def test_committed_relay_drops_recent_tts_echo(monkeypatch) -> None:
    ts = iter([300.0, 300.1, 300.2, 300.3])
    monkeypatch.setattr("familiar_agent.realtime_stt_session._dedupe_now", lambda: next(ts))
    monkeypatch.setattr("familiar_agent.voice_guard._guard_now", lambda: next(ts))

    guard = VoiceLoopGuard(suppression_window_secs=1.0)
    guard.remember("こんにちは")
    guard.after_speech(played=True)

    session = RealtimeSttSession("dummy", voice_guard=guard)
    committed_q: asyncio.Queue[str] = asyncio.Queue()
    input_q: asyncio.Queue[str | None] = asyncio.Queue()
    session._incoming_committed = committed_q
    session._committed_queue = input_q

    task = asyncio.create_task(session._committed_relay())
    await committed_q.put("こんにちは。")
    await asyncio.sleep(0.05)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task

    assert input_q.empty()


@pytest.mark.asyncio
async def test_committed_relay_schedules_restart_after_loop_watchdog(monkeypatch) -> None:
    stt_ts = iter([400.0, 401.0, 402.0, 403.0])
    guard_ts = iter([410.0, 410.1, 410.2, 410.3, 410.4])
    monkeypatch.setattr("familiar_agent.realtime_stt_session._dedupe_now", lambda: next(stt_ts))
    monkeypatch.setattr("familiar_agent.voice_guard._guard_now", lambda: next(guard_ts))

    guard = VoiceLoopGuard(suppression_window_secs=2.0, loop_trigger_count=3)
    guard.remember("おはよう")
    guard.after_speech(played=True)

    session = RealtimeSttSession("dummy", voice_guard=guard)
    committed_q: asyncio.Queue[str] = asyncio.Queue()
    input_q: asyncio.Queue[str | None] = asyncio.Queue()
    session._incoming_committed = committed_q
    session._committed_queue = input_q

    scheduled: list[str] = []
    monkeypatch.setattr(session, "_schedule_restart", lambda reason: scheduled.append(reason))

    task = asyncio.create_task(session._committed_relay())
    await committed_q.put("おはよう")
    await committed_q.put("おはよう")
    await committed_q.put("おはよう")
    await asyncio.sleep(0.05)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task

    assert scheduled == ["watchdog_loop"]


def test_create_realtime_stt_session_uses_stt_language(monkeypatch) -> None:
    monkeypatch.setenv("REALTIME_STT", "true")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "key")
    monkeypatch.setenv("STT_LANGUAGE", "ja")

    session = create_realtime_stt_session()

    assert session is not None
    assert session._language_code == "ja"


def test_create_realtime_stt_controller_wraps_configured_session(monkeypatch) -> None:
    monkeypatch.setenv("REALTIME_STT", "true")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "key")

    controller = create_realtime_stt_controller()

    assert controller is not None
    assert isinstance(controller, RealtimeSttController)


# ── 担い手の名前（GUI の起動メッセージが実物とずれていた）───────────────────────
#
# 起動メッセージが `🎤 Realtime STT ON (ElevenLabs)` の固定文字列で、既定のローカル
# （faster-whisper）で動いていても ElevenLabs と表示していた。どちらで書き起こしている
# かは実機の切り分けで最初に見る情報なので、実物を出す。
#
# 名前は**担い手を選ぶのと同じ判定**から作る。別々に持つと、片方だけ直したときにまた
# ずれる。


def test_the_engine_label_names_the_local_transcriber_by_default() -> None:
    session = RealtimeSttSession("", "ja", stt_config=SimpleNamespace(engine="whisper"))
    assert session.engine_label == "faster-whisper"


def test_the_engine_label_names_elevenlabs_when_switched_back() -> None:
    session = RealtimeSttSession("k", "ja", stt_config=SimpleNamespace(engine="elevenlabs"))
    assert session.engine_label == "ElevenLabs"


def test_the_controller_passes_the_engine_label_through() -> None:
    """GUI が触るのは包み（`RealtimeSttController`）なので、そちらからも読める。"""
    session = RealtimeSttSession("", "ja", stt_config=SimpleNamespace(engine="whisper"))
    assert RealtimeSttController(session).engine_label == "faster-whisper"


# ── `REALTIME_STT=on` でも集音を起こす（実機 2026-09-16 09:16・STT=False）────────
#
# `.env` は `on` だったが、ここだけ `1/true/yes` しか受けず集音が作られなかった。
# `config.py` の `_bool_env` は `on` を真と読み、Test STT ボタンはそちらを見るので
# 「OK」と出る一方で常時集音は無い、という食い違いになる。真偽の読み方は 1 箇所に寄せる。


def test_create_realtime_stt_session_accepts_on_like_the_config_does(monkeypatch) -> None:
    monkeypatch.setenv("REALTIME_STT", "on")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "key")

    assert create_realtime_stt_session() is not None


def test_the_session_makes_the_name_a_word_group(monkeypatch, tmp_path) -> None:
    """`ME.md` の「名前：」が語の組の先頭（先頭の綴りが直すべき語・2026-09-20）。"""
    (tmp_path / "ME.md").write_text(
        "# 私について\n\n名前：パジュ、はじゅ、パチュ\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REALTIME_STT", "true")
    monkeypatch.setenv("STT_ENGINE", "whisper")
    session = create_realtime_stt_session()
    assert session is not None
    assert session._stt_config.word_groups == (("パジュ", ("はじゅ", "パチュ")),)


def test_short_answers_reach_the_loop() -> None:
    """「はい」「うん」は確認待ちへの答えになる（2026-10-13 19:19：「3 分測って」の確認に「はい」と答えたのに、入口の言いよどみの一覧で
    黙って捨てられた）。意味のない音を落とすのは Jev の発話の意味（成立しないもの → 黙る）に任せる。「ま」「ん」は 1 字で、2 字未満として捨てる。"""
    assert should_skip_stt("はい") is False
    assert should_skip_stt("うん") is False


def test_hesitations_are_still_dropped() -> None:
    """**反証の側**：言いよどみは今のまま捨てる。"""
    for word in ("えー", "ええと", "えっと", "あの", "その", "うーん", "んー"):
        assert should_skip_stt(word) is True


@pytest.mark.asyncio
async def test_mic_audio_is_dropped_while_the_chart_says_speaking() -> None:
    """マイクの音は、状態図の声が話しているあいだ送らない（録音の声のあいだも・環-aw 第 5 段）。"""
    voice = {"speaking": True}
    guard = VoiceLoopGuard()
    guard.attach(lambda: voice["speaking"])
    session = RealtimeSttSession("dummy", voice_guard=guard)
    client = AsyncMock()
    client.connected = True
    session._stt_client = client
    await session._send_audio(b"\x00\x00")
    client.send_audio.assert_not_awaited()
    voice["speaking"] = False
    await session._send_audio(b"\x00\x00")
    client.send_audio.assert_awaited_once()


@pytest.mark.asyncio
async def test_audio_is_sent_while_speaking_only_when_the_guard_hears(monkeypatch) -> None:
    """環-bd 段 3：調べながら話しているあいだはマイクの音を送る。**反証の側**：ほかの話のあいだは送らない。"""
    from familiar_agent.config import AgentConfig
    from familiar_agent.voice_guard import VoiceLoopGuard

    monkeypatch.setattr(AgentConfig, "audio_device", "YVC-300")  # 試験の共通の準備は空にしている

    class _Client:
        def __init__(self) -> None:
            self.sent: list[bytes] = []

        async def send_audio(self, data: bytes) -> None:
            self.sent.append(data)

    guard = VoiceLoopGuard()
    guard.attach(lambda: True)
    guard.voice_to_home(True)
    session = RealtimeSttSession("dummy", voice_guard=guard)
    client = _Client()
    session._stt_client = client  # type: ignore[assignment]
    session._mic_capture = type("Mic", (), {"device_name": "Yamaha YVC-300 Pro"})()  # type: ignore[assignment]
    await session._send_audio(b"dropped")
    guard.hear_this_voice(True)  # 呼び手が、この声で聞くと告げた
    await session._send_audio(b"sent")
    # **反証の側（見直しの指摘）**：マイクが家の機器でなければ（既定の入力へ落ちた）、自分の声が消えないので送らない。
    session._mic_capture = type("Mic", (), {"device_name": "内部オーディオ"})()  # type: ignore[assignment]
    await session._send_audio(b"internal")
    assert client.sent == [b"sent"]
