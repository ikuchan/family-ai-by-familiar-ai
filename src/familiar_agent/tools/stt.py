"""Speech-to-Text tool using ElevenLabs Scribe API.

Records audio from:
1. Local PC microphone (via sounddevice) — primary
2. Camera RTSP stream (via PyAV) — fallback when no mic is available

Transcription is done via the ElevenLabs /v1/speech-to-text endpoint.
"""

from __future__ import annotations

import asyncio
import io
import logging
import threading
import time
from typing import TYPE_CHECKING

from ..core.model_resource import _HF_LOAD_LOCK, ModelResource

import contextlib
import ctypes
import os

import aiohttp

from .mic import describe_sounddevice_input_failure

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

_CHANNELS = 1  # mono
_ELEVENLABS_STT_URL = "https://api.elevenlabs.io/v1/speech-to-text"


@contextlib.contextmanager
def _suppress_alsa_errors():
    """Suppress ALSA/PortAudio error messages that pollute the terminal.

    On WSL2 and some Linux setups, ALSA writes error messages directly to
    /dev/tty (not stderr). When Textual holds the TTY in raw mode, these
    non-UTF-8 bytes cause a UnicodeDecodeError crash. This context manager
    silences them via the ALSA error handler API and by briefly redirecting
    file descriptors 1 and 2.
    """
    # --- ctypes: replace ALSA's error handler with a no-op ---
    try:
        _ErrorHandlerFunc = ctypes.CFUNCTYPE(
            None,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
        )
        _noop_handler = _ErrorHandlerFunc(lambda *_: None)
        _asound = ctypes.cdll.LoadLibrary("libasound.so.2")
        _asound.snd_lib_error_set_handler(_noop_handler)
        _alsa_silenced = True
    except Exception:
        _alsa_silenced = False

    # --- fd-level redirect: send fd2 (stderr) to /dev/null ---
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    old_stderr_fd = os.dup(2)
    os.dup2(devnull_fd, 2)
    try:
        yield
    finally:
        os.dup2(old_stderr_fd, 2)
        os.close(old_stderr_fd)
        os.close(devnull_fd)
        # Restore default ALSA error handler
        if _alsa_silenced:
            try:
                _asound.snd_lib_error_set_handler(None)
            except Exception:
                pass


#: ほかのモデルが読み終えるのを待つ上限（秒）。過ぎたら待たずに読む（耳が止まったままになるより、同時に読むほうがよい）。
_LOAD_TURN_SEC = 60.0


def _whisper_place(name: str) -> str:
    """モデルの置き場所。手元の控えを先に引き（通信しない）、無ければ外から取る。"""
    from faster_whisper.utils import download_model
    from huggingface_hub.errors import LocalEntryNotFoundError

    if os.path.isdir(name):
        return name
    try:
        place = str(download_model(name, local_files_only=True))
        if os.path.isfile(os.path.join(place, "model.bin")):  # 取る途中で止まった控えは使わない
            return place
    except LocalEntryNotFoundError:
        pass
    logger.info("書き起こしのモデル %s は手元にそろっていないので、外から取る", name)
    return str(download_model(name))


def _build_whisper_model(cfg, place: str):
    """`faster-whisper` のモデルを、置き場所から組む（差し替え点）。"""
    from faster_whisper import WhisperModel

    return WhisperModel(
        place,
        device=cfg.whisper_device,
        compute_type=cfg.whisper_compute_type,
    )


class _WhisperModel(ModelResource):
    """書き起こしのモデルを持つ。

    **縮退する側**である（`fatal=False`）——読めなくても落とさない。書き起こしができない
    だけにする（機器は落ちる前提のもので、モデルが載らないことでターンごと壊すわけには
    いかない）。**マイクが無い構成では `faster-whisper` ごと入っていないことがある**が、
    それは永続的な失敗として型枠が扱うので、呼ぶたびに読み直すことはない（出-c・以前は
    失敗を記憶しておらず、書き起こしのたびに数秒を失っていた）。
    """

    def __init__(self, cfg) -> None:
        super().__init__(name="書き起こし", fatal=False)
        self._cfg = cfg

    def _load(self):
        place = _whisper_place(
            self._cfg.whisper_model
        )  # 外から取ることがあるので、錠の外で済ませる
        # ほかのモデルと同時に読むと、Python 全体が止まるので、順番を待つ（環-be）。
        my_turn = _HF_LOAD_LOCK.acquire(timeout=_LOAD_TURN_SEC)
        if not my_turn:
            logger.warning(
                "ほかのモデルが %.0f 秒読み終えないので、待たずに書き起こしのモデルを読む",
                _LOAD_TURN_SEC,
            )
        try:
            started = time.monotonic()
            model = _build_whisper_model(self._cfg, place)
            took = time.monotonic() - started
        finally:
            if my_turn:
                _HF_LOAD_LOCK.release()
        logger.info(
            "STT: モデルを読んだ（%s・%s・%s・%.1f 秒）",
            self._cfg.whisper_model,
            self._cfg.whisper_device,
            self._cfg.whisper_compute_type,
            took,
        )
        return model


# プロセスで1つだけ持つ。読み込みに数秒かかり VRAM も使うので、呼ばれるたびに読み直す
# わけにはいかない。
_whisper: "_WhisperModel | None" = None
#: 器を 1 つだけ作るための錠。起動の先読みと書き起こしが別のスレッドから同時に来ても、重み（VRAM 約 1.9 GiB）を
#: 二度読まない（器ごとに読む錠を持つので、器が 2 つできると 2 回読む）。
_WHISPER_LOCK = threading.Lock()


def load_whisper_model(cfg):
    """書き起こしモデルを返す（1度だけ読む）。読めなければ `None`。"""
    global _whisper
    with _WHISPER_LOCK:
        if _whisper is None:
            _whisper = _WhisperModel(cfg)
        holder = _whisper
    return holder.ensure()


def ensure_whisper_model(cfg) -> None:
    """起動時にモデルを読む（使う構成のときだけ）。

    **最初の書き起こしを待たせない。** 読み込みに数秒かかる。使わない構成
    （`STT_ENGINE=elevenlabs`）では読まない（VRAM を無駄に占めない）。
    """
    if cfg.engine != "whisper":
        return
    load_whisper_model(cfg)


class STTTool:
    """Record audio and transcribe via ElevenLabs Scribe."""

    def __init__(
        self,
        api_key: str,
        language: str = "ja",
        rtsp_url: str = "",
        engine: str = "elevenlabs",
        stt_config=None,
    ) -> None:
        self.engine = engine
        # モデルの設定（`STTConfig`）。渡されなければ書き起こしの時点で作る。
        self._stt_config = stt_config
        self._api_key = api_key
        self._language = language
        self._rtsp_url = rtsp_url

    # ── public API ────────────────────────────────────────────────────────

    async def record_and_transcribe(self, stop_event: asyncio.Event) -> str:
        """Record until stop_event is set, then transcribe and return text."""
        # Try PC mic first
        audio_bytes = await asyncio.to_thread(self._record_mic, stop_event)

        # Fallback to RTSP camera mic
        if audio_bytes is None and self._rtsp_url:
            logger.info("STT: no local mic, falling back to RTSP camera mic")
            audio_bytes = await self._record_rtsp(stop_event)

        if not audio_bytes:
            return ""

        if self.engine == "whisper":
            return await self._transcribe_whisper(audio_bytes)
        return await self._transcribe_elevenlabs(audio_bytes)

    async def _transcribe_whisper(self, audio_bytes: bytes) -> str:
        """ローカルの `faster-whisper` で書き起こす。

        重い呼び出しなのでスレッドへ逃がす（GPU を回すあいだイベントループを塞がない）。
        失敗しても例外は投げず空文字を返す（従来の経路と同じ degrade）。
        """
        if not audio_bytes:
            return ""
        cfg = self._stt_config
        if cfg is None:
            from ..config import STTConfig

            cfg = STTConfig()
        # 読み終えるのを待つのもループの外で（環-be）。起動直後は先読みが 30 秒ほどかかる。
        model = await asyncio.to_thread(load_whisper_model, cfg)
        if model is None:
            return ""

        def _work() -> str:
            import io

            started = time.monotonic()
            segments, info = model.transcribe(
                io.BytesIO(audio_bytes),
                language=self._language or None,
                vad_filter=True,  # 無音を落とす（幻聴のような書き起こしを抑える）
            )
            text = "".join(seg.text for seg in segments).strip()
            logger.info(
                "STT: 書き起こした（%d 字・%.2f 秒・音声 %.1f 秒）",
                len(text),
                time.monotonic() - started,
                getattr(info, "duration", 0.0),
            )
            return text

        try:
            return await asyncio.to_thread(_work)
        except Exception as e:  # noqa: BLE001
            logger.exception("STT: 書き起こしに失敗した: %s", e)
            return ""

    # ── recording helpers ─────────────────────────────────────────────────

    def _record_mic(self, stop_event: asyncio.Event) -> bytes | None:
        """Block and record from the default microphone until stop_event is set.

        Returns WAV bytes, or None if no microphone is available.
        """
        try:
            import numpy as np
            import sounddevice as sd
            import soundfile as sf
        except ImportError:
            logger.warning("STT: sounddevice/soundfile not installed")
            return None

        chunks: list = []

        try:
            with _suppress_alsa_errors():
                # Use the device's native sample rate to avoid paInvalidSampleRate errors
                device_info = sd.query_devices(kind="input")
                sample_rate = int(device_info["default_samplerate"])

                with sd.InputStream(
                    samplerate=sample_rate,
                    channels=_CHANNELS,
                    dtype="float32",
                ) as stream:
                    logger.info("STT: recording from local mic at %dHz...", sample_rate)
                    start = time.time()
                    while not stop_event.is_set() and time.time() - start < 60:
                        chunk, _ = stream.read(1024)
                        chunks.append(chunk)
                        time.sleep(0.01)  # yield slightly; this is already in a thread
        except sd.PortAudioError as e:
            logger.warning("STT: %s", describe_sounddevice_input_failure(e))
            return None

        if not chunks:
            return None

        audio = np.concatenate(chunks, axis=0)
        buf = io.BytesIO()
        sf.write(buf, audio, sample_rate, format="WAV", subtype="PCM_16")
        return buf.getvalue()

    async def _record_rtsp(self, stop_event: asyncio.Event) -> bytes:
        """Record audio from the RTSP stream using PyAV until stop_event is set.

        PyAV (pip install av) ships pre-built wheels with bundled ffmpeg libs —
        no system ffmpeg installation required.
        """

        def _record_sync() -> bytes:
            try:
                import av
            except ImportError:
                logger.warning("STT: PyAV (av) not installed — RTSP audio unavailable")
                return b""

            try:
                import numpy as np
                import soundfile as sf
            except ImportError:
                logger.warning("STT: numpy/soundfile not installed")
                return b""

            try:
                container = av.open(
                    self._rtsp_url,
                    options={"rtsp_transport": "tcp"},
                )
            except Exception as e:
                logger.warning("STT: RTSP connection failed: %s", e)
                return b""

            try:
                audio_stream = next((s for s in container.streams if s.type == "audio"), None)
                if audio_stream is None:
                    logger.warning("STT: RTSP stream has no audio track")
                    return b""

                resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
                chunks: list = []
                start = time.time()

                for frame in container.decode(audio_stream):
                    if stop_event.is_set():
                        break
                    if time.time() - start > 60:
                        break
                    if not hasattr(frame, "to_ndarray"):
                        continue
                    for resampled in resampler.resample(frame):  # type: ignore[arg-type]
                        chunks.append(resampled.to_ndarray())
            except Exception as e:
                logger.warning("STT: RTSP decode error: %s", e)
                return b""
            finally:
                container.close()

            if not chunks:
                return b""

            audio = np.concatenate(chunks, axis=0)
            buf = io.BytesIO()
            sf.write(buf, audio.flatten(), 16000, format="WAV", subtype="PCM_16")
            duration = len(audio.flatten()) / 16000
            logger.info("STT: RTSP recording captured %.1fs of audio", duration)
            return buf.getvalue()

        return await asyncio.to_thread(_record_sync)

    # ── transcription ─────────────────────────────────────────────────────

    async def _transcribe_elevenlabs(self, audio_bytes: bytes) -> str:
        """Send audio to ElevenLabs Scribe and return the transcript."""
        if not audio_bytes:
            return ""

        headers = {"xi-api-key": self._api_key}
        form = aiohttp.FormData()
        form.add_field(
            "file",
            audio_bytes,
            filename="audio.wav",
            content_type="audio/wav",
        )
        form.add_field("model_id", "scribe_v1")
        form.add_field("tag_audio_events", "false")
        if self._language:
            form.add_field("language_code", self._language)

        try:
            timeout = aiohttp.ClientTimeout(total=60)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(_ELEVENLABS_STT_URL, headers=headers, data=form) as resp:
                    if resp.status != 200:
                        body = await resp.text()
                        logger.warning("STT: ElevenLabs error %d: %s", resp.status, body[:200])
                        return ""
                    data = await resp.json()
                    text: str = data.get("text", "")
                    logger.info("STT: transcribed %d chars", len(text))
                    return text
        except Exception as e:
            logger.warning("STT: transcription failed: %s", e)
            return ""
