"""TTS tool - voice of the embodied agent.

Built-in tools:
- say(text): speak aloud. 合成の担い手は TTS_ENGINE で決まる（gemini＝Gemini TTS・既定／
  sbv2＝ローカルの Style-Bert-VITS2／elevenlabs＝外部 API）。角括弧タグ [cheerful] を
  渡せるのは解する担い手だけ。
  When ELEVENLABS_API_KEY is unset, runs in display-only (silent) mode — text is shown but not spoken.
Config: ELEVENLABS_API_KEY, TTS_VOICE_ID, GO2RTC_URL, TTS_OUTPUT.

**主と控えの 2 段**（環-v・2026-09-24）。主が話せなかったら控え（既定は SBV2）で 1 回だけ
話し直す。主は外の API なのでネットが切れれば黙るが、家に居る相手からは壊れたのと区別が
つかない。控えはローカルで動くので、そこだけは代えられない。控えは起動時から温めておく。

担い手ごとに渡す文が違う（`_text_for_synth`）。ElevenLabs は漢字を読めないので全文を
ひらがなに、SBV2 は `pyopenjtalk` の読み違いだけを表で直し、Gemini はそのまま渡す。
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import logging
import os
import queue
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import urllib.request
import wave
from pathlib import Path
from typing import AsyncGenerator, cast
from urllib.parse import quote

from ..core import redact
from ..voice_guard import VoiceLoopGuard, get_shared_voice_guard

logger = logging.getLogger(__name__)


def _write_pcm_as_wav(
    pcm_bytes: bytes, sample_rate: int = 16000, tmp_dir: str | None = None
) -> str:
    """Write raw 16-bit mono PCM bytes to a temp WAV file and return the path.

    Builds the 44-byte WAV/RIFF header without any external dependency.
    """
    num_channels = 1
    bits_per_sample = 16
    byte_rate = sample_rate * num_channels * bits_per_sample // 8
    block_align = num_channels * bits_per_sample // 8
    data_size = len(pcm_bytes)
    file_size = 36 + data_size  # RIFF chunk size = file_size - 8

    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        file_size,
        b"WAVE",
        b"fmt ",
        16,  # fmt chunk size
        1,  # PCM format
        num_channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        data_size,
    )

    suffix = ".wav"
    kwargs: dict = {"suffix": suffix, "delete": False}
    if tmp_dir:
        kwargs["dir"] = tmp_dir
    with tempfile.NamedTemporaryFile(**kwargs) as f:
        f.write(header)
        f.write(pcm_bytes)
        return f.name


def _write_tmp_audio(data: bytes, suffix: str = ".mp3") -> str:
    """Write raw audio bytes to a temp file and return the path."""
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(data)
        return f.name


_GO2RTC_CACHE = Path.home() / ".cache" / "embodied-claude" / "go2rtc"
# On Windows the binary is go2rtc.exe; on other platforms there is no extension.
_GO2RTC_BIN = _GO2RTC_CACHE / "go2rtc"
_GO2RTC_CONFIG = _GO2RTC_CACHE / "go2rtc.yaml"


def _ensure_go2rtc(api_url: str) -> None:
    """Start go2rtc if it's not already running."""
    try:
        urllib.request.urlopen(f"{api_url}/api", timeout=2)
        return  # already running
    except Exception:
        pass

    if not _GO2RTC_BIN.exists():
        logger.warning("go2rtc binary not found at %s", _GO2RTC_BIN)
        return
    if not _GO2RTC_CONFIG.exists():
        logger.warning("go2rtc config not found at %s", _GO2RTC_CONFIG)
        return

    logger.info("Starting go2rtc...")
    subprocess.Popen(
        [str(_GO2RTC_BIN), "-config", str(_GO2RTC_CONFIG)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    import time

    for _ in range(10):
        time.sleep(0.5)
        try:
            urllib.request.urlopen(f"{api_url}/api", timeout=1)
            logger.info("go2rtc started")
            return
        except Exception:
            continue
    logger.warning("go2rtc did not start in time")


# 自分で起こした合成サーバー。終了時に止めるために持つ（人が別に立てたものは触らない）。
# 角括弧タグ（[cheerful] など）を指示として解する担い手とモデル。ここに載っていないものには
# 渡さない——解さないモデルへ渡せば、そのまま音になるか、音素として崩れる。ElevenLabs でも
# 解するのは `eleven_v3` だけで、既定の flash は解さない。
TAG_AWARE_ENGINES = ("elevenlabs",)
TAG_AWARE_MODELS = ("eleven_v3",)
DEFAULT_ELEVENLABS_MODEL = "eleven_flash_v2_5"

#: Gemini TTS の既定（環-v・`根拠台帳` §45）。実機で詰まった 5 文を漢字のまま 5/5 で読み、
#: 感情も 3 つとも聞き分けられた組み合わせ。同じモデルでも声で変わる。
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash-lite-tts"
DEFAULT_GEMINI_VOICE = (
    "ja-jp-commercial-3"  # 出-cs・本人の決定（`config.TTSConfig.gemini_voice` と同じ）
)

#: Gemini の逐次の返りは生 PCM（24kHz・16bit・mono）。一括のときだけ WAV で返る。
GEMINI_RATE = 24000


_sbv2_proc: "subprocess.Popen | None" = None

#: 控えを起こすのに要る空き（GB・GPU と主記憶）。使うのは 1.9 と 2.3（2027-01-02 実測）。夜の学習が GPU を使っている
#: あいだは足りなくなるので、起こさない（環-by）。
_SPARE_NEEDS_GB = (2.5, 4.0)
#: 起こした控えが話せるようになるのを待つ上限と、見に行く間隔（秒）。読み込みは 13 秒（2027-01-02 実測）。
_SPARE_WAKE_SEC = 40.0
_SPARE_POLL_SEC = 0.5
#: 控えを使わないまま、これだけたったら止める（秒・〔仮〕）。
_SPARE_REST_SEC = 1800.0
#: 控えを起こし始めたときに鳴らす録音の言葉（2027-01-02・本人の選択）。録音は `scripts/gen_credit_voices.py` が作る。
SPARE_WAKING = "声の準備をしています。少し待ってね。"
_SPARE_WAKING_WAV = Path(__file__).resolve().parent.parent / "sounds" / "spare_waking.wav"
_spare_lock = threading.Lock()
_spare_rest: "threading.Timer | None" = None


def stop_sbv2_server() -> None:
    """自分で起こした合成サーバーを止める。

    **GPU を握り続けさせない。** モデルを載せたまま残ると、他の作業で GPU を使うときに
    邪魔になる。次の起動で読み込み（実測 2.8 秒）をやり直すことになるが、それは払える。

    自分が起こしていないなら何もしない。人が別に立てている場合がある。
    """
    global _sbv2_proc, _spare_rest
    if _spare_rest is not None:
        _spare_rest.cancel()
        _spare_rest = None
    proc = _sbv2_proc
    _sbv2_proc = None
    if proc is None or proc.poll() is not None:
        return
    logger.info("SBV2 の合成サーバーを止める")
    with contextlib.suppress(Exception):
        proc.terminate()


def _sbv2_is_alive(url: str) -> bool:
    """合成サーバーが応えるか。"""
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=2) as resp:
            return resp.status == 200
    except Exception:  # noqa: BLE001
        return False


def _spawn_sbv2(cfg) -> None:
    """合成サーバーを起こす（別プロセス・SBV2 専用の venv で走らせる）。

    本体の venv では動かない（Python と torch の版が違う）。`SBV2_PYTHON` が指す
    インタプリタで `scripts/sbv2_server.py` を実行する。
    """
    python = Path(os.path.expanduser(cfg.sbv2_python))
    script = Path(__file__).resolve().parents[3] / "scripts" / "sbv2_server.py"
    if not python.exists():
        logger.warning("SBV2 の python が見つからない（合成は使えない）: %s", python)
        return
    if not script.exists():
        logger.warning("SBV2 のサーバーが見つからない: %s", script)
        return
    env = dict(os.environ)
    env["SBV2_MODEL"] = cfg.sbv2_model
    env["SBV2_MODEL_DIR"] = os.path.expanduser(cfg.sbv2_model_dir)
    # url から待ち受け先を渡す（既定 127.0.0.1:5001）。
    host_port = cfg.sbv2_url.split("//", 1)[-1]
    if ":" in host_port:
        env["SBV2_HOST"], env["SBV2_PORT"] = host_port.split(":", 1)
    logger.info("SBV2 の合成サーバーを起こす（%s・モデル %s）", python, cfg.sbv2_model)
    global _sbv2_proc
    _sbv2_proc = subprocess.Popen(
        [str(python), str(script)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
    )


def _gemini_client(api_key: str):
    """Gemini の口（差し替え点）。**鍵ごとに 1 つだけ持つ。**

    `genai.Client` は接続の設定を抱えるので、発話のたびに作ると支度を払い直すことになる。
    """
    global _gemini_clients
    client = _gemini_clients.get(api_key)
    if client is None:
        from google import genai

        client = genai.Client(api_key=api_key)
        _gemini_clients[api_key] = client
    return client


_gemini_clients: dict = {}


def ensure_sbv2_server(cfg, *, engine: str, output: str) -> None:
    """起動時に合成サーバーを起こす（使う構成のときだけ）。

    **待たない。** モデルの読み込みに十数秒かかるので、起動を塞がずに投げておく。最初の
    発話までに間に合わなければ、その1回だけ話せない（degrade して次から鳴る）。

    主が Gemini なら、控えの SBV2 は起こさない（環-by・本人の決定 2027-01-02）。回数切れで断られたときに `_wake_spare` が
    起こす。断られたときに起こす道は Gemini にしか無いので、ほかの主の控えは起動時から起こす。

    使わない構成（別のエンジン・音を出さない）では起こさない。GPU と十数秒を無駄にしない。
    """
    if output == "silent":
        return
    spare = getattr(cfg, "fallback_engine", "")
    if engine != "sbv2" and not (spare == "sbv2" and engine != "gemini"):
        return
    if _sbv2_is_alive(cfg.sbv2_url):
        return
    _spawn_sbv2(cfg)


def _free_gb() -> tuple[float, float]:
    """GPU と主記憶の空き（GB）。GPU を読めなければ 0。"""
    gpu = 0.0
    with contextlib.suppress(Exception):
        import torch

        gpu = torch.cuda.mem_get_info()[0] / 1e9
    with open("/proc/meminfo", encoding="ascii") as f:
        ram = next(int(line.split()[1]) for line in f if line.startswith("MemAvailable"))
    return gpu, ram / 1e6


def _refused_for_quota(error: Exception) -> bool:
    """1 日の回数の枠が尽きて断られたか（429）。1 分あたりの枠と残高切れも同じ符号で返るので、枠の名前で分ける。"""
    return "RESOURCE_EXHAUSTED" in str(error) and "per_day" in str(error)


def _wake_spare() -> None:
    """控えの合成サーバーを起こす（環-by）。待たない。空きが足りなければ起こさない。

    起こしてあれば何もしない。読み込めずに終わったものも、休ませる時計が片付けるまでは起こし直さない（返事のたびに
    待たせない）。
    """
    from ..config import TTSConfig

    cfg = TTSConfig()
    with _spare_lock:
        if _sbv2_proc is None and not _sbv2_is_alive(cfg.sbv2_url):
            gpu, ram = _free_gb()
            if gpu < _SPARE_NEEDS_GB[0] or ram < _SPARE_NEEDS_GB[1]:
                logger.warning(
                    "控えの声を起こせない（空きが足りない・GPU %.1f GB・主記憶 %.1f GB）", gpu, ram
                )
                return
            _spawn_sbv2(cfg)
    _rest_spare(True)


def _spare_is_waking(url: str) -> bool:
    """自分で起こした控えが、まだ読み込んでいる途中か。"""
    proc = _sbv2_proc
    return proc is not None and proc.poll() is None and not _sbv2_is_alive(url)


def _wait_for_spare(url: str) -> None:
    """自分で起こした合成サーバーが、読み込みを終えて応えるまで待つ。起こしていなければ待たない。

    上限まで待っても応えなければ止める（次の返事も同じだけ待たせない）。
    """
    limit = time.monotonic() + _SPARE_WAKE_SEC
    while (proc := _sbv2_proc) is not None and proc.poll() is None:
        if _sbv2_is_alive(url):
            return
        if time.monotonic() > limit:
            logger.warning("控えの声が %.0f 秒で起きなかったので止めた", _SPARE_WAKE_SEC)
            proc.terminate()
            return
        time.sleep(_SPARE_POLL_SEC)


def _rest_spare(later: bool) -> None:
    """控えを止める時計を、置き直す（`later`）か外す。使っているあいだは外す。自分で起こしていなければ置かない。

    もう落ちている控えの時計は動かさない（返事が続いても、片付けて起こし直せるように）。
    """
    global _spare_rest
    with _spare_lock:
        if _spare_rest is not None:
            if _sbv2_proc is not None and _sbv2_proc.poll() is not None:
                return
            _spare_rest.cancel()
            _spare_rest = None
        if later and _sbv2_proc is not None:
            _spare_rest = threading.Timer(_SPARE_REST_SEC, stop_sbv2_server)
            _spare_rest.daemon = True
            _spare_rest.start()


class _SynthRefused(Exception):
    """合成の担い手が断った（返りの文を持つ・`_say_elevenlabs` がそのまま返す）。"""


class TTSTool:
    """Text-to-speech using ElevenLabs, played via go2rtc camera speaker and/or local speaker."""

    def __init__(
        self,
        api_key: str,
        voice_id: str,
        go2rtc_url: str = "http://localhost:1984",
        go2rtc_stream: str = "tapo_cam",
        output: str = "local",
        voice_guard: VoiceLoopGuard | None = None,
        engine: str = "elevenlabs",
        sbv2_url: str = "http://127.0.0.1:5001",
        sbv2_style: str = "Neutral",
        sbv2_weight: float = 1.0,
        elevenlabs_model: str = DEFAULT_ELEVENLABS_MODEL,
        careful_model: str = "eleven_v3",
        speed: float = 0.9,
        gemini_model: str = DEFAULT_GEMINI_MODEL,
        gemini_voice: str = DEFAULT_GEMINI_VOICE,
        gemini_api_key: str = "",
        fallback_engine: str = "",
    ) -> None:
        self.engine = engine
        # Gemini TTS と、主が話せなかったときの控え（環-v・2026-09-24）。
        self.gemini_model = gemini_model
        self.gemini_voice = gemini_voice
        self.gemini_api_key = gemini_api_key
        self.fallback_engine = fallback_engine
        self.elevenlabs_model = elevenlabs_model
        # じっくり読む声と、読み上げの速さ（環-u・2026-09-21）。
        self.careful_model = careful_model
        self.speed = float(speed)
        self.sbv2_url = sbv2_url
        self.sbv2_style = sbv2_style
        self.sbv2_weight = sbv2_weight
        self.api_key = api_key
        self.voice_id = voice_id
        self.go2rtc_url = go2rtc_url
        self.go2rtc_stream = go2rtc_stream
        # "local" = PC speaker only, "remote" = camera speaker only, "both" = both simultaneously
        self.output = output
        self._voice_guard = voice_guard or get_shared_voice_guard()
        # Serialize concurrent say() calls so audio never overlaps
        self._lock = asyncio.Lock()
        # 返事 1 つ（分けて話す長い返事も）を話し終わるまで、ほかの声を待たせる（出-dh 段 1 の直し）。`_lock` は 1 回の再生。
        self._reply_lock = asyncio.Lock()
        if self.api_key:
            _ensure_go2rtc(self.go2rtc_url)

    @property
    def understands_tags(self) -> bool:
        """この担い手が角括弧タグを指示として解するか。

        整え方・`say` の説明・規則の3箇所がこの1つの値を見る。担い手を切り替えたときに
        どれかだけが取り残されないようにするためである。
        """
        return self.engine in TAG_AWARE_ENGINES and self.elevenlabs_model in TAG_AWARE_MODELS

    def _clean_for_speech(self, text: str) -> str:
        """声にする前に整える。丸括弧のト書きは常に落とす（読み上げても意味が無い）。

        角括弧タグは、解する担い手にだけ残す。
        """
        from .._ui_helpers import clean_spoken_text, strip_stage_directions

        if self.understands_tags:
            return strip_stage_directions(text)
        return clean_spoken_text(text)

    def _elevenlabs_payload(self, text: str, *, careful: bool = False) -> dict:
        """ElevenLabs へ送る中身（環-u・2026-09-21）。

        `careful` は**じっくり読む声**（既定 `eleven_v3`）。漢字を読めるので**ひらがな化を
        通さない**。合成に 3.4 秒かかるので、主LLM が外への問い合わせの返りで話すときだけ使う
        （`core/voice_rules.careful_voice`）。`speed` は両方に掛ける（既定 0.9・1.0 は速すぎた）。
        """
        model = (
            getattr(self, "careful_model", "eleven_v3")
            if careful
            else getattr(self, "elevenlabs_model", DEFAULT_ELEVENLABS_MODEL)
        )
        body = text if careful else self._text_for_synth(text, engine="elevenlabs")
        return {
            "text": body,
            "model_id": model,
            "voice_settings": {
                "stability": 0.5,
                "similarity_boost": 0.75,
                "speed": float(getattr(self, "speed", 0.9)),
            },
        }

    def _text_for_synth(self, text: str, engine: str = "") -> str:
        """合成器へ渡す文。担い手ごとに、必要なぶんだけ直す。

        - `elevenlabs`：漢字を読めないので全文をひらがなに（環-t・出-ac）
        - `sbv2`：自前で読むが `pyopenjtalk` の読み違いが残るので**表の分だけ**当てる（環-v）
        - `gemini`：**何もしない**。漢字をそのまま読めることが選んだ理由である（環-v）

        声の門（`voice_guard`）へは元の文を渡す——書き起こし（漢字まじり）との照合に使うため。
        """
        from ..core.reading import fix_readings, for_speech

        engine = (
            engine or self.engine
        )  # 控えの担い手で作るときは、その担い手の読み（出-dh 段 1 の直し）
        if engine == "elevenlabs":
            return for_speech(text)
        if engine == "sbv2":
            return fix_readings(text)
        return text

    async def say(
        self, text: str, output: str | None = None, *, gain: float = 1.0, careful: bool = False
    ) -> str:
        """声に出す。合成の担い手は `engine` で決まる。`gain` はこの 1 回の再生にだけ掛ける倍率。

        `output`："local"＝PC のスピーカー／"remote"＝カメラのスピーカー（go2rtc）／
        "both"＝両方／"silent"＝出さない（実機テスト用・**合成も走らせない**）。

        同時に呼ばれても音が重ならないよう、`self._lock` で直列にする。
        """
        if output is None:
            output = self.output
        if output == "silent":
            return f"Said (silent): {text[:60]}"
        reply_lock = self.__dict__.setdefault(
            "_reply_lock", asyncio.Lock()
        )  # `__new__` で組んだ道具にも
        async with reply_lock:
            return await self._say_locked(text, output, gain=gain, careful=careful)

    async def _say_locked(self, text: str, output: str, *, gain: float, careful: bool) -> str:
        """`say` の中身（返事 1 つぶんの錠の中）。"""
        from ..core.voice_rules import split_for_speech

        self._gain = gain  # この 1 回の再生にだけ効く（`_play_paths`／`_play_local` が読む）
        # 長い返事は 100 字以内に分け、話しながら次を作る（出-dh 段 1 の直し・本人の決定イ）。担い手ごとの道は
        # 200 字を超えた文を切っていた。短い返事は、いまの 1 回の道のまま。
        parts = split_for_speech(self._clean_for_speech(text))
        if len(parts) > 1:
            return await self._say_parts(parts, output, careful=careful)
        result = await self._say_with(self.engine, text, output, careful=careful)
        # 控えへ落ちる（環-v）。控え（`TTS_FALLBACK`）はローカルの SBV2。回数切れで断られたときに起こす・環-by。
        # **1 回だけ**。控えでも駄目なら、主の言い分をそのまま返す（何が起きたかが残る）。
        # 控えは既存のテストが `__new__` で組む道具にも無い。他の後付けの属性（`speed`・
        # `careful_model`）と同じく `getattr` で受ける。
        fallback = getattr(self, "fallback_engine", "")
        if not result.startswith("Said:") and fallback and fallback != self.engine:
            logger.warning(
                "%s で話せなかったので控え（%s）へ落ちる（%s）",
                self.engine,
                fallback,
                redact.chars(text),
            )
            spare = await self._say_with(fallback, text, output, careful=careful)
            if spare.startswith("Said:"):
                return spare
        return result

    async def _say_with(self, engine: str, text: str, output: str, *, careful: bool) -> str:
        """担い手を 1 つ名指しで合成する。主にも控えにも同じ口を使う。

        声ごとに、どの担い手で話したかを 1 行残す（知-ak-に）。`.env` が担い手の決定を上書きしていても
        ログから気づけなかった。中身は出さず、字数と秒だけ。
        """
        started = time.monotonic()
        if engine == "sbv2":
            result = await self._say_sbv2(text, output)
        elif engine == "gemini":
            result = await self._say_gemini(text, output)
        else:
            result = await self._say_elevenlabs(text, output, careful=careful)
        took = time.monotonic() - started
        if result.startswith("Said:"):
            logger.info("TTS: %s で話した（%d 字・%.2f 秒）", engine, len(text), took)
        else:
            logger.info("TTS: %s で話せなかった（%d 字・%.2f 秒）", engine, len(text), took)
        return result

    async def _say_gemini(self, text: str, output: str) -> str:
        """Gemini TTS で合成して鳴らす（環-v・2026-09-24）。

        **逐次で受け取る。** 最初の音までが 0.98 秒、音が全部そろうまでは長文で 3.9 秒で、
        待ちを決めるのは前者である（`根拠台帳` §45）。

        **合成しながら鳴らす**（出-by・2026-10-13）。出口がこの機体で `pw-play` があれば、最初の生の音が届いた時点で
        鳴らし始める（`_stream_gemini`）。10/12 23:59 の答えは、最初の音 0.91 秒に対し全部そろうまで 3.62 秒待っていた。
        WAV で届いた・カメラのスピーカー・`pw-play` が無いときは、今までどおり溜めてから鳴らす。

        サーバーが返さなくても例外は投げない。話せなかったことだけを返す。
        """
        text = self._clean_for_speech(text)
        if not text:
            return "Said: (nothing to speak after cleaning)"

        async with self._lock:
            voice_guard = self._voice_guard or get_shared_voice_guard()
            self._voice_guard = voice_guard
            played_via: list[str] = []
            tmp_path: str | None = None
            voice_guard.remember(text)
            try:
                binary = _pw_play_binary() if output == "local" else None
                try:
                    if binary:
                        state, audio, is_wav = await asyncio.to_thread(
                            self._stream_gemini, text, binary
                        )
                        if state == "played":
                            played_via = ["local"]
                            return f"Said: {text[:50]}... (via local・逐次)"
                        if state == "failed":
                            return f"話せなかった（合成に失敗）: {redact.chars(text)}"
                    else:
                        audio, is_wav = await asyncio.to_thread(self._synth_gemini, text)
                except Exception as e:  # noqa: BLE001
                    logger.warning("Gemini で合成できなかったので話せなかった: %s", e)
                    return f"話せなかった（合成に失敗）: {redact.chars(text)}"
                if not audio:
                    return f"話せなかった（音が返らなかった）: {redact.chars(text)}"
                tmp_path = (
                    _write_tmp_audio(audio, suffix=".wav")
                    if is_wav
                    else _write_pcm_as_wav(audio, sample_rate=GEMINI_RATE)
                )
                played_via = await self._play_paths(tmp_path, output)
                if not played_via:
                    return "話せなかった（鳴らせる出力が無い）"
                return f"Said: {text[:50]}... (via {', '.join(played_via)})"
            finally:
                if played_via:
                    voice_guard.remember(text)
                if tmp_path is not None:
                    with contextlib.suppress(OSError):
                        os.unlink(tmp_path)

    async def voice_for_device(self, text: str) -> AsyncGenerator[bytes, None]:
        """端末へ送る返事の声。家と同じく、Gemini で話せなければ控え（SBV2）で作る（出-fj・本人の選択 2027-01-02）。

        途中まで話した声は、控えで言い直さない。控えでも作れなければ、Gemini の失敗を呼び手へ投げる（字だけ届く）。
        """
        spoke = False
        failed: "Exception | None" = None
        try:
            async with contextlib.aclosing(self._gemini_for_device(text)) as voices:
                async for chunk in voices:
                    spoke = True
                    yield chunk
        except Exception as e:  # noqa: BLE001
            failed = e
        if not spoke and self._wakes_spare() and self._clean_for_speech(text):
            try:
                async with contextlib.aclosing(self._spare_for_device(text)) as voices:
                    async for chunk in voices:
                        yield chunk
                return
            except Exception as e:  # noqa: BLE001
                logger.warning("TTS: 端末への声を控えでも作れなかった（%s）", type(e).__name__)
        if failed is not None:
            raise failed

    async def _spare_for_device(self, text: str) -> AsyncGenerator[bytes, None]:
        """控えの声を、端末へ送る生の音で返す。起きる途中なら、先に空の音（溜めずに流す合図）と、待ってほしいという録音を返す。"""
        from ..core.voice_rules import split_for_speech
        from ..io.device_link import wav_pcm

        text = self._clean_for_speech(text)
        if await asyncio.to_thread(_spare_is_waking, self.sbv2_url):
            yield b""
            yield await asyncio.to_thread(wav_pcm, str(_SPARE_WAKING_WAV), _SPARE_WAKING_WAV.name)
        made = 0
        for part in split_for_speech(text):
            # 1 つ作れなくても、残りは話す（家の `_say_parts` と同じ）
            try:
                wav = await self._synth_sbv2(part)
                pcm = await asyncio.to_thread(wav_pcm, io.BytesIO(wav), "控えの声")
            except Exception as e:  # noqa: BLE001
                logger.warning("TTS: 控えの声の 1 つを作れなかった（%s）", type(e).__name__)
                continue
            if pcm:
                made += 1
                yield pcm
        if not made:
            raise OSError("控えから音が返らなかった")
        logger.info("TTS: 端末への声を控え（sbv2）で作った（%d 字）", len(text))

    async def _gemini_for_device(self, text: str) -> AsyncGenerator[bytes, None]:
        """端末へ送る返事の声（端-c c5・案 A・本人の決定 2026-12-12）。家と同じ字の整え方と同じ合成で、鳴らさずに生の音
        （`GEMINI_RATE`・16 bit・1 ch）を届いたそばから返す。

        声が家と同じことがいちばん大事なので、家の声が Gemini でなければ作らない。合成の失敗は呼び手へ投げる。家の声の錠は取らない（家では鳴らさない）。
        WAV で届いたら、家と同じく全部そろえてから 1 つの WAV として読み、24 kHz でなければ送らない（違う高さに聞こえる）。
        声にした字は家の声の見張りに覚えさせない（見張りは家が話しているあいだいちばん新しい声とだけ比べるので、端末の声で
        上書きすると、家自身の声のかけらを人の言葉と取り違える）。
        """
        if self.engine != "gemini":
            logger.info("TTS: 端末への声は作らない（家の声が Gemini でない・%s）", self.engine)
            return
        text = self._clean_for_speech(text)
        if not text:
            return
        stop = threading.Event()  # 呼び手がやめたら、受け取る側にもやめさせる
        items = self._gemini_items(text, stop=stop)
        try:
            while True:
                try:
                    item = await asyncio.to_thread(items.get, True, _STREAM_IDLE_SEC)
                except queue.Empty:
                    logger.warning(
                        "TTS: Gemini の音が届かないので端末への声を止めた（%.1f 秒）",
                        _STREAM_IDLE_SEC,
                    )
                    return
                if item is None:
                    return
                if isinstance(item, Exception):
                    raise item
                data, mime = cast("tuple[bytes, str]", item)
                if "wav" in mime:
                    pcm = await self._whole_wav(data, items)
                    if pcm:
                        yield pcm
                    return
                yield data
        finally:
            stop.set()

    @staticmethod
    async def _whole_wav(first: bytes, items: "queue.Queue[object]") -> bytes:
        """WAV で届いた音を、残りも受けて 1 つの WAV として読み、中の音を返す。24 kHz・16 bit・1 ch でなければ空。"""
        parts = [first]
        while True:
            try:
                rest = await asyncio.to_thread(items.get, True, _STREAM_IDLE_SEC)
            except queue.Empty:
                break
            if rest is None:
                break
            if isinstance(rest, Exception):
                raise rest
            parts.append(cast("tuple[bytes, str]", rest)[0])
        with wave.open(io.BytesIO(b"".join(parts))) as w:
            shape = (w.getframerate(), w.getsampwidth(), w.getnchannels())
            if shape != (GEMINI_RATE, 2, 1):
                logger.warning(
                    "TTS: 端末への声が 24 kHz・16 bit・1 ch でないので送らない（%s）", shape
                )
                return b""
            return w.readframes(w.getnframes())

    def _gemini_config(self):
        """Gemini TTS の呼び出しの設定（声の名前）。溜める道と逐次に鳴らす道で同じものを使う。"""
        from google.genai import types

        return types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=self.gemini_voice)
                )
            ),
        )

    def _gemini_items(
        self, text: str, stop: "threading.Event | None" = None
    ) -> "queue.Queue[object]":
        """Gemini の逐次の返りを、別のスレッドで受けて列へ入れる。

        列に入るのは（音, mime）・終わりの `None`・失敗の例外。受け手は `_STREAM_IDLE_SEC` を上限に待つ（Gemini が
        途中で黙っても、声の錠を握ったまま返らなくならないように）。逐次に鳴らす道と溜めてから鳴らす道が使う。
        """
        client = _gemini_client(self.gemini_api_key)
        config = self._gemini_config()
        items: "queue.Queue[object]" = queue.Queue()

        def _read() -> None:
            try:
                for chunk in client.models.generate_content_stream(
                    model=self.gemini_model,
                    contents=self._text_for_synth(text, engine="gemini"),
                    config=config,
                ):
                    if stop is not None and stop.is_set():
                        break  # 呼び手がやめた（端末への声・聞かれない音を作り続けない）
                    parts = (chunk.candidates[0].content.parts or []) if chunk.candidates else []
                    for part in parts:
                        blob = getattr(part, "inline_data", None)
                        if blob is not None and blob.data:
                            items.put((blob.data, str(blob.mime_type or "")))
                items.put(None)
            except Exception as e:  # noqa: BLE001
                # 回数切れで断られたら、控えを起こす（環-by。端末への声も同じ・出-fj）。
                if self._wakes_spare() and _refused_for_quota(e):
                    with contextlib.suppress(Exception):
                        _wake_spare()
                items.put(e)

        threading.Thread(target=_read, daemon=True, name="tts-stream").start()
        return items

    def _wakes_spare(self) -> bool:
        """断られたときに SBV2 を起こす構成か（主が Gemini、控えが SBV2）。"""
        return self.engine == "gemini" and getattr(self, "fallback_engine", "") == "sbv2"

    def _stream_gemini(self, text: str, binary: str) -> "tuple[str, bytes, bool]":
        """Gemini から逐次に受け取りながら、`pw-play` の標準入力へ流し込んで鳴らす（出-by）。

        返りは（結果, 届いた音, WAV か）。結果は `played`（1 つでも鳴らした。途中で止まっても控えへは落ちない。同じ文を
        頭から 2 回聞かせないため）・`buffered`（WAV で届いたので、溜めた音を呼び手が今までどおり鳴らす）・`failed`
        （何も鳴らさないうちに失敗。呼び手は控えへ落ちる）。音が `_STREAM_IDLE_SEC` 届かなければ止める。
        """
        items = self._gemini_items(text)
        started = time.monotonic()
        first: "float | None" = None
        began = 0.0
        buf: list[bytes] = []
        proc: "subprocess.Popen | None" = None
        locked = False
        sink = _sink_state_or_unknown()
        target = _pw_target()
        get_shared_voice_guard().voice_to_home(target is not None)  # 家の機器へ出るか（環-bd 段 3）
        where = target or "既定"
        watch: "threading.Timer | None" = None
        # 書き込みごとの「書き終えた」印と、止めるかを決める鍵。印は鍵の中で立て、見張りは鍵の中で印を見てから
        # 止める（書き終えた直後や次の塊の書き込み中に、前の塊の見張りが鳴っても止めない）。
        guard = threading.Lock()
        stalled: list[bool] = []
        margin = _play_margin()

        def _stalled(p: "subprocess.Popen", done: threading.Event) -> None:
            with guard:
                if done.is_set():
                    return
                stalled.append(True)
                logger.warning(
                    "TTS: 音の出口が止まったので pw-play を止めた（逐次・出口 %s）", where
                )
                with contextlib.suppress(Exception):
                    p.kill()

        try:
            while True:
                try:
                    item = items.get(timeout=_STREAM_IDLE_SEC)
                except queue.Empty:
                    logger.warning(
                        "TTS: Gemini の音が届かないので止めた（%.1f 秒・逐次）", _STREAM_IDLE_SEC
                    )
                    if proc is not None:
                        with contextlib.suppress(Exception):
                            proc.kill()
                    return ("played" if proc is not None else "failed"), b"".join(buf), False
                if item is None:
                    break
                if isinstance(item, Exception):
                    logger.warning("Gemini で合成できなかった（逐次）: %s", item)
                    if proc is None:
                        return "failed", b"", False
                    break
                data, mime = cast("tuple[bytes, str]", item)
                if first is None:
                    first = time.monotonic() - started
                    if "wav" in mime:
                        # 一括の WAV で届いた。溜めて、呼び手が今までどおり鳴らす。
                        buf.append(data)
                        while True:
                            try:
                                rest = items.get(timeout=_STREAM_IDLE_SEC)
                            except queue.Empty:
                                # 待ちが切れた例外は文が空で、呼び手の警告の理由が空になっていた（出-es・見直しの指摘）。
                                logger.warning(
                                    "TTS: Gemini の音が届かないので止めた（%.1f 秒・WAV）",
                                    _STREAM_IDLE_SEC,
                                )
                                return "failed", b"", False
                            if rest is None:
                                break
                            if isinstance(rest, Exception):
                                raise rest
                            buf.append(cast("tuple[bytes, str]", rest)[0])
                        return "buffered", b"".join(buf), True
                buf.append(data)
                if proc is None:
                    _PLAYBACK_LOCK.acquire()
                    locked = True
                    args = [
                        binary,
                        "--raw",
                        f"--rate={GEMINI_RATE}",
                        "--channels=1",
                        "--format=s16",
                    ]
                    if target:
                        args.append(f"--target={target}")
                    gain = float(getattr(self, "_gain", 1.0))
                    args += [f"--volume={gain:g}", "--media-role=Communication", "-"]
                    proc = subprocess.Popen(
                        args,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE,
                    )
                    began = time.monotonic() - started
                # 出口が止まると `pw-play` が読まなくなり、書き込みが返らない（出-du・11/23 に 21 分止まった）。見張りは
                # 書き込みのあいだだけ掛ける（Gemini の届きが遅いだけなら止めない）。元気な `pw-play` なら、書き込みは
                # その塊の声の長さのうちに返るので、それ＋余裕＋音を待つ上限で止める。止めれば Broken pipe で返る。
                done = threading.Event()
                watch = threading.Timer(
                    len(data) / 2 / GEMINI_RATE + margin + _STREAM_IDLE_SEC,
                    _stalled,
                    args=(proc, done),
                )
                watch.daemon = True
                watch.start()
                try:
                    proc.stdin.write(data)  # type: ignore[union-attr]
                    proc.stdin.flush()  # type: ignore[union-attr]
                except OSError as e:
                    # 見張りが止めたあとの Broken pipe は見込みどおりなので、trace は付けない。
                    logger.warning("TTS: 声を流し込めなかった（逐次）: %s", e, exc_info=not stalled)
                    break
                finally:
                    with guard:
                        done.set()
                    watch.cancel()
            if proc is None:
                return "failed", b"", False
            with contextlib.suppress(Exception):
                proc.stdin.close()  # type: ignore[union-attr]
            pcm = b"".join(buf)
            seconds = len(pcm) / 2 / GEMINI_RATE
            played_for = time.monotonic() - started - began
            try:
                code = proc.wait(timeout=max(0.0, seconds - played_for) + _play_margin())
            except subprocess.TimeoutExpired:
                with contextlib.suppress(Exception):
                    proc.kill()
                logger.warning("声の再生が終わらないので打ち切った（pw-play・逐次）")
                return "played", pcm, False
            took = time.monotonic() - started - began
            logger.info(
                "TTS: Gemini で合成した（%s・%s・最初の音 %.2f 秒・鳴り始め %.2f 秒・全部 %.2f 秒・%d 字・逐次）",
                self.gemini_model,
                self.gemini_voice,
                first or 0.0,
                began,
                time.monotonic() - started,
                len(text),
            )
            if code != 0:
                err = b""
                with contextlib.suppress(Exception):
                    err = proc.stderr.read() or b""  # type: ignore[union-attr]
                logger.warning(
                    "声を鳴らせなかった（pw-play・逐次・戻り値 %s・出口 %s・既定の出口 %s）：%s",
                    code,
                    where,
                    sink,
                    err.decode(errors="replace").strip()[:_PW_ERR_CHARS],
                )
                return "played", pcm, False
            import numpy as np

            end, gap = _voice_shape(np.frombuffer(pcm, dtype="<i2") / 32768.0, GEMINI_RATE)
            logger.info(
                "声を鳴らした（pw-play・逐次・戻り値 0・%.2f 秒／声 %.2f 秒・出口 %s"
                "・有音の終わり %.2f 秒・最長の無音 %.2f 秒・既定の出口 %s）",
                took,
                seconds,
                where,
                end,
                gap,
                sink,
            )
            return "played", pcm, False
        finally:
            if watch is not None:
                watch.cancel()
            if locked:
                _PLAYBACK_LOCK.release()

    def _synth_gemini(self, text: str) -> "tuple[bytes, bool]":
        """逐次に受け取って繋ぐ。返りは（音のバイト列, それが WAV か）。

        **`mime_type` で見分ける。** 逐次は生 PCM、一括は WAV で返る（2026-09-24 実測）。
        包み方を間違えると、雑音になるか無音になる。

        音が `_STREAM_IDLE_SEC` 届かなければ、途中まで届いた音を捨てて `TimeoutError` を投げる（出-es 第 3 段）。
        まだ何も鳴らしていないので、呼び手は話せなかったとして控えへ落ちる（控えが頭から言う）。
        """
        items = self._gemini_items(text)
        started = time.monotonic()
        first: float | None = None
        buf: list[bytes] = []
        is_wav = False
        while True:
            try:
                item = items.get(timeout=_STREAM_IDLE_SEC)
            except queue.Empty:
                logger.warning(
                    "TTS: Gemini の音が届かないので止めた（%.1f 秒・溜めてから鳴らす道）",
                    _STREAM_IDLE_SEC,
                )
                raise TimeoutError("Gemini の音が届かない") from None
            if item is None:
                break
            if isinstance(item, Exception):
                raise item
            data, mime = cast("tuple[bytes, str]", item)
            if first is None:
                first = time.monotonic() - started
            is_wav = is_wav or "wav" in mime
            buf.append(data)
        logger.info(
            "TTS: Gemini で合成した（%s・%s・最初の音 %.2f 秒・全部 %.2f 秒・%d 字）",
            self.gemini_model,
            self.gemini_voice,
            first if first is not None else float("nan"),
            time.monotonic() - started,
            len(text),
        )
        return b"".join(buf), is_wav

    async def _say_sbv2(self, text: str, output: str) -> str:
        """ローカルの Style-Bert-VITS2 で合成して鳴らす（出-a）。

        サーバーが落ちていても例外は投げない。話せなかったことだけを返す（機器は落ちる
        前提のもので、発話の失敗でターンごと壊すわけにはいかない）。
        """
        text = self._clean_for_speech(text)
        if not text:
            return "Said: (nothing to speak after cleaning)"

        async with self._lock:
            voice_guard = self._voice_guard or get_shared_voice_guard()
            self._voice_guard = voice_guard
            played_via: list[str] = []
            tmp_path: str | None = None
            voice_guard.remember(text)
            try:
                # 返事の最初の一言のときだけ鳴らす。続きのかたまりの声は、この道を通らずに作る。
                if self._wakes_spare() and await asyncio.to_thread(_spare_is_waking, self.sbv2_url):
                    await self._say_waking()
                try:
                    tmp_path = await self._synth_file("sbv2", text, False)
                except Exception as e:  # noqa: BLE001
                    logger.warning("SBV2 で合成できなかったので話せなかった: %s", e)
                    return f"話せなかった（合成に失敗）: {redact.chars(text)}"
                voice_guard.remember(text)  # 控えが起きるのを待つあいだに、覚えが切れる（15 秒）
                played_via = await self._play_paths(tmp_path, output)
                if not played_via:
                    return "話せなかった（鳴らせる出力が無い）"
                return f"Said: {text[:50]}... (via {', '.join(played_via)})"
            finally:
                if played_via:
                    voice_guard.remember(text)
                if tmp_path is not None:
                    with contextlib.suppress(OSError):
                        os.unlink(tmp_path)

    async def _synth_sbv2(self, text: str) -> bytes:
        """合成サーバーへ投げて WAV を受け取る。控えに回っているときは、起きるのを待ち、使い終えたら止める時計を置く。"""
        if not self._wakes_spare():
            return await self._post_sbv2(text)
        _rest_spare(False)
        try:
            await asyncio.to_thread(_wait_for_spare, self.sbv2_url)
            return await self._post_sbv2(text)
        finally:
            _rest_spare(True)

    async def _say_waking(self) -> None:
        """控えが起きるまで 20 秒ほど黙るので、待ってほしいと録音で伝える。鳴らせなくても返事は続ける。"""
        try:
            if self._voice_guard is not None:
                self._voice_guard.remember(SPARE_WAKING)
            played = await self._play_paths(str(_SPARE_WAKING_WAV), self.output)
            logger.info(
                "TTS: 控えを起こすあいだの録音を%s", "鳴らした" if played else "鳴らせなかった"
            )
        except Exception:  # noqa: BLE001
            logger.warning("TTS: 控えを起こすあいだの録音を鳴らせなかった", exc_info=True)

    async def _post_sbv2(self, text: str) -> bytes:
        import aiohttp

        payload = {"text": text, "style": self.sbv2_style, "weight": self.sbv2_weight}
        timeout = aiohttp.ClientTimeout(total=30)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(f"{self.sbv2_url}/synth", json=payload) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    raise OSError(f"SBV2 が {resp.status} を返した: {body[:80]}")
                return await resp.read()

    async def _play_paths(self, tmp_path: str, output: str) -> list[str]:
        """出来た音声ファイルを、指定された出力へ鳴らす。鳴った先の名前を返す。"""
        played_via: list[str] = []
        if output in ("remote", "both"):
            ok, msg = await asyncio.to_thread(
                _play_via_go2rtc, tmp_path, self.go2rtc_url, self.go2rtc_stream
            )
            if ok:
                played_via.append("camera")
            else:
                logger.warning("go2rtc playback failed: %s", msg)
        if output in ("local", "both") or (output == "remote" and not played_via):
            if await _play_local(tmp_path, gain=getattr(self, "_gain", 1.0)):
                played_via.append("local")
        return played_via

    async def _say_elevenlabs(self, text: str, output: str, *, careful: bool = False) -> str:
        """外部 API（ElevenLabs）で合成して鳴らす。SBV2 が動かないときの逃げ道。"""
        if not self.api_key:
            return f"(silent) {text}"

        # 丸括弧のト書き（'（静かに待つ）'）は落とし、[audio tags] は残す——eleven_v3 は
        # それを話し方の指示として解する。
        text = self._clean_for_speech(text)
        if not text:
            return "Said: (nothing to speak after cleaning)"

        async with self._lock:
            voice_guard = getattr(self, "_voice_guard", None)
            if voice_guard is None:
                voice_guard = get_shared_voice_guard()
                self._voice_guard = voice_guard
            played_via: list[str] = []
            tmp_path: str | None = None
            voice_guard.remember(text)
            try:
                try:
                    tmp_path = await self._synth_elevenlabs_file(text, careful=careful)
                except _SynthRefused as e:
                    return str(e)

                if output in ("remote", "both"):
                    ok, msg = await asyncio.to_thread(
                        _play_via_go2rtc, tmp_path, self.go2rtc_url, self.go2rtc_stream
                    )
                    if ok:
                        played_via.append("camera")
                    else:
                        logger.warning("go2rtc playback failed: %s", msg)
                        if output == "remote":
                            return f"TTS remote playback failed: {msg}"

                if output in ("local", "both") or (output == "remote" and not played_via):
                    local_ok = await _play_local(tmp_path, gain=getattr(self, "_gain", 1.0))
                    if local_ok:
                        played_via.append("local")

                if not played_via:
                    return "TTS playback failed (no working audio player found)"
                return f"Said: {text[:50]}... (via {', '.join(played_via)})"
            finally:
                if played_via:
                    voice_guard.remember(text)
                if tmp_path is not None:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass

    async def _synth_elevenlabs_file(self, text: str, *, careful: bool = False) -> str:
        """ElevenLabs で合成し、音声ファイルの場所を返す。断られたら `_SynthRefused`（返りの文を持つ）。"""
        import aiohttp

        url = f"https://api.elevenlabs.io/v1/text-to-speech/{self.voice_id}?output_format=pcm_16000"
        headers = {"xi-api-key": self.api_key, "Content-Type": "application/json"}
        payload = self._elevenlabs_payload(text, careful=careful)
        async with aiohttp.ClientSession() as session:
            async with session.post(url, json=payload, headers=headers) as resp:
                if resp.status != 200:
                    err = await resp.text()
                    raise _SynthRefused(f"TTS API failed ({resp.status}): {err[:80]}")
                content_type = resp.headers.get("Content-Type", "")
                audio_data = await resp.read()
        # ElevenLabs may return MP3 even when PCM was requested (model-dependent).
        # Detect by content-type and save to the correct format.
        is_mp3 = "mpeg" in content_type or audio_data[:3] in (b"ID3", b"\xff\xfb", b"\xff\xf3")
        if is_mp3:
            return _write_tmp_audio(audio_data, suffix=".mp3")
        return _write_pcm_as_wav(audio_data, sample_rate=16000)

    async def _synth_file(self, engine: str, text: str, careful: bool) -> str:
        """担い手を名指しで、声を作ってファイルにする（鳴らさない）。作れなければ例外（出-dh 段 1 の直し）。"""
        if engine == "sbv2":
            return _write_tmp_audio(await self._synth_sbv2(text), suffix=".wav")
        if engine == "gemini":
            audio, is_wav = await asyncio.to_thread(self._synth_gemini, text)
            if not audio:
                raise OSError("Gemini から音が返らなかった")
            if is_wav:
                return _write_tmp_audio(audio, suffix=".wav")
            return _write_pcm_as_wav(audio, sample_rate=GEMINI_RATE)
        if not self.api_key:
            raise OSError("ElevenLabs の鍵が無い")
        return await self._synth_elevenlabs_file(text, careful=careful)

    async def _say_parts(self, parts: "list[str]", output: str, *, careful: bool) -> str:
        """長い返事を、かたまりごとに話す。鳴らしているあいだに次のかたまりの声を作っておく（出-dh 段 1 の直し・本人の決定イ）。

        Gemini は 1 つ目を、いまの 1 回の道（届いた分から鳴らす）で話し、そのあいだに 2 つ目を作る（最初の声を遅らせない）。
        ほかの担い手（Style-Bert-VITS2 は同じ GPU を使う）は、1 つ目を作り終えてから 2 つ目を頼む。以後はどれも、鳴らして
        いるあいだに次を作る。主の担い手で作れなかったかたまりは控えで作り直し、それでも作れなければ飛ばして続ける（警告に
        残す）。1 つでも話せたら成功と返す（全部の言い直しを招かない）。声の門（自分の声を聞き取らない印）は返事全体で 1 回
        立て、話し終わるまで下げない。打ち切られたら、作りかけ・作り終えた次のかたまりも捨てる。Gemini はスレッドで作るので、
        打ち切っても作り終えるまでは止まらない（作った声は使わない）。
        """
        fallback = getattr(self, "fallback_engine", "")
        engines = [self.engine] + ([fallback] if fallback and fallback != self.engine else [])
        used: list[str] = []

        async def make(part: str) -> "str | None":
            for engine in engines:
                try:
                    path = await self._synth_file(engine, part, careful)
                except asyncio.CancelledError:
                    raise
                except Exception:  # noqa: BLE001
                    logger.warning(
                        "TTS: %s でかたまりを作れなかった（%d 字）",
                        engine,
                        len(part),
                        exc_info=True,
                    )
                    continue
                used.append(engine)
                return path
            return None

        async def say_first(part: str) -> bool:
            for engine in engines:
                try:
                    if (await self._say_with(engine, part, output, careful=careful)).startswith(
                        "Said:"
                    ):
                        used.append(engine)
                        return True
                except asyncio.CancelledError:
                    raise
                except Exception:  # noqa: BLE001
                    logger.warning("TTS: %s で 1 つ目を話せなかった", engine, exc_info=True)
            return False

        voice_guard = self._voice_guard or get_shared_voice_guard()
        self._voice_guard = voice_guard
        whole = "".join(parts)
        voice_guard.remember(whole)
        started = time.monotonic()
        played, lost = 0, 0
        stream_first = self.engine == "gemini"
        start = 1 if stream_first else 0
        nxt: "asyncio.Future[str | None] | None" = asyncio.ensure_future(make(parts[start]))
        try:
            if stream_first:
                ok = await say_first(parts[0])
                played, lost = played + ok, lost + (not ok)
                # 1 つ目の道が 1 つ目のかたまりだけを覚え直すので、返事全体を覚え直す（切れ端は全体と比べる・環-bd 段 3）。
                voice_guard.remember(whole)
            for i in range(start, len(parts)):
                assert nxt is not None
                path = await nxt
                nxt = asyncio.ensure_future(make(parts[i + 1])) if i + 1 < len(parts) else None
                if path is None:
                    lost += 1
                    continue
                voice_guard.remember(whole)  # 控えが起きるのを待つあいだに、覚えが切れる（15 秒）
                try:
                    async with self._lock:
                        ok = bool(await self._play_paths(path, output))
                    played, lost = played + ok, lost + (not ok)
                finally:
                    with contextlib.suppress(OSError):
                        os.unlink(path)
        finally:
            if nxt is not None:
                if not nxt.done():
                    nxt.cancel()
                elif not nxt.cancelled() and nxt.exception() is None and nxt.result():
                    with contextlib.suppress(OSError):
                        os.unlink(str(nxt.result()))  # 作り終えていた次のかたまりの音声ファイル
            if played > 0:
                voice_guard.remember(whole)
        logger.info(
            "TTS: %s で分けて話した（%d 字・%d かたまり・%.2f 秒）",
            "・".join(dict.fromkeys(used)) or self.engine,
            len(whole),
            len(parts),
            time.monotonic() - started,
        )
        if lost:
            logger.warning("TTS: 分けた %d かたまりのうち %d つを話せなかった", len(parts), lost)
        if not played:
            return f"話せなかった（分けた {len(parts)} かたまり）"
        return f"Said: {parts[0][:50]}... (分けて {len(parts)} かたまり)"

    def get_tool_definitions(self) -> list[dict]:
        return [
            {
                "name": "say",
                "description": (
                    "Speak text aloud. Use this to communicate with people in the room."
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "text": {
                            "type": "string",
                            "description": (
                                "Text to speak. Can include ElevenLabs audio tags "
                                "like [cheerful], [warmly]."
                                if self.understands_tags
                                else "Text to speak. Plain text only — bracket tags "
                                "are stripped and have no effect."
                            ),
                        },
                        # 写真に誰が写っていたかの見立て（出-an・2026-09-22）。**口に出すなら
                        # 機械にも渡す**——推し量ること自体は禁じないが、推し量ったなら顔ぶれにも
                        # 使う。実機 15:57 の写真で測ると、欄が無ければ 6 回とも「パパ」と呼んで
                        # 機械へは何も渡らず、欄を足せば 6 回とも書く。確信度は受け側で 0.6 を
                        # 上限に掛ける（写真の読み取りの見立てと同じ扱い・`core/seen_people`）。
                        "seen_people": {
                            "type": "array",
                            "description": (
                                "いま届いた写真に人が写っているなら、誰だと思うかを一人ずつ書く。"
                                "見た目と【一緒に暮らす人たち】の記述から推し量ってよい。"
                                "誰か分からない人は name を空にして、数に入れる。"
                                "写真が届いていない反復では書かない。"
                            ),
                            "items": {
                                "type": "object",
                                "properties": {
                                    "name": {
                                        "type": "string",
                                        "description": "家族の呼び方（分からなければ空）",
                                    },
                                    "confidence": {"type": "number", "description": "0.0〜1.0"},
                                },
                                "required": ["name", "confidence"],
                            },
                        },
                    },
                    # 記憶の申告は引数に持たない。Jev が発話前の検査と同じ呼び出しで聞く（記-r・2026-10-14）。
                    "required": ["text"],
                },
            },
        ]

    async def call(self, tool_name: str, tool_input: dict) -> tuple[str, None]:
        if tool_name == "say":
            result = await self.say(
                tool_input["text"],
                gain=float(tool_input.get("gain", 1.0) or 1.0),
                careful=bool(tool_input.get("careful", False)),
            )
            return result, None
        return f"Unknown tool: {tool_name}", None


def gemini_wav(cfg, text: str, voice: str) -> bytes:
    """Gemini で 1 文を合成し、WAV（24 kHz・モノ）のバイト列で返す（出-bv・作り置きの声を作るスクリプトが使う）。

    音が返らなければ例外にする（空の WAV を書かない）。
    """
    import io
    import wave

    from google.genai import types

    client = _gemini_client(cfg.gemini_api_key)
    config = types.GenerateContentConfig(
        response_modalities=["AUDIO"],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
            )
        ),
    )
    buf: list[bytes] = []
    for chunk in client.models.generate_content_stream(
        model=cfg.gemini_model, contents=text, config=config
    ):
        for part in (chunk.candidates[0].content.parts or []) if chunk.candidates else []:
            blob = getattr(part, "inline_data", None)
            if blob is not None and blob.data:
                buf.append(blob.data)
    pcm = b"".join(buf)
    if not pcm:
        raise RuntimeError(f"Gemini から音が返らなかった（{voice}：{text}）")
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(GEMINI_RATE)
        w.writeframes(pcm)
    return out.getvalue()


def describe_voice(cfg) -> str:
    """起動時に出す、声の担い手の 1 行（知-ak-に）。鍵の値は入れない。

    `.env` の `TTS_ENGINE` が担い手の決定（`根拠台帳` §45）を 9/24 から上書きしていたのに、ログに
    何で話しているかが出ず、気づけなかった。
    """

    def _one(engine: str) -> str:
        if engine == "gemini":
            return f"gemini（{getattr(cfg, 'gemini_model', '?')}・{getattr(cfg, 'gemini_voice', '?')}）"
        if engine == "sbv2":
            return f"sbv2（{getattr(cfg, 'sbv2_model', '?')}・{getattr(cfg, 'sbv2_style', '?')}）"
        return f"{engine}（{getattr(cfg, 'elevenlabs_model', '?')}）"

    fallback = getattr(cfg, "fallback_engine", "")
    spare = _one(fallback) if fallback and fallback != cfg.engine else "なし"
    return f"声の担い手：主 {_one(cfg.engine)}／控え {spare}・出力 {getattr(cfg, 'output', '?')}"


def _pulse_env() -> dict[str, str] | None:
    """Build env dict with PULSE_SERVER/PULSE_SINK if set. Returns None if neither is set."""
    server = os.environ.get("PULSE_SERVER")
    sink = os.environ.get("PULSE_SINK")
    if not server and not sink:
        return None
    env = os.environ.copy()
    if server:
        env["PULSE_SERVER"] = server
    if sink:
        env["PULSE_SINK"] = sink
    return env


def _resolve_output_device() -> int | None:
    """声を出す sounddevice の機器の番号（名前は `audio_devices.device_name()`）。無ければ None（既定）。

    **PipeWire（PulseAudio）側の出口を先に選ぶ**（知-ak-ろ・2026-10-07 実機）。ALSA の `hw:1,0` を直に・排他で開くと、
    音楽（spotifyd）が PipeWire で Yamaha を握っているあいだ `Device unavailable` で声が 10 回消えた。選び方は
    `audio_devices.pick_device`（マイクと同じ）。
    """
    from .audio_devices import device_name, pick_device

    name = device_name()
    if not name:
        return None
    try:
        import sounddevice as sd

        return pick_device(list(sd.query_devices()), list(sd.query_hostapis()), name, kind="output")
    except Exception:  # noqa: BLE001
        return None


# ── pw-play で鳴らす（知-ak-ろ 段 4・2026-10-07）──────────────────────────────
#
# 段 2 で声を PortAudio の PulseAudio の口から出したところ、鳴り終わりの待ち（`sd.wait()`）が戻らず、減音が戻らない・
# 続く返事が出ない・GUI を閉じてもプロセスが終わらない、になった（実機 20:34:33）。PipeWire 付属の `pw-play` を別の
# プロセスで呼び（固まっても止めるのは子だけ）、声の長さ＋余裕（`TTS_PLAY_MARGIN_SEC`・5 秒〔仮〕）で打ち切る。


def _pw_play_binary() -> "str | None":
    """`pw-play` の場所。無ければ None（差し替え点）。"""
    return shutil.which("pw-play")


def _pw_target() -> "str | None":
    """`pw-play --target` に渡す出口の名前（PipeWire 側で名前に `device_name()` を含むもの）。無ければ None。"""
    from .audio_devices import device_name, is_pipewire, pick_device

    name = device_name()
    if not name:
        return None
    try:
        import sounddevice as sd

        devices, apis = list(sd.query_devices()), list(sd.query_hostapis())
        i = pick_device(devices, apis, name, kind="output")
        if i is None or not is_pipewire(apis, devices[i]):
            return None
        return str(devices[i]["name"])
    except Exception:  # noqa: BLE001  機器を数え直している途中（USB の付け直し）などは既定の出口へ
        return None


#: 無音とみなす強さ。その声のいちばん大きい音より 40 dB 小さい（知-ak-に・〔仮〕本人の承認 2026-10-12）。
_SILENCE_BELOW_PEAK_DB = 40.0
#: 声の強さを測る区切り（秒）。
_SHAPE_FRAME_SEC = 0.02


def _voice_shape(data, rate: int) -> "tuple[float, float]":
    """合成した声の（有音の終わり, 最長の無音）を秒で返す（知-ak-に）。

    声が途中で切れて聞こえたとき、合成した音そのものが途中から無音なのかを見分けるため。
    区切りごとの強さ（RMS）が、その声の最大より `_SILENCE_BELOW_PEAK_DB` 小さければ無音とみなす。
    """
    import numpy as np

    a = np.asarray(data, dtype=np.float64)
    if a.ndim > 1:
        a = a.mean(axis=1)
    step = max(1, int(rate * _SHAPE_FRAME_SEC))
    n = len(a) // step
    if n == 0:
        return 0.0, 0.0
    rms = np.sqrt((a[: n * step].reshape(n, step) ** 2).mean(axis=1))
    peak = float(rms.max())
    if peak <= 0.0:
        return 0.0, n * step / rate
    voiced = rms >= peak * 10 ** (-_SILENCE_BELOW_PEAK_DB / 20)
    end = (int(np.nonzero(voiced)[0][-1]) + 1) * step / rate
    longest = run = 0
    for v in voiced:
        run = 0 if v else run + 1
        longest = max(longest, run)
    return end, longest * step / rate


def _sink_state() -> str:
    """PipeWire の**既定の**出口の名前・音量・ミュート（知-ak-に・差し替え点）。

    `--target` で名指しした出口の音量ではない。名指しできなかったとき（出口 既定）に、声が実際に
    どこへ流れたかを見るため。`wpctl` は `PIPEWIRE_REMOTE` に従うので、遠隔デスクトップの口は
    起動時に外してある（`io/audio_env`）。
    """

    def _wpctl(*args: str) -> str:
        r = subprocess.run(
            ["wpctl", *args, "@DEFAULT_AUDIO_SINK@"], capture_output=True, text=True, timeout=1
        )
        return r.stdout or ""

    vol = _wpctl("get-volume")
    name = "?"
    for line in _wpctl("inspect").splitlines():
        if "node.description" in line and "=" in line:
            name = line.split("=", 1)[1].strip().strip('"')
            break
    parts = vol.split()
    level = parts[1] if len(parts) > 1 else "?"
    muted = "あり" if "[MUTED]" in vol else "なし"
    return f"{name}・音量 {level}・ミュート{muted}"


def _sink_state_or_unknown() -> str:
    """出口を聞けなくても声は止めない。"""
    try:
        return _sink_state()
    except Exception:  # noqa: BLE001
        return "不明"


def _play_margin() -> float:
    from ..config import TTSConfig

    return float(TTSConfig().play_margin_sec)


def _mp3_to_wav(mp3_path: str) -> str:
    """MP3 を PyAV で読み、一時の WAV（モノ・44.1kHz）に書く。呼び手が消す。"""
    import av
    import numpy as np
    import soundfile as sf

    container = av.open(mp3_path)
    try:
        stream = next(s for s in container.streams if s.type == "audio")
        resampler = av.AudioResampler(format="s16p", layout="mono", rate=44100)
        chunks = [
            rf.to_ndarray()
            for f in container.decode(stream)
            if isinstance(f, av.AudioFrame)
            for rf in resampler.resample(f)
        ]
        chunks += [rf.to_ndarray() for rf in resampler.resample(None)]
    finally:
        container.close()
    audio = np.concatenate(chunks, axis=1).flatten().astype(np.float32) / 32768.0
    fd, out = tempfile.mkstemp(suffix=".wav", prefix="familiar_play_")
    os.close(fd)
    sf.write(out, audio, 44100)
    return out


#: 逐次に鳴らしているとき、Gemini の音がこの秒数届かなければ止める（出-by・〔仮〕本人の承認 2026-10-13）。
_STREAM_IDLE_SEC = 10.0

#: 鳴らせなかったときにログへ残すエラー出力の長さ（知-ak-は）。
_PW_ERR_CHARS = 200


def _play_with_pw_play(binary: str, audio_path: str, gain: float, quiet: bool = False) -> bool:
    """`pw-play` で鳴らし、声の長さ＋余裕で打ち切る。戻り値が 0 で鳴り終われば True。

    鳴らした結果を毎回 1 行残す（知-ak-は）。戻り値とエラー出力を捨てていたので、声が途中で切れたとき
    （実機 10/12 11:41・11:49）に何が起きたか分からなかった。戻り値が 0 でなければ話せなかったとする。
    """
    import soundfile as sf

    tmp = _mp3_to_wav(audio_path) if audio_path.lower().endswith(".mp3") else None
    path = tmp or audio_path
    try:
        data, rate = sf.read(path)
        seconds = len(data) / float(rate)
        end, gap = _voice_shape(data, rate)
        sink = _sink_state_or_unknown()
        target = _pw_target()
        get_shared_voice_guard().voice_to_home(target is not None)  # 家の機器へ出るか（環-bd 段 3）
        args = [binary]
        if target:
            args.append(f"--target={target}")
        args += [f"--volume={gain:g}", "--media-role=Communication", path]
        limit = seconds + _play_margin()
        started = time.monotonic()
        proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        try:
            _, err = proc.communicate(timeout=limit)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(Exception):
                proc.kill()
            logger.warning("声の再生が %.1f 秒で終わらないので打ち切った（pw-play）", limit)
            return False
        took = time.monotonic() - started
        where = target or "既定"
        if proc.returncode != 0:
            head = (err or b"").decode(errors="replace").strip()[:_PW_ERR_CHARS]
            logger.warning(
                "声を鳴らせなかった（pw-play・戻り値 %s・出口 %s・既定の出口 %s）：%s",
                proc.returncode,
                where,
                sink,
                head,
            )
            return False
        # 電子音のように短く繰り返す音は DEBUG にする（出-bu・1 秒ごとに INFO が増えるので）。
        logger.log(
            logging.DEBUG if quiet else logging.INFO,
            "声を鳴らした（pw-play・戻り値 0・%.2f 秒／声 %.2f 秒・出口 %s"
            "・有音の終わり %.2f 秒・最長の無音 %.2f 秒・既定の出口 %s）",
            took,
            seconds,
            where,
            end,
            gap,
            sink,
        )
        if took < seconds:
            # 鳴り終わりを待って戻るので、ふつうは声の長さ以上かかる（実測 6.36 秒の声で 6.42〜6.67 秒）。
            logger.warning(
                "声の長さより早く終わった（%.2f 秒／声 %.2f 秒・出口 %s）", took, seconds, where
            )
        return True
    finally:
        if tmp:
            with contextlib.suppress(OSError):
                os.remove(tmp)


def _wait_bounded(sd, seconds: float) -> bool:
    """`sd.wait()` を上限つきで待つ。越えたら `sd.stop()` して False（固まった待ちでプロセスを止めない）。"""
    done = threading.Event()

    def _wait() -> None:
        with contextlib.suppress(Exception):
            sd.wait()
        done.set()

    threading.Thread(target=_wait, daemon=True, name="tts-wait").start()
    limit = seconds + _play_margin()
    if done.wait(limit):
        return True
    with contextlib.suppress(Exception):
        sd.stop()
    logger.warning("声の再生が %.1f 秒で終わらないので打ち切った（PortAudio）", limit)
    return False


#: 再生はプロセス内で 1 本ずつ（出-ad・2026-09-19）。タイマーの音（1 秒の wav）と知らせの声（mp3）が同じ
#: 機器 `hw:1,0`（排他）を別スレッドから同時に開き、PortAudio（ALSA）が `Device unavailable` のあと
#: `double free or corruption` でプロセスごと落ちた（実機 11:39）。鍵を取ってから開く。音の 1 秒 → 声 →
#: 音の次の 1 秒、と交互になる。
_PLAYBACK_LOCK = threading.Lock()


async def _play_via_sounddevice(audio_path: str, gain: float = 1.0, *, quiet: bool = False) -> bool:
    """Play WAV or MP3 file using sounddevice (pure Python, no system dependency).

    WAV: decoded by soundfile directly, resampled to the output device's native rate
    so we avoid PortAudio paInvalidSampleRate (e.g. Yamaha requires 48 kHz).
    MP3: decoded frame-by-frame with PyAV (av package), then played via sounddevice.
    再生は `_PLAYBACK_LOCK` で 1 本ずつ（同じ機器を同時に開かない）。
    """

    def _play() -> bool:
        with _PLAYBACK_LOCK:
            return _play_unlocked()

    def _play_unlocked() -> bool:
        binary = _pw_play_binary()
        if binary:
            try:
                return _play_with_pw_play(binary, audio_path, gain, quiet)
            except Exception as e:  # noqa: BLE001
                logger.warning("pw-play で鳴らせなかったので PortAudio で鳴らす: %s", e)
        if audio_path.lower().endswith(".mp3"):
            return _play_mp3_via_pyav(audio_path, gain)
        else:
            try:
                import numpy as np
                import sounddevice as sd
                import soundfile as sf
            except ImportError:
                return False
            try:
                data, samplerate = sf.read(audio_path)
                end, gap = _voice_shape(data, samplerate)
                logger.info(
                    "声を鳴らす（PortAudio・声 %.2f 秒・有音の終わり %.2f 秒・最長の無音 %.2f 秒）",
                    len(data) / float(samplerate),
                    end,
                    gap,
                )
                device_idx = _resolve_output_device()
                # Determine device's native sample rate; resample if needed.
                try:
                    dev_info = sd.query_devices(device_idx, kind="output")
                    native_rate = int(dev_info["default_samplerate"])
                except Exception:
                    native_rate = samplerate
                if native_rate != samplerate and native_rate > 0:
                    ratio = native_rate // samplerate
                    if ratio > 0:
                        data = (
                            np.repeat(data, ratio, axis=0)
                            if data.ndim > 1
                            else np.repeat(data, ratio)
                        )
                    play_rate = native_rate
                else:
                    play_rate = samplerate
                if gain != 1.0:
                    # タイマーの声だけ大きく（`TIMER_VOICE_GAIN`）。範囲を超えた分は飽和させる。
                    data = np.clip(data * gain, -1.0, 1.0)
                sd.play(data, play_rate, device=device_idx)
                return _wait_bounded(sd, len(data) / float(play_rate))
            except Exception as e:
                logger.warning("sounddevice/soundfile WAV playback failed: %s", e)
                return False

    return await asyncio.to_thread(_play)


def _play_mp3_via_pyav(mp3_path: str, gain: float = 1.0) -> bool:
    """Decode MP3 with PyAV to s16 PCM, play via sounddevice.

    Uses s16 interleaved stereo (simpler than fltp planar) for cross-platform reliability.
    """
    try:
        import av
        import numpy as np
        import sounddevice as sd
    except ImportError:
        logger.warning("PyAV, numpy, or sounddevice not available for MP3 decoding")
        return False
    try:
        TARGET_RATE = 44100
        container = av.open(mp3_path)
        audio_stream = next((s for s in container.streams if s.type == "audio"), None)
        if audio_stream is None:
            container.close()
            return False

        # Resample to s16p mono @ TARGET_RATE — planar mono avoids stereo packing ambiguity
        resampler = av.AudioResampler(format="s16p", layout="mono", rate=TARGET_RATE)
        chunks_nd: list = []

        for frame in container.decode(audio_stream):
            if not isinstance(frame, av.AudioFrame):
                continue
            for rf in resampler.resample(frame):
                chunks_nd.append(rf.to_ndarray())  # shape: (1, n_samples)

        # Flush resampler
        for rf in resampler.resample(None):
            chunks_nd.append(rf.to_ndarray())

        container.close()
        if not chunks_nd:
            return False

        # Concatenate along samples axis → (1, total_samples) → flatten to (total_samples,)
        audio = np.concatenate(chunks_nd, axis=1).flatten().astype(np.float32) / 32768.0
        if gain != 1.0:
            audio = np.clip(audio * gain, -1.0, 1.0)
        # 出力機器は wav と同じ口で選ぶ（機器指定が無く、既定の出力＝PC のスピーカーへ出ていた・2026-09-19）
        sd.play(audio, TARGET_RATE, device=_resolve_output_device())
        return _wait_bounded(sd, len(audio) / float(TARGET_RATE))
    except Exception as e:
        logger.warning("PyAV MP3 playback failed: %s", e)
        return False


async def _play_local(tmp_path: str, gain: float = 1.0) -> bool:
    """Play audio file on the local PC speaker. Returns True on success.

    試す順：機器の名前（`audio_devices.device_name()`・家では "YVC-300"）があれば、まず sounddevice の道（`pw-play`
    を含む）。だめなら paplay（PulseAudio）、mpv、最後に sounddevice。名前が空のとき（試験）は paplay から。

    Note: file is always WAV (pcm_16000) so paplay needs no ffmpeg conversion.
    """
    pulse_env = _pulse_env()

    # --- sounddevice with named output device (Linux: avoids ALSA hw exclusive-access
    #     conflict when mic is simultaneously open via PortAudio on the same device) ---
    tried_sd = False
    from .audio_devices import device_name

    if device_name():
        sd_ok = await _play_via_sounddevice(tmp_path, gain=gain)
        if sd_ok:
            return True
        tried_sd = True

    # --- paplay (PulseAudio native, WAV only) ---
    paplay = shutil.which("paplay")
    if paplay and tmp_path.lower().endswith((".wav", ".wave")):
        try:
            proc = await asyncio.create_subprocess_exec(
                paplay,
                tmp_path,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
                env=pulse_env,
            )
            _, stderr = await proc.communicate()
            if proc.returncode == 0:
                return True
            err = stderr.decode(errors="replace").strip()
            logger.warning("paplay failed (exit %d): %s", proc.returncode, err[:120])
        except (FileNotFoundError, OSError) as e:
            logger.warning("Could not launch paplay: %s", e)

    # --- mpv ---
    mpv = shutil.which("mpv")
    if mpv:
        try:
            proc = await asyncio.create_subprocess_exec(
                mpv,
                "--no-terminal",
                tmp_path,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
                env=pulse_env,
            )
            _, stderr = await proc.communicate()
            if proc.returncode == 0:
                return True
            logger.warning(
                "mpv failed (exit %d): %s", proc.returncode, stderr.decode(errors="replace")[:120]
            )
        except (FileNotFoundError, OSError) as e:
            logger.warning("Could not launch mpv: %s", e)

    # --- sounddevice (pure Python, no system dependency) ---
    if tried_sd:
        # 最初に同じ道（pw-play）で失敗している。もう一度呼ぶと同じ声が 2 回鳴りうる（知-ak-は）。
        return False
    return await _play_via_sounddevice(tmp_path, gain=gain)


def _play_via_go2rtc(file_path: str, go2rtc_url: str, stream_name: str) -> tuple[bool, str]:
    """Play audio file through camera speaker via go2rtc backchannel (sync, run in thread)."""
    try:
        abs_path = os.path.abspath(file_path)
        src = f"ffmpeg:{abs_path}#audio=pcma#input=file"
        url = (
            f"{go2rtc_url}/api/streams?dst={quote(stream_name, safe='')}&src={quote(src, safe='')}"
        )
        req = urllib.request.Request(url, method="POST", data=b"")
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = json.loads(resp.read())

        # Check if a sender was established (camera supports backchannel)
        has_sender = any(consumer.get("senders") for consumer in body.get("consumers", []))
        if not has_sender:
            return False, "go2rtc: no audio sender (camera may not support backchannel)"

        # Find ffmpeg producer ID to poll for completion
        ffmpeg_producer_id = None
        for p in body.get("producers", []):
            if "ffmpeg" in p.get("source", ""):
                ffmpeg_producer_id = p.get("id")
                break

        if ffmpeg_producer_id:
            import time

            for _ in range(60):
                time.sleep(0.5)
                try:
                    with urllib.request.urlopen(f"{go2rtc_url}/api/streams", timeout=5) as r:
                        streams = json.loads(r.read())
                    stream = streams.get(stream_name, {})
                    still_playing = any(
                        p.get("id") == ffmpeg_producer_id for p in stream.get("producers", [])
                    )
                    if not still_playing:
                        break
                except Exception:
                    break

        return True, f"played via go2rtc → {stream_name}"
    except Exception as exc:
        return False, f"go2rtc error: {exc}"
