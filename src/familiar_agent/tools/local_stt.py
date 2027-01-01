"""常時集音をローカルで行う（出-a）。

ElevenLabs の WebSocket（`realtime_stt.py`）はサーバー側で VAD を持ち、区間を切って
書き起こしを返していた。ローカル化すると**その両方を自分でやる**ことになる。

- 区間を切る … `silero_vad.VADIterator`（逐次・16kHz・**512 サンプル固定**）
- 書き起こす … `faster-whisper`（`stt.py` のモデルを共有する）

**口の形は `RealtimeSttClient` に揃える。** `on_committed`／`on_partial` を `asyncio.Queue`
で持ち、`connected` を返す。こうしておけば、`RealtimeSttSession` は担い手を差し替えるだけで
済む（配信のゲート＝`VoiceLoopGuard` も従来どおり効く）。

**部分結果は出さない。** 途中で何度も書き起こすと GPU を無駄に回す（発話 3 秒なら 6 回）。
代わりに発話の始まりを `on_speech_start` で知らせ、GUI が「聞いています」の印を出す。

**音量だけでは切れない**（実測：話した区間の下位 25% が無音と重なる）。息継ぎで切らないため、
無音が既定 1.0 秒続いてから区間を確定させる。
"""

from __future__ import annotations

from datetime import date
import asyncio
import collections
import logging
import math
import os
import time
from typing import Callable

from ..core.wake_window import VoiceText

logger = logging.getLogger(__name__)


def drop_if_hallucination(text: str) -> str:
    """Whisper の幻聴の定型文なら空に（知-y・2026-09-19）。INFO に字数だけ残す。

    「ご視聴」「ご清聴」を含めば、前置きや混ざった発話ごと捨てる（知-be・2026-10-27）。本当の発話が混ざりうるので、
    INFO には本文を出さない（本文はセグメントの DEBUG にだけ出る）。
    """
    from ..core.stt_rules import is_hallucination

    if text and is_hallucination(text):
        logger.info("STT: 幻聴の定型文なので捨てた（%d 字）", len(text))
        return ""
    return text


# silero-vad が要求するフレーム長（16kHz のとき）。**この値は動かせない。**
FRAME_SAMPLES = 512
_RATE = 16000
_BYTES_PER_SAMPLE = 2


def should_use_local(cfg) -> bool:
    """常時集音をローカルで行うか（`STT_ENGINE`）。"""
    return getattr(cfg, "engine", "whisper") == "whisper"


class LocalSttEngine:
    """マイクの音を受け、区間が終わったら書き起こしを配る。

    `feed()` は `MicCapture` のコールバックから呼ばれる。溜めて 512 サンプルずつ VAD へ
    渡し、無音が続いたら溜めた音を書き起こす。
    """

    def __init__(self, cfg) -> None:
        self._cfg = cfg
        self.on_partial: asyncio.Queue[str] | None = None
        self.on_committed: asyncio.Queue[str] | None = None
        # 発話の始まりを知らせる差し込み口（GUI が「聞いています」を出す）。
        self.on_speech_start: Callable[[], None] | None = None
        self._vad = None
        self._buffer = bytearray()  # 512 サンプルに切り出す前の余り
        self._segment = bytearray()  # いま溜めている発話
        self._speaking = False
        self._writing = 0  # 書き起こし中の区間の数（前の区間が済む前に次が始まりうる・出-ff）
        self._segment_limit = int(cfg.max_segment_sec * _RATE) * _BYTES_PER_SAMPLE
        # 短い区間を持ち越すためのしきい値。**諦める時機は時刻で測る**（VAD は境目しか
        # 返さないので、無音のフレーム数は数えられない）。
        self._min_bytes = int(cfg.min_segment_sec * _RATE) * _BYTES_PER_SAMPLE
        self._held = bytearray()  # 次の発話まで持ち越している短い区間
        # 話し始める前の音（知-z-は 段 2）。黙っているあいだも直近 `preroll_sec` ぶんを持ち、話し始めたら頭に付ける。
        # VAD が「話し始めた」と言ったフレームから溜めていたので、名前の頭（「パ」の破裂）が欠けた（実機 2026-10-07：
        # 残した声 5 つのうち 4 つが最初の 100 ミリ秒から大きな声で、書き起こしは「アジュー」か名前なし）。
        pre_frames = math.ceil(float(getattr(cfg, "preroll_sec", 0.0)) * _RATE / FRAME_SAMPLES)
        self._preroll: "collections.deque[bytes]" = collections.deque(maxlen=max(pre_frames, 1))
        self._use_preroll = pre_frames > 0
        self._held_since: float | None = None  # 持ち越し始めた時刻
        # 区切りの話し始めた時刻（出-bb）。書き起こしが済んだ時刻ではなく、これを届いた時刻として渡す。
        self._started_at: float | None = None

    @property
    def connected(self) -> bool:
        """ローカルなので、繋がっているかを問う相手がいない。常に真。"""
        return True

    async def connect(self) -> None:
        """VAD を用意する（`RealtimeSttClient.connect` と同じ位置に置く）。"""
        await asyncio.to_thread(self._ensure_vad)

    async def close(self) -> None:
        """溜めているものを捨てる。書き起こしかけは配らない。"""
        self._buffer.clear()
        self._segment.clear()
        self._held.clear()
        self._speaking = False
        self._held_since = None
        self._started_at = None
        self._heard("")

    async def send_audio(self, pcm16le: bytes) -> None:
        """`RealtimeSttClient` と同じ名前の口（セッション側の分岐を減らす）。"""
        await self.feed(pcm16le)

    async def feed(self, pcm16le: bytes) -> None:
        """音を受け取り、512 サンプルずつ VAD へ渡す。"""
        if not pcm16le:
            return
        self._buffer.extend(pcm16le)
        step = FRAME_SAMPLES * _BYTES_PER_SAMPLE
        while len(self._buffer) >= step:
            frame = bytes(self._buffer[:step])
            del self._buffer[:step]
            await self._handle_frame(frame)

    # ── 中身 ───────────────────────────────────────────────────────────────

    async def _handle_frame(self, frame: bytes) -> None:
        """1 フレームを VAD へ渡し、区間の始まりと終わりに応じて溜める。

        **VAD は境目でしか値を返さない**（`start`／`end`。発話中も無音中も `None`）。
        無音の長さは VAD が内部で見ているので、こちらでフレームを数えてはいけない。
        """
        event = self._vad_step(frame)
        if event == "start" and not self._speaking:
            self._begin_speech()
        if not self._speaking:
            if self._use_preroll:
                self._preroll.append(frame)
            # 黙っているあいだ。持ち越しているものがあれば、諦める時機を計る。
            if self._held and self._held_since is not None:
                if time.monotonic() - self._held_since >= self._cfg.hold_give_up_sec:
                    await self._flush_held()
            return
        self._segment.extend(frame)
        if event == "end":
            await self._commit()
        elif len(self._segment) >= self._segment_limit:
            # 長すぎる区間は区切る。雑音が続いたときに溜め続けない。
            logger.info("STT: 発話が %.0f 秒を超えたので区切る", self._cfg.max_segment_sec)
            await self._commit(force=True)

    def _begin_speech(self) -> None:
        from ..voice_guard import get_shared_voice_guard

        self._speaking = True
        get_shared_voice_guard().hearing_began()
        now = time.monotonic()
        if not self._held:
            # 持ち越しに続けて話したなら、最初の断片の話し始めのまま（ひと続きの言葉・出-bb）
            self._started_at = now
        elif self._held_from_own_voice(now):
            # 持ち越した断片がパジュの声の最中に始まり、いまの話し始めが話し終えたあとなら、話し始めはいまにする（出-ev）。
            # 断片の音は捨てずにつなぐ。確認の問いの言い終わりに重ねた短い「はい」も断片になるので、ここで捨てると決定トを
            # 崩す（相談役の指摘）。捨てるかは、声の特徴を見られるループの門（`_own_voice_overlap`）が決める。
            self._started_at = now
        # 持ち越している短い区間があれば、その続きとして溜める（文脈を繋ぐ）。その後ろに話し始める前の音（知-z-は）。
        self._segment = bytearray(self._held)
        for pre in self._preroll:
            self._segment.extend(pre)
        self._preroll.clear()
        self._held.clear()
        self._held_since = None
        if self.on_speech_start is not None:
            try:
                self.on_speech_start()
            except Exception:  # noqa: BLE001
                logger.debug("STT: 発話の始まりを知らせられなかった")

    def _heard(self, text: str) -> None:
        """聞き終えたことを、声の見張りへ知らせる（出-ff）。文が空なら、言葉は無かった。短い区間を持ち越すあいだは知らせず
        （まだ話の途中とみる）、ほかに話している・持ち越している・書き起こし中の声があれば、話しているままにする。"""
        from ..voice_guard import get_shared_voice_guard

        get_shared_voice_guard().hearing_ended(
            words=bool(text), next_voice=self._speaking or bool(self._held) or self._writing > 0
        )

    def _held_from_own_voice(self, now: float) -> bool:
        """持ち越した断片が、聞かずに鳴らしたパジュの声の最中に始まり、いまはもう話し終えたあとか（出-ev）。"""
        from ..voice_guard import get_shared_voice_guard

        guard = get_shared_voice_guard()
        return (
            self._started_at is not None
            and guard.own_voice_at(self._started_at)
            and not guard.own_voice_at(now)
        )

    async def _commit(self, *, force: bool = False) -> None:
        """区間の終わり。長ければ書き起こし、短ければ次の発話まで持ち越す。

        短い断片では whisper が文脈を掴めず崩れる（実測）。`force` は上限で区切るときだけ
        真にする（長さは足りているので持ち越す意味がない）。
        """
        audio = bytes(self._segment)
        self._segment.clear()
        self._speaking = False
        if not audio:
            return
        if not force and len(audio) < self._min_bytes:
            self._held = bytearray(audio)
            self._held_since = time.monotonic()
            logger.debug(
                "STT: 区間が短いので持ち越す（%.1f 秒）", len(audio) / (_RATE * _BYTES_PER_SAMPLE)
            )
            return
        await self._write(audio, identify=True)

    async def _flush_held(self) -> None:
        """持ち越していた区間を、諦めて単独で書き起こす。"""
        audio = bytes(self._held)
        self._held.clear()
        self._held_since = None
        if audio:
            logger.debug("STT: 次の発話が来ないので持ち越しを配る")
            await self._write(audio)

    async def _write(self, audio: bytes, *, identify: bool = False) -> None:
        """書き起こして配る。失敗しても落とさない。

        `identify` のとき（1.5 秒以上の区切り・知-ae）は、書き起こしと並べて声の特徴を取り出し、`VoiceText.voice`
        に載せる。持ち越して単独で配る短い断片には載せない（短いと特徴が揺れる）。特徴が取れなくても文字は配る。
        """
        # 届いた時刻は話し始め（出-bb・2026-10-08 実機 18:19）。書き起こしの後で打つと、声が長いほど窓が実質短くなる
        # （「週末の天気は」は話し始めが窓の 1.5 秒後、書き起こしの後で 5.8 秒後）。
        started_at, self._started_at = self._started_at, None
        embedding = asyncio.create_task(self._voice_of(audio)) if identify else None
        self._last_measures: "tuple[float | None, float | None]" = (None, None)
        self._writing += 1
        try:
            text = await asyncio.to_thread(self._transcribe, audio)
        except Exception as e:  # noqa: BLE001
            logger.exception("STT: 書き起こしに失敗した: %s", e)
            text = ""
        finally:
            self._writing -= 1
        self._heard(text)
        voice = await embedding if embedding is not None else None
        no_speech, logprob = getattr(self, "_last_measures", (None, None))
        queue = self.on_committed
        if text and queue is not None:
            queue.put_nowait(
                VoiceText(text, at=started_at, voice=voice, no_speech=no_speech, logprob=logprob)
            )
        # 渡したあとで残す（書き起こしを待たせない・見直しの指摘）。集めるのは、名前に似た声だけ（出-eh・2026-12-27 本人「A」）。
        why = "名前" if self._sounds_like_name(text) else ""
        collecting = self._collecting() and bool(why)
        if collecting or getattr(self._cfg, "save_audio", False):
            await asyncio.to_thread(
                self._save_segment, audio, text, collecting, (no_speech, logprob), why
            )

    def _sounds_like_name(self, text: str) -> bool:
        """書き起こしに名前の終わりの 2 音があるか、文の頭か区切りの直後が名前か（1 字違いも・起こす判定と同じ読み方・出-eh）。名前は `ME.md` の呼び名
        （`STTConfig.names`）で、無ければ何も名前とみなさない。"""
        from ..core.wake_window import from_name, heard_name, sounds_like_name

        names = [n for n in (getattr(self._cfg, "names", ()) or ()) if n]
        return bool(text and names) and (
            sounds_like_name(text, names) or heard_name(from_name(text, names), names)
        )

    def _collecting(self) -> bool:
        """録音を集める期限の日までか（環-bi A3）。期限で止まるのは残すことだけで、集めた録音は自動では消さない（比べ終えて
        から手で消す・課題8 環-bi）。日付として読めなければ集めない（見直しの指摘）。"""
        until = getattr(self._cfg, "save_audio_until", "")
        if not isinstance(until, str) or not until:
            return False
        try:
            return date.today() <= date.fromisoformat(until)
        except ValueError:
            logger.warning("STT: 録音を残す期限が日付として読めないので、集めない")
            return False

    def _save_segment(
        self,
        audio: bytes,
        text: str,
        collecting: bool = False,
        measures: "tuple[float | None, float | None]" = (None, None),
        why: str = "",
    ) -> None:
        """区切りの音と記録を残す（知-z-は・`STT_SAVE_AUDIO=1` のときだけ）。失敗しても書き起こしは止めない。

        名前が書き起こしから落ちる理由を、実際の声で調べるため。文が空（捨てた・落ちた）でも残す。最新
        `save_audio_max` 件まで。文は家族の言葉なので、この場所の中だけに置き、ログには出さない。
        """
        import datetime
        import json
        from pathlib import Path

        try:
            import numpy as np
            import soundfile as sf

            folder = Path(os.path.expanduser(str(self._cfg.save_audio_dir)))
            if collecting:
                folder = (
                    folder / "a3"
                )  # 集めた録音は分けて置く（調べるための録音と混ぜない・環-bi A3）
            folder.mkdir(parents=True, exist_ok=True)
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            base = folder / f"seg_{stamp}"
            samples = np.frombuffer(audio, dtype=np.int16)
            sf.write(str(base.with_suffix(".wav")), samples, _RATE, subtype="PCM_16")
            no_speech, logprob = measures
            record = {
                "at": stamp,
                "text": text,
                "no_speech": no_speech,
                "logprob": logprob,
                "seconds": round(len(samples) / _RATE, 3),
                # なぜ残したか（集めた録音だけ・環-bi A3）。
                **({"why": why} if collecting else {}),
            }
            base.with_suffix(".json").write_text(
                json.dumps(record, ensure_ascii=False), encoding="utf-8"
            )
            keep = int(getattr(self._cfg, "save_audio_max", 20))
            if collecting:
                keep = int(getattr(self._cfg, "save_audio_collect_max", 500))
            for old in sorted(folder.glob("seg_*.wav"))[:-keep]:
                old.unlink(missing_ok=True)
                old.with_suffix(".json").unlink(missing_ok=True)
        except Exception:  # noqa: BLE001
            logger.warning("STT: 区切りの音を残せなかった（書き起こしは続ける）", exc_info=True)

    async def _voice_of(self, audio: bytes):
        """区切りの声の特徴（取れなければ None・落とさない）。"""
        try:
            return await asyncio.to_thread(self._embed, audio)
        except Exception:  # noqa: BLE001
            logger.warning("STT: 声の特徴を取り出せなかった（文字は配る）", exc_info=True)
            return None

    def _embed(self, audio: bytes):
        """声の特徴を取り出す（差し替え点・CPU）。"""
        from ..recognition.voice import embed_pcm

        return embed_pcm(audio)

    def _ensure_vad(self):
        """VAD を1度だけ用意する（差し替え点）。

        **無音の窓は VAD が内部で持つ**（`min_silence_duration_ms`）。フレームごとの
        「無音かどうか」は外から見えないので、自分で数えることはできない。
        """
        if self._vad is not None:
            return self._vad
        from silero_vad import VADIterator, load_silero_vad

        started = time.monotonic()
        self._vad = VADIterator(
            load_silero_vad(),
            sampling_rate=_RATE,
            min_silence_duration_ms=int(self._cfg.vad_silence_sec * 1000),
        )
        logger.info(
            "STT: VAD を用意した（%.1f 秒・無音 %.1f 秒で区間の終わり）",
            time.monotonic() - started,
            self._cfg.vad_silence_sec,
        )
        return self._vad

    def _vad_step(self, frame: bytes) -> str | None:
        """1 フレームを VAD へ渡し、境目なら "start"／"end" を返す（差し替え点）。"""
        import numpy as np
        import torch

        vad = self._ensure_vad()
        samples = np.frombuffer(frame, dtype=np.int16).astype("float32") / 32768.0
        result = vad(torch.from_numpy(samples), return_seconds=False)
        if not result:
            return None
        return "start" if "start" in result else "end"

    def _transcribe(self, audio: bytes) -> str:
        """溜めた PCM をそのまま書き起こす（差し替え点）。

        モデルは `stt.py` と共有する（VRAM 1,936 MiB を二重に持たない）。

        **WAV に包んで渡してはいけない。** faster-whisper は容れ物を渡されると PyAV で
        復号し 16kHz へ再標本化する。その再標本化が `EAGAIN` を返したとき、PyAV が errno の
        説明文を ascii で読もうとして落ちる（`LANG=ja_JP.UTF-8` では説明文が日本語）。
        音はすでに 16kHz なので、float32 の配列を渡せば復号も再標本化も起きない。
        """
        import numpy as np

        from .stt import load_whisper_model

        from ..core.stt_rules import fix_words

        model = load_whisper_model(self._cfg)
        if model is None:
            return ""

        groups = tuple(getattr(self._cfg, "word_groups", ()) or ())
        samples = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0
        started = time.monotonic()
        segments, info = model.transcribe(
            samples,
            language=(self._cfg.language or None),
            vad_filter=False,  # 区間は既に VAD で切ってある
            # **名前（`hotwords`）も例文（`initial_prompt`）も渡さない**（知-z-は イ-1・2026-10-07）。例文は
            # 2026-09-20 に、はっきりしない音へそのまま書き出された（「パジュ、3 分測って。」が会話として上がった）。
            # 名前の綴りの一覧は 2026-10-07 15:17 に崩れた形で書き出され、「パジュ」1 語にすると聞こえた「アジュ」と
            # 合わずに名前ごと消えた（頭を付けた声 4 つで 1 回）。渡さなければ 4 回とも「アジュー」などが取れ、
            # 聞き違いは下の直す表で「パジュ」に直る。
        )
        # 話していないのに「ご視聴ありがとうございました」のような定型句が書き起こされる。
        # Whisper は無音や物音に字幕の常套句を当てる。実機15件にラベルを付けて測ると、
        # 幻聴は全件 `no_speech_prob` 0.722 以上、本物は全件 0.709 以下で分かれた。
        # `avg_logprob` は重なるので使わない（幻聴のほうが尤度が高いことすらある）。
        #
        # **`no_speech_prob` は 30 秒の窓ごとの値**で、同じ書き起こしのセグメントは同じ値を
        # 持つ。よってセグメント単位では捨て分けられず、まるごと採るか捨てるかになる。
        # 本文は会話内容なので info へ出さず、字数だけにする。
        parts: list[str] = []
        no_speech = 0.0
        logprob = 0.0
        for seg in segments:
            parts.append(seg.text)
            no_speech = max(no_speech, float(getattr(seg, "no_speech_prob", 0.0)))
            logprob = min(logprob, float(getattr(seg, "avg_logprob", 0.0)))
            logger.info(
                "STT: セグメント（no_speech_prob=%.3f・avg_logprob=%.3f・%.1f〜%.1f 秒・%d 字）",
                getattr(seg, "no_speech_prob", float("nan")),
                getattr(seg, "avg_logprob", float("nan")),
                getattr(seg, "start", 0.0),
                getattr(seg, "end", 0.0),
                len(seg.text.strip()),
            )
            logger.debug("STT: セグメントの本文: %s", seg.text.strip()[:120])
        # 名前で起きる基準が見る（2026-10-05）。`_write` が入力の印に載せる。
        self._last_measures = (no_speech, logprob) if parts else (None, None)
        if parts and no_speech > self._cfg.no_speech_max:
            logger.info(
                "STT: 音声でないとみなして捨てた（no_speech_prob=%.3f > %.3f・%d 字）",
                no_speech,
                self._cfg.no_speech_max,
                len("".join(parts).strip()),
            )
            logger.debug("STT: 捨てた本文: %s", "".join(parts).strip()[:120])
            return ""
        text = drop_if_hallucination("".join(parts).strip())
        if not text:
            return ""
        # 語の組を当てる（あり得る語 → 直すべき語・`-` の組は消す）。
        fixed = fix_words(text, groups)
        if fixed != text:
            # 何を当てたかだけ残す（本文は会話内容なので出さない）
            hit = [w for _t, samples in groups for w in samples if w in text]
            logger.info("STT: 語を直した（%d 件・%d 字 → %d 字）", len(hit), len(text), len(fixed))
            text = fixed
        if not text:
            return ""
        logger.info(
            "STT: 書き起こした（%d 字・%.2f 秒・音声 %.1f 秒）",
            len(text),
            time.monotonic() - started,
            len(audio) / (_RATE * _BYTES_PER_SAMPLE),
        )
        return text
