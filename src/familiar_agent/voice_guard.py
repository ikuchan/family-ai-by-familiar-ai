"""Voice-loop guard for TTS -> realtime STT echo suppression.

声が出ているか（話している）は、見張りが数えずに、つないだ読み口から読む。読み口は、ループが作った状態図の声の話している
（環-aw 第 5 段・`InformationProcessing._paju`）。状態は状態図、見張りのデータ（言った文の印、話し終えてからの 1.2 秒、
こだまの数え）は見張りに持つ。話し終えたことは、状態図の話しているを出る動作が `after_speech` で知らせる。

調べながら話しているあいだ（途中のひとことと合間の返事・外への調べものが飛んでいる）は、話している最中もマイクの音を送り、
書き起こしも通す（`hears`・環-bd 段 3・2026-12-08 本人「話し終えてから応じる」）。言っている文の跳ね返り（言った文の印に
似た書き起こし）は、そのあいだも捨てる。聞いているかの読み口も、ループがつなぐ（`attach` の `hearing`）。
"""

from __future__ import annotations

import re
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from difflib import SequenceMatcher

_SUPPRESSION_WINDOW_SECS = 1.2
_FINGERPRINT_TTL_SECS = 15.0
_LOOP_WINDOW_SECS = 8.0
_LOOP_TRIGGER_COUNT = 3
_SIMILARITY_THRESHOLD = 0.88
_TAG_RE = re.compile(r"\[[^\[\]]+\]")
#: 聞いているあいだ、言っている文の切れ端とみなす決まり（環-bd 段 3）。含まれていれば切れ端とみなすのは 4 字から、
#: 同じ長さの窓で似ているかを見るのは 6 字から（家族の短い返事「待って」「明日は？」を切れ端として捨てない）。
_FRAGMENT_MIN_CHARS = 4
_FRAGMENT_FUZZY_MIN_CHARS = 6
_FRAGMENT_SIMILARITY = 0.8
#: 切れ端を比べる前に除く字（句読点・記号・空白。文の境目をまたいだ切れ端も見つける）。
#: 話し始めたまま終わりが届かない声を、話している最中とみなす上限（出-ff）。話の途中で耳が閉じると終わりが届かない。
#: 1 つの区切りの上限 30 秒に、書き起こしの遅れ（混んでいると 20 秒ほど）を足した長さ。
_HEARING_MAX_SECS = 60.0
_SYMBOLS_RE = re.compile(r"[\W_]+")


def _guard_now() -> float:
    """Return the monotonic clock used by the voice guard."""
    return time.monotonic()


def _normalize_voice_text(text: str) -> str:
    """Normalize spoken text for fuzzy self-echo detection."""
    normalized = _TAG_RE.sub(" ", text or "")
    normalized = normalized.strip().lower()
    normalized = re.sub(r"\s+", " ", normalized)
    normalized = normalized.strip(" 　。、！？…・「」『』（）()!?,.\"'")
    return normalized


@dataclass(frozen=True)
class VoiceGuardDecision:
    """Result of checking whether a transcript should be suppressed."""

    blocked: bool
    reason: str | None = None
    should_restart: bool = False


class VoiceLoopGuard:
    """Small state machine for preventing TTS from looping back into realtime STT."""

    def __init__(
        self,
        *,
        suppression_window_secs: float = _SUPPRESSION_WINDOW_SECS,
        fingerprint_ttl_secs: float = _FINGERPRINT_TTL_SECS,
        loop_window_secs: float = _LOOP_WINDOW_SECS,
        loop_trigger_count: int = _LOOP_TRIGGER_COUNT,
    ) -> None:
        self._suppression_window_secs = suppression_window_secs
        self._fingerprint_ttl_secs = fingerprint_ttl_secs
        self._loop_window_secs = loop_window_secs
        self._loop_trigger_count = loop_trigger_count
        #: 声が出ているかの読み口（状態図の声の話している）。つないでいなければ出ていないと読む。
        self._speaking_reader: Callable[[], bool] | None = None
        #: この声で聞くか（呼び手が言い始めに告げる・途中のひとことと合間の返事だけ・環-bd 段 3）と、この声が家の機器へ
        #: 出たか（tts が鳴らすときに告げる）。どちらも話し終えたら（`after_speech`）消す。
        self._hear_voice = False
        self._voice_home = False
        #: 聞いていた声の、話し終えてからの 1.2 秒の終わり（このあいだも切れ端の跳ね返りを捨てる）。
        self._heard_echo_until = 0.0
        self._suppressed_until = 0.0
        #: 鳴った声を最後に話し終えた時刻（出-ev）。
        self._spoke_until = 0.0
        #: いま鳴らしている声の鳴り始め（状態図の声が話しているに入った時刻・出-ev）。話し終えたら消す。
        self._voice_from: float | None = None
        #: 最近鳴った声の（鳴り始め, 話し終え）。聞きながら話した声（環-bd 段 3）は入れない。この中に始まった録音は、
        #: パジュの声と重なっている（出-ev）。
        self._own_voices: deque[tuple[float, float]] = deque(maxlen=8)
        #: いま聞いている声の始まり（書き起こし終わるまで・出-ff）と、言葉のあった声を最後に聞き終えた時刻。
        self._hearing_from: float | None = None
        self._heard_until: float | None = None
        self._recent_tts_fingerprints: deque[tuple[str, float]] = deque()
        self._loop_fingerprint = ""
        self._loop_counter = 0
        self._loop_last_time = 0.0

    def attach(self, speaking: Callable[[], bool] | None) -> None:
        """声が出ているかの読み口をつなぐ（ループが状態図を作るとき）。"""
        self._speaking_reader = speaking

    def hear_this_voice(self, on: bool) -> None:
        """これから出す声で聞くかを告げる（ループの `_speak` が言い始めに・環-bd 段 3）。"""
        self._hear_voice = on

    def voice_to_home(self, home: bool) -> None:
        """いま鳴らす声が家の機器（YAMAHA・機器の中で自分の声がほぼ消える）へ出るかを告げる（tts が鳴らすときに）。"""
        self._voice_home = home

    @property
    def hears(self) -> bool:
        """話しているのに聞いているか（調べながら話している・環-bd 段 3）。呼び手が聞くと告げ、声が家の機器へ出たときだけ。"""
        return self.speaking and self._hear_voice and self._voice_home

    @property
    def speaking(self) -> bool:
        """True while Paju's voice is playing (read from the attached chart)."""
        return self._speaking_reader is not None and bool(self._speaking_reader())

    @property
    def gated(self) -> bool:
        """True while STT should be treated as gated by active or recent TTS."""
        return self.speaking or _guard_now() < self._suppressed_until

    @property
    def loop_counter(self) -> int:
        """Current watchdog counter for repeated self-echo candidates."""
        return self._loop_counter

    @property
    def spoke_until(self) -> float:
        """鳴った声を最後に話し終えた時刻（`time.monotonic()` の秒・出-ev）。まだ話していなければ 0。"""
        return self._spoke_until

    def before_speech(self) -> None:
        """話し始めた（状態図の話しているに入る動作から・出-ev）。どの出口（家の機器・端末・カメラ）の声でも呼ばれる。"""
        self._voice_from = _guard_now()

    def own_voice_at(self, at: float) -> bool:
        """`at`（`time.monotonic()` の秒）に、聞かずに鳴らしたパジュの声が鳴っていたか（出-ev）。"""
        return any(start <= at < end for start, end in self._own_voices)

    def hearing_began(self) -> None:
        """誰かが話し始めた（書き起こしの部品から・出-ff）。"""
        self._hearing_from = _guard_now()

    def hearing_ended(self, *, words: bool, next_voice: bool = False) -> None:
        """聞き終えた（出-ff）。`words` は言葉が書き起こされたか。物音なら、話していたことにしない。`next_voice` は、
        もう次の声を聞いているか。"""
        if not next_voice:
            self._hearing_from = None
        if words:
            self._heard_until = _guard_now()

    def others_talking(self, pause_sec: float) -> bool:
        """誰かが話している最中か、話がやんで `pause_sec` 秒たっていないか（出-ff）。自分から話しかけるのを待つのに使う。"""
        now = _guard_now()
        if self._hearing_from is not None and now - self._hearing_from < _HEARING_MAX_SECS:
            return True
        return self._heard_until is not None and now - self._heard_until < pause_sec

    def remember(self, text: str) -> None:
        """言った文の印を覚える（声の担い手が、言い始めと、鳴った言い終わりに呼ぶ）。"""
        normalized = _normalize_voice_text(text)
        if normalized:
            self._remember_fingerprint(normalized, _guard_now())

    def after_speech(self, *, played: bool) -> None:
        """話し終えた（状態図の話しているを出る動作から）。鳴ったときだけ、そこから 1.2 秒を数える。

        声は dif の声の鍵で 1 本ずつ通るので、ほかの声がまだ鳴っていることは無い。
        """
        now = _guard_now()
        heard = self._hear_voice and self._voice_home
        self._hear_voice = self._voice_home = False
        start, self._voice_from = self._voice_from, None
        if played:
            self._spoke_until = now
            if start is not None and not heard:
                self._own_voices.append((start, now))
            self._suppressed_until = max(
                self._suppressed_until, now + self._suppression_window_secs
            )
            if heard:
                self._heard_echo_until = now + self._suppression_window_secs
        else:
            self._suppressed_until = min(self._suppressed_until, now)

    def should_gate_partial(self, text: str) -> bool:
        """Return True when a partial transcript should be hidden while TTS is gated."""
        decision = self.check_transcript(text, count_for_watchdog=False)
        return decision.blocked

    def check_transcript(self, text: str, *, count_for_watchdog: bool = True) -> VoiceGuardDecision:
        """Decide whether a committed transcript should be suppressed."""
        normalized = _normalize_voice_text(text)
        if not normalized:
            self._reset_loop()
            return VoiceGuardDecision(blocked=False)

        now = _guard_now()
        self._expire(now)
        matches_recent = self._matches_recent_fingerprint(normalized)

        # 聞いているあいだと、聞いていた声を話し終えてからの 1.2 秒は、言っている文の切れ端（短い・少し崩れた）も
        # 跳ね返りとして捨てる。こだまの数えは戻さない（跳ね返りと人の言葉が交互に来ても、跳ね返りの数えを続ける）。
        hears = self.hears
        if (
            not matches_recent
            and (hears or now < self._heard_echo_until)
            and self._is_fragment_of_latest(normalized, fuzzy=count_for_watchdog)
        ):
            return VoiceGuardDecision(blocked=True, reason="tts_fragment")
        if hears and not matches_recent:
            return VoiceGuardDecision(blocked=False)

        if self.speaking:
            should_restart = (
                self._register_loop_echo(normalized, now)
                if count_for_watchdog and matches_recent
                else False
            )
            return VoiceGuardDecision(
                blocked=True, reason="tts_active", should_restart=should_restart
            )

        if now < self._suppressed_until and matches_recent:
            should_restart = (
                self._register_loop_echo(normalized, now) if count_for_watchdog else False
            )
            return VoiceGuardDecision(
                blocked=True, reason="tts_suppression", should_restart=should_restart
            )

        self._reset_loop()
        return VoiceGuardDecision(blocked=False)

    def _expire(self, now: float) -> None:
        while self._recent_tts_fingerprints:
            _text, ts = self._recent_tts_fingerprints[0]
            if now - ts <= self._fingerprint_ttl_secs:
                break
            self._recent_tts_fingerprints.popleft()
        if now - self._loop_last_time > self._loop_window_secs:
            self._reset_loop()

    def _remember_fingerprint(self, normalized: str, now: float) -> None:
        self._recent_tts_fingerprints.append((normalized, now))
        self._expire(now)

    def _matches_recent_fingerprint(self, normalized: str) -> bool:
        for fingerprint, _ts in reversed(self._recent_tts_fingerprints):
            if normalized == fingerprint:
                return True
            if len(normalized) >= 8 and (normalized in fingerprint or fingerprint in normalized):
                return True
            if min(len(normalized), len(fingerprint)) < 4:
                continue
            ratio = SequenceMatcher(None, normalized, fingerprint).ratio()
            if ratio >= _SIMILARITY_THRESHOLD:
                return True
        return False

    def _is_fragment_of_latest(self, normalized: str, *, fuzzy: bool = True) -> bool:
        """いちばん新しく言った文の切れ端か。記号を除いて、`_FRAGMENT_MIN_CHARS` 字から含まれる、または（`fuzzy` のとき）
        `_FRAGMENT_FUZZY_MIN_CHARS` 字から同じ長さの窓で `_FRAGMENT_SIMILARITY` 以上似ている。前に言った文とは比べない
        （家族が繰り返した短い言葉を捨てない）。途中の書き起こし（毎秒何度も届く）では似かたを見ない（`fuzzy=False`）。"""
        if not self._recent_tts_fingerprints:
            return False
        text = _SYMBOLS_RE.sub("", normalized)
        said = _SYMBOLS_RE.sub("", self._recent_tts_fingerprints[-1][0])
        n = len(text)
        if n < _FRAGMENT_MIN_CHARS or n > len(said):
            return False
        if text in said:
            return True
        return (
            fuzzy
            and n >= _FRAGMENT_FUZZY_MIN_CHARS
            and any(
                SequenceMatcher(None, text, said[i : i + n]).ratio() >= _FRAGMENT_SIMILARITY
                for i in range(len(said) - n + 1)
            )
        )

    def _register_loop_echo(self, normalized: str, now: float) -> bool:
        if (
            normalized == self._loop_fingerprint
            and now - self._loop_last_time <= self._loop_window_secs
        ):
            self._loop_counter += 1
        else:
            self._loop_fingerprint = normalized
            self._loop_counter = 1
        self._loop_last_time = now
        return self._loop_counter >= self._loop_trigger_count

    def _reset_loop(self) -> None:
        self._loop_fingerprint = ""
        self._loop_counter = 0
        self._loop_last_time = 0.0


_SHARED_VOICE_GUARD: VoiceLoopGuard | None = None


def get_shared_voice_guard() -> VoiceLoopGuard:
    """Return the process-wide voice guard shared by TTS and realtime STT."""
    global _SHARED_VOICE_GUARD
    if _SHARED_VOICE_GUARD is None:
        _SHARED_VOICE_GUARD = VoiceLoopGuard()
    return _SHARED_VOICE_GUARD
