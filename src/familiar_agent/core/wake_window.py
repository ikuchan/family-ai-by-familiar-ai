"""ウェイクワードと窓（出-as・出-au・2026-09-26・`設計方針_判定の段` v0.1 §2.1）。純関数と小さな器。

名前を聞くまでは、入力を会話として受けない。家族どうしの話・食事のあいさつ・幻聴の定型文にまで返事を
していた（実機 2026-09-26 朝）。名前を聞いたら 10 秒の窓を開き、窓の中の入力・返事・つなぎで、そこから
10 秒へ延ばす。**キーボードも声と同じ**で、名前で窓を開ける（出-au で改めた）。窓は届いた時刻で判定する。

**窓は出来事で開け閉めする。** 声が鳴ったか・マイクで聞いたかは見ない——`.env.quiet`（声を出さない・
マイクを聞かない）でも同じ動きにするため。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, cast

from .silence_rules import _loose, _one_insertion_apart, _within_one_edit, names_me

#: 窓の長さ（出-as の 1 分 → 30 秒・2026-09-26・`設計方針_判定の段` §2.1 → 10 秒・2026-10-07 本人の決定）。
WAKE_WINDOW_SEC = 10.0


def heard_name(text: str, names: "list[str]") -> bool:
    """ウェイクワードを聞いたか。**文頭に**名前があれば（1 字違いまで・`names_me`・2026-09-30 に「文のどこか」から改めた）。

    **名前が設定されていなければ、声は何も聞かない**（本人の決定 2026-09-26）。呼ばれたと分かる材料が
    無いのに受けると、周りの会話にまで返事をする元に戻る。キーボードの入力は別の口で、いつでも受ける。
    """
    if not names:
        return False
    return names_me(text, names)


#: 文の区切り（出-bh）。この直後に名前があれば呼ばれたとみなす。「、」は入れない（「ねえ、パジュ」は通さない・2026-09-30）。
_BREAKS = frozenset("。．.？?！!")


def from_name(text: str, names: "list[str]") -> str:
    """文頭に名前が無ければ、区切りの直後の名前から後ろを返す（出-bh・2026-10-11・本人の決定ア）。無ければそのまま。

    書き起こしが前の家族の会話や雑音と名前を 1 つにまとめ、「…ちょっとしていいの?アパージュ、おはよう」を窓の外として
    捨てた（10/11 08:18）。名前より前はパジュへの言葉ではないので落とす。区切りは「。？！?!.」と空白。
    """
    if not names or names_me(text, names):
        return text
    for i in range(1, len(text)):
        if not (text[i - 1] in _BREAKS or text[i - 1].isspace()):
            continue
        rest = text[i:]
        if rest[:1].isspace() or rest[:1] in _BREAKS:
            continue  # 区切りが続くなら、最後の区切りの直後で見る
        if names_me(rest, names):
            return rest
    return text


def called_part(text: str, names: "list[str] | tuple[str, ...]") -> str:
    """名前で始まる言葉の、最初の文（出-fp・2027-01-02 本人「A」）。名前だけの文なら次の文まで。名前で始まらなければそのまま。

    家の話し声が続いていると、書き起こしは「パジュ、何時?」の後ろに別の話を 1 つにまとめる。返すか黙るかをまとめて決めると、
    意味が通らない言葉と読んで黙った（2027-01-02 18:22）。「.」は小数（3.5 度）にもあるので、文の終わりと見ない。
    """
    if not names or not names_me(text, names):
        return text
    from .wake_strictness import is_name_only, is_name_repeat

    for i, ch in enumerate(text):
        if ch == "." or ch not in _BREAKS:
            continue
        if not (is_name_only(text[:i], names) or is_name_repeat(text[:i], names)):
            return text[: i + 1]
    return text


def _plain(s: str) -> str:
    """呼び方の違いだけを均す：カタカナをひらがなに、長音を落とす（濁点と小書きは残す）。"""
    out = []
    for ch in s:
        if ch in ("ー", "〜", "～"):
            continue
        o = ord(ch)
        out.append(chr(o - 0x60) if 0x30A1 <= o <= 0x30F6 else ch)
    return "".join(out)


def sounds_like_name(text: str, names: "list[str]") -> bool:
    """文のどこかに、名前の終わりの 2 音があるか（呼んでも起きなかった声を見分ける記録用・2026-12-06）。

    頭が崩れた・落ちた名前や、文の途中の名前も拾う。名前でない語も混じるが、分けるのは本人。
    """
    plain = _plain(text).lower()
    return any(len(p := _plain(n).lower()) >= 2 and p[-2:] in plain for n in names)


def _head_at(text: str) -> int:
    """文頭の空白と記号を飛ばした位置（`silence_rules._head` と同じ飛ばし方）。"""
    import unicodedata

    i = 0
    while i < len(text) and (text[i].isspace() or unicodedata.category(text[i])[0] in "PSZ"):
        i += 1
    return i


def fix_name(text: str, names: "list[str]") -> "tuple[str, str]":
    """文頭の聞き違いの名前を、当たった名前に直す（知-ap・2026-10-10・本人の決定）。返りは（先へ渡す文, 画面の文）。

    窓の門は文頭の 1 字違いまで名前とみなす（`names_me`）が、文は書き起こしのまま O・調停・主LLM に渡っていた。
    10/08 18:16「バージュ音楽をかけて」に、主LLM が「『バージュ』っていう曲かアーティストですか？」と聞き返した。
    直すのは聞き違えた部分だけで、画面には聞こえたままの形に名前を括弧で添える（`バージュ（パジュ）音楽をかけて`）。

    長音とかなの違いだけ（「パジュー」「ぱじゅ」）は直さない。聞き違いではなく呼び方の違いで、主LLM も読める。
    名前が文頭に無ければ、何も変えない。
    """
    if not names or not names_me(text, names):
        return text, text
    i0 = _head_at(text)
    rest = text[i0:]
    for raw in names:
        n = _loose(raw)
        if not n:
            continue
        # 当たり方の近い順に探す：ゆるい読みが同じ → 同じ長さで 1 字違い → 1 字の抜け・足し（`names_me` と同じ許し方）。
        # 同じ段では長いほうを取り、名前の後ろの長音まで聞き違いに含める。
        tiers: "list[list[int]]" = [[], [], []]
        for k in range(1, len(rest) + 1):
            lp = _loose(rest[:k])
            if lp == n:
                tiers[0].append(k)
            elif len(n) >= 3 and len(lp) == len(n) and _within_one_edit(lp, n):
                tiers[1].append(k)
            elif len(n) >= 3 and abs(len(lp) - len(n)) == 1 and _one_insertion_apart(lp, n):
                tiers[2].append(k)
        for found in tiers:
            if not found:
                continue
            k = max(found)
            heard = rest[:k]
            if _plain(heard) == _plain(raw):
                return text, text  # 呼び方の違いだけ
            return (
                text[:i0] + raw + rest[k:],
                text[:i0] + heard + f"（{raw}）" + rest[k:],
            )
    return text, text


class InputText(str):
    """届いた入力の印。中身はただの文字列で、**出どころと届いた時刻**を運ぶ（出-as 段 2・出-au 段 1-1）。

    積むところ（声の書き起こし・キーボードの 3 か所）が包み、`agent.run` の先頭が読む。窓は**届いた時刻**で
    判定する（`設計方針_判定の段` §2 原則 3）——画面は前の `run()` が返るまで次の入力を取らないので、取り出した
    時刻で見ると、窓の中で言った声を窓が切れた後として捨てることがある。画面と待ち行列の型は `str` のまま。
    """

    source = "keyboard"
    at: float

    def __new__(cls, text: str, at: "float | None" = None) -> "InputText":
        obj = super().__new__(cls, text)
        obj.at = time.monotonic() if at is None else float(at)
        return obj


class VoiceText(InputText):
    """声の書き起こし（`realtime_stt_session._committed_relay`・TUI の録音）。

    `voice` はその区切りの声の特徴（ECAPA・知-ae）。ローカルの書き起こしが 1.5 秒以上の区切りにだけ載せる。
    短い断片・ElevenLabs・TUI の録音には無い（None）。
    """

    source = "voice"
    voice: "Any" = None
    #: 書き起こしの無音らしさ（区切りのいちばん大きい値）と確かさ（いちばん低い値）。名前で起きる基準が見る
    #: （2026-10-05）。ローカルの書き起こしだけが載せる。
    no_speech: "float | None" = None
    logprob: "float | None" = None

    def __new__(
        cls,
        text: str,
        at: "float | None" = None,
        voice: "Any" = None,
        no_speech: "float | None" = None,
        logprob: "float | None" = None,
    ) -> "VoiceText":
        obj = cast("VoiceText", super().__new__(cls, text, at))
        obj.voice = voice
        obj.no_speech = no_speech
        obj.logprob = logprob
        return obj


class KeyText(InputText):
    """キーボードで打たれた入力（GUI・TUI・CUI）。"""

    source = "keyboard"


def source_of(text: str) -> str:
    """入力の出どころ。印があればそれ、無ければ `keyboard`（`.env.quiet` の入力もこれ）。"""
    return text.source if isinstance(text, InputText) else "keyboard"


def voice_of(text: str) -> "Any":
    """入力に載っている声の特徴（知-ae）。声でない入力や、特徴の無い声は None。"""
    return getattr(text, "voice", None) if isinstance(text, VoiceText) else None


def measures_of(text: str) -> "tuple[float | None, float | None]":
    """入力に載っている書き起こしの（無音らしさ, 確かさ）。無ければ (None, None)。"""
    if isinstance(text, VoiceText):
        return text.no_speech, text.logprob
    return None, None


def arrived_at(text: str, *, now: "float | None" = None) -> float:
    """入力が届いた時刻（`time.monotonic()` の秒）。印が無ければ呼んだ時刻。"""
    if isinstance(text, InputText):
        return text.at
    return time.monotonic() if now is None else now


@dataclass
class WakeWindow:
    """会話として受ける窓。`until` は窓が閉じる時刻（`time.monotonic()` の秒）。"""

    #: 話しているあいだと、答えるまでの求めのあいだは、上限（`paju_state.HOLD_CAP_SEC`）の先に置いて保つ（`PajuState._hold_window`）。長い返事を話しているうちに窓が切れ、
    #: 聞き返しへの返事を窓の外として捨てたため（2026-10-07 実機 23:18）。
    until: float = 0.0
    #: 窓の会話の番号と、その会話が始まった時刻（環-ar 段 A）。閉じた窓を開けるたびに番号が進む。
    session: int = 0
    started: float = 0.0
    #: 窓の持ち主（端-b 段 1-ろ・課題9 §7.4）。家は空、端末はその端末の名前。開いている窓の持ち主は変わらず、ほかの口は
    #: 開け直しも延ばしもできない（排他の仕組みは窓だけ）。閉じた窓は誰のものでもない（`owner_at`）。
    owner: str = ""
    #: いまの持ち主が窓を開けた時刻。それより前に話し始めた言葉には、持ち主は居なかった（`owner_at`）。
    owned_since: float = 0.0

    def is_open(self, now: float) -> bool:
        return now < self.until

    def owner_at(self, now: float) -> "str | None":
        """`now` に開いていた窓の持ち主。閉じていたか、いまの持ち主が開けるより前なら None。"""
        return self.owner if self.is_open(now) and now >= self.owned_since else None

    def open(self, now: float, *, resume: bool = False, owner: str = "") -> None:
        """名前を聞いた・キーボードで打たれた・端末から届いた。そこから `WAKE_WINDOW_SEC`（縮めない）。

        閉じた窓を開けると、新しい窓の会話になり、開けた口（`owner`）が持ち主になる（環-ar 段 A）。`resume` は、返事の
        話し終わりに開け直すとき（出-cx・出-cw）で、同じ会話の続きとして番号を変えない。まだ会話が無ければ始める。
        開いている窓が別の口のものなら、何もしない。
        """
        if self.is_open(now) and self.owner != owner:
            return
        if not self.is_open(now):
            # 持ち主の変わる窓は、話し終わりの開け直しでも新しい窓の会話（別の口の会話を続けない）。
            if not resume or self.session == 0 or owner != self.owner:
                self.session += 1
                self.started = now
            self.owner = owner
            self.owned_since = now
        self.until = max(self.until, now + WAKE_WINDOW_SEC)

    def extend(self, now: float, *, owner: str = "") -> None:
        """窓の中の入力・返事・つなぎ。**窓が開いていて持ち主の口のときだけ**そこから `WAKE_WINDOW_SEC` へ延ばす。

        切れた後の返事は話さない（独り言）ので、延ばして開け直さない。
        """
        if self.is_open(now):
            self.open(now, owner=owner)

    def close(self) -> None:
        self.until = 0.0
