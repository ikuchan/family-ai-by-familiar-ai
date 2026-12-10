"""沈黙依頼の機械の守り（2026-09-16 実機）。

読むのは調停（軽量LLM）だが、読みだけに任せると両方向で外れた：「待てぃ」「しなよ」（STT の
断片）を沈黙の依頼と読んで 60 分黙り、「話していいよ」を解除と読まなかった。設計（名前で呼ばれた
ときだけ受ける）を、プロンプトの指示でなく機械で守る。

- `names_me`：発話が自分の名前（`ME.md` の名前・呼び方）で始まるか。掛ける側・解く側・窓の門の条件。
- `is_release`：黙っているあいだに「話していい」と言われたか。解く側の条件（調停の返りに依らない）。
- `silence_note`：調停へ渡す「いま黙っている」の一行。黙っている前提が無いと「解かれた」と読めない。
"""

from __future__ import annotations

import re
import unicodedata
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..silence_state import SilenceRequest

_RELEASE = re.compile(r"(話|はな|しゃべ|喋)(し|っ)?て(も)?(いい|良い|よい)")


_SMALL_KANA = str.maketrans("ぁぃぅぇぉゃゅょっゎ", "あいうえおやゆよつわ")


def _loose(s: str) -> str:
    """名前を比べるための**ゆるい読み**。

    STT は「パジュ」を はじゅ／パチュー と書く（2026-09-17 実機）。カタカナはひらがなに、
    長音は落とし、小書きは大きく、濁点・半濁点は落とす（NFD で分解して結合記号を捨てる）。
    """
    out = []
    for ch in unicodedata.normalize("NFD", (s or "").lower()):
        if ch in ("\u3099", "\u309a", "ー", "〜", "～"):
            continue
        o = ord(ch)
        if 0x30A1 <= o <= 0x30F6:  # カタカナ → ひらがな
            ch = chr(o - 0x60)
        out.append(ch)
    return "".join(out).translate(_SMALL_KANA)


def _within_one_edit(a: str, b: str) -> bool:
    """同じ長さの 2 語が 1 文字の置き換え以内か（挿入・削除は窓の長さで別に見る）。"""
    return sum(x != y for x, y in zip(a, b)) <= 1


def _head(text: str) -> str:
    """文頭の空白と記号（、。！？ など）を飛ばす。呼びかけの言葉（ねえ・あのさ）は飛ばさない。"""
    i = 0
    while i < len(text) and (text[i].isspace() or unicodedata.category(text[i])[0] in "PSZ"):
        i += 1
    return text[i:]


def names_me(utterance: str, names: "list[str] | tuple[str, ...]", *, fuzzy: bool = True) -> bool:
    """発話が自分の名前のどれかで**始まる**か（2026-09-30・本人の決定）。

    以前は文の**どこかに**名前があれば当たり、テレビの台詞や名前を話題にしただけの言葉で窓が開いた
    （残っている書き起こしで、文頭に無かった 10 件がすべて誤検出）。文頭の空白と記号は飛ばし、
    呼びかけの言葉（ねえ・あのさ）は飛ばさない（本人の決定「許さない」）。

    ゆるい読み（`_loose`）で比べ、名前が 3 文字以上なら**文頭の位置で** 1 文字違いまで許す（置き換え
    1 つ、または 1 文字の抜け・足し）。2 文字以下は何にでも当たるので完全一致のまま。
    """
    text = _head(_loose(utterance))
    for raw in names:
        n = _loose(raw)
        if not n:
            continue
        if text.startswith(n):
            return True
        if not fuzzy or len(n) < 3:  # 厳しい基準は 1 字違いを許さない（2026-10-05）
            continue
        for width in (len(n), len(n) - 1, len(n) + 1):
            w = text[:width]
            if len(w) != width:
                continue
            if width == len(n) and _within_one_edit(w, n):
                return True
            if width != len(n) and _one_insertion_apart(w, n):
                return True
    return False


def mentions_me(utterance: str, names: "list[str] | tuple[str, ...]") -> bool:
    """発話の**どこかに**自分の名前があるか（`names_me` と同じゆるい読み・1 文字違いは許さない）。

    窓の中で家族を呼んだ言葉に、崩れて書き起こされた自分の名前（「パジュー」）が入っていないかを見る（出-er・2026-12-10）。
    1 文字違いを文のどこでも許すと、2 文字の窓が「ジュース」などに当たる（見直しの指摘）。
    """
    text = _loose(utterance)
    return any(n and n in text for n in (_loose(raw) for raw in names))


def starts_like_me(utterance: str, names: "list[str] | tuple[str, ...]") -> bool:
    """発話が自分の名前に似た語で始まるか。3 文字以上の名前は、書き起こしが取り違える音（し⇔ち など）の 1 文字の置き換えまで
    許す（「パチュー」）。

    `names_me` と違い、1 文字の抜け・足しも、ほかの音の置き換えも許さない。家族を呼んだ言葉の続きでは、2 文字の「じゅ」
    （「ジュース」）や、最後の 1 音違い（「パジャマ」）まで当たってしまう（出-er・見直しの指摘）。
    """
    text = _head(_loose(utterance))
    for raw in names:
        n = _loose(raw)
        if n and (
            text.startswith(n)
            or (len(n) >= 3 and len(text) >= len(n) and _confused_once(text[: len(n)], n))
        ):
            return True
    return False


#: 書き起こしが取り違える音の組（ゆるい読みのあと・濁点と小書きは落ちている）。「パジュ」を「パチュー」と書いた（2026-09-17）。
_CONFUSED = frozenset(
    {("し", "ち"), ("ち", "し"), ("し", "ひ"), ("ひ", "し"), ("ち", "つ"), ("つ", "ち")}
)


def _confused_once(a: str, b: str) -> bool:
    """同じ長さの 2 語が、取り違える音の組（`_CONFUSED`）の置き換え 1 つだけで一致するか。"""
    diff = [(x, y) for x, y in zip(a, b) if x != y]
    return len(diff) == 1 and diff[0] in _CONFUSED


def _one_insertion_apart(a: str, b: str) -> bool:
    """長さが 1 違う 2 語が、1 文字の挿入だけで一致するか。"""
    if len(a) > len(b):
        a, b = b, a
    i = j = 0
    skipped = False
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            i += 1
            j += 1
        elif not skipped:
            skipped = True
            j += 1
        else:
            return False
    return True


def is_release(utterance: str) -> bool:
    """「話していいよ」「しゃべってもいい」の類か。"""
    return bool(_RELEASE.search(utterance or ""))


def silence_note(req: "SilenceRequest | None", *, now: float) -> str:
    """調停の `[いま]` に添える一行。依頼が無い・切れているなら空。"""
    if req is None or now >= req.until:
        return ""
    left = max(1, int((req.until - now) // 60))
    if getattr(req, "reason", "").startswith("timer:"):
        return f"タイマーが鳴るまで黙っている（{req.person}が掛けた・あと約 {left} 分）"
    return f"黙っているよう頼まれている（{req.person}から・あと約 {left} 分）"
