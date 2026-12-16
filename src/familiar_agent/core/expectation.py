"""期待の基準値と、反応との比べ方（`設計方針_自尊と期待` の決定 141・2026-12-16 本人の決定）。

期待は 2 項目で持つ。

- **返事の率**：直近 14 日の、パジュの声への反応のうち返事があった割合（有無の側）。
- **返事の温かさ**：同じ 14 日の、返事に付いた夜の値（文ニ、0.5 が思っていたとおり）の平均（中身の側）。

休む（REST）が毎晩、今日の基準値を計算して残し、反応ごとに、その反応の日の基準値と比べる（`loop/rest_gaps`）。夜の問い
（文ニ）は期待の 1 行を見ても返事なしを悪く読み続けるので（20 回中 7 回で 0.20）、比べるのは機械の引き算で行う。
件数が足りない項目は比べない（返事の率は反応 20 件、返事の温かさは夜の値のある返事 10 件・仮）。
"""

from __future__ import annotations

from dataclasses import dataclass

from .reaction import REPLY

#: 返事の率を使う最少の反応の件数（第 1 段の 1 行と同じ・`MemoryConfig.gap_usual_min`）。
MIN_REACTIONS = 20
#: 返事の温かさを使う最少の、夜の値のある返事の件数（仮・決定 141）。
MIN_WARMTH = 10


@dataclass(frozen=True)
class Expectation:
    """ある日の期待の基準値の元（その日の前の日までの 14 日の件数と和）。"""

    reactions: int = 0
    replies: int = 0
    warmth_sum: float = 0.0
    warmth_n: int = 0

    @property
    def reply_rate(self) -> "float | None":
        return self.replies / self.reactions if self.reactions >= MIN_REACTIONS else None

    @property
    def warmth(self) -> "float | None":
        return self.warmth_sum / self.warmth_n if self.warmth_n >= MIN_WARMTH else None

    def to_json_dict(self) -> dict:
        return {
            "reactions": self.reactions,
            "replies": self.replies,
            "reply_rate": None if self.reply_rate is None else round(self.reply_rate, 3),
            "warmth_n": self.warmth_n,
            "warmth": None if self.warmth is None else round(self.warmth, 3),
        }


@dataclass(frozen=True)
class Gap:
    """1 つの反応と、その日の基準値との差。比べられない項目は None。"""

    presence: "float | None"
    content: "float | None"


def compare(*, kind: str, ni: "float | None", base: Expectation) -> Gap:
    """有無の差（返事なら 1、なければ 0 から返事の率を引く）と、中身の差（返事の夜の値から返事の温かさを引く）。"""
    replied = kind == REPLY
    rate, warmth = base.reply_rate, base.warmth
    presence = None if rate is None else (1.0 if replied else 0.0) - rate
    content = None if not replied or ni is None or warmth is None else ni - warmth
    return Gap(presence=presence, content=content)
