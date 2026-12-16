"""期待の基準値と、反応との比べ方（`設計方針_自尊と期待` の決定 141・2026-12-16 本人の決定）。

期待は 2 項目で持つ。

- **返事の率**：直近 14 日の、パジュの声への反応のうち返事があった割合（有無の側）。
- **返事の温かさ**：同じ 14 日の、返事に付いた夜の値（文ニ、0.5 が思っていたとおり）の平均（中身の側）。

休む（REST）が毎晩、今日の基準値を計算して残し、反応ごとに、その反応の日の基準値と比べる（`loop/rest_gaps`）。夜の問い
（文ニ）は期待の 1 行を見ても返事なしを悪く読み続けるので（20 回中 7 回で 0.20）、比べるのは機械の引き算で行う。
件数が足りない項目は比べない（返事の率は反応 20 件、返事の温かさは夜の値のある返事 10 件・仮）。

問いかけの声（「？」で終わる声）は、相手と時間帯ごとの返事の割合を期待にする（決定 145〜148）。区切りは、その人への
問いかけの直近 30 回を、回数が均等な 6 つに分けて作る（1 日は朝 5 時から数える）。声の前に、いまの時間帯の区切りを
1 行（`ask_line`）にして声を書く LLM に渡す。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta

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


def compare(
    *, kind: str, ni: "float | None", base: Expectation, expected: "float | None" = None
) -> Gap:
    """有無の差（返事なら 1、なければ 0 から、その声の期待〔`expected_presence`〕を引く。無ければ全体の返事の率）と、
    中身の差（返事の夜の値から返事の温かさを引く）。"""
    replied = kind == REPLY
    rate, warmth = (base.reply_rate if expected is None else expected), base.warmth
    presence = None if rate is None else (1.0 if replied else 0.0) - rate
    content = None if not replied or ni is None or warmth is None else ni - warmth
    return Gap(presence=presence, content=content)


#: 区切りに使う、その人への問いかけの直近の回数と、区切りの数（決定 148）。
ASK_RECENT = 30
ASK_BANDS = 6
#: 1 日の数え始め（朝 5 時・分）。夜中をまたぐ時間帯を 1 つの区切りにするため。
_DAY_START = 5 * 60
_DAY = 24 * 60


def is_question(text: str) -> bool:
    """声が問いかけで終わるか（最後の文に「？」がある・決定 147）。`say("…")` の書式なら中の文で見る。"""
    found = re.findall(r'say\("(.*?)"\)', text or "")
    body = (found[-1] if found else text or "").strip()
    return bool(re.search(r"[？?][^。！!？?]*$", body))


@dataclass(frozen=True)
class AskBand:
    """問いかけの時間帯の区切り 1 つ。`start`・`end` は 0 時からの分（朝 5 時から始まり、翌朝 5 時を超えうる）。"""

    start: int
    end: int
    n: int
    m: int


def _offset(at: datetime) -> int:
    return (at.hour * 60 + at.minute - _DAY_START) % _DAY


def ask_bands(points: "list[tuple[datetime, bool]]") -> "list[AskBand]":
    """(声の時刻, 返事があったか) から、直近 `ASK_RECENT` 回を、回数が均等な `ASK_BANDS` 個に分ける。"""
    recent = sorted(points, key=lambda p: p[0])[-ASK_RECENT:]
    pts = sorted((_offset(at), replied) for at, replied in recent)
    k = min(ASK_BANDS, len(pts))
    if not k:
        return []
    size, extra = divmod(len(pts), k)
    groups, i = [], 0
    for g in range(k):
        n = size + (1 if g < extra else 0)
        groups.append(pts[i : i + n])
        i += n
    merged: list = [groups[0]]
    for grp in groups[1:]:  # 同じ時刻で始まる区切りは、幅が 0 になるので前の区切りに入れる
        if grp[0][0] == merged[-1][0][0]:
            merged[-1] = merged[-1] + grp
        else:
            merged.append(grp)
    groups = merged
    starts = [0] + [grp[0][0] for grp in groups[1:]]
    ends = starts[1:] + [_DAY]
    # 数は区切りの [始め, 終わり) で数え直す（切れ目が同じ時刻のあいだに落ちると、前の区切りに後ろの時刻が残るため）
    return [
        AskBand(
            start=_DAY_START + a,
            end=_DAY_START + b,
            n=sum(1 for o, _ in pts if a <= o < b),
            m=sum(1 for o, r in pts if a <= o < b and r),
        )
        for a, b in zip(starts, ends)
    ]


def band_at(bands: "list[AskBand]", at: datetime) -> "AskBand | None":
    """その時刻の区切り。"""
    minute = _DAY_START + _offset(at)
    return next((b for b in bands if b.start <= minute < b.end), None)


def _clock(minute: int) -> str:
    h, m = divmod(minute % _DAY, 60)
    return f"{h}時" if not m else f"{h}時{m}分"


def ask_line(band: AskBand, name: str) -> str:
    """声を書く LLM に渡す期待の 1 行（決定 146）。区切りは 1 時間より狭いことがあるので、半端な分は分まで書く。"""
    return (
        f"[期待] {_clock(band.start)}〜{_clock(band.end)}に{name}へ問いかけると、"
        f"最近 {band.n} 回中 {band.m} 回返事があった。"
    )


def bands_to_json(bands: "list[AskBand]") -> list:
    return [[b.start, b.end, b.n, b.m] for b in bands]


def bands_from_json(data) -> "list[AskBand]":
    return [AskBand(*map(int, x)) for x in data or []]


#: 声の種類（決定 143）。家族の言葉への答え、自分から話しかけた声、先回りの知らせ。
ANSWER, TALK, PREFETCH = "答え", "話しかけ", "先回り"
#: 声の種類の返事の率を使う最少の反応の件数（仮・決定 143）。
MIN_ORIGIN = 10
_URGE_HEAD, _PREFETCH_HEAD = "[内的な促し:", "[調べておいたこと]"


def origin_of(parent_direction: "str | None", parent_content: "str | None") -> "str | None":
    """声の元の記録から、声の種類を決める。タイマーなどの知らせと、元の分からない声は None。"""
    if parent_direction == "発話":
        return ANSWER
    if parent_direction == "情動" and str(parent_content or "").startswith(_URGE_HEAD):
        return TALK
    if parent_direction == "機器" and str(parent_content or "").startswith(_PREFETCH_HEAD):
        return PREFETCH
    return None


@dataclass(frozen=True)
class Fact:
    """反応 1 つの、期待を作る材料（声の時刻、反応の種類、声の種類、問いかけか、相手の人）。"""

    said_id: str
    at: datetime
    kind: str
    origin: "str | None"
    question: bool
    person: "str | None"


def ask_points(facts: "list[Fact]") -> "dict[str, list[tuple[datetime, bool]]]":
    """人ごとの、問いかけの声の (時刻, 返事があったか)（古い順）。相手の分かる問いかけだけ。"""
    out: dict[str, list[tuple[datetime, bool]]] = {}
    for f in sorted(facts, key=lambda f: f.at):
        if f.question and f.person:
            out.setdefault(f.person, []).append((f.at, f.kind == REPLY))
    return out


def _day_start(at: datetime) -> datetime:
    from ..store.expectation_gaps import day_start

    return day_start(at)


def expected_presence(fact: Fact, facts: "list[Fact]", *, days: int = 14) -> "float | None":
    """その声に返事が来る期待（決定 143〜148）。その声の日より前の反応だけで作る。

    問いかけで相手が分かれば、その人の問いかけの区切りの、その時間帯の割合。そうでなければ、声の種類の直近 `days` 日の
    返事の率（`MIN_ORIGIN` 件から）。どちらも無ければ None（呼び手は全体の返事の率を使う）。
    """
    end = _day_start(fact.at)
    if fact.question and fact.person:
        before = [f for f in facts if f.at < end]
        band = band_at(ask_bands(ask_points(before).get(fact.person, [])), fact.at)
        if band is not None and band.n:
            return band.m / band.n
    if fact.origin is not None:
        start = end - timedelta(days=days)
        same = [f for f in facts if f.origin == fact.origin and start <= f.at < end]
        if len(same) >= MIN_ORIGIN:
            return sum(f.kind == REPLY for f in same) / len(same)
    return None
