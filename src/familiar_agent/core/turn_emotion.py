"""やり取りの感情の見立て（情-t・2026-12-20・`設計方針_感情の見立て` の決定 (1)〜(9)・純関数）。

感情を動かすのは期待との差と情動である。ベース（W の感情の平均と平静を Safety の高さで混ぜる）に、いまの文の読み、
その人の記憶との距離（期待との差）、情動の表（Seeking、Rest、Bond）を足し引きし、最後に自尊で動きの大きさを変える。
DB も Jev も呼ばない。材料は呼び手（`loop/evaluator`）がそろえる。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..config import TurnEmotionConfig
from ..drive_register import AiDrivers
from ..mood_register import MoodPAD

_AXES = ("p", "pn", "dom")


@dataclass(frozen=True)
class Scene:
    """Jev が見分けた場面（情動の表を引くため・決定 (8)）。"""

    #: 家族がパジュに質問した、頼みごとをした。
    asked: bool = False
    #: パジュが新しいことを知った（調べもので知った、話で知った）。
    learned: bool = False
    #: 家族からパジュに話しかけた（パジュから話した回は False）。
    spoken: bool = False


@dataclass(frozen=True)
class PersonView:
    """話している相手の記憶全体から見た、いま届いた言葉（決定 (2)、(3)）。"""

    #: その人の面の記憶の件数。
    n: int
    #: その人の面の記憶の感情の平均（測った記憶だけ）。
    pad: MoodPAD
    #: 届いた言葉と、その人の記憶の意味の平均とのコサイン。
    closeness: float
    #: その人の記憶ひとつひとつと平均とのコサインの、平均と散らばり（ふだんの近さ）。
    usual: float
    spread: float

    def surprise(self) -> float:
        """ふだんの近さからどれだけ遠いか（0 はいつもどおり、散らばり 2 つぶん遠いと 1）。"""
        if self.spread <= 0:
            return 0.0
        return _clip((self.usual - self.closeness) / (2.0 * self.spread))


@dataclass(frozen=True)
class TurnContext:
    """見立ての材料（呼び手 `agent` がそろえて評価器へ渡す）。"""

    #: W の感情の平均（`w_mean`・測った記憶が無ければ None）。
    w: "MoodPAD | None"
    #: 話し手の記憶から見た言葉（話し手が分からない、自分から話した回は None）。
    person: "PersonView | None"
    drives: AiDrivers
    esteem: float
    #: 家族が話した回か（自分から話した回は False）。
    talked: bool = False


def w_mean(items: "list[tuple[MoodPAD, float]]") -> "MoodPAD | None":
    """W の感情の平均（決定 (4)）。重みは根づき（`compute_n_pad` と同じ）。自己認識は混ぜない。空なら None。"""
    total = sum(w for _pad, w in items)
    if total <= 0:
        return None
    return MoodPAD(
        p=sum(pad.p * w for pad, w in items) / total,
        pn=sum(pad.pn * w for pad, w in items) / total,
        a=sum(pad.a * w for pad, w in items) / total,
        dom=sum(pad.dom * w for pad, w in items) / total,
    )


def _clip(x: float) -> float:
    return max(0.0, min(1.0, x))


def _s_curve(x: float, center: float, steep: float) -> float:
    """0〜1 を S 字（ロジスティック関数）に写す。0 で 0、1 で 1、中心で半分になるようにそろえる（決定 (7)）。"""

    def raw(v: float) -> float:
        return 1.0 / (1.0 + math.exp(-steep * (v - center)))

    lo, hi = raw(0.0), raw(1.0)
    return (raw(_clip(x)) - lo) / (hi - lo)


def _seeking_felt(x: float, line: float) -> float:
    """Seeking の高さを、境が 0.5 に当たる目盛りに読み替える（0 と 1 は動かない）。

    間隔を延ばすと同じ時間でも低く溜まるので、そのまま読むと感情の出方が変わる（`設計方針_自尊と期待` 決定 166）。
    """
    x = _clip(x)
    return 0.5 * x / line if x < line else 0.5 + 0.5 * (x - line) / (1.0 - line)


def _get(pad: MoodPAD, axis: str) -> float:
    return float(getattr(pad, axis))


#: 話し手が分からない回の、その人の記憶の量の効き（仮・見直し 2026-12-20）。目安の件数だけ知っている人と同じ。
UNKNOWN_SPEAKER_KNOWN = 0.5


def turn_emotion(
    *,
    talked: bool,
    text: MoodPAD,
    w: "MoodPAD | None",
    person: "PersonView | None",
    scene: Scene,
    drives: AiDrivers,
    esteem: float,
    arousal: float,
    k: TurnEmotionConfig,
) -> MoodPAD:
    """その回の感情（快、不快、掌握）を作る。高ぶりは渡された `arousal`（いまの驚き）のまま。

    `talked` は家族が話した回か。自分から話した回は会話ではないので、情動の表（Seeking、Rest、Bond）を引かない。
    `text` はいまの文の読み、`w` は W の感情の平均（思い出した記憶が無ければ None）、`person` は話し手の記憶から
    見た言葉（話し手が分からなければ None）。
    """
    calm = MoodPAD()
    safety = _clip(drives.safety) ** k.safety_power
    # その人の記憶の量（決定 (3)）。話し手が分からない回は `UNKNOWN_SPEAKER_KNOWN`。
    known = person.n / (person.n + k.person_n0) if person is not None else UNKNOWN_SPEAKER_KNOWN
    # ベース（決定 (4)、(3)）：W の平均にその人との記憶の感情を混ぜ、Safety で平静と混ぜる。
    mem = {}
    for ax in _AXES:
        own = _get(w, ax) if w is not None else None
        theirs = _get(person.pad, ax) if person is not None else None
        if own is None and theirs is None:
            mem[ax] = _get(calm, ax)
        elif theirs is None:
            mem[ax] = own  # type: ignore[assignment]
        elif own is None:
            mem[ax] = theirs
        else:
            mem[ax] = own * (1 - known / 2) + theirs * known / 2
    base = {ax: _get(calm, ax) * (1 - safety) + mem[ax] * safety for ax in _AXES}

    d = {ax: k.text * (_get(text, ax) - _get(calm, ax)) for ax in _AXES}  # 文の読み（決定 (8)）
    # その人との記憶の温かさ（決定 (3)）。温かいほど Bond の快が大きく、Rest の不快が小さい。
    warm = 1.0 + (person.pad.p - person.pad.pn) if person is not None else 1.0
    seeking = _seeking_felt(drives.seeking, k.seek_line)
    if person is not None:  # 期待との差（決定 (2)）：強さは距離、向きは情動
        z = person.surprise()
        d["p"] += k.dist * z * seeking
        d["dom"] += k.dist * z * (seeking - safety)
        d["pn"] += k.dist * z * safety
    if not talked:  # 会話ではない回は、情動の表を引かない（ベースと文の読みと距離だけ）
        scene = Scene()
    if seeking >= 0.5 and (scene.asked or scene.learned):  # 決定 (5)
        v = k.seek * (seeking - 0.5) / 0.5 * known
        d["p"] += v
        d["dom"] += v
    if seeking < 0.5 and scene.asked:
        v = k.seek * (0.5 - seeking) / 0.5 * known
        d["pn"] += v
        d["dom"] -= v
    rest = _clip(drives.rest)
    if scene.spoken and rest > k.rest_gate:  # 決定 (6)
        d["pn"] += k.rest * (rest - k.rest_gate) / (1 - k.rest_gate) * (2 - warm) * known
    if (
        talked
    ):  # 決定 (7)：会話をするだけで。Bond の高さは S 字で効かせる（低いうちはほとんど足さない）
        d["p"] += k.bond * _s_curve(drives.bond, k.bond_center, k.bond_steep) * warm * known

    gain = k.esteem_gain_at_zero - _clip(esteem)  # 決定 (9)
    out = {ax: _clip(base[ax] + gain * d[ax]) for ax in _AXES}
    return MoodPAD(p=out["p"], pn=out["pn"], a=_clip(arousal), dom=out["dom"])
