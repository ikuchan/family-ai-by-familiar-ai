"""内部状態（気分・欲求）を主LLM へ渡す言葉（情-f・2026-09-14・記-al 決定 128〜130 で気分を数字に）。

**気分は 4 軸の数字と、家のふだんの幅。** 例：「快 0.10・不快 0.12・高ぶり 0.52・掌握 0.50（ふだんの幅 快 0.08〜0.17・…）」。
ふだんの幅は、計測ログの 1 週間ぶんの気分の行から、軸ごとに上下 1 割を除いた範囲（p10〜p90）で、REST が晩に
測り直す（`loop/rest_settings.refresh_usual_range`）。以前の 4 軸 × 5 段の言葉には、境目が重なる軸で平静のすぐ下が
「とても低い」になる癖があった（家の 247 回のうち 156 回）。主LLM がこの数字で言い方の調子を変えることは、
作った会話で確かめた（決定 128、131）。数字を声に出さないのは決まりの文（`no-raw-internal-metrics`）が受け持つ。

**欲求は発火した軸を明示し、ほかはその軸の p70 を超えたものだけ弱く添える。** 固定の
0.5／0.75 では REST（人が居るあいだ放電されず 0.95 に張り付く）が常に「高」、BOND
（0.00〜0.08）が常に「低」で、情報が無かった。軸ごとの分位なら、張り付いた軸は自分の p70 を
超えないので出ない。欲求の数字は出さない。境目（`DriveP70`）は層 3 の設定値で、REST 内省が合わせ直す。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

#: 気分の軸の日本語名（プロンプトに出る語・設計の言葉・決定 120）と、計測ログの列名。
MOOD_AXES = (("p", "快", "P"), ("pn", "不快", "Pn"), ("a", "高ぶり", "A"), ("dom", "掌握", "Dom"))
DRIVE_AXES = (
    ("seeking", "SEEKING", "探索したい"),
    ("rest", "REST", "休みたい"),
    ("bond", "BOND", "つながりたい"),
    ("safety", "SAFETY", "安心したい"),
)
_DRIVE_WEAK = {
    "seeking": "探索したさ",
    "rest": "休みたさ",
    "bond": "つながりたさ",
    "safety": "安心したさ",
}

#: 1 週間の気分の行がこれに満たなければ、ふだんの幅は測れない（仮の値・決定 133・家はいま 1 週間で 48 行）。
USUAL_MIN_ROWS = 20
#: 軸の幅（p90 − p10）がこれに満たなければ、その軸は測れない（ほとんど動かなかった週・仮の値）。その軸だけ前の幅のまま。
USUAL_MIN_WIDTH = 0.01


@dataclass(frozen=True)
class UsualRange:
    """気分 4 軸のふだんの幅 (p10, p90)。初期値は入れる時点の家の 1 週間ぶん（12-09〜12-16・48 行・決定 133）。"""

    p: tuple[float, float] = (0.08, 0.17)
    pn: tuple[float, float] = (0.06, 0.11)
    a: tuple[float, float] = (0.50, 0.57)
    dom: tuple[float, float] = (0.45, 0.58)
    #: 沈んで家族の言葉に黙るかの基準：掌握の下側 5％点（p05）。調停がこれを Jev に渡し、黙るかは Jev が考える（記-al 決定 158・
    #: 本人「不快で黙らないのはいいけど掌握に対応してほしい」「毎晩調節できますか？90％タイル。片側五％にしきいちを」
    #: 「基準を決めるのが先ほどの仕組みで、それに対して今の値をjevに渡して、考えさせてください」）。
    #: 4 週間ぶんの行から測る（本人「直近1週間だけ見るのは短くないですか??」に「4 週間」）。初めの値は、入れる時点の計測ログの
    #: 4 週間ぶん（134 行）の p05。
    quiet_dom: float = 0.45

    def to_json_dict(self) -> dict:
        d: dict = {axis: list(getattr(self, axis)) for axis, _name, _col in MOOD_AXES}
        d["quiet_dom"] = self.quiet_dom
        return d

    @classmethod
    def from_json_dict(cls, d: dict) -> "UsualRange":
        # 境目を持たない前の形（12/20 より前に置いた行）は、初めの境目を使う。
        quiet = float(d["quiet_dom"]) if "quiet_dom" in d else cls.quiet_dom
        return cls(
            **{axis: (float(d[axis][0]), float(d[axis][1])) for axis, _n, _c in MOOD_AXES},
            quiet_dom=quiet,
        )


def measure_usual(rows, last: UsualRange, line_rows=None) -> "UsualRange | None":
    """計測ログの行から、気分のふだんの幅を測る（決定 129、130、133）。

    沈んで黙る線（掌握の p05）は `line_rows`（4 週間ぶん・無ければ `rows`）から測り、行が足りなければ前の線のまま。
    行が足りなければ None（呼び手は最後に測れた幅を使い続ける）。幅がほぼ 0 の軸は、その軸だけ `last` の幅のまま
    （高ぶりは 0.50 に積み上がりやすく、1 軸のせいでほかの軸まで測り直せなくなるのを避ける）。
    """
    from .measure import _quantile

    mood = [r for r in rows if r.kind == "気分"]
    if len(mood) < USUAL_MIN_ROWS:
        return None
    got: dict = {"quiet_dom": last.quiet_dom}
    for axis, _name, col in MOOD_AXES:
        vals = []
        for r in mood:
            try:
                v = float(r.fields[col])
            except (KeyError, ValueError):
                continue
            if math.isfinite(
                v
            ):  # nan・inf は数えない（幅が nan になり、比べるといつも偽・出-es 第 12 段）
                vals.append(v)
        lo, hi = round(_quantile(vals, 0.1), 2), round(_quantile(vals, 0.9), 2)
        flat = len(vals) < USUAL_MIN_ROWS or hi - lo < USUAL_MIN_WIDTH - 1e-9
        got[axis] = getattr(last, axis) if flat else (lo, hi)
    line = []
    for r in line_rows if line_rows is not None else mood:
        if r.kind != "気分":
            continue
        try:
            v = float(r.fields["Dom"])
        except (KeyError, ValueError):
            continue
        if math.isfinite(v):
            line.append(v)
    if len(line) >= USUAL_MIN_ROWS and max(line) - min(line) >= USUAL_MIN_WIDTH - 1e-9:
        got["quiet_dom"] = round(_quantile(line, 0.05), 2)
    return UsualRange(**got)


@dataclass(frozen=True)
class DriveP70:
    """欲求 4 軸の p70。初期値は 2026-09-14 の実測（09-12〜14・2,093 回）。"""

    seeking: float = 0.66
    rest: float = 0.95
    bond: float = 0.03
    safety: float = 0.75


def mood_words(mood, usual: UsualRange) -> str:
    """気分を「快 0.10・不快 0.12・高ぶり 0.52・掌握 0.50（ふだんの幅 快 0.08〜0.17・…）」に。未測定（None）ならそう言う。"""
    if mood is None:
        return "気分は測れていない"
    now = "・".join(f"{name} {getattr(mood, axis):.2f}" for axis, name, _col in MOOD_AXES)
    usual_text = "・".join(
        f"{name} {getattr(usual, axis)[0]:.2f}〜{getattr(usual, axis)[1]:.2f}"
        for axis, name, _col in MOOD_AXES
    )
    return f"{now}（ふだんの幅 {usual_text}）"


def drive_words(drives, fired: str, p70: DriveP70) -> str:
    """欲求を「発火：SEEKING（探索したい）（ほかに 安心したさ がやや）」に。"""
    head = "発火：なし"
    for axis, label, verb in DRIVE_AXES:
        if axis == (fired or "").lower():
            head = f"発火：{label}（{verb}）"
    weak = [
        _DRIVE_WEAK[axis]
        for axis, _label, _verb in DRIVE_AXES
        if axis != (fired or "").lower() and float(getattr(drives, axis, 0.0)) > getattr(p70, axis)
    ]
    if weak:
        return f"{head}（ほかに {'・'.join(weak)} がやや）"
    return head


_MOOD_ASKED = re.compile(
    r"((気分(?!転換)|機嫌|調子|気持ち)(は|って|を)[^。？?]{0,8}|(気分|機嫌|調子|気持ち)[、 　]*)"
    r"(どう(?![もし])|どんな|いかが|(何|なに)(?![かでも])|教えて|聞かせて)"
    r"|(どんな|どういう)(気分|機嫌|調子|気持ち|感情)"
    r"|(気分|機嫌|調子|気持ち)(は|って)?[、。 　]*[？?]"
    r"|(気分|機嫌|調子|気持ち)(は|って)[、。 　]*$"
    r"|(気分|機嫌|調子)は?(いい|良い|よい|悪い|わるい)(の|です)?か?[？?]"
    r"|元気(です|だった|にして(る|た|ます))?(の|か)?[。？? 　]*$"
)


def asks_mood(utterance: str) -> bool:
    """気分や調子を尋ねる言葉か（出-fn）。だれの気分かは見ない（広く当て、主LLM が読んで決める）。"""
    return bool(_MOOD_ASKED.search(utterance or ""))


def pi_line(mood, drives, *, fired: str, usual: UsualRange, p70: DriveP70) -> str:
    """主LLM へ渡す 1 行。気分は数字とふだんの幅、欲求は言葉。"""
    return f"[内部状態(PI)] 気分：{mood_words(mood, usual)} / {drive_words(drives, fired, p70)}"
