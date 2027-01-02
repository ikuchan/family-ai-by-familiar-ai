"""定点：見回り・在席マップ・norm が共有する N 個の向き。

`知覚在席` §3-3 が定めるとおり、PTZ カメラは一度に1方向しか見ないので、**単一フレームの
不検出は部屋が空であることを意味しない**。在席も見えの「普通」も定点ごとに持ち、現在の
向きを最寄りの定点へ対応づける。どの定点からも離れていれば移動中とみなし、在席と norm を
更新しない（振動中ゲート・[D-向き]）。

定点は**カメラのプリセットと Config の和**である。プリセットは人がカメラのアプリで足せる
ので、後から増えたものが自動で定点になる。しきい値内に重なる向きは1つに畳み、Config 側の
名前を残す。

値は ONVIF の正規化座標 $[-1, 1]$ で、角度ではない。
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# ONVIF の絶対 pan/tilt 空間（実機で確認：pan・tilt とも [-1, 1]）。
_LIMIT = 1.0

# 実機（Tapo C211）の機械可動範囲。正規化値 [-1,1] の全幅がこの角度に当たる。
_PAN_RANGE_DEG = 340.0
_TILT_RANGE_DEG = 70.0
# 距離を pan の刻みに揃えるための係数。同じ正規化値でも tilt は 5 倍狭い角度を表すので、
# 素のユークリッド距離では tilt 側だけ 5 倍厳しくなり、ほぼ同じ向きなのに「移動中」と
# 判定されて、その定点の「普通」が育たない。
_TILT_TO_PAN = _TILT_RANGE_DEG / _PAN_RANGE_DEG


@dataclass(frozen=True)
class Pose:
    """一つの定点。`name` は人が読む名前で、想起や発話にそのまま出る。"""

    name: str
    pan: float
    tilt: float


def parse_poses(text: str) -> list[Pose]:
    """`名前:pan,tilt;名前:pan,tilt` を読む。

    読めない項目は落として次へ進む。設定の誤記でカメラごと止めるより、読めた定点だけで
    動くほうがよい（定点ゼロでも見ること自体はできる）。
    """
    poses: list[Pose] = []
    for chunk in text.split(";"):
        item = chunk.strip()
        if not item:
            continue
        try:
            name, values = item.split(":", 1)
            pan_s, tilt_s = values.split(",", 1)
            pan, tilt = float(pan_s), float(tilt_s)
        except ValueError:
            logger.warning("定点の設定を読めなかったので飛ばす: %.40s", item)
            continue
        if abs(pan) > _LIMIT or abs(tilt) > _LIMIT:
            logger.warning("定点が可動範囲の外なので飛ばす: %.40s", item)
            continue
        poses.append(Pose(name.strip(), pan, tilt))
    return poses


def _distance(a: Pose, b: Pose) -> float:
    """向きの隔たり。**pan の正規化値に揃えて**測る（実質は角度差）。

    しきい値を1つで済ませるには、両軸が同じ単位でなければならない。pan の 0.05 は 8.5°、
    tilt の 0.05 は 1.75° で、素のまま足すと軸によって意味が変わる。
    """
    return math.hypot(a.pan - b.pan, (a.tilt - b.tilt) * _TILT_TO_PAN)


def merge_poses(config: list[Pose], presets: list[Pose], tolerance: float) -> list[Pose]:
    """Config の定点とカメラのプリセットを合わせる。Config が主で、プリセットが補い。

    しきい値内に重なるものは同じ定点として畳む。畳まないと、同じ向きに「普通」と在席マップが
    2つずつでき、どちらも育たない。名前は Config 側を残す（プリセットを足したときに Config を
    書き換える手作業を要らなくする）。
    """
    merged: list[Pose] = list(config)
    for extra in presets:
        near = next((p for p in merged if _distance(p, extra) <= tolerance), None)
        if near is not None:
            logger.debug("定点が重なるので畳む: %s ← %s", near.name, extra.name)
            continue
        merged.append(extra)
    return merged


async def build_pose_registry(
    config_text: str, camera, tolerance: float
) -> "tuple[list[Pose], bool]":
    """定点一覧を組む。Config を読み、カメラのプリセットを足す。返りは（一覧、プリセットを読めたか）。

    在席マップ・norm・見回りが同じ一覧を使う必要があるので、一箇所で組んで配る。
    プリセットは、カメラの ONVIF が繋がったときに読む（`EmbodiedAgent._on_camera_connected`・知-bw）。人が後から足した
    ものは、次の起動から定点になる。カメラが無い、あるいはプリセットを読めないときは Config の分だけを返す。読めたかも
    返すので、呼び手は、読めなかった読みで覚えた定点を上書きしない。カメラが無ければ「読めた」とする。
    """
    poses = parse_poses(config_text)
    presets: "list[Pose] | None" = []
    if camera is not None:
        try:
            presets = await camera.presets()
        except Exception:  # noqa: BLE001
            logger.warning("カメラのプリセットを読めなかったので設定の定点だけ使う", exc_info=True)
            presets = None
    merged = merge_poses(poses, presets or [], tolerance)
    logger.info(
        "定点 %d 件（設定 %d ＋ プリセット %s）：%s",
        len(merged),
        len(poses),
        len(presets) if presets is not None else "読めず",
        "、".join(p.name for p in merged) or "なし",
    )
    return merged, presets is not None


def nearest_pose(poses: list[Pose], pan: float, tilt: float, tolerance: float) -> Pose | None:
    """いまの向きに対応する定点。どこからも離れていれば `None`（移動中）。

    絶対移動には誤差があるので、少しのずれは同じ定点として吸収する。厳密に一致を求めると、
    到着するたびに移動中と判定されて「普通」が育たない。
    """
    here = Pose("", pan, tilt)
    best = min(poses, key=lambda p: _distance(p, here), default=None)
    if best is None or _distance(best, here) > tolerance:
        return None
    return best


#: 右＝pan が**小さい**側（実機 2026-09-16 12:41：pan 正の側へ回すと左を向いた。Tapo C210 の
#: pan は正が左）。仮置きの True は逆だった。
RIGHT_IS_POSITIVE_PAN = False
DIRECTIONS = ("右", "左", "上", "下")


def pose_toward(
    poses: list[Pose], here: tuple[float, float], direction: str, *, tolerance: float = 0.02
) -> "Pose | None":
    """いまの向き `here` から、その方向にある定点のうち最も近いもの。無ければ None（知-m ③）。

    関係を人が書かなくても、定点の pan/tilt から「右で最も近い」は決まる。`tolerance` 以内の差は
    同じ向きとみなし、その方向には数えない（絶対移動の誤差で自分自身を選ばないため）。
    """
    pan, tilt = float(here[0]), float(here[1])
    sign = 1.0 if RIGHT_IS_POSITIVE_PAN else -1.0
    if direction == "右":
        key = lambda p: (p.pan - pan) * sign  # noqa: E731
    elif direction == "左":
        key = lambda p: (pan - p.pan) * sign  # noqa: E731
    elif direction == "上":
        key = lambda p: (p.tilt - tilt) * _TILT_TO_PAN  # noqa: E731
    elif direction == "下":
        key = lambda p: (tilt - p.tilt) * _TILT_TO_PAN  # noqa: E731
    else:
        return None
    ahead = [p for p in poses if key(p) > tolerance]
    if not ahead:
        return None
    return min(ahead, key=lambda p: _distance(p, Pose("", pan, tilt)))


def turn_sideways(pan: float, direction: str, degrees: float) -> float:
    """いまの pan から右か左へ `degrees` 度回った先の pan。端を越えるなら端（知-m・2027-01-02）。"""
    step = degrees / (_PAN_RANGE_DEG / (2 * _LIMIT))
    if (direction == "右") != RIGHT_IS_POSITIVE_PAN:
        step = -step
    return max(-_LIMIT, min(_LIMIT, pan + step))


#: 行き先のすぐ後に続く言い方（「窓のほうを」「右に」）。
_TOWARD = "(?:の?ほう|の方)?(?:を|に|へ|も)?"
#: 向きを言う「右」「下」など（「下さい」「上着」の字は数えない）。
_DIRECTION_WORD = re.compile("[右左上下](?:の|を|に|へ|側|も|や|と|向|見)")


def asked_pose(poses: list[Pose], said: str) -> str:
    """人が「◯◯のほう向いて（見て）」と名指した定点の名前。はっきり 1 つのときだけ返し、ほかは空（知-m）。

    「窓のほう向いて」に書き手が「左」と書き、隣の定点で止まった（2027-01-01 実機 22:33）。「窓の隣」「窓の右」「窓じゃなくて」
    のように名前が目印でしかないときは、名前だけでは決められないので、書き手の読みに任せる。
    """
    names = [p.name for p in poses if p.name and p.name in said]
    if len(names) != 1 or _DIRECTION_WORD.search(said.replace(names[0], "")):
        return ""
    return (
        names[0]
        if re.search(re.escape(names[0]) + _TOWARD + "(?:向[いけ]|見)て(?!な[いかくけ])", said)
        else ""
    )


def asked_target(poses: list[Pose], said: str) -> dict:
    """言葉だけで決まる `look` の行き先。名指しの定点か、向くだけの頼みの「右」など。決まらなければ空（知-m）。"""
    if named := asked_pose(poses, said):
        return {"pose": named}
    if any(p.name and p.name in said for p in poses) or not only_turn(poses, said):
        return {}  # 名前が 2 つ当たる（「窓」と「窓側」）ときは、書き手の読みに任せる
    return {"direction": next(d for d in DIRECTIONS if d in said)}


def beside_a_place(poses: list[Pose], said: str, direction: str) -> bool:
    """「テレビの右」「窓より左」のように、定点を目印にした右・左か（「左を見て、窓は開いてる？」は違う・知-m）。"""
    places = "|".join(re.escape(p.name) for p in poses if p.name)
    return bool(
        places
        and re.search(
            f"(?:{places})(?:の|より)(?:もっと|すぐ|もう少し|少し|もうちょっと|ちょっと)?{direction}",
            said,
        )
    )


def asks_to_turn(poses: list[Pose], said: str) -> bool:
    """場所か向きに続く「向いて」「見て」が、頼みの形で終わっているか（知-m）。

    「窓見てる人だれ？」「窓見てくれてありがとう」「窓見てた？これ見て」は、窓を向く頼みではない。
    """
    places = "|".join(re.escape(w) for w in (*DIRECTIONS, *(p.name for p in poses if p.name)))
    return bool(
        re.search(
            f"(?:{places}){_TOWARD}(?:向[いけ]|見)て"
            "(?:みて|ください|下さい|くれる|くれない|もらえる|ほしい)?[ねよ]?(?:[、。！？!?\\s]|$)",
            said,
        )
    )


def only_turn(poses: list[Pose], said: str) -> bool:
    """首を向けるだけの頼みか（「パジュ、右向いて」）。ほかの言葉が少しでも付いていれば偽（知-m）。

    行き先と「向いて」だけでできているかを見る。問いの言葉を並べて除く形では、「右向いて、鍵を探して」が漏れる。
    """
    places = "|".join(re.escape(w) for w in (*DIRECTIONS, *(p.name for p in poses if p.name)))
    return bool(
        re.fullmatch(
            "(?:[ァ-ヶー]{2,6}(?:さん|ちゃん|くん)?[、。,\\s]*)?(?:もっと|ちょっと|もう少し)?"
            f"(?:{places}){_TOWARD}向[いけ]て(?:みて|ください|下さい|くれる|もらえる|ほしい)?[ねよ]?[。！？!?\\s]*",
            said.strip(),
        )
    )
