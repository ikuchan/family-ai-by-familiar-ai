"""だれでも知っていて変わらないことは、ネットで調べずに答える（知-ch・2027-01-01 本人「判定基準を精緻に調整できるなら」）。

「富士山は何メートル？」に、調べてから答えて話し始めまで 7.3 秒かかった。調停が `search_deferred` と決めたときだけ、窓の会話と
問いを渡して、(1) 答えがどの種類のことか、(2) 会話が無いと何のことか分からない問いか、を Jev に聞く。「だれでも知っている」が
線に届き、会話の続きでなければ、調べずに軽く返す。ほかはいままでどおり調べる。

会話の続きの問い（「首都はどこ？」）を外すのは、ブラジルの話の続きのとき 0.88 で即答しようとしたためである（間違えやすい問い
として置いていた）。線 0.80 と測った結果は `設計方針_判定の段` にある。問いの文や渡す材料を変えたら、測り直す。
"""

from __future__ import annotations

import logging
import re

from ..backends.jev import choice, noul

logger = logging.getLogger(__name__)

QUESTION = "common_knowledge"
FOLLOWS = "follows"
#: 会話の続きの問いと見なす線。
FOLLOWS_MAX = 0.5
_COMMON = "common"
_KINDS = {
    _COMMON: "世の中のだれでも知っていて、何年たっても変わらず、答えが 1 つに決まっていること。小学校で習う事実・計算・"
    "ことわざ・有名な場所や高さ。大人に聞けば、ほとんどの人が調べずに正しく言える",
    "detail": "変わらないが、多くの大人は正確に言えないこと。出来事の年・細かい数字・順位の 2 番目より下・"
    "あまり知られていない場所や作品・専門の数",
    "changes": "時がたつと変わること。値段・人口・記録・いまの役職・営業時間・天気・ニュース・いちばん新しいもの・"
    "『いま』『いちばん』が年によって入れ替わるもの",
    "ours": "この家の家族のこと。予定・物の置き場所・昨日したこと・家族の誕生日や仕事、またはロボット自身のこと",
}
#: 調べてと頼まれた言葉。知っていることでも調べる。
_ASKED_TO_LOOK_UP = re.compile(
    r"調べ|しらべ|検索|ネット|サーチ|ググ|確かめ|たしかめ|確認|最新|探し|さがし|調査"
)
_FOLLOWS = (
    "[いま届いた問い] は、主語や対象が省かれていて、それだけを聞いた人には、何について尋ねているのか分からないか"
    "（「首都はどこ？」「足は何本？」「じゃあ一番高いのは？」は、はい。「日本の首都はどこ？」「クモの足は何本？」「12かける8は？」は、いいえ）"
)
_ASK = (
    "家族が家のロボットに尋ねた。[いま届いた問い] の答えは、どの種類のことか。窓の会話があれば、何のことを尋ねているかを"
    "会話から読む（火星の話の続きの「一番高い山は？」は、火星の山のこと）。迷ったら common は選ばない。"
)


def before(talk: str, said: str) -> str:
    """窓の会話から、いま届いた問いの行（いちばん後ろ）を外す。

    調停の前に窓の会話へ足されているので、そのまま渡すと同じ問いが 2 回並び、測った形と違う。
    """
    lines = talk.rstrip().split("\n")
    if len(lines) > 1 and said.strip() and lines[-1].rstrip("」 ").endswith(said.strip()):
        lines.pop()
    return "\n".join(lines) if len(lines) > 1 else ""


async def probabilities(client, said: str, talk: str = "") -> "tuple[float, float]":
    """（だれでも知っていて変わらないことを尋ねている, 会話が無いと何のことか分からない）の確率。`talk` は窓の会話。

    聞けなければ（0, 1）で、調べる側に倒れる。
    """
    from .jev_judges import _ask

    state = f"{talk}\n\n[いま届いた問い]\n{said}".lstrip()
    answer = await _ask(client, state, {QUESTION: choice(_ASK, _KINDS), FOLLOWS: noul(_FOLLOWS)})
    got = getattr(answer, "answers", None) or {}
    try:
        common = float(((got.get(QUESTION) or {}).get("probabilities") or {}).get(_COMMON) or 0.0)
        return common, float((got.get(FOLLOWS) or {}).get("noul", 1.0))
    except (TypeError, ValueError, AttributeError):
        return 0.0, 1.0


async def is_common(client, said: str, line: float, talk: str = "") -> bool:
    """調べずに答えてよい問いか。聞けない・調べてと頼まれた・会話の続きの問いなら、いいえ（調べる）。"""
    if not said.strip() or _ASKED_TO_LOOK_UP.search(said):
        return False
    common, follows = await probabilities(client, said, before(talk, said))
    logger.info(
        "Jev 判定 だれでも知っていることか %.2f（境目 %.2f）・会話の続きか %.2f",
        common,
        line,
        follows,
    )
    return common >= line and follows < FOLLOWS_MAX
