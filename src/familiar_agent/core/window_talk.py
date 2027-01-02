"""窓の会話（環-ar 段 A・2026-10-25・本人の決定）。純関数と器。

窓が開いてから閉じるまでの会話を、ひとつの会話として 1 行ずつ持つ。Jev・軽量LLM・主LLM に渡すのは、数と時間で切った
直近（主 6 往復・軽量と Jev 3 往復・5 分まで）ではなく、この窓の会話の全部である。窓の外では、いまどおりの直近に戻る。

**行は出来事が起きたその場で足し、書いた行は書き換えない。** 主LLM には 1 行ずつを別のまとまりにして渡し、最後の行に
キャッシュの印を置く。前の行が 1 字でも変わると、そこから後ろのキャッシュが外れる。DB から引き直さないのも同じ理由で、
後から話者を付け替えても、前の行の名前は変わらない（直しは、その言葉が新しい行として載る）。

調べた結果は短い 1 行（`RESULT_MAX_CHARS`）で、全文はいまどおり作業状態の W に置く。器はメモリ上にだけ置き、再起動で
消えてよい（窓も消える）。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import asyncio

#: 調べた結果の 1 行に載せる字数（2026-10-25 本人の決定）。
RESULT_MAX_CHARS = 80


def _one_line(text: str) -> str:
    return " ".join(str(text or "").split())


def result_text(query: str, result: str) -> str:
    """調べた結果を、窓の会話の 1 行の本文にする（「調べた（語）：結果」・結果は `RESULT_MAX_CHARS` 字まで）。"""
    body = _one_line(result)
    if len(body) > RESULT_MAX_CHARS:
        body = body[:RESULT_MAX_CHARS] + "…"
    return f"調べた（{_one_line(query)[:RESULT_MAX_CHARS]}）：{body}"


@dataclass(frozen=True)
class Turn:
    """窓の会話の声と言葉の順（記-al 段 1）。パジュの声（`paju`）か家族の言葉か、その記録の id、本文。

    `asks` は返事を求めるパジュの声（自分から話しかけた声と先回りの知らせ）。窓が閉じたとき、声ごとの反応を
    `core/reaction.outcomes` が読む。調べた結果の行は声でも言葉でもないので持たない。`talking` は、そのうち自分から
    話しかけた声（bond の発火）で、手応えを次に話しかけるときの材料に残す（記-al 段 3・`core/talk_feedback`）。
    """

    paju: bool
    obs_id: str
    text: str
    asks: bool = False
    talking: bool = False
    #: 家族の言葉への答えなら、声になったあと Jev が出す「満足してもらえる見込み」（決定 151）。背景で埋まる。
    predicted: "float | None" = None
    #: 家族の言葉なら、だれが言ったか（分からなければ空・記-ap）。
    who: str = ""


@dataclass
class WindowTalk:
    """1 つの窓の会話。`session` は `WakeWindow.session`、`opened_at` は窓が開いた時刻（その場の時計）。"""

    session: int
    opened_at: datetime
    lines: list[str] = field(default_factory=list)
    #: 窓が開く前のやりとり（記-ar・見出しつきの文）と、その行の記録の id。最初に要るときに 1 度だけ引き、書き換えない（主LLM の
    #: キャッシュは前方一致）。まだ引いていなければ None、無ければ空。
    before: "str | None" = None
    before_ids: "frozenset[str]" = frozenset()
    #: この窓の、いま生きている最終版の id（段 E：窓の中の次の最終版が改訂で畳む）。
    final_id: str = ""
    #: 窓の最終版を書く背景の仕事の最後（段 E）。次の最終版はこれが済んでから書く（同じものを二度畳まない）。
    final_tail: "asyncio.Task[None] | None" = None
    #: 窓の 1 つ目の最終版が続きの辺で結んだ「前」（段 E）。書き直した最終版にも付け直す。
    before_id: str = ""
    #: 窓の中の求めの経緯（調べた結果・見たもの・声にならなかった閉じ方・段 E）。窓の最終版に全部載せる。
    steps: list[str] = field(default_factory=list)
    #: この窓で調停の Jev が「使う」と選んだスキルの名前（環-au）。窓が閉じるまで載せる（窓と一緒に消える）。
    skills: list[str] = field(default_factory=list)
    #: 行になった記録の id（段 B）。Jev へ送る W は、これを思い出した記憶の列から外す（同じ話を 2 回載せない）。
    ids: set[str] = field(default_factory=set)
    #: 声と言葉の順（記-al 段 1）。窓が閉じたら、パジュの声ごとの反応をここから読み、読んだぶんは空にする。
    turns: list[Turn] = field(default_factory=list)
    #: 返事を求めるパジュの声のうち、もう家族の声が来たもの（出-et・声の位置と本文）。聞かずに受けるのは、その声のあとの最初の声だけ。
    #: 声そのものでなく位置で持つ（`fill` が記録の id を埋めるとき、声を作り直すため）。
    heard_after: "tuple[int, str] | None" = None

    def add(
        self, at: datetime, who: str, text: str, obs_id: str = "", *, turn: "Turn | None" = None
    ) -> None:
        """1 行足す。前の行には触らない。`obs_id` はその行の記録（調べた結果のように、記録が別にある行は空）。

        `turn` はパジュの声か家族の言葉のときに渡す（記-al 段 1）。
        """
        body = _one_line(text)
        if body:
            self.lines.append(f"- {at:%H:%M:%S} {who}：{body}")
            if obs_id:
                self.ids.add(obs_id)
            if turn is not None:
                self.turns.append(turn)

    def fill(self, turn: Turn, obs_id: str) -> None:
        """先に足した声（`turn`・id は空）に、書けた記録の id を埋める（記-al 段 3・書くあいだに届いた返事と並びを保つ）。

        書くあいだにこの会話が結ばれていれば（窓が替わった）、声はもう無いので埋めない（その声の反応は落ちる）。
        """
        self.ids.add(obs_id)
        for i, t in enumerate(self.turns):
            if t is turn:
                self.turns[i] = replace(t, obs_id=obs_id)
                return

    def predict(self, obs_id: str, predicted: float) -> None:
        """声（`obs_id`）の行に、背景で出た見込み P を埋める（決定 151）。会話がもう結ばれていれば何もしない。"""
        for i, t in enumerate(self.turns):
            if t.paju and t.obs_id == obs_id:
                self.turns[i] = replace(t, predicted=predicted)
                return

    def said_by(self, me: str) -> bool:
        """パジュ（`me`。宛先つきの「パジュ（パパへ）」も）の行が、もうあるか（記-ak：会話中の型は、まだ無いときだけ）。"""
        for line in self.lines:
            who = line[len("- 00:00:00 ") :].split("：", 1)[0]
            if who == me or who.startswith(me + "（"):
                return True
        return False

    def header(self) -> str:
        return f"[窓の会話（{self.opened_at:%H:%M:%S} から・古い順・全部）]"

    def blocks(self) -> "tuple[str, ...]":
        """見出しと、1 行ずつ（主LLM へ別のまとまりとして渡す）。行が無ければ空。"""
        if not self.lines:
            return ()
        return (self.header(), *self.lines)

    def render(self) -> str:
        """1 つの文（Jev・軽量LLM へ渡す）。行が無ければ空。"""
        return "\n".join(self.blocks())
