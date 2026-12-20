"""評価器 — ターン評価の集合（W2b-2）。判定は Jev、文章は軽量LLM（出-au 段 5・`core/jev_judges`）。

agent.py から分離した、次の3つを持つ（発話前の検査・記憶の申告は `core/jev_judges` へ移した。続き先の判定は記-t 段 3 で撤去した）。

- emotion_for_turn: ターンの感情を PAD で評価し派生ラベルを返す（値踏みゲート込み・判定は Jev）
- summarize_exchange: やり取りを1文へ蒸留（記憶保存用・軽量LLM が書く）
- infer_companion_mood: 相手の気分を分類（判定は Jev・使えなければ既定の absent）

依存は構築時に注入する utility_backend・backend・jev。mood レジスタは読まない（感情の見立てに
いまの気分を添えない・情-t 2026-11-24）。
"""

from __future__ import annotations

from collections.abc import Callable

import logging

from .._i18n import _t
from ..core import jev_judges
from ..config import TurnEmotionConfig
from ..core.context_parts import Stance as _Stance
from ..core.turn_emotion import TurnContext, turn_emotion
from ..emotion_pad import label_from_pad
from ..mood_register import MoodPAD

logger = logging.getLogger(__name__)


# ── プロンプトとパラメータ ───────────────────────────────────────────────────

# 発話の前に規則違反を見る（出-f）。**規則の写しをここに置かない。** 正本は
# `EVENT_SYSTEM_PROMPT` の `(rules ...)` で、システム文として渡る。写しを持てば、正本が
# 変わったときにここだけ古くなる。
# 値踏みゲート（課題5・Config 差し替え可）。A<A_GATE は評価器を呼ばず P/Pn/Dom＝M。
A_GATE = 0.25

# Conversation save prompt — distill what happened into one sentence
_SUMMARY_PROMPT = """\
Summarize this exchange in one sentence that captures the emotional core. \
Write in {lang}.
Speaker: {user}
Agent: {agent}

One sentence only."""
# 日本語の一文は 80 トークンに収まらないことがあり、7 日で 4 件に 1 件が途中で切れて記憶になった（2026-12-06）。
SUMMARY_MAX_TOKENS = 200


class Evaluator:
    """軽量LLM を使うターン評価をまとめる。

    構築時に utility_backend（評価用の安い経路）と backend（主経路）を注入する。
    専用の utility backend が無い（utility is backend）環境では、余計な LLM 往復を
    避けて発見的手法やスキップに落とす。
    """

    def __init__(
        self,
        utility_backend,
        backend,
        *,
        context=None,
        jev=None,
        me: "Callable[[], str] | None" = None,
    ) -> None:
        """`context(stance)` は立ち位置と文脈を返す（出-e）。

        渡さなければ立ち位置を渡さない（いままでと同じ）。材料が欠けたときも `None` を
        返してよい——`FAMILY.md` が無い機体でターンを落とさない。
        """
        self._utility_backend = utility_backend
        self.backend = backend
        self._context = context
        # 判定は Jev（出-au 段 5-6：感情の評価と気分の見立て）。無ければ未測定・既定の気分。
        self._jev = jev
        #: Jev の問いでパジュ自身を書く名前を返す口（W と同じ `config.agent_names`・記-z）。無ければ判定の既定。
        self._me = me

    def _stance(self, stance) -> "str | None":
        """立ち位置と文脈を引く。提供者が無ければ `None`。"""
        if self._context is None:
            return None
        return self._context(stance)

    async def emotion_for_turn(
        self,
        text: str,
        arousal: float,
        heard: "str | None" = None,
        context: "TurnContext | None" = None,
    ) -> "tuple[MoodPAD | None, float, str]":
        """ターンの感情を PAD で評価し、A と派生ラベルを合わせて返す（W2b-2）。

        返すのは `(PAD, A, ラベル)` で、**測れなかったときの PAD は `None`**（050）。
        Jev が P/Pn/Dom を出す（A は機械 arousal・A_gate 未満は呼ばない）。いまの気分は添えない（答えが
        そこへ引かれる・情-t）。

        **未測定のラベルは `neutral`。** `observations.emotion` は NOT NULL で、粗い分類に
        すぎない（正は PAD である）。ラベルまで欠かせると既存の読み手が全部 None を扱う
        ことになり、得るものより失うものが大きい。
        """
        if context is not None:
            return await self._feeling_from(text, arousal, heard, context)
        # **感情を作るのはパジュである**（出-e）。判定は Jev（出-au 段 5-6）。
        pad, a = await jev_judges.judge_emotion(
            self._jev,
            text=text,
            arousal=arousal,
            a_gate=A_GATE,
            me=self._me() if self._me is not None else None,
            heard=heard,  # 家族が話した回のその言葉（情-t・2026-12-19）
        )
        return pad, a, ("neutral" if pad is None else label_from_pad(pad))

    async def _feeling_from(
        self, text: str, arousal: float, heard: "str | None", ctx: "TurnContext"
    ) -> "tuple[MoodPAD | None, float, str]":
        """会話の回の感情（情-t・2026-12-20・`設計方針_感情の見立て`）。

        Jev に文の読みと場面を 1 回で聞き、ベース（W の平均と平静を Safety で混ぜる）、期待との差、情動の表、自尊の
        倍率で作る（`core.turn_emotion`）。文の読みが測れなければ未測定（050）。
        """
        read, scene, a = await jev_judges.judge_turn(
            self._jev,
            text=text,
            arousal=arousal,
            a_gate=A_GATE,
            me=self._me() if self._me is not None else None,
            heard=heard,
        )
        if read is None or scene is None:
            return None, a, "neutral"
        pad = turn_emotion(
            talked=ctx.talked,
            text=read,
            w=ctx.w,
            person=ctx.person,
            scene=scene,
            drives=ctx.drives,
            esteem=ctx.esteem,
            arousal=a,
            k=TurnEmotionConfig(),
        )
        # 家で振れを数えるための内訳（数だけ・家族の言葉は出さない）。
        w_part = "なし" if ctx.w is None else f"({ctx.w.p:.2f},{ctx.w.pn:.2f},{ctx.w.dom:.2f})"
        view = ctx.person
        far_part = "なし" if view is None else f"{view.n}件 遠さ {view.surprise():.2f}"
        logger.info(
            "感情の見立て：文(快,不快,掌握)=(%.2f,%.2f,%.2f) W %s 人 %s 場面(問,知,話)=(%d,%d,%d) "
            "情動(S,R,B,Sa)=(%.2f,%.2f,%.2f,%.2f) 自尊 %.2f → (%.2f,%.2f,%.2f)",
            read.p,
            read.pn,
            read.dom,
            w_part,
            far_part,
            scene.asked,
            scene.learned,
            scene.spoken,
            ctx.drives.seeking,
            ctx.drives.rest,
            ctx.drives.bond,
            ctx.drives.safety,
            ctx.esteem,
            pad.p,
            pad.pn,
            pad.dom,
        )
        return pad, a, label_from_pad(pad)

    async def infer_companion_mood(self, text: str) -> str:
        """相手の言葉から相手の気分を見立てる（判定は Jev・出-au 段 5-6）。

        言葉が短すぎれば `absent`。Jev が使えないときも見立てずに既定の `absent`（本人の決定 2026-09-27）。
        """
        if not text or len(text.strip()) < 3:
            return "absent"
        return await jev_judges.judge_companion_mood(self._jev, text=text)

    async def summarize_exchange(self, user_input: str, agent_response: str) -> str:
        """Distill an exchange into one sentence for memory storage."""
        # 自分の記憶に残す言葉なので、一人称で立つ。
        result = await self._utility_backend.complete(
            _SUMMARY_PROMPT.format(
                lang=_t("summary_lang"),
                user=user_input[:200],
                agent=agent_response[:200],
            ),
            max_tokens=SUMMARY_MAX_TOKENS,
            system=self._stance(_Stance.PAJU),
        )
        return result or agent_response[:100]
