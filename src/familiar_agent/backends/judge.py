"""判断の口：Gemini Decision 2 に聞き、聞けなければ Jev に聞く（環-bi・2026-12-17 本人「全部替える。失敗したら Jev」）。

判定の側（`core/jev_judges`・調停・休む）は、この口を `agent._jev` として、`available` と `ask` だけで使う。
どちらのモデルが答えたかは返りの `model` に残るので、線や問いをモデルで選ぶ所（宛先の線・約束の問い）はそれを見る。

待つ秒は、呼び手が決めた秒（`jev_timeout_sec`・夜は `gap_night_timeout_sec`）を基にする。Gemini はその `FIRST_SHARE`
の分を使い、聞けなければ Jev が前と同じくまるごとの秒を使う（大きな材料の判断で Jev が 0.9〜1.8 秒かかることがあり、残りだけ
では足りない・見直しの指摘）。倒したときは、いちばん長くて 1.6 倍待つ。Jev の鍵が無ければ、Gemini がまるごとの秒を使う。
切り替えは `AgentConfig.judge_model` の既定値 1 つ。
"""

from __future__ import annotations

import copy
import logging
import time
from typing import Any

from .jev import JevAnswer, JevClient

logger = logging.getLogger(__name__)

#: 全体の秒のうち、Gemini が使う割合。Gemini の中央は 0.30 秒・最大 0.43 秒、Jev は 0.17 秒・0.21 秒（2026-12-17 に
#: 宛先の判断で 10 回ずつ測った・大きな材料の判断は測っていない）。話す前の検査の 2 秒なら Gemini 1.2 秒（仮）。
FIRST_SHARE = 0.6

#: Gemini に聞けなかったあと、Gemini を飛ばして Jev に直接聞く秒（仮）。試用版が詰まったときに、返事の前の判断が続けて
#: Gemini の持ち分を待たないように（見直しの指摘）。
SKIP_AFTER_FAILURE_SEC = 60.0


class JudgeClient:
    """Gemini に聞き、聞けなければ Jev に聞く口。どちらかが使えれば `available`。"""

    def __init__(self, first: Any, fallback: Any, *, timeout: float) -> None:
        self._first = first
        self._fallback = fallback
        self.timeout = float(timeout)
        #: Gemini を飛ばす期限（`time.monotonic()`）。写し（`with_timeout`）とも分け合うので箱に入れる。
        self._skip: "dict[str, float]" = {"until": 0.0}

    @property
    def available(self) -> bool:
        return bool(getattr(self._first, "available", False)) or bool(
            getattr(self._fallback, "available", False)
        )

    @property
    def primary(self) -> str:
        """ふだん答えるモデル（"gemini"／"jev"）。問いをモデルで選ぶ所が見る。"""
        return "gemini" if getattr(self._first, "available", False) else "jev"

    def with_timeout(self, seconds: float) -> "JudgeClient":
        """待つ秒だけを変えた写し（元の口は話す前の検査が使うので変えない）。"""
        other = copy.copy(self)
        other.timeout = float(seconds)
        return other

    async def ask(self, state: "str | dict | list", questions: "dict[str, dict]") -> JevAnswer:
        answer = JevAnswer(ok=False, error="使える口が無い")
        fallback = bool(getattr(self._fallback, "available", False))
        skipping = fallback and time.monotonic() < self._skip["until"]
        if getattr(self._first, "available", False) and not skipping:
            share = self.timeout * FIRST_SHARE if fallback else self.timeout
            answer = await self._first.with_timeout(share).ask(state, questions)
            if answer.ok or not fallback:
                return answer
            self._skip["until"] = time.monotonic() + SKIP_AFTER_FAILURE_SEC
            logger.warning(
                "Gemini に聞けず Jev に聞く（%s・%.0f 秒は Jev に直接聞く）",
                answer.error,
                SKIP_AFTER_FAILURE_SEC,
            )
        if not fallback:
            return answer
        return await self._fallback.with_timeout(self.timeout).ask(state, questions)


def make_judge(config: Any) -> Any:
    """設定の `judge_model` で判断の口を作る。"gemini" なら Gemini→Jev、"jev" なら Jev だけ。"""
    from .gemini_decision import GeminiDecisionClient

    jev = JevClient.from_env(timeout=config.jev_timeout_sec)
    if getattr(config, "judge_model", "jev") != "gemini":
        return jev
    # 鍵は声の合成と同じ Gemini の鍵（`GEMINI_TTS_API_KEY`、無ければ `UTILITY_API_KEY`）。
    gemini = GeminiDecisionClient(api_key=config.tts.gemini_api_key, timeout=config.jev_timeout_sec)
    return JudgeClient(gemini, jev, timeout=config.jev_timeout_sec)
