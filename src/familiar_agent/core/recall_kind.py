"""想起の型（記-ak・2026-12-13 本人の決定）。

人の言葉への最初の想起で、Jev が「どんな言葉か」を 3 つから選び（`jev_judges.judge_recall_kind`）、採点の段でその型の重みと
半減期を使う。式の形は変えず、値だけを変える（本人「数式の一貫性は同じくらい重要」）。

- **会話中**：いまの会話の続きで、直前のやりとりの中身を指す言葉（もう一度言って・それで？）。言葉が指す中身と重ならない
  ので言葉の近さを下げ、新しさを強くし、半減期を 1 時間にする。窓が開いたばかりで、窓の会話にまだパジュの行が無いときだけ
  使う（直前の返事が W に見えていれば要らない。見えているときに使うと、画面にある会話の近くの記録が席を取り、話題に合う
  記憶を押し出した・試しの 36 件）。12/12 20:51 の「もう1度言って」は、窓が開き直した直後で、前の答えが W に無かった。
- **情報収集**：天気・試合の結果・ニュース・予定を調べて答える問い。中身は道具で取るので（`skills/天気.md` など）、想起は
  その話題にまつわる経験を気持ちに沿って出す（本人「言葉の近さを近くのものだけを選ぶと、同じような情報を想起してしまう。
  この記憶の背景にあった経験である、感情や情動に沿って思い出すことが、パジュらしさにつながる」）。言葉の近さを下げ、気分の
  重みを上げる。半減期はふだんのまま。
- **ふだん**：それ以外。いまの重みのまま。

候補は 1 回だけ集める。重みと半減期は採点にしか効かないので、候補を集めるあいだに Jev が答え、採点の段でその答えを読む
（`Picker`）。答えが無い・`wait_sec` までに来ない・Jev が使えないときは、ふだん。型ごとの値は `MemoryConfig.recall_kinds`。
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import time
from dataclasses import dataclass, replace
from typing import Any, Mapping

from ..config import RecallWeights

logger = logging.getLogger(__name__)

KINDS = ("会話中", "情報収集", "ふだん")
USUAL = "ふだん"
TALK = "会話中"


def asks(*, trigger: str, chain: int, round_: int, jev: Any, utterance: str) -> bool:
    """想起の型を Jev に聞くか。人の言葉への最初の想起だけ（調べた結果が返ったあとの想起・2 回目からの反復・考え直しは
    いままでどおり）。Jev が使えなければ聞かない（ふだん）。

    反復の数（`chain`）は主LLM の返りで 0 に戻るので、考えた回数（`round_`・主LLM を何回目に呼ぶか）でも見る。
    考え直し（主LLM の下書きのあとで言葉が足された）の反復は、反復の 1 回目でも考えた回数が 2 回目になる。
    """
    return (
        trigger == "発話"
        and chain == 1
        and round_ == 1
        and bool(utterance)
        and jev is not None
        and bool(getattr(jev, "available", False))
    )


@dataclass(frozen=True)
class Way:
    """選んだ型と、その重み・半減期（日。None ならいつもの半減期）。"""

    kind: str
    weights: RecallWeights
    half_life_days: "float | None"


def way_for(
    kind: "str | None",
    base: RecallWeights,
    kinds: "Mapping[str, Mapping[str, float]]",
    *,
    window_fresh: bool,
) -> Way:
    """Jev の答え `kind` を、採点に使う重みと半減期にする。型の値は `base` の軸を上書きする（書かない軸は `base` のまま）。"""
    if kind == TALK and not window_fresh:
        kind = USUAL
    values = kinds.get(kind or "") if kind != USUAL else None
    if not values:
        return Way(USUAL, base, None)
    weights = replace(base, **{k: float(v) for k, v in values.items() if k.startswith("w_")})
    half = values.get("half_life_days")
    return Way(str(kind), weights, None if half is None else float(half))


class Picker:
    """採点の段で呼ぶ（想起は別の糸で回る）。Jev の答えを `wait_sec` まで待ち、重みと半減期を返す。"""

    def __init__(
        self,
        answer: "concurrent.futures.Future[str | None]",
        *,
        base: RecallWeights,
        kinds: "Mapping[str, Mapping[str, float]]",
        window_fresh: bool,
        wait_sec: float,
    ) -> None:
        self._answer = answer
        self._base = base
        self._kinds = kinds
        self._window_fresh = window_fresh
        self._wait_sec = wait_sec
        self._started = time.monotonic()
        self.way = Way(USUAL, base, None)

    @classmethod
    def of(cls, task: "asyncio.Future[str | None]", **kw: Any) -> "Picker":
        """ループの上の Jev の仕事から作る（答えを糸どうしで受け渡せる形に移す）。"""
        answer: "concurrent.futures.Future[str | None]" = concurrent.futures.Future()

        def done(t: "asyncio.Future[str | None]") -> None:
            if t.cancelled() or t.exception() is not None:
                answer.set_result(None)
            else:
                answer.set_result(t.result())

        task.add_done_callback(done)
        return cls(answer, **kw)

    def __call__(self) -> "tuple[RecallWeights, float | None]":
        try:
            kind = self._answer.result(timeout=self._wait_sec)
        except concurrent.futures.TimeoutError:
            kind = None
            logger.info("想起の型：Jev の答えが %.1f 秒で来ないので、ふだん", self._wait_sec)
        self.way = way_for(kind, self._base, self._kinds, window_fresh=self._window_fresh)
        logger.info(
            "想起の型：%s（Jev の答え %s・%.2f 秒）",
            self.way.kind,
            kind or "なし",
            time.monotonic() - self._started,
        )
        return self.way.weights, self.way.half_life_days
