"""Observation and emotional memory for the embodied agent.

Built-in tools:
- recall(hint, n): retrieve semantically similar memories via pgvector cosine similarity.
（記憶を書くのはループ（`OIF.write`）。主LLM に渡していなかった `remember` の道具は環-ab で外した。）
Storage: PostgreSQL + pgvector (situated_memories, bge-m3).
Memory is scoped per person via PersonMemoryManager (person_id).
Config: DATABASE_URL.
"""

from __future__ import annotations

import asyncio
import logging
import math
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from ..config import MemoryConfig, RecallWeights
from ..db import Database, get_db, vec_to_sql
from ..mood_register import MoodPAD, load_current_mood
from ..core.heard import HEARD_DIRECTION
from ..core.info_measure import _derive_groundedness
from ..core.fact_keys import Fact
from ..store import fact_keys as fact_keys_store
from ..store.fact_keys import FactSource
from ..core.keyword_rules import drop_common, pick_words, rank_boost
from ..core.mental_item import (  # noqa: F401  既存の呼び出し側が memory 経由で引くための再輸出
    MentalItem,
    PrimitiveMentalItem,
    _row_to_mental_item,
)
from ..store.relations import (
    KIND_EXCHANGE,
    KIND_UNCLASSIFIED,
    RelationStore,
)
from ..store import clock
from ..store.context import StoreContext, viewpoint_of
from ..store.jobs import JobQueue
from ..store.persons import PersonRegistry
from ..store.observations import ObservationStore
from ..store.situated import (  # noqa: F401  既存の呼び出し側が memory 経由で引くための再輸出
    SituatedVectors,
    _situated_vector,
    load_embedding_mean,
)
from ..store.db_compat import _RealDictConnWrapper, _SQLiteConnWrapper
from ..store.embedding import (  # noqa: F401  既存の呼び出し側が memory 経由で引くための再輸出
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    _coerce_to_embedding_dim,
    _cosine_similarity,
    _decode_vector,
    _EmbeddingModel,
    _RuriModel,
    _encode_vector,
    _normalise,
)
from ..person_memory_manager import AGENT_SELF_ID, DEFAULT_PERSON_ID
from ..time_decay import DecayState

if TYPE_CHECKING:
    from ..person_memory_manager import PersonMemoryManager

logger = logging.getLogger(__name__)


DB_PATH_UNUSED = ""  # kept for API compatibility, ignored

# Time-window dedup: identical (writer, content, direction) within this many seconds
# is treated as a duplicate and silently skipped. Set to 0 to disable.


def _to_epoch(dt) -> float | None:
    if dt is None:
        return None
    if isinstance(dt, str):
        try:
            dt = datetime.fromisoformat(dt)
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _stretch_relevance(cosine: float, *, c_lo: float, c_hi: float) -> float:
    """r 軸＝コサインの固定係数 min-max 伸長（課題5 v0.24 D 節）。

    r = clip((cos - c_lo) / (c_hi - c_lo), 0, 1)。seed や候補数に依存しない。
    確定値は c_lo=0.0 / c_hi=1.0 で、このとき伸長は恒等になる（平均中心化後の
    実測でコサインが [0,1] にほぼ収まったため・根拠台帳 v0.7 §3）。恒等でも式を
    通すのは、両係数が Config で可変であり、値を変えたときに r の経路が一本で
    あることを保つためである。

    c_hi <= c_lo の縮退時は段階を作れないので、0除算を避けてステップ関数
    （cos >= c_hi で 1、そうでなければ 0）へ退化させる。
    """
    span = c_hi - c_lo
    if span <= 0.0:
        return 1.0 if cosine >= c_hi else 0.0
    return max(0.0, min(1.0, (cosine - c_lo) / span))


@dataclass(frozen=True)
class _ScoreParts:
    """想起の採点の内訳。`e` は項を外したとき None。

    2つの合成量がある。**地力（merit・記号 `m`）**＝加算部の加重平均で、時間経過を
    含んだ重要度。関連は入らない。**適合度（fit・記号 `f`）**＝`r^(w_r) × m` で、
    W を選ぶのはこれ。いまの問いへの適合を含むので、同じ記録でも問いが変われば変わる。
    """

    fit: float
    r: float
    t: float
    g: float
    m: float
    e: float | None
    p: float | None = None
    # どちらの頭が r を決めたか（記-y）。ログで「どっちが選んだか」を出すために持つ。
    head: str = "bge-m3"
    # Ruri の近さを伸ばした値。Ruri の数値が無い記録では None。
    r_ruri: float | None = None


def _once_each(rows: "list[dict]", main: str) -> "list[dict]":
    """同じ記録の行を 1 行だけにする。場所はいちばん上の行のもの、中身は `main` の面があればそれ。"""
    best: "dict[str, dict]" = {}
    for r in rows:
        if r["id"] not in best or (r["person_id"] == main != best[r["id"]]["person_id"]):
            best[r["id"]] = r  # 書き直しても、並びの場所は最初のまま
    return list(best.values())


def _nearest_first(*axes: "list[dict]", n: int) -> "list[dict]":
    """いくつかの軸の行を、記録ごとにいちばん近い `score` で 1 本に並べ、上位 `n` 件を返す（記-ad）。"""
    best: dict[str, tuple[float, dict]] = {}
    for rows in axes:
        for r in rows:
            sc = float(r["score"])
            if r["id"] not in best or sc > best[r["id"]][0]:
                best[r["id"]] = (sc, r)
    return [r for _, r in sorted(best.values(), key=lambda v: -v[0])][:n]


def _score_breakdown(
    cosine: float,
    ts,
    last_recalled_at,
    groundedness_g0: float,
    groundedness_n: int,
    *,
    obs_pad: tuple[float, float, float, float] | None = None,
    mood_pad: tuple[float, float, float, float] | None = None,
    half_life_days: float,
    floor: float,
    reference_epoch: float | None = None,
    c_lo: float = 0.0,
    c_hi: float = 1.0,
    w_r: float = 1.0,
    w_t: float = 1.0,
    w_e: float = 1.0,
    w_g: float = 1.5,
    w_p: float = 0.0,
    p: float | None = None,
    sigma: float = 1.0,
    g_floor: float = 0.0,
    ruri_cosine: float | None = None,
    ruri_c_lo: float | None = None,
    ruri_c_hi: float | None = None,
) -> _ScoreParts:
    """想起スコアと各軸の内訳を返す（合成式の正本）。

    `_compute_final_score` はここから `score` を取り出すだけの薄い包みである。
    内訳を別に組み立てると式が二重になり、片方だけ直したときにずれるので、
    計算はこの関数だけが持つ。`e` は項を外したとき None になる。

    式と各軸の意味は `_compute_final_score` の docstring にある。
    """
    # 起点は**書かれた時刻**だけ。強化B（使ったら若返る）は仕組みごと後回しにした。
    # `last_recalled_at` を起点にすると、想起で更新されるたびに t=1 へ戻り、一度上がった
    # 記録が自分を押し上げ続ける（実機で 47日前の挨拶が t=1.000 で居座り、5秒前の自分の
    # 発話を押し出した）。設計（課題5 F節）も「想起では触らない」と定めている。
    base = ts
    origin = _to_epoch(base)
    if origin is None:
        origin = datetime.now(timezone.utc).timestamp()
    state = DecayState(
        origin_epoch=origin,
        half_life_seconds=half_life_days * 86400.0,
        floor=floor,
        # **強化A（想起回数で実効半減期を伸ばす）は無い。** `課題5` F節が廃止と
        # 確定させ、043 で `recall_count` 列ごと落とした（重要さは根づきの n が担い、
        # t は純粋な時間減衰）。かつて効いていた頃は 想起回数が 20 なら半減期が
        # 3×2^20 日＝8600年になり、**何度も想起された古い記録が永久に t=1** だった
        # （実機で 47日前の挨拶が t=1.000 で上位を占め、5秒前の自分の発話を押し出した）。
    )
    # 時間軸の基準。既定は「いま」だが、調停が人の言葉から動かせる（「去年の夏の話」）。
    ref_epoch = (
        reference_epoch if reference_epoch is not None else datetime.now(timezone.utc).timestamp()
    )

    r = _stretch_relevance(cosine, c_lo=c_lo, c_hi=c_hi)
    # 2 つめの頭 Ruri（記-y）。頭ごとに 0〜1 へ伸ばし、**大きいほう**を r にする。Ruri の近さは
    # 平均を引かないので 0.78〜0.9 に詰まっており、そのままでは bge-m3（平均を引く）と目盛りが違う。
    # 同じ値なら bge-m3（いまの頭）を選ぶ。Ruri の数値が無い記録は bge-m3 だけで決まる。
    head = "bge-m3"
    r_ruri: float | None = None
    if ruri_cosine is not None:
        if ruri_c_lo is None or ruri_c_hi is None:
            # 伸ばしていない Ruri（0.8 前後）は bge-m3 をいつも上回る。渡し忘れを黙って通さない。
            raise ValueError("ruri_cosine を渡すときは ruri_c_lo と ruri_c_hi も渡す")
        r_ruri = _stretch_relevance(ruri_cosine, c_lo=ruri_c_lo, c_hi=ruri_c_hi)
        if r_ruri > r:
            r, head = r_ruri, "Ruri"
    t = state.score(ref_epoch)
    # open な記録は下限で持ち上げる（a_open・`課題5_パラメータ仮案` §184）。max なので
    # 導出が下限より高い記録は下がらない。open でない記録は g_floor=0.0 で素通りする。
    g = max(_derive_groundedness(float(groundedness_g0), int(groundedness_n)), g_floor)

    e: float | None = None
    numerator = w_t * t + w_g * g
    denominator = w_t + w_g
    if obs_pad is not None and mood_pad is not None:
        e = _emotion_match(obs_pad, mood_pad, sigma=sigma)
        numerator += w_e * e
        denominator += w_e

    # 顔ぶれ相関 p（第5軸・役割2）。顔ぶれの他者ゼロなら p は None で項ごと外す。
    if p is not None and w_p > 0.0:
        numerator += w_p * p
        denominator += w_p

    m = 1.0 if denominator <= 0.0 else numerator / denominator
    return _ScoreParts(fit=(r**w_r) * m, r=r, t=t, g=g, m=m, e=e, p=p, head=head, r_ruri=r_ruri)


def _compute_final_score(
    cosine: float,
    ts,
    last_recalled_at,
    groundedness_g0: float,
    groundedness_n: int,
    *,
    obs_pad: tuple[float, float, float, float] | None = None,
    mood_pad: tuple[float, float, float, float] | None = None,
    half_life_days: float,
    floor: float,
    c_lo: float = 0.0,
    c_hi: float = 1.0,
    w_r: float = 1.0,
    w_t: float = 1.0,
    w_e: float = 1.0,
    w_g: float = 1.5,
    sigma: float = 1.0,
) -> float:
    """想起スコアのハイブリッド合成（課題5 v0.24 D 節・Phase 2 スライス3）。

        score = r^{w_r} × M,  M = (w_t·t + w_e·e + w_g·a) / (w_t + w_e + w_g)

    関連 r だけが乗算ゲート（段階的関連係数）で、t・e・a は加重平均で補償的に
    束ねる。純積ではないので、一軸が低いだけで記憶が消えることはない。加算部の
    重みが全0なら M=1（score は r だけ）。

    - r：`_stretch_relevance` でコサインを伸長した値。
    - t：`DecayState`（強化B＝last_recalled_at を origin にして若返り。**強化A＝
      想起回数で半減期を伸ばす仕組みは無い**＝`課題5` F節で廃止確定・043 で列ごと
      撤去。重要さは根づきの n が担い、t は純粋な時間減衰）。時間減衰はこの軸に一元化し、
      importance の日次減衰は使わない（P-1・[D-想起合成]）。
    - e：`_emotion_match(obs_pad, mood_pad)`＝**今の気分と観測 PAD の距離**。
      記憶どうしの感情距離ではない（`感情ループ全体像` の `M → RECALL`）。
      mood_pad が None（mood を読めなかった経路）のときは e 項を分子分母から
      外す。中立0.5で埋めると「気分に一致する記憶」を偽って作ってしまうため。
      obs_pad が None のときも同様に外す。
    - a：`_derive_groundedness(a0, n)`（イベント駆動・時間では減らさない）。
    - p（顔ぶれ相関）は知覚待ちのため項ごと持たない。課題5 の「顔ぶれゼロなら
      w_p 項を外す」に一致する。

    係数は MemoryConfig から注入する。計算の実体は `_score_breakdown` にある
    （内訳ログと式を共有するため）。
    """
    return _score_breakdown(
        cosine,
        ts,
        last_recalled_at,
        groundedness_g0,
        groundedness_n,
        obs_pad=obs_pad,
        mood_pad=mood_pad,
        half_life_days=half_life_days,
        floor=floor,
        c_lo=c_lo,
        c_hi=c_hi,
        w_r=w_r,
        w_t=w_t,
        w_e=w_e,
        w_g=w_g,
        sigma=sigma,
    ).fit


# ── Helpers ────────────────────────────────────────────────────────────────

# 時刻の整形は store/clock.py が持つ。既存の呼び出し名はそのまま使えるようにする。
_ts_to_date = clock.ts_to_date
_ts_to_time = clock.ts_to_time


def _obs_pad_of(row) -> "tuple[float, float, float, float] | None":
    """観測行から採点用の PAD を作る。**測れていなければ None**（050）。

    P/Pn/Dom のどれかが NULL なら未測定である。A（高ぶり）は機械値なので常に入るが、
    A だけでは感情の一致を測れない（`LABEL_PAD` は4次元で、e 軸は PAD 距離である）。
    """
    p, pn, dom = row["emotion_p"], row["emotion_pn"], row["emotion_dom"]
    if p is None or pn is None or dom is None:
        return None
    return (float(p), float(pn), float(row["emotion_a"]), float(dom))


def _mood_pad_of(row) -> "MoodPAD | None":
    """観測行から W へ載せる PAD を作る。**測れていなければ None**（050）。"""
    quad = _obs_pad_of(row)
    return None if quad is None else MoodPAD(p=quad[0], pn=quad[1], a=quad[2], dom=quad[3])


def _emotion_match(
    obs_pad: tuple[float, float, float, float],
    mood_pad: tuple[float, float, float, float],
    *,
    sigma: float = 1.0,
    lambdas: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    epsilon: float = 0.001,
) -> float:
    """感情一致 e を導出する（課題5 v0.24・ガウシアン）。

    各 PAD 軸を ε で両端へ寄せロジットで元空間へ戻し、軸重み λ_i つきの
    二乗距離 D²=Σ λ_i (logit(x_obs)-logit(x_mood))² を作り、
    e=exp(-D²/(2σ²)) を返す。完全一致で e=1、遠いほど 0 へ。
    σ は Config（`recall_emotion_sigma`）から、λ_i・ε は既定値を使う。

    `mood_pad` には**今の気分**を渡す（記憶どうしの感情距離ではない）。
    `_compute_final_score` の加算部の一項として使う（スライス3 で接続）。
    """

    def _logit(x: float) -> float:
        x = min(max(x, epsilon), 1.0 - epsilon)
        return math.log(x / (1.0 - x))

    d2 = 0.0
    for xo, xm, lam in zip(obs_pad, mood_pad, lambdas):
        delta = _logit(xo) - _logit(xm)
        d2 += lam * delta * delta
    return math.exp(-d2 / (2.0 * sigma * sigma))


# ── ObservationMemory ──────────────────────────────────────────────────────


#: **W の1行は言葉で書く。** `(会話)` のような種別の語をそのまま括弧に入れた形は、
#: 読み手（主LLM・軽量LLM）が対応表を知っていて初めて意味になる記号である。とくに
#: 誰の記録かは、種別と主体を並べただけでは読みにならない（`(会話・いちろう)` は
#: 「いちろうが書いた」とも読める）。**種別ごとに、主体の入る文面を持つ。**
#:
#: `{名}` にその記録の主体（`actor` の面）が入る。パジュ自身は `me_name` の名前（記-x）。
SUBJECT_PHRASE: dict = {
    "発話": "{名}が言った",
    # 窓の外で聞こえた家族の話（記-ae・2026-11-23）。パジュに言ったことと読まないように。
    HEARD_DIRECTION: "{名}が話していた（パジュ宛てではない）",
    "独白": "{名}が考えた（言わなかった）",
    "会話": "{名}との会話",
    "観察": "{名}が見た",
    "求め": "{名}が調べていたこと",
    # 最終版（記-u 段 1）。機器や情動から始まった求めにも、窓の会話の全部にも合う言葉にした（本人）。
    "最終版": "{名}のやりとりのまとめ",
    "保留": "{名}が言えずにいたこと",
    "情動": "{名}の内から起きたこと",
    "機器": "{名}のまわりで起きたこと",
    "記憶": "その日のまとめ",
    "人物": "{名}についてのまとめ",
    "好奇心": "{名}が気になったこと",
    "内省": "{名}のふり返り",
}


def subject_line(direction: str, name: "str | None") -> str:
    """その記録が何で、誰のものかを**言葉で**返す。

    **分からないほうを落とす。** 種別を知らなければ主体だけ言い（`いちろうの記録`）、
    主体が分からなければ種別だけ言う（`会話`）。名前を捏造しない——`actor` の面は
    `materialize_now` で立つので、W に載る時点でまだ無いことがある。
    """
    phrase = SUBJECT_PHRASE.get(direction or "")
    if phrase and name:
        return phrase.format(名=name)
    if name:
        return f"{name}の記録"
    return direction or "記録"


#: about の面（話題にされた人の面）の言葉の頭。その人から見た言葉なので、読み手にはその人の名前で書く（記-ae）。
ABOUT_TAG = "[自分のこと] "


def name_about(content: str, whom: "str | None") -> str:
    """about の面の言葉の頭「[自分のこと] 」を「[〈その人〉のこと] 」にする（記-ae）。名前が無ければそのまま。

    「自分」はその人から見た言葉で、W や道具の返りの読み手には、パジュか相手か読めない。保存する言葉は変えない。
    """
    if whom and content.startswith(ABOUT_TAG):
        return f"[{whom}のこと] " + content[len(ABOUT_TAG) :]
    return content


def _first_alias(display: str) -> str:
    """呼び方の一覧から、呼びかけに使う名前だけを採る（`get_person_name` と同じ割り方）。"""
    out = display
    for sep in ("、", ","):
        out = out.split(sep)[0]
    return out.strip()


def _seat_open_records(results: list[dict], *, open_ids: set, n: int) -> list[dict]:
    """open な記録に W の席を予約し、残りを採点順で埋める（2026-09-12 実機で露見）。

    open は「この求めのために書いた、まだ決着していない記録」で、**似ている順で競わせる
    ものではない**。以前は根づきの底上げだけで、手がかりが版の文面だと他の版が「似ている」
    として上位を独占し、この求めで見たもの（`見えたもの：…`）が候補に在っても載らなかった。
    主LLM は「見たらしいが何が見えたか書いていない」版を渡され、`see` を5回出した。

    候補に無いものは載せられない（一次絞りの側の話）。open どうしは採点順、枠は超えない。
    """
    ranked = sorted(results, key=lambda r: r["fit"], reverse=True)
    seated = [r for r in ranked if r.get("memory_id") in open_ids][:n]
    rest = [r for r in ranked if r.get("memory_id") not in open_ids]
    return seated + rest[: max(0, n - len(seated))]


class ObservationMemory:
    """PostgreSQL-backed memory store scoped to one person_id."""

    # いまの話者のほかに、同じ求めで話した人（`with_others`・記-ao）。
    _others: "tuple[str, ...]" = ()

    _embedder: "_EmbeddingModel" = (
        _EmbeddingModel()
    )  # class-level default; tests can patch via __class__

    def __init__(
        self,
        db_path: str = DB_PATH_UNUSED,  # ignored, kept for compat
        model_name: str = EMBEDDING_MODEL,
        person_id: str = DEFAULT_PERSON_ID,
    ) -> None:
        self._person_id = person_id
        self._db: Database = get_db()
        self._db_lock = self._db.lock
        self._embedder = _EmbeddingModel(model_name)
        # 2 つめの頭 Ruri（記-y）。インスタンスごとに持つ（試験は `_load` の差し替えだけで偽物になる）。
        self._ruri = _RuriModel()
        self._build_layers()
        import os

        if os.environ.get("FAMILIAR_EMBEDDING_PREWARM", "1").lower() not in {
            "0",
            "false",
            "no",
            "off",
        }:
            self._embedder.pre_warm()
            # Ruri も同じ切り替えで先に読む（最初の書き込みが読み込みを待たない・記-y）。
            self._ruri.pre_warm()

    def _build_layers(self) -> None:
        """層を組み立てる。依存は引数に出す（宿主の名前空間を共有しない）。

        向きは jobs → observations → situated / legacy の一方向。
        """
        self._ctx = StoreContext(
            db=self._db,
            lock=self._db_lock,
            person_id=self._person_id,
            embedder=self._embedder,
            others=self._others,
        )
        self._situated = SituatedVectors(self._ctx)
        # Ruri は記録の層だけが使うので、層が共有する文脈には入れず、記録の層へ直接渡す（記-y）。
        # `__new__` で組んだ記憶（試験）は Ruri を持たない＝Ruri は休み。
        self._observations = ObservationStore(
            self._ctx, situated=self._situated, ruri=getattr(self, "_ruri", None)
        )
        self._jobs = JobQueue(self._ctx, observations=self._observations)
        self._persons_store = PersonRegistry(self._ctx)

    # ── Internals ──────────────────────────────────────────────────────────

    def is_embedding_ready(self) -> bool:
        return self._embedder.is_ready()

    def embedding_failed(self) -> bool:
        # `failed` はモデル資源（MR）の型枠が持つ属性になった（出-c）。
        return self._embedder.failed

    def close(self) -> None:
        self._db.close()

    def _ensure_connected(self):
        if callable(getattr(self._db, "conn", None)):
            conn = self._db.conn()
            return _RealDictConnWrapper(conn)
        # Raw sqlite3 connection (used in tests via _memory_with_rows)
        return _SQLiteConnWrapper(self._db)

    @staticmethod
    def _now() -> str:
        """TEXT 列向けの現在時刻（store/clock.py の使い分けに従う）。"""
        return clock.now_utc_iso()

    # ── 層への委譲 ────────────────────────────────────────────────────────
    # 公開面は従来どおり ObservationMemory に集める（呼び出し側を変えないため）。
    # 委譲するのは**外から呼ばれるものだけ**で、層の内部ヘルパーは委譲しない
    # （層の内側が外から触れる状態を残さないため）。署名は層の実物に合わせて
    # 書く。`*a, **kw` にすると、何を受けるかがここから読めなくなる。
    # 自動転送（__getattr__）は使わない。何が公開面かがコードから読めなくなる。

    # 人物レジストリ（store/persons.py）
    def register_person(
        self, name: str, display_name: str = "", person_id: str | None = None
    ) -> str:
        return self._persons_store.register_person(name, display_name, person_id)

    def list_persons(self) -> list[dict]:
        return self._persons_store.list_persons()

    def update_display_name(self, person_id: str, display_name: str) -> bool:
        """呼び方を `FAMILY.md` に合わせる（知-af・人物表へ委譲）。"""
        return self._persons_store.update_display_name(person_id, display_name)

    # 観測（store/observations.py）
    def mark_superseded(
        self, old_id: "str", new_id: "str", kind: "str" = KIND_UNCLASSIFIED
    ) -> "bool":
        return self._observations.mark_superseded(old_id, new_id, kind)

    def link(
        self,
        kind: "str",
        members: "Sequence[tuple[str, str, int | None]]",
        *,
        at: "datetime | None" = None,
    ) -> "int | None":
        """関係を1つ書く（種類は `kind` が言う）。

        **一つの関係が何個でも項を持つ**（`設計方針_MI間の関係`）。改訂・継起・やりとり・
        共起が同じ器に載るので、書く口も1つでよい。以前は用途ごとの面（`record_exchange`
        ほか）に分かれており、共起だけは面が無く、呼び手が `RelationStore(self._ctx)` と
        **私的属性を掴んで**いた。
        """
        return RelationStore(self._ctx).add(kind, list(members), at=at)

    def extend(self, relation_id: "int", members: "Sequence[tuple[str, str, int | None]]") -> int:
        """既にある関係の末尾へ項を足す（要約は背景で遅れて来る）。"""
        return RelationStore(self._ctx).extend(int(relation_id), list(members))

    def relink(
        self, kind: str, relation_id: "int", members: "Sequence[tuple[str, str, int | None]]"
    ) -> int:
        """種類が `kind` の関係の項をまるごと差し替える（id はそのまま・経験繋がりの入れ替え・出-bq）。"""
        return RelationStore(self._ctx).replace_members(kind, int(relation_id), list(members))

    def unlink(self, kind: str, relation_id: "int") -> bool:
        """種類が `kind` の関係を外す（経験繋がりの残り・出-bq）。"""
        return RelationStore(self._ctx).remove(kind, int(relation_id))

    def fact_pending(self, limit: int) -> "list[FactSource]":
        """鍵の文の抜き待ちの本文（記-ad・`store/fact_keys.pending`）。"""
        return fact_keys_store.pending(self._ctx, limit)

    def replace_candidates(self, since, *, per_key: int, min_cos: float) -> list:
        """事実の置き換えの候補の組（記-ah 段 2・`store/fact_keys.replace_candidates`）。"""
        return fact_keys_store.replace_candidates(
            self._ctx, since, per_key=per_key, min_cos=min_cos
        )

    def replacements_of(self, obs_ids: "list[str]") -> dict:
        """記録の id → 置き換えられた事実（記-ah 段 3・`RelationStore.replacements_of`）。"""
        return RelationStore(self._ctx).replacements_of(list(obs_ids))

    def record_replacement(self, old_obs, old_key, new_obs, new_key, *, valid_at) -> "int | None":
        """置き換えの関係を書く（記-ah・`RelationStore.record_replacement`）。"""
        return RelationStore(self._ctx).record_replacement(
            old_obs, old_key, new_obs, new_key, valid_at=valid_at
        )

    def fact_ready(self) -> bool:
        """鍵の文を Ruri で点にできるか（記-ad）。読み込めなければ、事実を抜いても書けない。"""
        return self._ruri.ensure() is not None

    def write_fact_keys(
        self, sources: "list[FactSource]", facts: "list[list[Fact] | None]", *, model: str
    ) -> "tuple[int, int] | None":
        """本文ごとに抜いた事実を鍵の文にし、Ruri で点にして、その本文の記録すべてに書く（記-ad）。

        (書けた本文の種類, 書いた行の数) を返す。事実が None の本文（返りに番号が無かった）は書かない。
        Ruri が点にできなければ何も書かず None（印も付けないので、次に抜き直す）。
        事実の無い本文の記録にも印を付ける。抜いたあとに本文が変わった記録は書かない（`store/fact_keys.write`）。
        """
        per_source = [[k for f in (fs or []) for k in f.keys()] for fs in facts]
        sentences = [sentence for keys in per_source for _, sentence in keys]
        vecs: "list[list[float]]" = []
        if sentences:
            got = self._ruri.encode_document(sentences)
            if not got or len(got) != len(sentences):
                logger.warning(
                    "鍵の文を Ruri で点にできなかった（%d 文・次に抜き直す）", len(sentences)
                )
                return None
            vecs = [list(v) for v in got]
        rows: "list[fact_keys_store.KeyRow]" = []
        k = 0
        for src, fs, keys in zip(sources, facts, per_source):
            if fs is None:
                continue
            with_vecs = [(side, sentence, vecs[k + j]) for j, (side, sentence) in enumerate(keys)]
            k += len(keys)
            rows.extend(
                fact_keys_store.KeyRow(obs_id, src.content, len(fs), with_vecs)
                for obs_id in src.obs_ids
            )
        done_ids, written = fact_keys_store.write(self._ctx, rows, model)
        return sum(1 for src in sources if done_ids & set(src.obs_ids)), written

    def experience_material(self, since: datetime) -> dict:
        """経験繋がりの材料（出-bq・`RelationStore.experience_material`）。"""
        from ..core.final_version import DIRECTION

        return RelationStore(self._ctx).experience_material(since, final_direction=DIRECTION)

    def about_pending(self, limit: int, *, since, until=None, obs_id=None) -> "list[dict]":
        """about の面を足すか調べる発話（記-ae 段 2・記憶の箱へ委譲）。"""
        return self._observations.about_pending(int(limit), since=since, until=until, obs_id=obs_id)

    def about_persons(self, obs_id: str) -> "list[str]":
        """その記録に about の面が立っている人（記-ae・記憶の箱へ委譲）。"""
        return self._observations.about_persons(obs_id)

    def add_about(self, obs_id: str, person_id: str) -> bool:
        """about の面を立てる（記-ae 段 2・記憶の箱へ委譲）。言葉の頭は `ABOUT_TAG`。"""
        return self._observations.add_about(obs_id, person_id, tag=ABOUT_TAG)

    def embeddings_of(self, obs_ids: "list[str]") -> dict:
        """記録の id → (時刻, 埋め込み)（出-bq・記憶の箱へ委譲）。"""
        return self._observations.embeddings(list(obs_ids))

    def exchange_roles_of(self, obs_ids: "list[str]") -> "dict[str, str]":
        """その記録たちが `やりとり` で取っている役割（起点・つなぎ・答え・要約・…）。"""
        return RelationStore(self._ctx).roles_of(list(obs_ids), KIND_EXCHANGE)

    def observations_fold_materials(self, directions: "tuple[str, ...]", *, before) -> list[dict]:
        """日次の畳み込みの材料（記-a-ろ-は・記-l・記憶の箱へ委譲）。"""
        return self._observations.fold_materials(tuple(directions), before=before)

    def core_faces(self) -> list[dict]:
        """核の面（記-a-ろ-ろ・記憶の箱へ委譲）。"""
        return self._observations.core_faces()

    def fresh_since_last_rest(self) -> list[dict]:
        """前回の内省以降の記録（記-a-ろ-ろ・記憶の箱へ委譲）。"""
        return self._observations.fresh_since_last_rest()

    def tree_summaries(self, directions, start, end, *, person_id=None) -> list[dict]:
        """記憶の木の節の要約（記-m・記憶の箱へ委譲）。畳まれた記録も返す。"""
        return self._observations.tree_summaries(directions, start, end, person_id=person_id)

    def tree_months(self, direction: str, *, person_id=None) -> list[str]:
        """その向きの要約がある月（記-m・記憶の箱へ委譲）。"""
        return self._observations.tree_months(direction, person_id=person_id)

    def core_records(self) -> list[dict]:
        """核の出来事（記-a-ろ-に・記憶の箱へ委譲）。"""
        return self._observations.core_records()

    def set_groundedness(
        self, obs_id: str, n: int, *, lower: bool = False, by: bool = False
    ) -> int:
        """全ての面の根づきを決める（既定は上げるだけ・`lower=True` で n にそろえる・`by=True` で n だけ動かす・store へ委譲）。"""
        return self._observations.set_groundedness(obs_id, int(n), lower=lower, by=by)

    def set_emotion(self, obs_id: str, p: float, pn: float, dom: float) -> "Any":
        """測った快・不快・掌握を書く（記-al 段 2・store へ委譲）。返りは書いた感情か None。"""
        return self._observations.set_emotion(obs_id, p, pn, dom)

    def decay_groundedness(self, delta: int) -> int:
        """参照されなかった核の根づきを減らす（記-a-ろ-ろ・記憶の箱へ委譲）。"""
        return self._observations.decay_groundedness(int(delta))

    def latest_exchange_origins(self, n: int, *, before: "datetime | None" = None) -> list[str]:
        """時系列で新しい順に、やりとりの起点を n 件（記-h・辺は見ない）。`before` より前だけ（窓の前のやりとり）。"""
        return RelationStore(self._ctx).latest_origins(int(n), KIND_EXCHANGE, before=before)

    def recent_finals(self, since: datetime, until: datetime, *, exclude_id: str) -> list[dict]:
        """`since` から `until` までに閉じた最終版を新しい順に（記-t 段 2・継起の候補）。"""
        from ..core.final_version import DIRECTION

        return RelationStore(self._ctx).recent_finals(
            since, until, exclude_id=exclude_id, direction=DIRECTION
        )

    def bodies(self, obs_ids: "list[str]") -> "dict[str, str]":
        """記録の本文を id で（`RelationStore.bodies`）。"""
        return RelationStore(self._ctx).bodies(list(obs_ids))

    def thread(self, obs_id: str, *, before: int, after: int) -> list[dict]:
        """継起を前後にたどる（記-q・`RelationStore.thread`）。"""
        return RelationStore(self._ctx).thread(obs_id, before=before, after=after)

    def id_from_short(self, short: str) -> "str | None":
        """W に印字した 12 桁の id から完全な id を引く（記-q）。"""
        return RelationStore(self._ctx).id_from_short(short)

    def recent_exchanges(self, origin_id: "str") -> "list[dict]":
        """継起をさかのぼり、各やりとりの口に出した項を古い順に返す。"""
        return RelationStore(self._ctx).recent_exchanges(origin_id)

    def apply_verdicts(self, verdicts: dict[str, str]) -> int:
        """想起した記憶の扱いの申告を反映する（store 層へ委譲）。"""
        return self._observations.apply_verdicts(verdicts)

    # 発話の記録へ足す印。**一度だけ**足す。何を調べているかは求めの版が持つので、
    # 発話の記録が持つ必要はない（二重に持つと、どちらが正かが曖昧になる）。
    LOOKUP_STARTED_NOTE = "検索を始めた"

    def note_lookup_started(self, obs_id: str) -> bool:
        """発話の記録へ「検索を始めた」を一度だけ足し、埋め込みを作り直す。

        発話の記録は求めの版チェーンの外にあるが、検索を始めたことはそこからも辿れた
        ほうがよい。足したときだけ True を返す。
        """
        if not obs_id:
            return False
        try:
            return self._observations.append_and_reembed(obs_id, self.LOOKUP_STARTED_NOTE)
        except Exception:
            logger.exception("note_lookup_started failed: %.8s", obs_id)
            return False

    async def get_earliest_date_async(self) -> "str | None":
        return await self._observations.get_earliest_date_async()

    # キュー（store/jobs.py）
    def append_memory_event(
        self,
        event_type: "str",
        payload: "dict",
        queue_job: "bool" = True,
        job_type: "str" = "materialize_observation",
    ) -> "tuple[str | None, bool]":
        return self._jobs.append_memory_event(event_type, payload, queue_job, job_type)

    async def append_memory_event_async(self, *a, **kw):
        return await self._jobs.append_memory_event_async(*a, **kw)

    def claim_pending_jobs(self, limit: "int" = 10) -> "list[dict]":
        return self._jobs.claim_pending_jobs(limit)

    def mark_job_done(self, job_id: "str") -> "bool":
        return self._jobs.mark_job_done(job_id)

    def mark_job_failed(
        self, job_id: "str", error: "str", retry_delay: "float" = 10.0, max_attempts: "int" = 3
    ) -> "str":
        return self._jobs.mark_job_failed(job_id, error, retry_delay, max_attempts)

    def materialize_event(self, event_id: "str") -> "bool":
        return self._jobs.materialize_event(event_id)

    # ── Person management ──────────────────────────────────────────────────

    def for_person(self, person_id: str) -> "ObservationMemory":
        """Return a lightweight view of this memory scoped to another person."""
        obj = object.__new__(ObservationMemory)
        obj._person_id = person_id
        obj._db = self._db
        obj._db_lock = self._db_lock
        obj._embedder = self._embedder
        obj._ruri = self._ruri
        obj._build_layers()
        return obj

    def with_others(self, others: "Sequence[str]") -> "ObservationMemory":
        """この人の面に、同じ求めで話したほかの人の面も合わせて引く記憶（記-ao）。書き込みの持ち主は変わらない。"""
        obj = self.for_person(self._person_id)
        obj._others = tuple(others)
        obj._build_layers()
        return obj

    # ── Perspective vector ─────────────────────────────────────────────────

    # ── Event / job queue ──────────────────────────────────────────────────

    def save_with_id(self, content: str, **kwargs) -> tuple[str | None, bool]:
        _pad = kwargs.get("emotion_pad")
        payload = dict(
            content=content,
            direction=kwargs.get("direction", "unknown"),
            emotion=kwargs.get("emotion", "neutral"),
            image_path=kwargs.get("image_path"),
            override_date=kwargs.get("override_date"),
            emotion_pad=_pad.to_json_dict() if _pad else None,
            # A（高ぶり）は機械値なので、PAD が測れなくても入る（050）。
            arousal=kwargs.get("arousal"),
            parent_id=kwargs.get("parent_id"),
            # 記録の時刻（記-t・最終版を閉じた時刻で書く）。payload は JSON で残るので文字列にする。
            at=kwargs["at"].isoformat() if kwargs.get("at") else None,
            # 言葉を受け取った日（家の暦）。後で書かれる記録も、「明日」をこの日から見た日付にする（出-ek の 3）。
            written_on=clock.today_local().isoformat(),
        )
        try:
            event_id, created_new = self.append_memory_event(
                "memory.save",
                payload,
                # 呼び手が自分で書き直すなら列に残さない。残すと、背景のやり直しと 2 件になる（出-eo 第 34 段）。
                queue_job=kwargs.get("retry_later", True),
                job_type="materialize_observation",
            )
            if not kwargs.get("materialize_now", True) and event_id:
                return event_id, True
            obs_id = event_id or str(uuid.uuid4())
            # 返るのは「この内容を保持する行の id」。重複スキップなら既存行の id なので、
            # 呼び出し側は必ず実在する行を指す（supersede の宛先に使える）。
            stored_id = self._observations.materialize_save_event(
                obs_id,
                payload,
                dedup_window_secs=MemoryConfig().dedup_window_secs,
                writer_id=kwargs.get("writer_id"),
                participants=kwargs.get("participants"),
            )
            return stored_id, stored_id is not None
        except Exception:
            logger.exception("save_with_id failed")
            return None, False

    async def save_async_with_id(self, *a, **kw) -> tuple[str | None, bool]:
        return await asyncio.to_thread(self.save_with_id, *a, **kw)

    def _content_novelty(self, content: str) -> float:
        """内容の新規性 novelty ∈ [0,1]（AGENT_SELF 視点・課題5 v0.26）。

        a0（保存時の活性）と A（評価器 arousal）の源。空内容は既定を返す。埋め込みは
        重いのでロック外で計算し、近傍検索だけロック内で行う。
        """
        cfg = MemoryConfig()
        content = (content or "").strip()
        if not content:
            return cfg.novelty_default
        try:
            vec = self._embedder.encode_document([content])[0]
        except Exception as e:  # noqa: BLE001
            logger.warning("content_novelty embed failed, using default: %s", e)
            return cfg.novelty_default
        with self._db_lock:
            conn = self._ctx.conn()
            return self._observations.content_novelty(
                np.asarray(vec, dtype=np.float32),
                conn,
                k=cfg.novelty_k,
                default=cfg.novelty_default,
            )

    async def content_novelty_async(self, content: str) -> float:
        return await asyncio.to_thread(self._content_novelty, content)

    #: その人の記憶の要約を持っておく秒数（情-t・作るのは 0.1 秒以下だが、話すたびに引かない）。
    PERSON_PROFILE_TTL_SEC = 3600.0

    def _person_view(self, content: str, person_id: str):
        """話している相手の記憶全体から見た、いま届いた言葉（`core.turn_emotion.PersonView`・情-t）。

        要約（件数、意味の平均、ふだんの近さ、感情の平均）は 1 時間ごとに作り直す。言葉が空、記憶が 2 件未満、
        埋め込みや DB が失敗したら None（呼び手は期待との差とその人の項を 0 にする）。
        """
        import time

        from ..core.turn_emotion import PersonView

        content = (content or "").strip()
        if not content or not person_id:
            return None
        cache = self.__dict__.setdefault("_person_profiles", {})
        try:
            vec = np.asarray(self._embedder.encode_document([content])[0], dtype=np.float32)
            with self._db_lock:
                conn = self._ctx.conn()
                hit = cache.get(person_id)
                if hit is None or time.monotonic() - hit[0] > self.PERSON_PROFILE_TTL_SEC:
                    hit = (time.monotonic(), self._observations.person_profile(person_id, conn))
                    cache[person_id] = hit
                prof = hit[1]
                if prof is None:
                    return None
                closeness = self._observations.closeness(vec, prof["centroid"], conn)
        except Exception:  # noqa: BLE001
            logger.warning("その人の記憶から言葉を見られなかった（期待との差は 0）", exc_info=True)
            return None
        return PersonView(
            n=prof["n"],
            pad=prof["pad"],
            closeness=closeness,
            usual=prof["usual"],
            spread=prof["spread"],
        )

    async def person_view_async(self, content: str, person_id: str):
        return await asyncio.to_thread(self._person_view, content, person_id)

    def _presence_correlation(
        self,
        q_vec,
        obs_ids: list[str],
        present_others: list[str],
        *,
        c_lo: float,
        c_hi: float,
    ) -> dict[str, float]:
        """顔ぶれ相関 p（obs_id → [0,1]・課題5 v0.26／[D-在席相関]）。

        顔ぶれの他者 q ごとに、クエリを q 視点で situate した situated コサインを r と同じ
        伸長で r_{p,q} 化し、obs_id ごとに noisy-OR `p = 1 − Π_q(1 − r_{p,q})` で束ねる。
        自分（AGENT_SELF）・話者の除外は呼び出し側で行う（present_others に含めない）。
        present_others か obs_ids が空なら {}（顔ぶれの他者ゼロ＝p 項を外す）。
        """
        if not obs_ids or not present_others:
            return {}
        mu = self._situated._embedding_mu()
        one_minus: dict[str, float] = {oid: 1.0 for oid in obs_ids}
        # クエリのベクトルは人に依らない（045）。人が効くのは、どの面と突き合わせるか
        # （`situated_cosines` の person 絞り）である。
        sit_q_sql = vec_to_sql(_situated_vector(q_vec, mu).tolist())
        for q in present_others:
            cosines = self._observations.situated_cosines(
                sit_q_sql,
                list(obs_ids),
                q,
            )
            for oid, cos in cosines.items():
                r_pq = _stretch_relevance(cos, c_lo=c_lo, c_hi=c_hi)
                one_minus[oid] *= 1.0 - r_pq
        return {oid: 1.0 - om for oid, om in one_minus.items()}

    def _diffuse_extend(
        self, results: list[dict], cfg, seed_vec=None, present_others: "list[str] | None" = None
    ) -> list[dict]:
        """拡散想起 (A)共起＋(B)主体で W を有界再帰で広げ、a0=0 の W 要素（dict）を返す。

        seed_vec があれば候補を seed から遠い順（新規性高い順）に並べ替えて novel を優先する（4b）。

        顔ぶれが2人以上いるとき、(B) 辺へ**共通の記憶**（全員が関係を持つ観測）を足す（段4）。
        """
        try:
            from ..core.diffuse import (
                diffuse_ids,
                interleave_orders_tagged,
                note_orders,
                select_entity_seeds,
            )
            from ..diffuse_store import (
                fetch_diffuse_rows,
                fetch_relation_persons,
                order_ids_by_farthest,
                order_ids_by_stalest,
                recall_by_person,
                shared_memory_ids,
            )
            from ..person_memory_manager import AGENT_SELF_ID, DEFAULT_PERSON_ID

            seed_ids = [r["memory_id"] for r in results]
            exclude = {AGENT_SELF_ID, DEFAULT_PERSON_ID, self._person_id, *self._others}
            # 共通の記憶は「その場に居合わせた人たち」で引く。現話者も顔ぶれである。
            # パジュ自身と既定の置き場は人ではないので外す。
            present_ids = [
                p
                for p in dict.fromkeys([self._person_id, *(present_others or [])])
                if p and p not in {AGENT_SELF_ID, DEFAULT_PERSON_ID}
            ]
            cap = max(1, cfg.diffuse_max_add)
            _far_share = float(getattr(cfg, "diffuse_far_share", 0.5))
            with self._db_lock:
                conn = self._db.conn()

                def _get_candidates(known: list[str]) -> list[str]:
                    # 共起は関係の器から引く（段 5）。種類で絞るのは層の側の仕事である。
                    # 錠は外側で取っているので、接続を渡して取り直させない。
                    cands = list(
                        RelationStore(self._ctx).cooccurring(
                            known, min_shared=2, limit=cap * 4, conn=conn
                        )
                    )
                    for pid in select_entity_seeds(fetch_relation_persons(conn, known), exclude)[
                        :cap
                    ]:
                        cands += recall_by_person(conn, pid, limit=cap)
                    # 段4：居合わせた人たちで共有している出来事。2人以上のときだけ効く。
                    cands += shared_memory_ids(conn, present_ids, limit=cap)
                    # 継起の前後 1 つずつ（記-q・2026-10-15・本人の決定ホ）。思い出した話の前とあとも候補にする。
                    # 上限（`diffuse_max_add`）は増やさず、ほかの出どころと取り合う。
                    neighbors = RelationStore(self._ctx).succession_neighbors(known, conn=conn)
                    if neighbors:
                        logger.info("関連想起：継起の前後 %d 件を候補に", len(neighbors))
                    cands += neighbors
                    # 経験繋がりの残りの項（出-bq・2026-12-22・本人の決定）。会話の流れで生まれた、意味の似ていない
                    # 記憶へ話を広げる。継起と同じく、上限は増やさない。
                    linked = RelationStore(self._ctx).experience_neighbors(
                        known, limit=cap, conn=conn
                    )
                    if linked:
                        logger.info("関連想起：経験繋がりの %d 件を候補に", len(linked))
                    cands += linked
                    # **2 つの並びから交互に取る**（記-a-ろ-い・2026-09-14）：seed から遠い順
                    # （分類上の新規性・4b）と、思い出していない順（`last_recalled_at` が古い・
                    # 掘り起こし）。配分は `diffuse_far_share`（層 3 の設定値）。
                    cands = list(dict.fromkeys(str(c) for c in cands if c))
                    far = (
                        order_ids_by_farthest(conn, cands, seed_vec)
                        if seed_vec is not None
                        else cands
                    )
                    stale = order_ids_by_stalest(conn, cands, [self._person_id, *self._others])
                    tagged = interleave_orders_tagged(far, stale, max_add=cap, far_share=_far_share)
                    note_orders(tagged)
                    return [i for i, _t in tagged]

                added = diffuse_ids(
                    seed_ids,
                    _get_candidates,
                    max_add=cap,
                    max_depth=max(1, cfg.diffuse_max_depth),
                )
                extra = fetch_diffuse_rows(conn, added)
            if extra:
                logger.info("diffuse recall: +%d MI（(A)共起/(B)関係の面）", len(extra))
            return extra
        except Exception:
            logger.warning("diffuse recall failed", exc_info=True)
            return []

    def recall(
        self,
        query: str,
        n: int = 3,
        min_score: float = 0.0,
        present_others: list[str] | None = None,
        exclude_ids: list[str] | None = None,
        time_ref: float | None = None,
        time_span_days: float | None = None,
        weights: "RecallWeights | None" = None,
        open_ids: list[str] | None = None,
        pick: "Callable[[], tuple[RecallWeights, float | None]] | None" = None,
    ) -> list[dict]:
        """Recall using situated vectors (pgvector cosine search).

        pick:        採点の段で重みと半減期を決める口（記-ak・`core/recall_kind.Picker`）。候補を集めたあとで 1 回
                     呼び、`(重み, 半減期の日か None)` で `weights` と半減期を置き換える。呼び手が時期の幅
                     （`time_span_days`）を渡したら、幅のほうを使う。候補の集め方は重みに依らないので、型を
                     決める問いを候補を集めるあいだに答えさせられる。

        min_score:   合成 final score の soft 床（生コサインではない）。無関係の
                     最終排除を担う（根拠台帳 §3–4）。候補をいくつ集めるかは床とは別で、
                     一次絞り件数 N（`recall_primary_n`）が決める。

        Scoring: `_compute_final_score` のハイブリッド合成（r・t・e・a）。
        Results are re-sorted by final_score before returning.
        """
        # e 軸の基準となる今の気分を1回だけ読む（想起1回につき M は1つ）。
        # DB ロックへ入る前に読むこと：load_current_mood() は内部で db.lock を
        # 取り、これは再入不可なのでロック内から呼ぶと停止する（平均中心化 C2 で
        # 実際に起きたデッドロックと同型）。
        mood_pad: tuple[float, float, float, float] | None
        try:
            _mood = load_current_mood()
            mood_pad = (_mood.p, _mood.pn, _mood.a, _mood.dom)
        except Exception:
            logger.warning("mood を読めないので e 軸を外して想起する", exc_info=True)
            mood_pad = None

        try:
            # 埋め込む手がかりは、版を書くときと同じ上限で切る（出-bz-は）。同じ文になるので、版の埋め込みの控えが
            # 当たる（10/13 03:55 は版が 8,192 字で切られ、全文の手がかりで計算し直していた）。語の軸には全文を渡す。
            from ..config import AgentConfig

            q_text = query[: AgentConfig().completion_content_max]
            q_vec = _coerce_to_embedding_dim(
                np.array(self._embedder.encode_query([q_text])[0], dtype=np.float32)
            )
            situated_q = _situated_vector(q_vec, self._situated._embedding_mu())
            q_sql = vec_to_sql(situated_q.tolist())
            # 2 つめの頭 Ruri の問い（記-y）。平均は引かない。数値にできない・Ruri が無いなら None＝休みで、
            # いままでどおり bge-m3 だけで想起する。
            _ruri = getattr(self, "_ruri", None)
            _rq = _ruri.encode_query([q_text]) if _ruri is not None else None
            ruri_q_sql = vec_to_sql(_rq[0]) if _rq else None

            _cfg = MemoryConfig()
            # 呼び出し側が trigger 別の採用値を渡してくる。渡さない経路（連想想起など）は
            # 基底のプロファイルで採点する（挙動不変）。
            _w = weights or RecallWeights(
                _cfg.recall_w_r,
                _cfg.recall_w_t,
                _cfg.recall_w_e,
                _cfg.recall_w_g,
                _cfg.recall_w_p,
            )
            # open な記録（この求めのために書いた、まだ決着していない O）。活性に下限を
            # 課して W へ浮かせる。集合にするのは行ごとに引くため。
            _open = set(open_ids or ())
            # 一次絞り件数 N（軸あたり・Config `recall_primary_n`）。各軸はここで N 件集め、
            # 採点して上位 n 件（正本の W 載せ上限 K）へ絞る。N は再スコア用でフルLLM へは
            # 渡らないので、トークン量とは無関係に広く取れる（`課題5_パラメータ仮案` §93）。
            # 床（min_score）の有無で N を変えない。床は採点後に効く別の決定である。
            fetch_n = _cfg.recall_primary_n
            # 何人かの面を引くとき（記-ao）、2 人ともに関わる記録は面の数だけ返る。軸ごとに、いちばん上の 1 行だけを
            # 残す（残さないと、その記録だけ順位の加点が人数ぶん付く）。件数が減らないよう、人数ぶん多く引いて N 件に切る。
            _others = self._others
            axis_n = fetch_n * (1 + len(_others))

            def _axis(rows: "list[dict]") -> "list[dict]":
                if not _others:
                    return rows
                return _once_each(rows, viewpoint_of(self._person_id))[:fetch_n]

            speaker_rows = _axis(
                self._observations.by_vector(q_sql, axis_n, exclude_ids=exclude_ids)
            )

            # 候補の obs_id → 行（列は obs レベルなのでどの視点由来でも同じ）。
            row_by_id: dict[str, dict] = {r["id"]: r for r in speaker_rows}
            # 軸ごとの順位（記-k）。**重複を畳まずに持つ**——union は obs で畳むので、
            # どの軸で何位だったかは `setdefault` の時点で消える。採点の後で底上げに使う。
            rank_by_id: dict[str, list[int]] = {}

            def _mark(axis_rows: "list[dict]") -> None:
                """その軸での順位（1 から）を積む。すでに union にある行にも積む。"""
                for _i, _r in enumerate(axis_rows, start=1):
                    rank_by_id.setdefault(_r["id"], []).append(_i)

            _mark(speaker_rows)
            # r（関連）の素点＝話者視点 situated コサイン。話者候補はそのまま持っている。
            cos_by_id: dict[str, float] = {r["id"]: float(r["score"]) for r in speaker_rows}

            # 新しさ軸の一次絞り（[D-想起合成] の多軸 union）。関連軸だけで候補を作ると、
            # 話題が近くない限り直近の記録が候補にすら入らず、t 軸は並べ替えにしか
            # 効かない。直前の会話を「思い出せない」のはこれが理由だった（実機で観測）。
            # w_t=0 のプロファイルではこの軸を集めない（設計どおり重み>0 の軸だけ union）。
            # 時間軸の一次絞り。基準時刻からの隔たりで取る（既定の基準は「いま」）。
            # 幅の指定があるときは、書かれた時刻と使った時刻の両方で探す。
            ref_epoch = time_ref if time_ref is not None else datetime.now(timezone.utc).timestamp()
            if _cfg.recall_w_t > 0.0:
                time_rows = _axis(
                    self._observations.by_time(ref_epoch, axis_n, exclude_ids=exclude_ids)
                )
                _mark(time_rows)
                for r in time_rows:
                    row_by_id.setdefault(r["id"], r)

            # いまの求めの生きている版は、どの軸にも拾われなくても候補に入れる（出-es）。席の予約（`_seat_open_records`）は
            # 候補に無いものを載せられない。調停が基準時刻を過去へ移すと、時間の軸はその頃を集め、書いたばかりの版は
            # 言葉が似ていない限り候補から外れ、調べた結果ごと W から落ちていた。足すのは版（向き「求め」・親はいまの求め）
            # だけで、求めの言葉と見た印は足さない（言葉は直近と窓の会話に載り、見た印まで足すと、頼まれた頃の記録の席を
            # 開いた記録が埋める）。軸ではないので順位の加点はしない。
            _missing = [i for i in _open if i not in row_by_id and i not in set(exclude_ids or ())]
            for r in self._observations.by_ids(_missing):
                if r.get("direction") == "求め" and r.get("parent_id"):
                    row_by_id.setdefault(r["id"], r)

            # 顔ぶれ相関 p（第5軸・役割2）の候補集合拡張（slice-2）。顔ぶれの他者 q 視点でも
            # 候補を取って union し、話者の問いと無関係でも顔ぶれの他者に結びつく記憶を W に上げる。
            # トグルで slice-1（話者候補の再採点のみ）へ退避できる。
            if present_others and _cfg.recall_presence_expand:
                mu = self._situated._embedding_mu()
                # クエリのベクトルは人に依らない（045）ので一度だけ作る。
                sit_q_sql = vec_to_sql(_situated_vector(q_vec, mu).tolist())
                for q in present_others:
                    other_rows = _axis(
                        self._observations.by_vector(sit_q_sql, axis_n, exclude_ids=exclude_ids)
                    )
                    _mark(other_rows)  # 顔ぶれの人ごとに 1 本の軸として数える
                    for r in other_rows:
                        row_by_id.setdefault(r["id"], r)  # 新規候補だけ足す
                # 顔ぶれの他者由来で話者候補に無い記憶へ、話者視点の r を補って公平に採点する。
                extra = [oid for oid in row_by_id if oid not in cos_by_id]
                if extra:
                    cos_by_id.update(
                        self._observations.situated_cosines(
                            q_sql, extra, [viewpoint_of(self._person_id), *self._others]
                        )
                    )

            # 感情軸の一次絞り。出発点は**そのターンの気分**で、気分が動けば候補も変わる。
            # 距離はロジット空間の L2（√λ 畳み込み済み）＝採点の D と同じもの。
            if _cfg.recall_w_e > 0.0 and mood_pad is not None:
                from ..emotion_pad import pad_to_search_vector

                mood_vec = "[" + ",".join(f"{v:.6f}" for v in pad_to_search_vector(mood_pad)) + "]"
                emotion_rows = _axis(
                    self._observations.by_emotion(mood_vec, axis_n, exclude_ids=exclude_ids)
                )
                _mark(emotion_rows)
                for r in emotion_rows:
                    row_by_id.setdefault(r["id"], r)

            # 語の軸（記-k）。**埋め込みは文全体の似かたを見る**ので、問いの形（「覚えてる？」）に
            # 引かれ、中身の語（本・キャンプ）では引けない。ありふれすぎる語は証拠にならないので
            # 落とす（母数の割合で見る）。語が残らなければこの軸は引かない。
            raw_words = pick_words(query)
            if raw_words:
                _counts, _total = self._observations.word_counts(raw_words)
                words = drop_common(raw_words, _counts, _total)
                if words:
                    word_rows = _axis(
                        self._observations.by_words(words, axis_n, exclude_ids=exclude_ids)
                    )
                    _mark(word_rows)
                    for r in word_rows:
                        row_by_id.setdefault(r["id"], r)
                    logger.debug("語の軸：%s → 候補 %d 件", words, len(word_rows))

            # Ruri の軸（記-y）。**ほかの軸の後に足す**——すでに拾われた記録の行（代表の面）は置き換えない。
            # bge-m3 の軸と同じ扱い（視点の面がある・隠されていない記録）。順位の加点は鍵の文の軸と 1 本にまとめて下で付ける。
            # 行の `score` は Ruri の近さなので `cos_by_id` には入れない——Ruri だけで拾った記録の bge-m3 の
            # 近さは、下の「関連軸以外から入った候補」の補いが埋める。
            ruri_rows: "list[dict]" = []
            if ruri_q_sql is not None:
                ruri_rows = self._observations.by_ruri(
                    ruri_q_sql, q_sql, _cfg.ruri_primary_n, exclude_ids=exclude_ids
                )
                for r in ruri_rows:
                    row_by_id.setdefault(r["id"], r)

            # 鍵の文の軸（記-ad）。記録から抜いた事実を問いの形に書き直した文と、問いの Ruri の近さで拾う。
            # Ruri の軸の後に候補を足す。**順位は Ruri の軸と 1 本にまとめて付ける**——記録ごとに本文と鍵の文の
            # 近いほうで並べ、上位 `ruri_primary_n` 件に 1 回だけ加点する。2 本の軸として別々に加点すると、両方で
            # 上位の記録が二重に持ち上がり、新しさと気分の軸より勝つ（課題8 記-ad の測り直し、2026-11-21）。
            key_rows: "list[dict]" = []
            if ruri_q_sql is not None:
                key_rows = self._observations.by_fact_keys(
                    ruri_q_sql, q_sql, _cfg.fact_keys_primary_n, exclude_ids=exclude_ids
                )
                for r in key_rows:
                    row_by_id.setdefault(r["id"], r)
            # 加点するのは 1 本に並べた上位 `ruri_primary_n` 件（測った形）。`fact_keys_primary_n` は候補に足す件数で、
            # 加点の件数ではない。本文だけで拾った記録も、鍵の文の行に押されて加点の外に出ることがある（測った形のまま）。
            _mark(_nearest_first(ruri_rows, key_rows, n=_cfg.ruri_primary_n))

            # 関連軸以外から入った候補には score 列が無いので、話者視点の r を補って
            # 公平に採点する（顔ぶれ相関の拡張と同じやり方）。
            missing = [oid for oid in row_by_id if oid not in cos_by_id]
            if missing:
                cos_by_id.update(
                    self._observations.situated_cosines(
                        q_sql, missing, [viewpoint_of(self._person_id), *self._others]
                    )
                )

            # p は union 全体に対して計算。顔ぶれの他者ゼロなら空＝各行 p=None で項落ち（不変）。
            p_by_id: dict[str, float] = {}
            if present_others:
                p_by_id = self._presence_correlation(
                    q_vec,
                    list(row_by_id),
                    present_others,
                    c_lo=_cfg.recall_c_lo,
                    c_hi=_cfg.recall_c_hi,
                )

            # 候補全部の Ruri の近さ（どの軸から入った記録にも付ける）。数値の無い記録は bge-m3 だけで採点する。
            ruri_cos: dict[str, float] = (
                self._observations.ruri_cosines(ruri_q_sql, list(row_by_id))
                if ruri_q_sql is not None
                else {}
            )
            # 候補があるのに Ruri の近さが 1 つも取れなければ、Ruri は効いていない（DB から引けない等）。
            # ログで「Ruri 0」（動いて負けた）と取り違えないよう、休みとして扱う。
            # 鍵の文の近さを Ruri の頭に入れる（記-ad）：記録の Ruri の近さは、本文と鍵の文のうち近いほう。
            # 鍵の文は Ruri で作った点なので、本文の Ruri の近さと同じ目盛りで比べられる。
            # 鍵の軸で拾った記録の近さはその行の score にあるので、残りの候補だけを読む。
            if ruri_q_sql is not None:
                key_cos = {r["id"]: float(r["score"]) for r in key_rows}
                key_cos.update(
                    self._observations.fact_key_cosines(
                        ruri_q_sql, [oid for oid in row_by_id if oid not in key_cos]
                    )
                )
                for oid, c in key_cos.items():
                    if c > ruri_cos.get(oid, -1.0):
                        ruri_cos[oid] = c
            # 鍵の文の近さを入れたあとで見る：本文の Ruri が引けなくても、鍵の文の近さで Ruri の頭は動く。
            ruri_resting = ruri_q_sql is None or (bool(row_by_id) and not ruri_cos)

            rows = list(row_by_id.values())
            if rows:
                if pick is not None:
                    _w, _half = pick()
                    if time_span_days is None:
                        time_span_days = _half
                results = []
                breakdowns: dict[Any, _ScoreParts] = {}
                lift_by_id: dict[str, float] = {}
                for row in rows:
                    cosine = cos_by_id.get(row["id"], 0.0)
                    parts = _score_breakdown(
                        cosine,
                        row["timestamp"],
                        row["last_recalled_at"],
                        float(row["groundedness_g0"]),
                        int(row["groundedness_n"]),
                        # PAD は未測定でありうる（050）。**測れていない記録に感情の
                        # 一致を問わない**——`obs_pad=None` で e 軸が外れ、残りの軸で
                        # 採点される（`_score_breakdown` は e が無い場合を扱える）。
                        obs_pad=_obs_pad_of(row),
                        mood_pad=mood_pad,
                        half_life_days=(
                            time_span_days
                            if time_span_days is not None
                            else _cfg.recall_half_life_days
                        ),
                        reference_epoch=ref_epoch,
                        floor=_cfg.recall_time_floor,
                        c_lo=_cfg.recall_c_lo,
                        c_hi=_cfg.recall_c_hi,
                        w_r=_w.w_r,
                        w_t=_w.w_t,
                        w_e=_w.w_e,
                        w_g=_w.w_g,
                        w_p=_w.w_p,
                        p=p_by_id.get(row["id"]),
                        sigma=_cfg.recall_emotion_sigma,
                        g_floor=(_cfg.recall_g_open if row["id"] in _open else 0.0),
                        ruri_cosine=ruri_cos.get(row["id"]),
                        ruri_c_lo=_cfg.ruri_c_lo,
                        ruri_c_hi=_cfg.ruri_c_hi,
                    )
                    # 軸ごとの順位による底上げ（記-k）。いくつもの軸で上位に来た記録ほど
                    # きつく持ち上がる。適合度の目盛りは残るので、5 軸の効きは変わらない。
                    # **1.0 で頭打ちにする**——軸の本数は顔ぶれの人数で増えるので底上げに
                    # 固定の上限が無く、そのまま足すと適合度が 0〜1 に収まらなくなる
                    # （本人の決定・2026-09-21）。頭打ちが効くのは類似がほぼ 1.0 の記録
                    # だけで（実機の最大は 0.389）、並びは変わらない。
                    lift = rank_boost(rank_by_id.get(row["id"], ()))
                    final = min(1.0, parts.fit + lift)
                    lift_by_id[row["id"]] = lift
                    # 合成スコアの soft 床。生コサインではなく最終スコアで絞る。
                    # **open な記録は床の対象外。** この求めのために書いたものは、手がかりと似て
                    # いなくても載せる（実機で見た印が fit=0.010 で床 0.05 に落ち、席に着く前に消えた）。
                    if min_score > 0.0 and final < min_score and row["id"] not in _open:
                        continue
                    # 採点の鍵は**面**（案3）。同じ出来事の別の面は別の候補なので、
                    # 出来事の id を鍵にすると後から来た面が前の面の内訳を消す。
                    _facet = row.get("facet_id") or row["id"]
                    breakdowns[_facet] = parts
                    results.append(
                        {
                            "memory_id": row["id"],
                            "facet_id": _facet,
                            "person_id": row.get("person_id", ""),
                            "relation_key": row.get("relation_key", ""),
                            "timestamp": row["timestamp"],
                            "summary": row["content"],
                            "groundedness_g0": row.get("groundedness_g0", 1.0),
                            "groundedness_n": row.get("groundedness_n", 0),
                            "last_recalled_at": row.get("last_recalled_at"),
                            "date": _ts_to_date(row["timestamp"]),
                            "time": _ts_to_time(row["timestamp"]),
                            "direction": row["direction"],
                            "emotion": row["emotion"],
                            "image_path": row["image_path"],
                            # 版の親（起点）。直近の枠に載ったやりとりの最終版を、思い出したことの列から外すのに使う（記-t）。
                            "parent_id": row.get("parent_id"),
                            "fit": final,
                            "confidence": max(0.0, min(1.0, (cosine + 1.0) / 2.0)),
                            "retrieval_method": "semantic",
                            # mood nudge（mood-c）の入力用に PAD と根づきの重みを露出。追加のみで挙動不変。
                            # **ここには a_open の下限を掛けない（意図的）。** この値は
                            # `compute_n_pad` で N_PAD の加重平均の**重み**になる。実測の
                            # 根づきは 0.057 程度（根拠台帳）で、open な記録を 1.0 で
                            # 入れると調査中の mood をトリガ O がほぼ独占し、人の問い1件の
                            # PAD が気分を決めてしまう。下限は「W から落とさない」ための
                            # ものなので、採点に使う a にだけ効かせる。
                            # 未測定なら載せない（050）。載せる側で中立に潰すと、mood nudge が
                            # 「測っていない中立」に引かれる。
                            "emotion_pad": _mood_pad_of(row),
                            "groundedness": _derive_groundedness(
                                float(row["groundedness_g0"]),
                                int(row["groundedness_n"]),
                            ),
                        }
                    )
                # 一次絞りで集めた N 件から、上位 n 件（正本の W 載せ上限 K）へ絞る。
                # **open な記録は席を予約する**——採点では負けても、この求めのために
                # 書いたものは必ず載せる。
                results = _seat_open_records(results, open_ids=_open, n=n)

                # どちらの頭が選んだか（記-y・本人の決定）。本番（info）で毎回見えるよう、件数だけを 1 行で出す。
                # 記憶の中身は出さない。1 件ずつの頭と 2 つの値は下の debug の内訳にある。
                _top = [breakdowns[item["facet_id"]].head for item in results[:10]]
                logger.info(
                    "想起 上位 %d 件の頭：bge-m3 %d%s",
                    len(_top),
                    _top.count("bge-m3"),
                    "（Ruri 休み）" if ruri_resting else f"・Ruri {_top.count('Ruri')}",
                )

                # 想起順の内訳。実機確認で「なぜこの順なのか」を後から再構成する
                # ために出す。記憶内容を含むうえ想起のたびに走るので debug 限定。
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "recall score: query=%r person=%s mood=%s 候補%d件",
                        query[:60],
                        self._person_id,
                        "なし" if mood_pad is None else "(%.2f,%.2f,%.2f,%.2f)" % mood_pad,
                        len(results),
                    )
                    for rank, item in enumerate(results[:10], start=1):
                        b = breakdowns[item["facet_id"]]
                        logger.debug(
                            "  #%d recall score=%.4f r=%.3f 頭=%s r_ruri=%s t=%.3f a=%.3f e=%s"
                            " | %s | %s | %s",
                            rank,
                            item["fit"],
                            b.r,
                            b.head,
                            "なし" if b.r_ruri is None else "%.3f" % b.r_ruri,
                            b.t,
                            b.g,
                            "なし" if b.e is None else "%.3f" % b.e,
                            _ts_to_date(item["timestamp"]),
                            item.get("relation_key", ""),
                            str(item["summary"])[:50],
                        )

                # 拡散想起（[D-WR拡散想起]・4a）：(A)共起＋(B)主体で W を再帰的に広げ、
                # g0=0（適合度も根づきも 0）で末尾へ足す（top-n の後）。
                if _cfg.diffuse_recall and results:
                    results.extend(
                        self._diffuse_extend(
                            results, _cfg, seed_vec=q_vec, present_others=present_others
                        )
                    )

                # **思い出した時を記録する**（記-a-ろ-い・2026-09-14）。一次想起・関連想起の
                # どちらで載ったものも、この面の `last_recalled_at` を今にする。採点の t の
                # 起点は作られた日（`timestamp`）だけなので、ここを更新しても一度上がった記録が
                # 自分を押し上げる循環は起きない（かつて起点を兼ねていた頃は 47 日前の挨拶が
                # t=1.000 で居座った）。`last_recalled_at` は関連想起の並び（思い出していない順）
                # にだけ効く。
                self._observations.touch_recalled([str(r.get("memory_id", "")) for r in results])

                return results

            # Fallback: plain keyword search when no situated vectors exist yet.
            # Skip when min_score > 0.0: keyword results have no cosine score so
            # the threshold cannot be enforced — return empty instead.
            if min_score > 0.0:
                return []
            return self._observations.keyword_fallback(query, n)
        except (TypeError, AttributeError, NameError):
            # コードの誤り（署名不一致・属性ミスなど）は degrade しない。`[]` に化けると
            # 「想起0件」に見えて原因が隠れる（by_vector に引数を足したとき、顔ぶれ相関の
            # テストが別の顔で落ちた）。呼び出し側まで伝播させて即座に表面化させる。
            logger.exception("recall failed (コードの誤り)")
            raise
        except Exception:
            # 運用上の失敗（DB 障害・埋め込み生成の失敗など）はトレース付きで loud に残しつつ
            # degrade する（hot path・会話は落とさない）。keyword_fallback へは流さない
            # （失敗を静かなテキスト検索で masking しない・棚卸し A1）。
            logger.exception("recall failed")
            return []

    async def recall_async(self, *a, **kw):
        return await asyncio.to_thread(self.recall, *a, **kw)

    # ── Format helpers (unchanged from original) ───────────────────────────

    def person_names(self, person_ids: "Sequence[str]") -> "dict[str, str]":
        """人の id → 呼び方の先頭（`voices_of` と同じ割り方）。登録の無い id は入らない（名前を捏造しない）。"""
        wanted = set(person_ids)
        if not wanted:
            return {}
        return {pid: _first_alias(d) for pid, d in self._displays().items() if pid in wanted}

    def _displays(self) -> "dict[str, str]":
        """人の id → 呼び方の一覧（表示名があればそれ）。名前の割り方はここと `_first_alias` の 2 つだけ。"""
        return {str(p["id"]): str(p.get("display_name") or p["name"]) for p in self.list_persons()}

    def voices_of(self, obs_ids: "list[str]") -> "dict[str, tuple[str, list[str]]]":
        """その記録たちの**主体と相手**を `obs_id → (誰がやったか, [誰へ…])` で返す。

        主体は `actor` の面（パジュ自身は印 `AGENT_SELF_ID`）、相手は `present` の面（そばに居た人）
        から自分を除いたもの。**一度に返すのは、W の 1 行が両方を要るからである**——別々の
        面にすると口が 2 つになり、問い合わせも 2 回になる（出-ak・2026-09-23）。

        面が立っていない記録は**入らない**（呼び手は主体も相手も言わない）。相手が分からない
        記録は、相手の並びが空で返る。

        名前は**呼び方の先頭**（`get_person_name` と同じ割り方）。一覧のまま渡すと W の行が
        `わたし（パパ、いちろう、いっちゃんさんへ）：` になる。
        """

        actors = self._situated.actors_of(obs_ids)
        if not actors:
            return {}
        present = self._situated.present_of(obs_ids)
        names = self._displays()
        out: dict[str, tuple[str, list[str]]] = {}
        for obs_id, pid in actors.items():
            if pid == AGENT_SELF_ID:
                # 名前ではなく印で返す（記-x）。名前は印字する側が `me_name` で書き、相手の判定は印で見る。
                who = AGENT_SELF_ID
            elif pid in names:
                who = _first_alias(names[pid])  # 相手と同じ割り方（出-es 第 12 段）
            else:
                continue
            heard = [
                _first_alias(names[q])
                for q in present.get(obs_id, [])
                if q != AGENT_SELF_ID and q in names
            ]
            out[obs_id] = (who, heard)
        return out

    def format_for_context(self, memories: list[dict]) -> str:
        if not memories:
            return ""
        from ..core import fact_replace
        from ..store.clock import local_tz

        lines = ["[過去の記憶（証拠つき）: conf<0.55 は不確か]:"]
        # 置き換えられた事実には期間を添える（記-ah 段 3・W と同じ注記）。読めなければ添えない。
        ids = [str(m.get("memory_id", "")) for m in memories if m.get("memory_id")]
        replaced: dict = {}
        try:
            replaced = self.replacements_of(ids) if ids else {}
        except Exception:  # noqa: BLE001
            logger.warning("事実の置き換えを読めなかった（期間を添えずに返す）", exc_info=True)
        for m in memories:
            fit_s = f" (適合度:{m['fit']:.2f})" if "fit" in m else ""
            conf = float(m.get("confidence", 0.0))
            conf_s = f" conf:{conf:.2f}"
            low = " low-confidence" if conf < 0.55 else ""
            emo = f" [{m['emotion']}]" if m.get("emotion") and m["emotion"] != "neutral" else ""
            # 12桁（ハイフンを除いた16進）。8桁だと記録が10万件規模でほぼ確実に衝突する。
            # 照合は呼び出し側が対応表で行うので、写し間違いは一致せず件数のずれに出る。
            sid = str(m.get("memory_id", "")).replace("-", "")[:12] or "?"
            subject = subject_line(str(m.get("direction", "")), m.get("actor_name"))
            lines.append(
                f"- {m.get('date', '?')} {m.get('time', '?')} id:{sid}{fit_s}{conf_s}{low}"
                f" {subject}{emo}: {m['summary'][:120]}"
                + fact_replace.note(replaced.get(str(m.get("memory_id", "")), []), local_tz())
            )
        return "\n".join(lines)


# ── MemoryTool ─────────────────────────────────────────────────────────────


class MemoryTool:
    """Agent-callable memory tools, routed through PersonMemoryManager."""

    def __init__(self, manager: "PersonMemoryManager") -> None:
        self._manager = manager

    @property
    def _write_store(self) -> ObservationMemory:
        # 話者未解決（声/カメラ/明示のどれも無い＝単独テキスト等）でも書けるよう、
        # 既定話者 DEFAULT_PERSON_ID の記憶へフォールバックする（優先度の floor）。
        # 自動ターン永続化の _active_memory と同じく、書き込みは常に person へ帰属させる。
        return self._manager.get_speaker_memory() or self._manager.get_memory_for(DEFAULT_PERSON_ID)

    @property
    def _agent_store(self) -> ObservationMemory:
        return self._manager.get_agent_memory()

    def get_tool_definitions(self) -> list[dict]:
        return [
            {
                "name": "recall",
                "description": "長期記憶を検索する。その場にいる全員の記憶を横断して探す。",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "n": {"type": "integer"},
                    },
                    "required": ["query"],
                },
            },
        ]

    async def call(
        self,
        tool_name: str,
        tool_input: dict,
        *,
        exclude_ids: list[str] | None = None,
        people: "list[str] | None" = None,
    ) -> tuple[str, str | None]:
        """`exclude_ids` は内部呼び出し用。自分が出した検索が自分自身を拾うのを防ぐ。

        `people` は記憶を引く人（人物 id）。無ければ家のそばに居る人（顔ぶれ）。端末の求めは端末の話者だけを渡す
        （家のそばに居る人は、端末の会話の相手ではない・端-b 段 1-ろ-3）。
        """
        if tool_name == "recall":
            return await self._recall(tool_input, exclude_ids=exclude_ids, people=people)
        return f"Unknown memory tool: {tool_name}", None

    async def _recall(
        self,
        inp: dict,
        *,
        exclude_ids: list[str] | None = None,
        people: "list[str] | None" = None,
    ) -> tuple[str, None]:
        query = inp["query"]
        n = int(inp.get("n", MemoryConfig().recall_k))
        all_results: list[dict] = []

        # agent self
        agent_mem = self._agent_store
        for m in await agent_mem.recall_async(query, n=n, exclude_ids=exclude_ids):
            m["_from"] = "自分"
            all_results.append(m)

        # all present persons（端末の求めは端末の話者）
        spaces = (
            self._manager.get_all_present_memories()
            if people is None
            else [(pid, self._manager.get_memory_for(pid)) for pid in people]
        )
        for pid, mem in spaces:
            name = self._manager.get_person_name(pid)
            for m in await mem.recall_async(query, n=n, exclude_ids=exclude_ids):
                m["_from"] = name
                if (
                    m.get("relation_key") == "about"
                ):  # この人の空間の about の面は、この人のこと（記-ae）
                    m["summary"] = name_about(str(m.get("summary", "")), name)
                all_results.append(m)

        all_results.sort(key=lambda x: x.get("fit", 0.0), reverse=True)
        top = all_results[:n]

        if not top:
            return "関連する記憶はありません。", None

        # 時刻のあとに、いまからの距離を添える（出-ds）。主LLM が、いつのことかを日時からの引き算に頼らずに読めるように。
        # 記憶（O）に書く文（版の文と最終版の経緯は `workspace.lookup_lines`、窓の会話の「調べた」の行は `_intake`）では、
        # この距離を外す（`workspace.strip_ago`）。
        now = clock.now_utc()
        lines = []
        for m in top:
            s = f" ({m['fit']:.2f})" if "fit" in m else ""
            ago = clock.since(m.get("timestamp"), now)
            lines.append(
                f"[{m.get('_from', '?')}] {m['date']} {m['time']}{ago}{s} [{m['emotion']}]: {m['summary'][:130]}"
            )
        return "\n".join(lines), None
