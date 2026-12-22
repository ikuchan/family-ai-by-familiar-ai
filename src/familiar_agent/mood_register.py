"""PAD (Pleasure/Pain, Arousal, Dominance) mood register.

Holds mood M as four independent axes (p, pn, a, dom), each decaying
toward its own rest value (REST_PAD) with a half-life of
HALF_LIFE_SECONDS=600s, persisted under agent_state key "mood_pad".

The rest point differs per axis. P (pleasure) and Pn (displeasure) are
one-sided amounts, so with nothing happening they fall back to "none"
(0.10). A (arousal) and Dom (dominance) run between two opposite poles,
so their calm point is the midpoint 0.50.

Unlike time_decay.DecayState (which decays a value toward a floor), an
axis below its rest value rises back toward it.

This is a thin vertical slice (Phase 1 B-1): the register, its decay
function, and its persistence exist here but are not wired to anything —
not to agent.py's `_mood`/`_decayed_mood`, not to mental_state.py's
AffectiveState, and not to the emotion->PAD mapping phi (deferred to
issue #11k). Connecting it to those is later work.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .core.inner_state import UsualRange

logger = logging.getLogger(__name__)

# 何も起きていないときに気分が戻る先。**軸ごとに違う**（案A・2026-09-04）。
# 快と不快は片側の量なので、何も起きなければ「無い」へ戻る。高ぶりと支配は
# 両極の軸なので中点 0.5 が平静である。実体は下の `REST_PAD`（MoodPAD が
# まだ定義されていないので、既定値はここの2定数から書く）。
REST_P = 0.10
REST_MID = 0.5
HALF_LIFE_SECONDS = 600.0
MOOD_STATE_KEY = "mood_pad"


@dataclass(frozen=True)
class MoodPAD:
    p: float = REST_P
    pn: float = REST_P
    a: float = REST_MID
    dom: float = REST_MID

    def clipped(self) -> "MoodPAD":
        return replace(
            self,
            p=max(0.0, min(1.0, self.p)),
            pn=max(0.0, min(1.0, self.pn)),
            a=max(0.0, min(1.0, self.a)),
            dom=max(0.0, min(1.0, self.dom)),
        )

    def to_json_dict(self) -> dict:
        return {"p": self.p, "pn": self.pn, "a": self.a, "dom": self.dom}

    @classmethod
    def from_json_dict(cls, data: dict) -> "MoodPAD":
        return cls(
            p=data.get("p", REST_P),
            pn=data.get("pn", REST_P),
            a=data.get("a", REST_MID),
            dom=data.get("dom", REST_MID),
        )


#: 何も起きていないときの気分。軸ごとの戻り先である（案A）。
REST_PAD = MoodPAD()


def decay_to_rest(
    mood: MoodPAD,
    elapsed_seconds: float,
    *,
    rest: MoodPAD = REST_PAD,
    half_life: float = HALF_LIFE_SECONDS,
) -> MoodPAD:
    """各軸を自分の戻り先へ、`half_life` 秒ごとに距離を半分にして近づける。

    戻り先は軸ごとに違う（案A）。単一の値で4軸を戻すと、快と不快が
    「中程度ある」状態へ居座り、`nostalgic` に近い位置が平静になってしまう。
    """
    factor = 2.0 ** (-max(0.0, elapsed_seconds) / half_life)
    return MoodPAD(
        p=rest.p + (mood.p - rest.p) * factor,
        pn=rest.pn + (mood.pn - rest.pn) * factor,
        a=rest.a + (mood.a - rest.a) * factor,
        dom=rest.dom + (mood.dom - rest.dom) * factor,
    ).clipped()


def load_mood(conn) -> MoodPAD:
    with conn.cursor() as cur:
        cur.execute("SELECT value_json FROM agent_state WHERE state_key = %s", (MOOD_STATE_KEY,))
        row = cur.fetchone()
    if not row:
        return MoodPAD()
    return MoodPAD.from_json_dict(json.loads(row[0]))


# 自己認識 MI を Nudge に含むときの既定重み（Config `self_mi_weight` の pure-function 既定）。
# 旧・根づき上限 C=2.0 の流用をやめ、支配しない薄い錨へ。実行時の値は
# nudge_current_mood が MemoryConfig から注入する。
SELF_KNOWLEDGE_MI_WEIGHT = 0.5

# 自己認識 MI の emotion（PAD）を持つ agent_state キー。既定は中立、REST が書き換える。
SELF_MI_STATE_KEY = "self_mi_emotion"


def compute_n_pad(
    items: "list[tuple[MoodPAD, float]]",
    *,
    self_pad: "MoodPAD | None" = None,
    self_weight: float = SELF_KNOWLEDGE_MI_WEIGHT,
    current: "MoodPAD | None" = None,
    current_share: float = 0.0,
) -> MoodPAD:
    """W の感情トーン N_PAD を根づき加重平均で作る（課題5）。

    `items`＝各 W MI の (PAD, 根づきの重み)。自己認識 MI（`self_pad`・重み
    `self_weight`）を常に足すので、W が空でも自己 MI emotion を返す（デフォルト感情）。
    `self_pad` 未指定は中立。N_PAD_x=(Σ a_i x_i + C·self_x)/(Σ a_i + C)（C＝self_weight）。

    `current`（その回の感情）は、高ぶりと掌握ではいままでどおり重み 1.0 の 1 件として平均に入る。快と不快では、
    寄せる先の取り分 s＝max(`current_share`, 重み 1.0 での取り分 1/(1+Σa_i+C)) を占める：
    X_N = s·X_cur + (1−s)·（記憶と自己認識の平均）（情-t・2026-11-24）。記憶が何件もあると重み 1.0 では薄まり、
    嬉しい話のあとでも気分がほとんど動かなかった。max なので、記憶が少ない回にいままでより弱まることはない。
    """
    if self_pad is None:
        self_pad = MoodPAD()
    total_w = self_weight
    sp = self_weight * self_pad.p
    spn = self_weight * self_pad.pn
    sa = self_weight * self_pad.a
    sdom = self_weight * self_pad.dom
    for pad, w in items:
        total_w += w
        sp += w * pad.p
        spn += w * pad.pn
        sa += w * pad.a
        sdom += w * pad.dom
    if current is None:
        return MoodPAD(sp / total_w, spn / total_w, sa / total_w, sdom / total_w).clipped()
    s = max(min(1.0, max(0.0, current_share)), 1.0 / (total_w + 1.0))
    return MoodPAD(
        s * current.p + (1 - s) * sp / total_w,
        s * current.pn + (1 - s) * spn / total_w,
        (sa + current.a) / (total_w + 1.0),
        (sdom + current.dom) / (total_w + 1.0),
    ).clipped()


def nudge_toward(mood: MoodPAD, n_pad: MoodPAD, *, risk: float = 0.0) -> MoodPAD:
    """W トーン N_PAD で mood を動かす（課題5・mood-a・未接続）。

    高ぶりが高いほど強く引かれる：A_M←max(A_M,A_N)／X_M←X_M+A_N(X_N−X_M)（X＝p,pn,dom）。
    push でなく漸近なので Dom の意味も壊れない。接続は mood-c。

    `risk`（自尊の段ごとの慎重さ・`expectation.RISK_AVERSION`・記-al 決定 90、91）：快を上げる引きを (1−risk) 倍、
    不快を上げる引きを (1+risk) 倍にする（不快は寄せる先を越えないよう 1 で止める）。下げる引き、高ぶり、掌握は変えない。
    risk 0 は今のパジュと同じ。
    """
    a_n = n_pad.a
    up_p = a_n * (1.0 - risk) if n_pad.p > mood.p else a_n
    up_pn = min(1.0, a_n * (1.0 + risk)) if n_pad.pn > mood.pn else a_n
    return MoodPAD(
        p=mood.p + up_p * (n_pad.p - mood.p),
        pn=mood.pn + up_pn * (n_pad.pn - mood.pn),
        a=max(mood.a, a_n),
        dom=mood.dom + a_n * (n_pad.dom - mood.dom),
    ).clipped()


def load_current_mood() -> MoodPAD:
    """自己接続で現在の mood を読む（W2b-2・読みだけ）。

    他状態モジュール（self_state 等）と同じく get_db() で接続し `load_mood` を呼ぶ。
    行が無ければ中立。mood の更新（nudge・save）は mood-c の `nudge_current_mood`。
    """
    from .db import get_db

    db = get_db()
    with db.lock:
        return load_mood(db.conn())


def _load_mood_with_updated_at(conn) -> "tuple[MoodPAD, datetime | None]":
    """mood と、その最終更新時刻（decay の経過起点）を読む（mood-c）。行が無ければ (中立, None)。"""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT value_json, updated_at FROM agent_state WHERE state_key = %s",
            (MOOD_STATE_KEY,),
        )
        row = cur.fetchone()
    if not row:
        return MoodPAD(), None
    updated = row[1]
    if isinstance(updated, str):
        updated = datetime.fromisoformat(updated)
    return MoodPAD.from_json_dict(json.loads(row[0])), updated


def load_self_mi_emotion(conn) -> MoodPAD:
    """自己認識 MI の emotion（PAD）を読む。未設定なら中立（REST が育てる対象）。"""
    with conn.cursor() as cur:
        cur.execute("SELECT value_json FROM agent_state WHERE state_key = %s", (SELF_MI_STATE_KEY,))
        row = cur.fetchone()
    if not row:
        return MoodPAD()
    return MoodPAD.from_json_dict(json.loads(row[0]))


def decay_and_nudge(
    mood: MoodPAD,
    elapsed_seconds: float,
    items: "list[tuple[MoodPAD, float]]",
    *,
    self_pad: "MoodPAD | None" = None,
    self_weight: float = SELF_KNOWLEDGE_MI_WEIGHT,
    current: "MoodPAD | None" = None,
    current_share: float = 0.0,
    risk: float = 0.0,
) -> MoodPAD:
    """mood を経過ぶん平静へ減衰させてから W トーン N_PAD へ nudge する（mood-c・純）。

    課題5：`decay_to_rest`（updated_at からの経過）→ `compute_n_pad`（W の PAD の
    根づき加重平均＋自己認識 MI）→ `nudge_toward`。`self_pad`/`self_weight` は
    自己認識 MI の emotion と重み（呼び出し側が store/Config から渡す）。
    """
    decayed = decay_to_rest(mood, elapsed_seconds)
    return nudge_toward(
        decayed,
        compute_n_pad(
            items,
            self_pad=self_pad,
            self_weight=self_weight,
            current=current,
            current_share=current_share,
        ),
        risk=risk,
    )


def nudge_current_mood(
    items: "list[tuple[MoodPAD, float]]", *, current: "MoodPAD | None" = None
) -> MoodPAD:
    """現 mood を読み、経過で減衰させ、W トーンで nudge して保存する（mood-c・接続）。

    経過秒＝now − updated_at（行が無ければ0）。評価器の後に、思い出した記憶（`items`）と、その回の感情
    （`current`・測れなければ None・情-t）から呼ぶ。自己認識 MI の emotion は store から、重みとその回の感情の
    取り分は Config から引く。新しい mood を返す。
    """
    from .config import MemoryConfig
    from .db import get_db

    from .core import expectation

    mem_cfg = MemoryConfig()
    self_weight = mem_cfg.self_mi_weight
    share = mem_cfg.turn_emotion_share
    band = expectation.esteem_band(load_current_esteem())  # ロックの外で読む
    # 慎重さは出来事のある回（思い出した記録かその回の感情がある）だけに効かせる。何も無い回の寄せる先は自己認識の点
    # （平静の側）なので、効かせると沈んだあとの戻りが遅くなる（決定 89「何も起きていない日はふだんどおり」・見直し）。
    risk = expectation.RISK_AVERSION[band] if (items or current is not None) else 0.0
    db = get_db()
    with db.lock:
        conn = db.conn()
        mood, updated_at = _load_mood_with_updated_at(conn)
        self_pad = load_self_mi_emotion(conn)
        if updated_at is not None:
            elapsed = (datetime.now(timezone.utc) - updated_at).total_seconds()
        else:
            elapsed = 0.0
        n_pad = compute_n_pad(
            items, self_pad=self_pad, self_weight=self_weight, current=current, current_share=share
        )
        new_mood = nudge_toward(decay_to_rest(mood, elapsed), n_pad, risk=risk)
        save_mood(conn, new_mood)
        conn.commit()
    # 観測（情-t・振れ幅を数える）：ターンごとの気分の移り変わりを 1 行で。INFO に残す（家は --debug なしで動かす
    # ので、DEBUG だと残らず、10/18 から振れ幅を数えられなかった）。1 回の返事につき 1 行。
    logger.info(
        "気分を動かした：(快,不快,高ぶり,支配)=(%.2f,%.2f,%.2f,%.2f)→(%.2f,%.2f,%.2f,%.2f) "
        "寄せる先=(%.2f,%.2f,%.2f,%.2f) 記録 %d 件 その回の感情 %s 前から %.0f 秒 自尊 %s",
        mood.p,
        mood.pn,
        mood.a,
        mood.dom,
        new_mood.p,
        new_mood.pn,
        new_mood.a,
        new_mood.dom,
        n_pad.p,
        n_pad.pn,
        n_pad.a,
        n_pad.dom,
        len(items),
        "あり" if current is not None else "なし",
        elapsed,
        band,
    )
    return new_mood


#: 自尊を読めない状態が続いているか。T が 0.5 秒ごとに読むので、警告は読めなくなった最初の 1 回だけにする。
_esteem_unreadable = False


def load_current_esteem() -> float:
    """自己接続で、いまの自尊の値を読むだけ（書かない・記-al 決定 153）。

    無い、読めない、値がおかしいときは上限（「高い」・今のパジュと同じ・決定 118）で続ける。自尊を書くのは休む
    （`loop/rest_gaps`）だけ。
    """
    global _esteem_unreadable
    from .core import expectation
    from .db import get_db

    try:
        db = get_db()
        with db.lock:
            conn = db.conn()
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT value_json FROM agent_state WHERE state_key = %s",
                    (expectation.ESTEEM_KEY,),
                )
                row = cur.fetchone()
        if not row:
            return expectation.ESTEEM_TOP
        raw = row[0] if isinstance(row, tuple) else row["value_json"]
        data = json.loads(raw) if isinstance(raw, str) else raw
        value = float(data["value"]) if isinstance(data, dict) else expectation.ESTEEM_TOP
        if value != value:  # NaN
            return expectation.ESTEEM_TOP
        _esteem_unreadable = False
        return min(expectation.ESTEEM_TOP, max(0.0, value))
    except Exception:  # noqa: BLE001  読めなければ今のパジュのまま
        if not _esteem_unreadable:
            logger.warning("自尊を読めなかったので、高いとして続ける", exc_info=True)
        _esteem_unreadable = True
        return expectation.ESTEEM_TOP


def save_mood(conn, mood: MoodPAD) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO agent_state (state_key, value_json, updated_at) VALUES (%s, %s, %s)"
            " ON CONFLICT (state_key) DO UPDATE SET value_json = EXCLUDED.value_json, updated_at = EXCLUDED.updated_at",
            (MOOD_STATE_KEY, json.dumps(mood.to_json_dict()), now),
        )


# 気分のふだんの幅（記-al 決定 128〜130、133）。REST が晩に計測ログの 1 週間ぶんから測り、測れたら置き直す。
# 測れない晩は置き直さないので、最後に測れた幅が残る。行が無ければ入れる時点の家の幅（`UsualRange()` の既定）。
USUAL_RANGE_KEY = "mood_usual_range"


def load_usual_range(conn) -> "UsualRange":
    from .core.inner_state import UsualRange

    with conn.cursor() as cur:
        cur.execute("SELECT value_json FROM agent_state WHERE state_key = %s", (USUAL_RANGE_KEY,))
        row = cur.fetchone()
    if not row:
        return UsualRange()
    try:
        return UsualRange.from_json_dict(json.loads(row[0]))
    except (KeyError, IndexError, TypeError, ValueError):
        logger.warning("気分のふだんの幅を読めなかったので、初めの幅を使う", exc_info=True)
        return UsualRange()


def save_usual_range(conn, usual: "UsualRange") -> None:
    now = datetime.now(timezone.utc).isoformat()
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO agent_state (state_key, value_json, updated_at) VALUES (%s, %s, %s)"
            " ON CONFLICT (state_key) DO UPDATE SET value_json = EXCLUDED.value_json, updated_at = EXCLUDED.updated_at",
            (USUAL_RANGE_KEY, json.dumps(usual.to_json_dict()), now),
        )


def load_current_usual_range() -> "UsualRange":
    """自己接続で、いまのふだんの幅を読む（`load_current_mood` と同じ形）。

    読み損ねたら初めの幅で続ける。気分の 1 行ごと落とすと、返事の回の文G も消える（見直しの指摘）。
    """
    from .core.inner_state import UsualRange
    from .db import get_db

    try:
        db = get_db()
        with db.lock:
            return load_usual_range(db.conn())
    except Exception:  # noqa: BLE001
        logger.warning("気分のふだんの幅を読めなかったので、初めの幅を使う", exc_info=True)
        return UsualRange()
