"""残高切れ（クレジット切れ）を見分ける（環-z・2026-10-05・`設計方針_クレジット切れの知らせ` v0.1）。純関数。

実機 2026-09-26、軽量LLM（Gemini）が 402「Your prepayment credits are depleted」を返し続けた。残高切れは待っても
戻らないので、一時的な失敗としてやり直さない（`backends/shared._is_transient_error`）。見分けは担い手ごとの返り方を
ここに並べる。Gemini 以外は文書の上の推測で、実際に切れたときのログで見直す。

- Gemini：402、または「credits are depleted」「prepayment credits」（実物で確認）。`RESOURCE_EXHAUSTED` は回数制限の
  429 にも使われるので、それだけでは残高切れとしない。
- Anthropic：「credit balance is too low」（400 の `invalid_request_error`）。
- OpenAI 系（GLM・Kimi を含む）：`insufficient_quota`・「insufficient balance」。
- Jev（TypeSafe AI）：402。
"""

from __future__ import annotations

import re

#: 担い手ごとの読み上げる名前（本人の決定・2026-10-05）。録音 `sounds/credit_<担い手>.wav` の文になる。
READINGS: "dict[str, str]" = {
    "anthropic": "クロード",
    "gemini": "ジェミニ",
    "openai": "チャットジーピーティー",
    "glm": "ジーエルエム",
    "kimi": "キミ",
    "jev": "ジェブ",
}


#: 利用額の上限を返すと分かっている担い手（上限の録音を作る相手・2026-12-21 実機で Anthropic）。
LIMITED: "tuple[str, ...]" = ("anthropic",)

#: 利用額の上限に届いたときの印の名前の末尾（`<担い手>_limit`・2026-12-21 本人の決定）。録音は `credit_<担い手>_limit.wav`。
LIMIT_SUFFIX = "_limit"


def sentence(name: str) -> str:
    """その担い手の残高切れ（`<担い手>_limit` なら利用額の上限）を知らせる一言（録音する文）。"""
    if name.endswith(LIMIT_SUFFIX):
        return f"{READINGS[name[: -len(LIMIT_SUFFIX)]]}の利用額が上限に届きました。"
    return f"{READINGS[name]}のクレジットが足りなくなりました。"


_MARKERS = (
    "credits are depleted",
    "prepayment credits",
    "credit balance is too low",
    "insufficient_quota",
    "insufficient balance",
    "balance is insufficient",
)


#: 利用額の上限に届いた返り（実機 2026-12-21：Anthropic の 400「You have reached your specified API usage limits.」）。
#: 本人が決めた上限なので、残高切れとは分けて知らせる。待っても（上限が戻る日まで）戻らない。ワークスペースに決めた上限は
#: 「specified workspace API usage limits」と、あいだに語が入る。あいだの語や「specified」の有無、単数の揺れによらず、
#: 「api usage limit(s)」だけで見る（3 回の見直しの指摘・2026-12-21。回数制限の 429 の文にはこの言葉が無い）。
_LIMIT = re.compile(r"api usage limits?")


def is_limit_reached(err: object) -> bool:
    """`err` が、利用額の上限（組織かワークスペース）に届いたことを表すか。"""
    return bool(_LIMIT.search(str(err).lower()))


def is_credit_exhausted(err: object) -> bool:
    """`err`（例外・状態の番号・文）が残高切れを表すか。"""
    if isinstance(err, int):
        return err == 402
    # 両方を見る（`code` が文や別の番号でも、`status_code` が 402 なら残高切れ・出-eo 第 12 段）。
    if 402 in (getattr(err, "code", None), getattr(err, "status_code", None)):
        return True
    text = str(err).lower()
    return any(m in text for m in _MARKERS)


# ── 専用の情動（知らせたい）の置き場（環-z 段 2）──────────────────────────────────────
#
# 担い手（anthropic・gemini・openai・glm・kimi・jev）→ 切れたと分かった時刻（ISO）。DB（`agent_state` の
# `credit_alerts`）に置き、再起動をまたいで残す。LLM の呼び出しのたびに読むので、プロセスの中に写しを持ち、
# 変わったときだけ書く。

import contextvars  # noqa: E402
import logging  # noqa: E402
import threading  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

from . import state_json  # noqa: E402

logger = logging.getLogger(__name__)

KEY = "credit_alerts"
_lock = threading.Lock()
_cache: "dict[str, str] | None" = None
#: いまの呼び出しの中で失敗を受け止めたか（`backends/shared.watch_credit` が見る）。
failed_in_call: "contextvars.ContextVar[bool]" = contextvars.ContextVar(
    "credit_failed_in_call", default=False
)


def forget_cache() -> None:
    """プロセスの写しを捨てる（次に DB から読み直す・試験と再起動の代わり）。"""
    global _cache
    with _lock:
        _cache = None


def _alerts() -> "dict[str, str]":
    global _cache
    if _cache is None:
        raw = state_json.read(KEY)
        _cache = dict(raw) if isinstance(raw, dict) else {}
    return _cache


def pending() -> "dict[str, str]":
    """いま立っている「知らせたい」（担い手 → 切れた時刻）。"""
    with _lock:
        return dict(_alerts())


def notice_key(name: str, err: object) -> "str | None":
    """担い手 `name` の失敗 `err` を知らせる印の名前（残高切れは `<担い手>`、上限は `<担い手>_limit`）。知らせない失敗は None。

    上限は残高切れと別の録音で知らせる（2026-12-21 本人の決定）。上限の録音が無い担い手（`LIMITED` の外）は、残高切れの
    録音で知らせる（黙らない・見直しの指摘）。録音は `sounds/credit_<印の名前>.wav`、文は `sentence(印の名前)`。
    """
    if not name:
        return None
    if is_credit_exhausted(err):
        return name
    if is_limit_reached(err):
        return name + LIMIT_SUFFIX if name in LIMITED else name
    return None


def note_failure(name: str, err: object) -> bool:
    """担い手 `name` の呼び出しが失敗した。残高切れなら「知らせたい」を立て、真を返す。"""
    failed_in_call.set(True)
    key = notice_key(name, err)
    if key is None:
        return False
    with _lock:
        alerts = _alerts()
        if key in alerts:
            return True
        alerts[key] = datetime.now(timezone.utc).isoformat()
        state_json.write(KEY, alerts)
    logger.warning("クレジット切れ：%s（知らせたいを立てた）", key)
    return True


def note_success(name: str) -> None:
    """担い手 `name` の呼び出しが通った。残高切れと上限の「知らせたい」が立っていれば消す（回復）。"""
    with _lock:
        alerts = _alerts()
        gone = [k for k in (name, name + LIMIT_SUFFIX) if k in alerts]
        if not gone:
            return
        for k in gone:
            del alerts[k]
        if alerts:
            state_json.write(KEY, alerts)
        else:
            state_json.clear(KEY)
    logger.info("クレジットが戻った：%s（知らせたいを消した）", name)
