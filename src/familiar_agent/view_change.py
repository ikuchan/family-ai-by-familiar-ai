"""見えが変わったかの足切りと、前と今の見比べ（知-i 段 2・`設計詳細_活性_O書込_知覚在席` §4）。

足切りは安く、見比べは高い。足切りが拾うのは、人が映っていない（枠が 0 個）・見えが落ち着いている
（移動平均からの隔たりが小さい）・前の見えから遠い・その定点をしばらく見比べていない回だけ。
物が変わったのか明るさだけなのかは、前（左）と今（右）を並べた 1 枚を見せて軽い視覚のモデルに聞く。

物が変わったら知らせ待ち（`agent_state` の `STATE_KEY`・定点ごとに新しいもの 1 つ）に置き（`note`）、人の言葉の求めの始めに
1 回だけ取り出して（`take`）、書き手と主LLM の [いま] に添える（`note_text`・段 2b）。言うかどうかは書き手が決める。
知らせ待ちはパジュの状態ではなく、見て気づいたことの記録なので、状態図には描かない（先回りの知らせと同じ）。DB の読み書きは
同期なので、呼び手が `asyncio.to_thread` で回す。読めなかったときは書かない（空として上書きしない）。
"""

from __future__ import annotations

import base64
import io
import json
import logging
import threading
from datetime import datetime, timedelta

from .core import state_json
from .store import clock
from .visual_norm import cosine_distance

logger = logging.getLogger(__name__)

KINDS = ("物", "明るさ", "なし")

_PROMPT = """\
同じカメラで同じ向きから撮った部屋の写真を、左右に並べてある。左が前、右が今。
人のことは考えない。置いてある物が増えた・減った・動いた・替わったかを見る。
明るさ・日の当たり方・照明の入り切り・画面の映りだけの違いは「明るさ」とする。
"what" は部屋の中のこととして書く（例：「台の上にあった黄色いケースが無くなった」「棚の上にコントローラーが置かれた」）。
左・右・写真・画像の言葉は使わない（家族に話す材料にする）。
出力は JSON だけ：{"kind": "物" | "明るさ" | "なし", "what": "物が変わったときだけ、何がどう変わったかを 1 文で"}
"""


def is_candidate(
    *,
    ref: list[float] | None,
    seen: list[float],
    surprise: float | None,
    boxes: int,
    checked_at: float | None,
    now: float,
    threshold: float,
    settled: float,
    cooldown_sec: float,
) -> bool:
    """見比べに回すか。前の見えが無い・枠がある・落ち着いていない・近い・最近見比べた、なら回さない。"""
    if ref is None or boxes > 0 or surprise is None or surprise > settled:
        return False
    if checked_at is not None and now - checked_at < cooldown_sec:
        return False
    return cosine_distance(ref, seen) >= threshold


_LONG_EDGE = 1024  # 並べる前に 1 枚ずつ長い辺をここまで縮める（送る量を抑える）


def side_by_side(before: bytes, after: bytes) -> str:
    """前（左）と今（右）を同じ高さで並べた JPEG を base64 で。重いので `compare` がループの外で呼ぶ。"""
    from PIL import Image

    a = Image.open(io.BytesIO(before)).convert("RGB")
    b = Image.open(io.BytesIO(after)).convert("RGB")
    a.thumbnail((_LONG_EDGE, _LONG_EDGE))
    b.thumbnail((_LONG_EDGE, _LONG_EDGE))
    h = min(a.height, b.height)
    a = a.resize((max(1, a.width * h // a.height), h))
    b = b.resize((max(1, b.width * h // b.height), h))
    out = Image.new("RGB", (a.width + b.width, h))
    out.paste(a, (0, 0))
    out.paste(b, (a.width, 0))
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def can_judge(backend) -> bool:
    """画像を見せて聞けるモデルか（CLI などの後ろ盾は画像を受けない）。"""
    return callable(getattr(backend, "complete_with_image", None))


async def compare(backend, before: bytes, after: bytes) -> tuple[str, str] | None:
    """前と今の画像（JPEG のバイト列）を並べて見比べる。並べられない（壊れた画像）ときも None。"""
    import asyncio

    try:
        image_b64 = await asyncio.to_thread(side_by_side, before, after)
    except Exception:  # noqa: BLE001
        logger.warning("見比べる画像を並べられなかった", exc_info=True)
        return None
    return await judge(backend, image_b64)


async def judge(backend, image_b64: str) -> tuple[str, str] | None:
    """並べた 1 枚を見せて、変わったものの種類と、物なら何が変わったかを返す。読めなければ None。"""
    try:
        raw = str(await backend.complete_with_image(_PROMPT, image_b64, max_tokens=300) or "")
    except Exception:  # noqa: BLE001
        logger.warning("見えの見比べを呼べなかった（前の見えは置き換えない）", exc_info=True)
        return None
    try:
        got = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
    except ValueError:
        logger.debug("見えの見比べの返りが JSON でない（%d 字）", len(raw))
        return None
    kind = str(got.get("kind", "")).strip()
    if kind not in KINDS:
        return None
    return kind, str(got.get("what", "")).strip() if kind == "物" else ""


# ── 物の変化を、次の話しかけで 1 回だけ渡す（知-i 段 2b）──────────────────────────────────────

STATE_KEY = "noticed_views"
_LOCK = (
    threading.Lock()
)  # 知らせ待ちを読んで書き直すところを順に回す（見比べの仕事と求めの始めが重なっても消さない）


def _items() -> "list[dict] | None":
    """知らせ待ちの項目。無ければ空、読めなければ None（呼び手は書かない）。"""
    ok, raw = state_json.read_checked(STATE_KEY)
    if not ok:
        return None
    return [x for x in raw if isinstance(x, dict)] if isinstance(raw, list) else []


def note(pose: str, what: str, *, now: datetime) -> bool:
    """物が変わった定点と、何が変わったかを知らせ待ちに置く。同じ定点の前のものは置き換える。置けたら True。"""
    with _LOCK:
        items = _items()
        if items is None:
            return False
        kept = [x for x in items if x.get("pose") != pose]
        return state_json.write(
            STATE_KEY, [*kept, {"pose": pose, "what": what, "at": now.isoformat()}]
        )


def take(*, now: datetime, max_hours: float) -> "list[tuple[str, str, datetime]]":
    """知らせ待ちを全部取り出して空にし、`max_hours` より新しいものを（定点, 何が, 見た時刻）で返す。

    渡したら、書き手が言っても言わなくても使い切り（1 回だけ触れる）。古いものは渡さずに捨てる。書けなければ何も返さない
    （書けないまま、話しかけのたびに同じことを渡さない）。
    """
    with _LOCK:
        items = _items()
        if not items:
            return []
        if not state_json.write(STATE_KEY, []):
            return []
    out: "list[tuple[str, str, datetime]]" = []
    floor = now - timedelta(hours=max_hours)
    for x in items:
        try:
            at = datetime.fromisoformat(str(x.get("at")))
        except ValueError:
            continue
        what = str(x.get("what") or "").strip()
        if what and at.tzinfo is not None and at > floor:
            out.append((str(x.get("pose") or ""), what, at))
    if len(out) < len(items):
        logger.info("見て気づいた変化：古い・読めない %d 件を渡さずに捨てた", len(items) - len(out))
    return out


def note_text(items: "list[tuple[str, str, datetime]]") -> str:
    """書き手と主LLM の [いま] の後ろに添える行。無ければ空。"""
    if not items:
        return ""
    lines = [f"- {pose}（{clock.now_local_str(at)} に見た）：{what}" for pose, what, at in items]
    return (
        "\n見回りで、前に見たときと比べて気づいた部屋の変化（話題にするかは任せる・伝えるのはこの 1 回だけ）：\n"
        + "\n".join(lines)
    )
