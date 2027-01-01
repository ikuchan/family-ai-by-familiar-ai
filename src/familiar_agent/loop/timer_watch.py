"""タイマーを鳴らす（知-n・2026-09-15・`設計方針_タイマー` v0.1）。T が毎 tick 呼ぶ。

`due` を過ぎた未発火・未取消のタイマーを拾い、**先に `fired_at` を打ってから**（二度鳴らさない）
`機器` の求め「タイマー：{label}」を積む。静穏時間の外か、確かめて掛けたもの（`passes_quiet`）
は、`passes_gate` で配信ゲート（在席の確かめ）を通り抜ける（知-cj）。
黙っている依頼は入口で見て、鳴ったタイマーは通す（`silence_hold.lifts`）。落ちていた間に due を過ぎたものは「遅れて」を添えて鳴る。
掛けているあいだ黙っていた分（`TIMER_SILENCE`）は、知らせの求めに聞いたことの列挙として載る（情-h）。
I は時計を見ない——時計を見るのは T だけ。
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from ..core.redact import tag

logger = logging.getLogger(__name__)

LATE_AFTER_SEC = 60.0  # これ以上遅れて鳴るなら「遅れて」を添える


def fire_due(
    store,
    dif,
    *,
    now: "datetime | None" = None,
    ring_sec: float = 0.0,
    quiet: bool = False,
    gain: float = 1.0,
) -> int:
    """鳴らした本数を返す。

    `ring_sec > 0` なら音（`DIF.ring`）も鳴らす（知-n-ろ）。静穏時間（`quiet`）に
    掛かる音は、確かめて掛けたもの（`passes_quiet`）だけ——声と同じ扱い。
    """
    now = now or datetime.now(timezone.utc)
    fired = 0
    for r in store.due_now(now=now):
        if not store.mark_fired(int(r["id"]), now=now):
            continue  # 誰かが先に鳴らした・止めた
        late = (now - r["due"]).total_seconds()
        who = str(r.get("asked_by") or "")
        content = f"タイマー：「{r['label']}」の時間" + (f"（{who}に頼まれたもの）" if who else "")
        if late >= LATE_AFTER_SEC:
            content += f"。{int(late // 60)} 分遅れて鳴っている（{r['due'].astimezone():%H:%M} の予定だった）"
        passes = bool(r.get("passes_quiet"))
        # 黙っていたあいだに聞いたことは、知らせの求めに `heard_while_silent` として載る（情-h）。
        may_sound = (
            passes or not quiet
        )  # 声も音と同じ。頼まれた言葉は、カメラに人が居なくても言う（知-cj）
        if ring_sec > 0 and may_sound:
            dif.ring(seconds=ring_sec, gain=gain)
        dif.device("タイマー", content, passes_gate=may_sound)
        logger.info(
            "タイマーが鳴った id=%s %s 遅れ=%.0f秒 通り抜け=%s",
            r["id"],
            tag(r["label"]),
            late,
            may_sound,
        )
        fired += 1
    return fired
