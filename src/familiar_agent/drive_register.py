"""Drive register (SEEKING, REST, BOND, SAFETY).

Holds the 4-drive vector `AiDrivers`, each axis in [0,1] with a still
(default) value of 0.0, persisted under agent_state key "drive5" (the name is from
when ESTEEM was a fifth drive; it was removed on 2026-12-22, 記-al 決定 161, and an
old "esteem" value in the row is ignored).

This started as a thin vertical slice (Phase 1 B-2). Accumulation, discharge and
mood modulation live in `core/drive_dynamics.py` and are driven by `loop/tonic.py`.
The old 15-drive system (state_key "desires") was removed on 2026-09-15 (環-d);
this register is the only drive state.

`AiDrivers` is distinct from mental_state.py's `DriveVector` — that module
is unchanged.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING
from dataclasses import dataclass, replace
from datetime import datetime, timezone

if TYPE_CHECKING:
    from .core.solitude import Solitude

DRIVE_STATE_KEY = "drive5"
#: ひとりの回数（情-d）。drive5 と同じ表に別の鍵で置く。
SOLITUDE_STATE_KEY = "drive5_solitude"


@dataclass(frozen=True)
class AiDrivers:
    seeking: float = 0.0
    rest: float = 0.0
    bond: float = 0.0
    safety: float = 0.0

    def clipped(self) -> "AiDrivers":
        return replace(
            self,
            seeking=max(0.0, min(1.0, self.seeking)),
            rest=max(0.0, min(1.0, self.rest)),
            bond=max(0.0, min(1.0, self.bond)),
            safety=max(0.0, min(1.0, self.safety)),
        )

    def to_json_dict(self) -> dict:
        return {
            "seeking": self.seeking,
            "rest": self.rest,
            "bond": self.bond,
            "safety": self.safety,
        }

    @classmethod
    def from_json_dict(cls, data: dict) -> "AiDrivers":
        return cls(
            seeking=data.get("seeking", 0.0),
            rest=data.get("rest", 0.0),
            bond=data.get("bond", 0.0),
            safety=data.get("safety", 0.0),
        )


def load_drives(conn) -> AiDrivers:
    with conn.cursor() as cur:
        cur.execute("SELECT value_json FROM agent_state WHERE state_key = %s", (DRIVE_STATE_KEY,))
        row = cur.fetchone()
    if not row:
        return AiDrivers()
    return AiDrivers.from_json_dict(json.loads(row[0]))


def load_current_drives() -> AiDrivers:
    """自己接続で現在の drive5 を読む（読みだけ・`load_current_mood` と同型）。

    GUI など、接続を持たない読み取り側のために get_db() で繋いで `load_drives` を呼ぶ。
    行が無ければ既定（全軸 0.0）。
    """
    from .db import get_db

    db = get_db()
    with db.lock:
        return load_drives(db.conn())


def load_drives_with_updated_at(conn) -> "tuple[AiDrivers, datetime | None]":
    """drive5 と最終更新時刻を読む（案B 起動時キャッチアップの経過起点）。行が無ければ (全0, None)。"""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT value_json, updated_at FROM agent_state WHERE state_key = %s",
            (DRIVE_STATE_KEY,),
        )
        row = cur.fetchone()
    if not row:
        return AiDrivers(), None
    updated = row[1]
    if isinstance(updated, str):
        updated = datetime.fromisoformat(updated)
    return AiDrivers.from_json_dict(json.loads(row[0])), updated


def catchup_dt(updated_at: "datetime | None", now_epoch: float) -> float:
    """停止していた秒数（now − updated_at）。updated_at 無し・未来は 0。cap なし（accumulate が [0,1] にクリップ）。"""
    if updated_at is None:
        return 0.0
    return max(0.0, now_epoch - updated_at.timestamp())


def save_drives(conn, drives: AiDrivers) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO agent_state (state_key, value_json, updated_at) VALUES (%s, %s, %s)"
            " ON CONFLICT (state_key) DO UPDATE SET value_json = EXCLUDED.value_json, updated_at = EXCLUDED.updated_at",
            (DRIVE_STATE_KEY, json.dumps(drives.to_json_dict()), now),
        )


def load_solitude(conn) -> "Solitude":
    """ひとりの回数（情-d）を読む。行が無ければ既定（全軸 0・未記録）。"""
    from .core.solitude import Solitude

    with conn.cursor() as cur:
        cur.execute(
            "SELECT value_json FROM agent_state WHERE state_key = %s", (SOLITUDE_STATE_KEY,)
        )
        row = cur.fetchone()
    if not row:
        return Solitude()
    return Solitude.from_json_dict(json.loads(row[0]))


def save_solitude(conn, solitude: "Solitude") -> None:
    now = datetime.now(timezone.utc).isoformat()
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO agent_state (state_key, value_json, updated_at) VALUES (%s, %s, %s)"
            " ON CONFLICT (state_key) DO UPDATE SET value_json = EXCLUDED.value_json, updated_at = EXCLUDED.updated_at",
            (SOLITUDE_STATE_KEY, json.dumps(solitude.to_json_dict()), now),
        )


def take_back_firing(axis: str) -> None:
    """言えずに終わった発火の 1 回を、ひとりの回数から戻す（自己接続・2026-12-25 本人の決定）。

    気持ちの溜まりは戻さない。満ちたまま残すと、すぐにまた言おうとして、同じ理由で止まり続ける。
    """
    from .db import get_db

    db = get_db()
    with db.lock:
        conn = db.conn()
        save_solitude(conn, load_solitude(conn).unfired(axis))
        conn.commit()
