"""反応ごとの期待との差の保存層（`expectation_gaps`・084・`設計方針_自尊と期待` の決定 111・第 1 段）。

第 1 段はパジュのふるまいを変えず、測って残すだけ。その場では Jev の判定（声を快く受け止めた反応だった確率）を書き、休む
（REST）では夜の差（文ニ、ホ、ヘの答え）と、そのとき見せた 1 行の分子と分母を書く。夜の差があること自体が測り済みの印で、
ほかに印は持たない。1 行が足りず測らなかった行は、夜の差を空のまま、測った時刻と 1 行の分子と分母を書いて閉じる（1 行の窓は
その行の日の前の日までで、行を書いた時点でもう変わらないため。閉じないと、古い順の上限で新しい行に届かなくなる）。会話の終わりの文（`state`）は DB の中だけに置き、ログには出さない。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

from ..db import under_db_lock
from . import clock

if TYPE_CHECKING:
    from ..core.expectation import Expectation, Fact


@dataclass(frozen=True)
class GapRow:
    """まだ夜の差を測っていない行。"""

    said_id: str
    kind: str
    state: str
    judged: "float | None"
    created_at: datetime


def day_start(at: datetime) -> datetime:
    """家の時間で、その日の 0 時。"""
    return at.astimezone(clock.local_tz()).replace(hour=0, minute=0, second=0, microsecond=0)


def put_state(cur, key: str, value) -> None:
    """`agent_state` の 1 行を書く（確定は呼び手。ほかの書き込みと 1 つの確定にするため）。"""
    cur.execute(
        "INSERT INTO agent_state (state_key, value_json, updated_at) VALUES (%s, %s, %s)"
        " ON CONFLICT (state_key) DO UPDATE SET value_json = EXCLUDED.value_json,"
        " updated_at = EXCLUDED.updated_at",
        (key, json.dumps(value), clock.now_utc().isoformat()),
    )


def _get(row, key: str, i: int):
    return row[i] if isinstance(row, tuple) else row[key]


@under_db_lock
class ExpectationGapStore:
    """`expectation_gaps` の読み書き。"""

    def __init__(self, conn) -> None:
        self._conn = conn

    def add(
        self,
        said_id: str,
        *,
        kind: str,
        state: str,
        judged: "float | None",
        at: "datetime | None" = None,
        predicted: "float | None" = None,
        unsatisfied: "float | None" = None,
    ) -> None:
        """その場の判定を書く。同じ声は 2 度書かない（反応は声に 1 つ）。見込み P と Y は決定 151（085）。"""
        with self._conn.cursor() as cur:
            cur.execute(
                "INSERT INTO expectation_gaps "
                "(said_id, kind, state, judged, created_at, predicted, unsatisfied) "
                "VALUES (%s, %s, %s, %s, COALESCE(%s, now()), %s, %s) "
                "ON CONFLICT (said_id) DO NOTHING",
                (said_id, kind, state, judged, at, predicted, unsatisfied),
            )
        self._conn.commit()

    def usual(self, at: datetime, *, days: int) -> "tuple[float, int]":
        """`at` の日の前の日までの `days` 日の、判定の和と件数（判定の無い行は数えない）。

        その行の日で区切るので、測るのが翌日にずれても同じ値になる。
        """
        end = day_start(at)
        start = end - timedelta(days=days)
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT COALESCE(SUM(judged), 0) AS num, COUNT(judged) AS den FROM expectation_gaps "
                "WHERE created_at >= %s AND created_at < %s",
                (start, end),
            )
            row = cur.fetchone()
        self._conn.commit()
        return float(_get(row, "num", 0)), int(_get(row, "den", 1))

    def expectation(self, at: datetime, *, days: int) -> "Expectation":
        """`at` の日の前の日までの `days` 日の、期待の基準値の元（決定 141）。

        反応の件数、返事の件数、返事に付いた夜の値（文ニ）の和と件数。夜の値は、その日より前に測ったものだけを数える
        （Jev が止まって測るのが遅れた行を入れない）。反応も夜の値もその日で区切るので、何日あとに数えても同じになる。
        """
        from ..core.expectation import REPLY, SATISFIED, Expectation

        end = day_start(at)
        start = end - timedelta(days=days)
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) AS n, COUNT(*) FILTER (WHERE kind IN (%s, %s)) AS r, "
                "COALESCE(SUM((night->>'ni')::real) FILTER (WHERE kind = %s AND night ? 'ni' "
                "AND night_at < %s), 0) AS ws, "
                "COUNT(*) FILTER (WHERE kind = %s AND night ? 'ni' AND night_at < %s) AS wn "
                "FROM expectation_gaps WHERE created_at >= %s AND created_at < %s",
                (REPLY, SATISFIED, REPLY, end, REPLY, end, start, end),
            )
            row = cur.fetchone()
        self._conn.commit()
        return Expectation(
            reactions=int(_get(row, "n", 0)),
            replies=int(_get(row, "r", 1)),
            warmth_sum=float(_get(row, "ws", 2)),
            warmth_n=int(_get(row, "wn", 3)),
        )

    def facts(self) -> "list[Fact]":
        """反応ごとの、期待を作る材料（古い順・決定 143〜148）。

        声の種類は声の元の記録から、問いかけかは声の文から決める（`core/expectation`）。相手は、声の元になった家族の言葉の
        話し手（`actor` の面）で、家族の言葉への答えにしか残らない。時刻は声を出した時刻（行は会話が閉じたときにまとめて
        書くので、行の時刻を使うと、同じ会話の声が 1 つの時刻に固まり、時間帯の区切りが偏る）。
        """
        from ..core.expectation import Fact, is_question, origin_of
        from ..person_memory_manager import AGENT_SELF_ID

        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT g.said_id, COALESCE(o.timestamp, g.created_at) AS at, g.kind, o.content, p.direction, p.content, "
                "g.predicted, g.unsatisfied, "
                "(SELECT s.person_id FROM situated_memories s WHERE p.direction = '発話' "
                "AND s.obs_id = p.id AND s.relation_key = 'actor' AND s.person_id <> %s "
                "ORDER BY s.person_id LIMIT 1) "
                "FROM expectation_gaps g LEFT JOIN observations o ON o.id = g.said_id "
                "LEFT JOIN observations p ON p.id = o.parent_id ORDER BY at",
                (AGENT_SELF_ID,),
            )
            rows = cur.fetchall()
        self._conn.commit()
        out = []
        for r in rows:
            sid, at, kind, said, pd, pc, pred, unsat, who = (
                tuple(r) if isinstance(r, tuple) else tuple(r.values())
            )
            out.append(
                Fact(
                    said_id=str(sid),
                    at=at,
                    kind=str(kind),
                    origin=origin_of(pd, pc),
                    question=is_question(str(said or "")),
                    person=None if who is None else str(who),
                    predicted=None if pred is None else float(pred),
                    unsatisfied=None if unsat is None else float(unsat),
                )
            )
        return out

    def unmeasured(self, *, only: "list[str] | None" = None, limit: int = 200) -> "list[GapRow]":
        """まだ夜の差を測っていない行（古い順）。"""
        sql = (
            "SELECT said_id, kind, state, judged, created_at FROM expectation_gaps "
            "WHERE night_at IS NULL"
        )
        args: list = []
        if only is not None:
            sql += " AND said_id = ANY(%s)"
            args.append(list(only))
        sql += " ORDER BY created_at LIMIT %s"
        args.append(limit)
        with self._conn.cursor() as cur:
            cur.execute(sql, args)
            rows = cur.fetchall()
        self._conn.commit()
        return [
            GapRow(
                said_id=str(_get(r, "said_id", 0)),
                kind=str(_get(r, "kind", 1)),
                state=str(_get(r, "state", 2)),
                judged=None if _get(r, "judged", 3) is None else float(_get(r, "judged", 3)),
                created_at=_get(r, "created_at", 4),
            )
            for r in rows
        ]

    def _close(self, sql: str, args: tuple, state: "tuple[str, object] | None") -> None:
        """行を閉じ、`state`（`agent_state` の鍵と値・自尊）があれば同じ確定で残す。別々に確定すると、あいだで止まった
        ときに、次の休むが同じ反応をもう一度自尊に数える（決定 153 は反応ごとに 1 回だけ）。"""
        try:
            with self._conn.cursor() as cur:
                cur.execute(sql, args)
                if state is not None:
                    put_state(cur, *state)
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    def set_night(
        self,
        said_id: str,
        *,
        num: float,
        den: int,
        night: dict,
        state: "tuple[str, object] | None" = None,
    ) -> None:
        """夜の差と、見せた 1 行の分子と分母を書いて閉じる。`state` は `_close`。"""
        self._close(
            "UPDATE expectation_gaps SET usual_num = %s, usual_den = %s, night = %s::jsonb, "
            "night_at = now() WHERE said_id = %s",
            (num, den, json.dumps(night), said_id),
            state,
        )

    def set_unsatisfied(self, said_id: str, unsatisfied: float) -> None:
        """あとから Y だけを書く（埋める道具・夜の値や測った時刻には触らない）。"""
        with self._conn.cursor() as cur:
            cur.execute(
                "UPDATE expectation_gaps SET unsatisfied = %s WHERE said_id = %s",
                (unsatisfied, said_id),
            )
        self._conn.commit()

    def set_short(
        self, said_id: str, *, num: float, den: int, state: "tuple[str, object] | None" = None
    ) -> None:
        """測らずに閉じる（1 行が足りない、または Jev の答えがそろわない・夜の差は空のまま・もう読み直さない）。`state` は `_close`。"""
        self._close(
            "UPDATE expectation_gaps SET usual_num = %s, usual_den = %s, night_at = now() "
            "WHERE said_id = %s",
            (num, den, said_id),
            state,
        )

    def night_of(self, said_id: str) -> "tuple[dict, float, int] | None":
        """測った夜の差と、見せた 1 行の分子と分母。測っていない・測らずに閉じたなら None。"""
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT night, usual_num, usual_den FROM expectation_gaps "
                "WHERE said_id = %s AND night IS NOT NULL",
                (said_id,),
            )
            row = cur.fetchone()
        self._conn.commit()
        if row is None:
            return None
        night = _get(row, "night", 0)
        if isinstance(night, str):
            night = json.loads(night)
        return dict(night), float(_get(row, "usual_num", 1)), int(_get(row, "usual_den", 2))


def open_store() -> ExpectationGapStore:
    """本番の接続で開く（その場の書き手 `event_loop._reappraise` と、休むの `rest_gaps` が使う）。"""
    from ..db import get_db

    return ExpectationGapStore(get_db().conn())
