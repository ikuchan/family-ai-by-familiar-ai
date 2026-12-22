"""過去の反応を、期待との差の表（`expectation_gaps`）へ埋める部品（`設計方針_自尊と期待` の決定 142・2026-12-16 本人
「近似も入れて 2 週間分埋める」）。道具は `scripts/backfill_expectation_gaps.py`。

- 12/14 からは、反応の結び目（関係「反応」）があるので、その種類をそのまま使う。
- それより前は窓の会話が残っていない。パジュの声（「自分が答えた：」の発話）と家族の言葉（求めの起点の発話）を時刻順に並べ、
  `gap_sec`（60 秒・仮）より空いたら別の会話とみなし、アプリと同じ `core/reaction.outcomes` で反応を読む（近似）。
  アプリが会話に並べる声だけを並べる：家族の言葉への答えと、返事を求める声（話しかける軸〔bond と、2026-12-22 より前の esteem〕の情動から話しかけた声、
  先回りの知らせ）。ほかの情動の声と機器の知らせ（タイマーなど）は並べない。結び目のある日からは近似を使わない。
- 書くのはアプリの口（`ExpectationGapStore.add`）だけ。同じ声は 2 度書かない。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from ..core import reaction
from ..core.window_talk import Turn

#: パジュの声の記録の頭（`event_loop` が書く形）。
SAID_HEAD = "自分が答えた："
#: 過去の記録で話しかけた軸。esteem の発火は 2026-12-22 に外した（記-al 決定 161）が、それより前の記録には残る。
TALKED_AXES = frozenset({"bond", "esteem"})
#: 情動の求めの起点の頭（`event_loop` が書く「[内的な促し:軸] …」）と、先回りの知らせの起点の頭（`loop/prefetch.KIND`）。
URGE_HEAD = "[内的な促し:"
PREFETCH_HEAD = "[調べておいたこと]"


@dataclass(frozen=True)
class Rec:
    """並べる記録 1 つ。`paju` はパジュの声、`asks` は返事を求める声（情動から話しかけた声）。"""

    id: str
    at: datetime
    text: str
    paju: bool
    asks: bool = False


def talks(recs: "list[Rec]", *, gap_sec: float) -> "list[list[Turn]]":
    """時刻順の記録を、`gap_sec` より空いたところで切って、会話ごとの声と言葉の順にする。"""
    out: list[list[Turn]] = []
    last: "datetime | None" = None
    for r in sorted(recs, key=lambda r: r.at):
        if last is None or (r.at - last).total_seconds() > gap_sec:
            out.append([])
        out[-1].append(Turn(paju=r.paju, obs_id=r.id, text=r.text, asks=r.asks, talking=r.asks))
        last = r.at
    return out


def outcomes(
    recs: "list[Rec]",
    *,
    gap_sec: float,
    recorded: "dict[str, tuple[str, str]] | None" = None,
    guess_until: "datetime | None" = None,
) -> "list[tuple[reaction.Outcome, list[Turn]]]":
    """声ごとの反応と、その会話の声と言葉の順。`recorded`（声の id → (種類, 返事の本文)）がある声は記録を使う。
    近似は `guess_until`（反応の結び目が書かれ始めた時刻）より前の声だけ。
    """
    recorded = recorded or {}
    at = {r.id: r.at for r in recs}
    got: list[tuple[reaction.Outcome, list[Turn]]] = []
    for turns in talks(recs, gap_sec=gap_sec):
        guessed = {o.said_id: o for o in reaction.outcomes(turns)}
        for t in turns:
            if not t.paju:
                continue
            if t.obs_id in recorded:
                kind, reply = recorded[t.obs_id]
                got.append((reaction.Outcome(kind, t.obs_id, t.text, reply_text=reply), turns))
            elif t.obs_id in guessed and (guess_until is None or at[t.obs_id] < guess_until):
                got.append((guessed[t.obs_id], turns))
    return got


def read_records(conn, *, since: datetime, until: datetime) -> "list[Rec]":
    """期間の、パジュの声（家族の言葉への答えと、情動から話しかけた声）と家族の言葉（求めの起点の発話）。"""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT o.id, o.timestamp, o.content AS text, p.direction AS parent, p.content AS origin "
            "FROM observations o "
            "LEFT JOIN observations p ON p.id = o.parent_id "
            "WHERE o.direction = '発話' AND o.timestamp >= %s AND o.timestamp < %s "
            "AND ((o.content LIKE %s AND p.direction IN ('発話', '情動', '機器')) "
            "OR (o.content NOT LIKE %s AND o.parent_id IS NULL)) ORDER BY o.timestamp",
            (since, until, SAID_HEAD + "%", SAID_HEAD + "%"),
        )
        rows = cur.fetchall()
    conn.commit()
    out = []
    for r in rows:
        rid, at, text, parent, origin = tuple(r) if isinstance(r, tuple) else tuple(r.values())
        paju = str(text).startswith(SAID_HEAD)
        asks = False
        if paju and parent == "情動":
            axis = str(origin or "")[len(URGE_HEAD) :].split("]", 1)[0].lower()
            if not str(origin or "").startswith(URGE_HEAD) or axis not in TALKED_AXES:
                continue  # 話しかける軸でない情動の声は、アプリも会話に並べない
            asks = True
        elif paju and parent == "機器":
            if not str(origin or "").startswith(PREFETCH_HEAD):
                continue  # タイマーなどの知らせは会話に並べない
            asks = True
        out.append(
            Rec(
                id=str(rid),
                at=at,
                text=str(text)[len(SAID_HEAD) :] if paju else str(text),
                paju=paju,
                asks=asks,
            )
        )
    return out


def first_recorded(conn) -> "datetime | None":
    """反応の結び目が書かれ始めた時刻（これより前だけを近似で読む）。"""
    with conn.cursor() as cur:
        cur.execute("SELECT min(created_at) FROM relations WHERE kind = %s", ("反応",))
        row = cur.fetchone()
    conn.commit()
    return row[0] if isinstance(row, tuple) else next(iter(row.values()))


def read_recorded(conn) -> "dict[str, tuple[str, str]]":
    """反応の結び目（関係「反応」）から、声の id → (種類, 返事の本文)。返事なし・途切れの本文は空。"""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT s.obs_id, o.role, CASE WHEN o.role = %s THEN x.content ELSE '' END "
            "FROM relations r "
            "JOIN relation_members s ON s.relation_id = r.id AND s.role = %s "
            "JOIN relation_members o ON o.relation_id = r.id AND o.role <> %s "
            "LEFT JOIN observations x ON x.id::text = o.obs_id::text "
            "WHERE r.kind = %s",
            (reaction.REPLY, reaction.ROLE_SAID, reaction.ROLE_SAID, "反応"),
        )
        rows = cur.fetchall()
    conn.commit()
    out: dict[str, tuple[str, str]] = {}
    for r in rows:
        sid, kind, reply = (r[0], r[1], r[2]) if isinstance(r, tuple) else tuple(r.values())
        out[str(sid)] = (str(kind), str(reply or ""))
    return out


def known(conn) -> "set[str]":
    """表にもう入っている声の id（Jev に聞き直さないため）。"""
    with conn.cursor() as cur:
        cur.execute("SELECT said_id FROM expectation_gaps")
        rows = cur.fetchall()
    conn.commit()
    return {str(r[0] if isinstance(r, tuple) else r["said_id"]) for r in rows}
