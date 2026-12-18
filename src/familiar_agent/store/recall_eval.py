"""記-an：想起の評価の問いと正解の組（試験用データの表 `testdata_ki_an_recall_eval`・086・`設計方針_想起を測る評価` §5）。

パジュの動きはこの表を読まない。問いを集める道具（`scripts/collect_ki_an_cases.py`）だけが、ここを通して読み書きする。
表には記録の番号だけを置き、発話の本文は写さない。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta

from ..db import under_db_lock

TABLE = "testdata_ki_an_recall_eval"
#: 正解の候補は、問いよりこれだけ前の記録から取る（いまの会話の中のことは、想起でなく直近のやりとりが受け持つ）。
GAP = timedelta(minutes=10)
#: 面のベクトルが問いに近い順に集める件数（床なし）。想起の上位とは別の道で、広く集める（§5 の 4）。30 件と 20 件では
#: 正解の見つかった問いが 43 件中 3 件、100 件と 50 件では 6 件だった（2026-12-18・仮（本人の確認待ち））。
NEAR_N = 100
#: 問いの語を本文に含む記録を、新しい順に集める件数。
WORD_N = 50
#: 問いから語を取る数（多いと、ありふれた語で候補が埋まる）。
WORDS_MAX = 5
#: 語：漢字・カタカナの 2 字以上。ひらがなの語は助詞や言い回しと見分けにくいので使わない。
_WORD = re.compile(r"[一-龥々ァ-ヶー]{2,}")
#: 家族の言葉の前のやりとりとして Jev に見せる件数と長さ。
RECENT_N = 6
RECENT_CHARS = 300


@dataclass(frozen=True)
class Record:
    id: str
    at: datetime
    text: str


def _get(row, key: str, i: int):
    return row[i] if isinstance(row, tuple) else row[key]


def _records(rows) -> "list[Record]":
    return [
        Record(str(_get(r, "id", 0)), _get(r, "timestamp", 1), _get(r, "content", 2) or "")
        for r in rows
    ]


@under_db_lock
class RecallEvalStore:
    """問いと正解の組の読み書きと、組を作るための記録の読み出し。"""

    def __init__(self, conn) -> None:
        self._conn = conn

    def family_words(self, *, since: datetime) -> "list[Record]":
        """家族の言葉（向き「発話」で親が無く、「自分が答えた：」で始まらない記録）を古い順に。パジュの声はこの頭で、ふつうは家族の言葉を親に持つ。"""
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT id, timestamp, content FROM observations WHERE direction = '発話' AND parent_id IS NULL "
                "AND content NOT LIKE '自分が答えた：%%' AND timestamp >= %s ORDER BY timestamp",
                (since,),
            )
            return _records(cur.fetchall())

    def recent(self, query_id: str) -> str:
        """問いの前 10 分の家族とパジュのやりとり（Jev に見せる・古い順）。"""
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT (p.parent_id IS NULL AND p.content NOT LIKE '自分が答えた：%%') AS fam, p.content "
                "FROM observations q JOIN observations p ON p.direction = '発話' "
                "AND p.timestamp < q.timestamp AND p.timestamp > q.timestamp - %s "
                "WHERE q.id = %s ORDER BY p.timestamp DESC LIMIT %s",
                (GAP, query_id, RECENT_N),
            )
            rows = cur.fetchall()
        lines = [
            ("家族：" if _get(r, "fam", 0) else "ロボット：")
            + (_get(r, "content", 1) or "")[:RECENT_CHARS]
            for r in reversed(rows)
        ]
        return "\n".join(lines)

    def viewpoint_of(self, query_id: str) -> str:
        """問いの面。話し手（`actor`）がパジュでなければその人、居なければパジュ自身（反復の面と同じ決め方）。"""
        from ..person_memory_manager import AGENT_SELF_ID

        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT person_id FROM situated_memories WHERE obs_id = %s AND relation_key = 'actor' "
                "AND person_id <> %s ORDER BY person_id LIMIT 1",
                (query_id, AGENT_SELF_ID),
            )
            row = cur.fetchone()
        return str(_get(row, "person_id", 0)) if row else AGENT_SELF_ID

    def candidates(self, query_id: str, *, viewpoint: str) -> "list[Record]":
        """正解の候補（§5 の 4）。問いより `GAP` 以上前で、その面から見える記録を、面の近さと語の一致の 2 つの道で集める。"""
        with self._conn.cursor() as cur:
            cur.execute("SELECT timestamp, content FROM observations WHERE id = %s", (query_id,))
            q = cur.fetchone()
            if not q:
                return []
            cutoff = _get(q, "timestamp", 0) - GAP
            # 問いのベクトルは、その面の行があればそれ、無ければほかの面の行（同じ出来事なので向きは近い）。無ければ近さの道は
            # 飛ばす（NULL との距離では並びが決まらず、無関係な記録が入る・見直しの指摘）。
            cur.execute(
                "SELECT vector FROM situated_memories WHERE obs_id = %s AND vector IS NOT NULL "
                "ORDER BY (person_id = %s) DESC LIMIT 1",
                (query_id, viewpoint),
            )
            vec = cur.fetchone()
            near: "list[Record]" = []
            if vec:
                cur.execute(
                    "SELECT o.id, o.timestamp, o.content FROM situated_memories s "
                    "JOIN observations o ON o.id = s.obs_id "
                    "WHERE s.person_id = %s AND o.timestamp < %s AND s.vector IS NOT NULL "
                    "GROUP BY o.id, o.timestamp, o.content ORDER BY min(s.vector <=> %s::vector) LIMIT %s",
                    (viewpoint, cutoff, str(_get(vec, "vector", 0)), NEAR_N),
                )
                near = _records(cur.fetchall())
            words = list(dict.fromkeys(_WORD.findall(_get(q, "content", 1) or "")))[:WORDS_MAX]
            by_word: "list[Record]" = []
            if words:
                cur.execute(
                    "SELECT o.id, o.timestamp, o.content FROM observations o WHERE o.timestamp < %s "
                    "AND o.content ILIKE ANY(%s) AND EXISTS (SELECT 1 FROM situated_memories s "
                    "  WHERE s.obs_id = o.id AND s.person_id = %s) ORDER BY o.timestamp DESC LIMIT %s",
                    (cutoff, [f"%{w}%" for w in words], viewpoint, WORD_N),
                )
                by_word = _records(cur.fetchall())
        seen: "dict[str, Record]" = {}
        for r in near + by_word:
            seen.setdefault(r.id, r)
        return list(seen.values())

    def has_pairs(self, query_id: str) -> bool:
        """その問いの組がもう表にあるか（回し直しで正解を `GOLD_MAX` 件より増やさないため）。"""
        with self._conn.cursor() as cur:
            cur.execute(f"SELECT 1 FROM {TABLE} WHERE query_id = %s LIMIT 1", (query_id,))
            return cur.fetchone() is not None

    def add(self, query_id: str, gold_id: str, *, viewpoint: str, source: str) -> bool:
        """組を 1 つ書く。2 つの番号が記録にあり、正解が問いより前のときだけ書く。書いたら真（同じ組は 1 度だけ）。"""
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT q.timestamp AS qt, g.timestamp AS gt FROM observations q, observations g "
                "WHERE q.id = %s AND g.id = %s",
                (query_id, gold_id),
            )
            row = cur.fetchone()
            if not row or not _get(row, "gt", 1) < _get(row, "qt", 0):
                return False
            cur.execute(
                f"INSERT INTO {TABLE} (query_id, gold_id, viewpoint, source) VALUES (%s, %s, %s, %s) "
                "ON CONFLICT (query_id, gold_id) DO NOTHING",
                (query_id, gold_id, viewpoint, source),
            )
            wrote = cur.rowcount == 1
        self._conn.commit()
        return wrote
