"""記-an：想起の評価の問いと正解の組（試験用データの表 `testdata_ki_an_recall_eval`・086・`設計方針_想起を測る評価` §5）。

パジュの動きはこの表を読まない。問いを集める道具（`scripts/collect_ki_an_cases.py`）だけが、ここを通して読み書きする。
表には記録の番号だけを置き、発話の本文は写さない。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta

from ..db import under_db_lock
from .relations import not_hidden

TABLE = "testdata_ki_an_recall_eval"
#: 正解の無い問いに本人が残す判定（087）。正解の行の判定は「正解」。
VERDICTS = ("記録に無い", "指摘ではない")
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
#: 休むときに後から書く要約の向き。時刻はその日・月・年の終わりだが、書くのは休むときなので、問いの時点に無かったことがある。
#: 正解の候補にせず、評価でも外す（2026-12-18・仮（本人の確認待ち））。
LATER_WRITTEN = (
    "記憶",
    "人物",
    "まとめ",
    "月のまとめ",
    "人の月のまとめ",
    "年のまとめ",
    "人の年のまとめ",
)
#: 本人が言葉で探したときに並べる件数。
SEARCH_N = 50


def _usable(alias: str) -> str:
    """正解にできる記録の述語。隠れていない（想起が返す）、後から書く要約でない。"""
    later = ", ".join(f"'{d}'" for d in LATER_WRITTEN)
    return f"{not_hidden(alias)} AND {alias}.direction NOT IN ({later})"


@dataclass(frozen=True)
class Record:
    id: str
    at: datetime
    text: str


@dataclass(frozen=True)
class Case:
    """評価する問い 1 つと、その正解（記録に残っているものだけ）。"""

    query_id: str
    text: str
    at: datetime
    viewpoint: str
    golds: "frozenset[str]"


def rank_of(
    recalled: "list[tuple[str, datetime | None, str]]",
    golds: "set[str] | frozenset[str]",
    *,
    query_at: datetime,
) -> "int | None":
    """想起の並び（記録の番号・時刻・向き）で、正解がいちばん上に来た順位（1 から）。問いの時点に在った記録だけで数える。

    いまの DB には問い自身と、問いより後の記録も入っている。数えると、それが正解の上に並ぶ（`設計方針_想起を測る評価` §6）。
    後から書く要約（`LATER_WRITTEN`）も、問いの時点に無かったことがあるので数えない（決定 (6)）。時刻の分からない記録も数えない。
    正解が並びに無ければ None。
    """
    rank = 0
    for oid, at, direction in recalled:
        if at is None or at >= query_at or direction in LATER_WRITTEN:
            continue
        rank += 1
        if oid in golds:
            return rank
    return None


def _lock_query(cur, query_id: str) -> None:
    """その問いの行を書く前に、問いごとの鍵をかける（トランザクションの終わりで外れる）。自動の集めと本人のページが同時に
    書いても、1 つの問いに正解と判定の両方が残らないように（見直しの指摘）。"""
    cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (f"{TABLE}:{query_id}",))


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
        """正解の候補（§5 の 4）。問いより `GAP` 以上前で、その面から見える記録を、面の近さと語の一致の 2 つの道で集める。

        隠れた記録（置き換えられた・畳まれた）は外す。想起が返さないので、正解にしても当たらない。後から書く要約
        （`LATER_WRITTEN`）も外す。
        """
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
                    f"WHERE s.person_id = %s AND o.timestamp < %s AND s.vector IS NOT NULL AND {_usable('o')} "
                    "GROUP BY o.id, o.timestamp, o.content ORDER BY min(s.vector <=> %s::vector) LIMIT %s",
                    (viewpoint, cutoff, str(_get(vec, "vector", 0)), NEAR_N),
                )
                near = _records(cur.fetchall())
            words = list(dict.fromkeys(_WORD.findall(_get(q, "content", 1) or "")))[:WORDS_MAX]
            by_word: "list[Record]" = []
            if words:
                cur.execute(
                    f"SELECT o.id, o.timestamp, o.content FROM observations o WHERE o.timestamp < %s AND {_usable('o')} "
                    "AND o.content ILIKE ANY(%s) AND EXISTS (SELECT 1 FROM situated_memories s "
                    "  WHERE s.obs_id = o.id AND s.person_id = %s) ORDER BY o.timestamp DESC LIMIT %s",
                    (cutoff, [f"%{w}%" for w in words], viewpoint, WORD_N),
                )
                by_word = _records(cur.fetchall())
        seen: "dict[str, Record]" = {}
        for r in near + by_word:
            seen.setdefault(r.id, r)
        return list(seen.values())

    def cases(self, *, source: "str | None" = None) -> "tuple[list[Case], int]":
        """評価する問い（古い順）と、外した組の数。発話の本文は表に無いので、記録から読む。`source` を渡すと、その出どころの
        組だけ（自動の正解は想起の見つけやすい記録に寄るので、本人の正解と分けて数える・決定 (7)）。

        正解の記録が消えた組、隠れた（置き換えられた・畳まれた）組、後から書く要約の組は外す。
        """
        with self._conn.cursor() as cur:
            cur.execute(
                f"SELECT e.query_id, e.gold_id, e.viewpoint, q.content, q.timestamp AS qt, "
                f"CASE WHEN {_usable('g')} THEN g.id END AS gid "
                f"FROM {TABLE} e LEFT JOIN observations q ON q.id = e.query_id "
                "LEFT JOIN observations g ON g.id = e.gold_id "
                "WHERE e.verdict = '正解' AND (%s::text IS NULL OR e.source = %s) ORDER BY q.timestamp, e.id",
                (source, source),
            )
            rows = cur.fetchall()
        by_query: "dict[str, Case]" = {}
        dropped = 0
        for r in rows:
            qid, gold, viewpoint = (
                str(_get(r, "query_id", 0)),
                str(_get(r, "gold_id", 1)),
                str(_get(r, "viewpoint", 2)),
            )
            at, gid = _get(r, "qt", 4), _get(r, "gid", 5)
            if at is None or gid is None:
                dropped += 1
                continue
            old = by_query.get(qid)
            golds = (old.golds if old else frozenset()) | {gold}
            by_query[qid] = Case(qid, _get(r, "content", 3) or "", at, viewpoint, golds)
        return list(by_query.values()), dropped

    def search(self, query_id: str, *, viewpoint: str, words: str) -> "list[Record]":
        """本人が打った言葉（空白で区切った語をすべて含む）で、正解にできる記録を新しい順に探す（§7）。
        問いより `GAP` 以上前で、その面から見えるものだけ。"""
        terms = [f"%{w}%" for w in words.split() if w]
        if not terms:
            return []
        with self._conn.cursor() as cur:
            cur.execute(
                f"SELECT o.id, o.timestamp, o.content FROM observations q JOIN observations o "
                f"ON o.timestamp < q.timestamp - %s WHERE q.id = %s AND o.content ILIKE ALL(%s) AND {_usable('o')} "
                "AND EXISTS (SELECT 1 FROM situated_memories s WHERE s.obs_id = o.id AND s.person_id = %s) "
                "ORDER BY o.timestamp DESC LIMIT %s",
                (GAP, query_id, terms, viewpoint, SEARCH_N),
            )
            return _records(cur.fetchall())

    def golds_of(self, query_id: str) -> "list[tuple[Record, str]]":
        """その問いに付いている正解の記録と出どころ（正解にできる記録だけ・古い順）。"""
        with self._conn.cursor() as cur:
            cur.execute(
                f"SELECT g.id, g.timestamp, g.content, e.source FROM {TABLE} e JOIN observations g ON g.id = e.gold_id "
                f"WHERE e.query_id = %s AND {_usable('g')} ORDER BY g.timestamp",
                (query_id,),
            )
            rows = cur.fetchall()
        return [(_records([r])[0], str(_get(r, "source", 3))) for r in rows]

    def texts(self, ids: "list[str]") -> "dict[str, str]":
        """記録の本文（評価の道具の確かめで、正解の本文を手がかりにするため）。無い番号は入らない。"""
        with self._conn.cursor() as cur:
            cur.execute("SELECT id, content FROM observations WHERE id = ANY(%s)", (list(ids),))
            return {str(_get(r, "id", 0)): _get(r, "content", 1) or "" for r in cur.fetchall()}

    def has_pairs(self, query_id: str) -> bool:
        """その問いの、正解にできる記録の組か本人の判定が、もう表にあるか（回し直しで正解を `GOLD_MAX` 件より増やさない
        ため。本人が判定した問いには、自動で正解を足さない）。隠れた組や要約の組しか無い問いは、集め直せる。"""
        with self._conn.cursor() as cur:
            cur.execute(
                f"SELECT 1 FROM {TABLE} e LEFT JOIN observations g ON g.id = e.gold_id "
                f"WHERE e.query_id = %s AND (e.verdict <> '正解' OR (g.id IS NOT NULL AND {_usable('g')})) LIMIT 1",
                (query_id,),
            )
            return cur.fetchone() is not None

    def remove(self, query_id: str, gold_id: str) -> bool:
        """組を 1 つ外す（本人がページで外す）。外したら真。"""
        with self._conn.cursor() as cur:
            cur.execute(
                f"DELETE FROM {TABLE} WHERE query_id = %s AND gold_id = %s", (query_id, gold_id)
            )
            removed = cur.rowcount == 1
        self._conn.commit()
        return removed

    def add(self, query_id: str, gold_id: str, *, viewpoint: str, source: str) -> bool:
        """組を 1 つ書く。2 つの番号が記録にあり、正解が問いより前のときだけ書く。書いたら真（同じ組は 1 度だけ）。
        本人の組で同じ自動の組があれば、出どころを本人に書き換えて真。"""
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT q.timestamp AS qt, g.timestamp AS gt FROM observations q, observations g "
                "WHERE q.id = %s AND g.id = %s",
                (query_id, gold_id),
            )
            row = cur.fetchone()
            if not row or not _get(row, "gt", 1) < _get(row, "qt", 0):
                return False
            _lock_query(cur, query_id)
            if source == "本人":
                # 本人が正解を付けたら、その問いの判定は外す（1 つの問いに正解と判定の両方は残さない）
                cur.execute(
                    f"DELETE FROM {TABLE} WHERE query_id = %s AND verdict <> '正解'", (query_id,)
                )
            else:
                cur.execute(
                    f"SELECT 1 FROM {TABLE} WHERE query_id = %s AND verdict <> '正解'", (query_id,)
                )
                if cur.fetchone() is not None:  # 本人が判定した問いに、自動で正解を足さない
                    return False
            cur.execute(
                f"INSERT INTO {TABLE} AS e (query_id, gold_id, viewpoint, source) VALUES (%s, %s, %s, %s) "
                # 本人が付け直した自動の組は、出どころを本人にする（本人が認めた正解・見直しの指摘）。自動は本人を上書きしない。
                "ON CONFLICT (query_id, gold_id) DO UPDATE SET source = EXCLUDED.source "
                "WHERE EXCLUDED.source = '本人' AND e.source <> '本人'",
                (query_id, gold_id, viewpoint, source),
            )
            wrote = cur.rowcount == 1
        self._conn.commit()
        return wrote

    def verdict_of(self, query_id: str) -> "str | None":
        """本人がその問いに残した判定（`VERDICTS` のどれか）。無ければ None。"""
        with self._conn.cursor() as cur:
            cur.execute(
                f"SELECT verdict FROM {TABLE} WHERE query_id = %s AND verdict <> '正解' LIMIT 1",
                (query_id,),
            )
            row = cur.fetchone()
        return None if row is None else str(_get(row, "verdict", 0))

    def mark(self, query_id: str, verdict: str, *, viewpoint: str) -> None:
        """本人の判定を残す（正解の無い問い）。その問いの自動の正解と前の判定は外す。判定は `VERDICTS` のどれか。
        本人の正解がある問いには付けない（ValueError）。"""
        if verdict not in VERDICTS:
            raise ValueError(f"知らない判定：{verdict}")
        with self._conn.cursor() as cur:
            _lock_query(cur, query_id)
            cur.execute(
                f"SELECT 1 FROM {TABLE} WHERE query_id = %s AND verdict = '正解' AND source = '本人'",
                (query_id,),
            )
            if cur.fetchone() is not None:
                # 本人の正解がある問いには判定を付けない（スマホで誤って押して、付けた正解を消さないため・見直しの指摘）
                self._conn.rollback()
                raise ValueError("本人の正解がある問いには、判定を付けない")
            cur.execute(f"DELETE FROM {TABLE} WHERE query_id = %s", (query_id,))
            cur.execute(
                f"INSERT INTO {TABLE} (query_id, gold_id, viewpoint, source, verdict) VALUES (%s, NULL, %s, '本人', %s)",
                (query_id, viewpoint, verdict),
            )
        self._conn.commit()

    def unmark(self, query_id: str) -> bool:
        """本人の判定を外す。外したら真。"""
        with self._conn.cursor() as cur:
            cur.execute(
                f"DELETE FROM {TABLE} WHERE query_id = %s AND verdict <> '正解'", (query_id,)
            )
            removed = cur.rowcount > 0
        self._conn.commit()
        return removed
