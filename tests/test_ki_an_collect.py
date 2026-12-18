"""記-an：想起の評価の問いを集める（`設計方針_想起を測る評価` §5）。

保存の口（`store/recall_eval`）の検め、家族の言葉の拾い方、面の決め方、正解の候補の範囲、Jev の答えの読み方を試す。
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest

from familiar_agent.backends.jev import JevAnswer
from familiar_agent.db import get_db
from familiar_agent.person_memory_manager import AGENT_SELF_ID
from familiar_agent.store.recall_eval import RecallEvalStore

T0 = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
PAPA = "43161802-0000-0000-0000-000000000001"


def _vec(i: int) -> str:
    return "[" + ",".join("1.0" if k == i else "0.0" for k in range(1024)) + "]"


def _obs(
    conn, text: str, at: datetime, *, parent: "str | None" = None, direction: str = "発話"
) -> str:
    oid = str(uuid.uuid4())
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO observations (id, content, timestamp, direction, parent_id) VALUES (%s,%s,%s,%s,%s)",
            (oid, text, at, direction, parent),
        )
    conn.commit()
    return oid


def _face(conn, oid: str, person: str, *, rel: str = "actor", vec: int = 0) -> None:
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO persons (id, name, display_name, created_at, updated_at) "
            "VALUES (%s,%s,%s,now(),now()) ON CONFLICT DO NOTHING",
            (person, f"試しの人{person[:8]}", "試しの人"),
        )
        cur.execute(
            "INSERT INTO situated_memories (id, obs_id, person_id, vector, relation_key) "
            "VALUES (%s,%s,%s,%s::vector,%s)",
            (str(uuid.uuid4()), oid, person, _vec(vec), rel),
        )
    conn.commit()


@pytest.fixture
def db():
    d = get_db()
    return d


def _store(db) -> RecallEvalStore:
    return RecallEvalStore(db.conn())


def _count(db) -> int:
    with db.lock, db.conn().cursor() as cur:
        cur.execute("SELECT count(*) AS n FROM testdata_ki_an_recall_eval")
        r = cur.fetchone()
    return int(r["n"] if isinstance(r, dict) else r[0])


def test_a_pair_is_written_only_when_the_gold_comes_before_the_query(db):
    """**反証の側**：正解が問いより後、番号が記録に無い組は書かない。"""
    conn = db.conn()
    gold = _obs(conn, "前の話", T0)
    query = _obs(conn, "覚えてないの？", T0 + timedelta(days=1))
    later = _obs(conn, "後の話", T0 + timedelta(days=2))
    s = _store(db)
    assert s.add(query, gold, viewpoint=PAPA, source="自動") is True
    assert s.add(query, gold, viewpoint=PAPA, source="自動") is False  # 同じ組は 1 度
    assert s.add(query, later, viewpoint=PAPA, source="自動") is False
    assert s.add(query, str(uuid.uuid4()), viewpoint=PAPA, source="自動") is False
    assert s.add(str(uuid.uuid4()), gold, viewpoint=PAPA, source="自動") is False
    assert _count(db) == 1


def test_family_words_leave_out_pajus_own_voices(db):
    conn = db.conn()
    word = _obs(conn, "ねえパジュ", T0)
    _obs(conn, "自分が答えた：はい", T0 + timedelta(seconds=5), parent=word)
    _obs(
        conn, "自分が答えた：おはよう", T0 + timedelta(seconds=9)
    )  # 親の無いパジュの声（19 件ある）
    own = _obs(conn, "自分がやるよ", T0 + timedelta(seconds=20))  # 「自分が」で始まる家族の言葉
    got = [w.id for w in _store(db).family_words(since=T0 - timedelta(days=1))]
    assert got == [word, own]


def test_the_viewpoint_is_the_speaker_and_otherwise_paju(db):
    conn = db.conn()
    by_papa = _obs(conn, "覚えてる？", T0)
    _face(conn, by_papa, AGENT_SELF_ID, rel="addressee")
    _face(conn, by_papa, PAPA)
    nobody = _obs(conn, "覚えてる？", T0)
    _face(conn, nobody, AGENT_SELF_ID)
    s = _store(db)
    assert s.viewpoint_of(by_papa) == PAPA
    assert s.viewpoint_of(nobody) == AGENT_SELF_ID


def test_candidates_are_earlier_than_the_conversation_and_seen_from_the_viewpoint(db):
    """候補は問いより 10 分以上前で、その面から見える記録。**反証の側**：問い自身、直前の会話、後の記録、別の面だけの記録は入らない。"""
    conn = db.conn()
    query = _obs(conn, "サッカーの合宿のこと覚えてないの？", T0 + timedelta(days=3))
    _face(conn, query, PAPA, vec=1)
    near = _obs(conn, "来週は合宿", T0)  # 面が近い
    _face(conn, near, PAPA, vec=1)
    word = _obs(conn, "サッカーの道具を買った", T0 + timedelta(days=1))  # 語が一致する
    _face(conn, word, PAPA, vec=7)
    just_before = _obs(conn, "合宿どうだった", T0 + timedelta(days=3) - timedelta(minutes=3))
    _face(conn, just_before, PAPA, vec=1)
    after = _obs(conn, "合宿の写真", T0 + timedelta(days=4))
    _face(conn, after, PAPA, vec=1)
    other_face = _obs(conn, "合宿の荷物", T0)
    _face(conn, other_face, "e3fd2591-0000-0000-0000-000000000001", vec=1)
    got = {c.id for c in _store(db).candidates(query, viewpoint=PAPA)}
    assert near in got and word in got
    assert not got & {query, just_before, after, other_face}


def test_a_query_without_a_vector_gets_only_word_candidates(db):
    """問いにベクトルが無ければ、近さの道は飛ばす（**反証の側**：飛ばさないと、無関係な記録が近さの順でない並びで入る）。"""
    conn = db.conn()
    query = _obs(conn, "合宿のこと覚えてないの？", T0 + timedelta(days=3))
    word = _obs(conn, "合宿は来週", T0)
    _face(conn, word, PAPA, vec=1)
    other = _obs(conn, "晩ごはんはカレー", T0)
    _face(conn, other, PAPA, vec=1)
    got = {c.id for c in _store(db).candidates(query, viewpoint=PAPA)}
    assert got == {word}


def test_a_query_with_pairs_already_is_known(db):
    """組のある問いは、回し直しで正解を足さない（正解は 3 件まで・見直しの指摘）。"""
    conn = db.conn()
    gold = _obs(conn, "前の話", T0)
    query = _obs(conn, "覚えてないの？", T0 + timedelta(days=1))
    s = _store(db)
    assert s.has_pairs(query) is False
    s.add(query, gold, viewpoint=PAPA, source="自動")
    assert s.has_pairs(query) is True


class _Fake:
    available = True

    def __init__(self, answers: dict) -> None:
        self.answers = answers
        self.asked: list = []

    async def ask(self, state, questions):
        self.asked.append((state, questions))
        return JevAnswer(
            ok=True,
            answers={k: self.answers.get(k, {"noul": 0.0}) for k in questions},
            model="jev-1.16.0",
        )


@pytest.mark.asyncio
async def test_the_forgot_signal_reads_the_yes_probability():
    from familiar_agent.core.jev_judges import judge_forgot

    assert await judge_forgot(
        _Fake({"forgot": {"noul": 0.62}}), text="覚えてないの？", recent=""
    ) == pytest.approx(0.62)


@pytest.mark.asyncio
async def test_gold_is_the_top_three_at_or_above_the_line():
    """正解は 0.7 以上を確率の高い順に 3 件まで。**反証の側**：0.7 未満は入らない。"""
    from familiar_agent.core.jev_judges import judge_gold

    probs = {"c0": 0.9, "c1": 0.65, "c2": 0.75, "c3": 0.95, "c4": 0.8}
    fake = _Fake({k: {"noul": v} for k, v in probs.items()})
    got = await judge_gold(
        fake, text="覚えてないの？", recent="", candidates=["a", "b", "c", "d", "e"]
    )
    assert got == [3, 0, 4]
