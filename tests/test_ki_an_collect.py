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


# --- 評価：正解の順位 ---


def test_the_rank_counts_only_records_before_the_query():
    """順位は、問いより前の記録だけで数える（**反証の側**：問い自身と後の記録を数えると、正解の順位が下がる）。"""
    from familiar_agent.store.recall_eval import rank_of

    q = T0 + timedelta(days=3)
    got = [
        ("query", q, "発話"),
        ("later", q + timedelta(days=1), "発話"),
        (
            "summary",
            T0 + timedelta(hours=12),
            "記憶",
        ),  # 後から書く要約は、当時は無かったことがあるので数えない
        ("other", T0, "発話"),
        ("gold", T0 + timedelta(days=1), "発話"),
        ("no-time", None, "発話"),
    ]
    assert rank_of(got, {"gold"}, query_at=q) == 2
    assert rank_of(got, {"missing"}, query_at=q) is None


def test_pairs_are_grouped_by_query_and_vanished_records_are_left_out(db):
    conn = db.conn()
    g1 = _obs(conn, "前の話 1", T0)
    g2 = _obs(conn, "前の話 2", T0 + timedelta(hours=1))
    q = _obs(conn, "覚えてないの？", T0 + timedelta(days=1))
    s = _store(db)
    s.add(q, g1, viewpoint=PAPA, source="自動")
    s.add(q, g2, viewpoint=PAPA, source="自動")
    with conn.cursor() as cur:
        cur.execute("DELETE FROM observations WHERE id = %s", (g2,))
    conn.commit()
    cases, dropped = s.cases()
    assert [(c.query_id, c.viewpoint, c.golds) for c in cases] == [(q, PAPA, frozenset({g1}))]
    assert dropped == 1


def test_texts_are_read_by_record_number(db):
    conn = db.conn()
    a = _obs(conn, "前の話", T0)
    assert _store(db).texts([a, str(uuid.uuid4())]) == {a: "前の話"}


def test_hidden_records_are_not_candidates_nor_counted_golds(db):
    """隠れた記録（置き換えられた・畳まれた）は、想起が返さない。候補にせず、評価でも外す（**反証の側**：入れると、
    想起がどう良くなっても当たらない正解が残る）。"""
    from tests.hidden_helper import hide

    conn = db.conn()
    query = _obs(conn, "合宿のこと覚えてないの？", T0 + timedelta(days=3))
    _face(conn, query, PAPA, vec=1)
    old = _obs(conn, "合宿は来週（古い版）", T0)
    _face(conn, old, PAPA, vec=1)
    new = _obs(conn, "合宿は再来週", T0 + timedelta(hours=1))
    _face(conn, new, PAPA, vec=1)
    with conn.cursor() as cur:
        hide(cur, old, new)
    conn.commit()
    s = _store(db)
    got = {c.id for c in s.candidates(query, viewpoint=PAPA)}
    assert new in got and old not in got
    s.add(query, old, viewpoint=PAPA, source="自動")
    assert s.has_pairs(query) is False  # 隠れた組しか無い問いは、集め直せる
    cases, dropped = s.cases()
    assert cases == [] and dropped == 1


# --- 本人が正解を付ける（§7） ---


def test_summaries_written_later_are_not_candidates_nor_counted(db):
    """休むときに後から書く要約（その日の要約・人物・まとめ）は、時刻が日や月の終わりでも、問いの時点には無かったことがある。
    候補にせず、評価でも外す（**反証の側**：入れると、当時は思い出せなかった記録を正解にしうる）。"""
    conn = db.conn()
    query = _obs(conn, "合宿のこと覚えてないの？", T0 + timedelta(days=3))
    _face(conn, query, PAPA, vec=1)
    raw = _obs(conn, "合宿は来週", T0)
    _face(conn, raw, PAPA, vec=1)
    summary = _obs(conn, "合宿の話をした日", T0 + timedelta(hours=12), direction="記憶")
    _face(conn, summary, PAPA, vec=1)
    s = _store(db)
    got = {c.id for c in s.candidates(query, viewpoint=PAPA)}
    assert raw in got and summary not in got
    s.add(query, summary, viewpoint=PAPA, source="自動")
    cases, dropped = s.cases()
    assert cases == [] and dropped == 1


def test_records_are_searched_by_the_words_the_owner_types(db):
    """本人が言葉で探す。問いより 10 分以上前で、その面から見えて、隠れていない記録だけ。"""
    conn = db.conn()
    query = _obs(conn, "覚えてないの？", T0 + timedelta(days=3))
    hit = _obs(conn, "歯医者は木曜", T0)
    _face(conn, hit, PAPA)
    other_face = _obs(conn, "歯医者は金曜", T0)
    _face(conn, other_face, "e3fd2591-0000-0000-0000-000000000001")
    later = _obs(conn, "歯医者に行った", T0 + timedelta(days=4))
    _face(conn, later, PAPA)
    got = [r.id for r in _store(db).search(query, viewpoint=PAPA, words="歯医者")]
    assert got == [hit]


def test_the_label_page_escapes_family_words(monkeypatch):
    """家族の言葉は、画面で HTML として読まれないように逃がす。"""
    import importlib.util
    import sys
    from pathlib import Path

    # ページは読み込むときに環境変数と import の道を変えるので、試験のあとで戻す（見直しの指摘）。
    monkeypatch.setenv("HOLD_MIGRATIONS", "")
    monkeypatch.setattr(sys, "path", list(sys.path))

    spec = importlib.util.spec_from_file_location(
        "label_ki_an", Path(__file__).parent.parent / "scripts" / "label_ki_an.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    html = mod.render_row("<b>パパ</b>&")
    assert "<b>" not in html and "&lt;b&gt;" in html


def test_the_golds_of_a_query_are_listed_with_their_source(db):
    conn = db.conn()
    gold = _obs(conn, "前の話", T0)
    query = _obs(conn, "覚えてないの？", T0 + timedelta(days=1))
    s = _store(db)
    s.add(query, gold, viewpoint=PAPA, source="本人")
    assert [(r.id, src) for r, src in s.golds_of(query)] == [(gold, "本人")]


def test_pairs_can_be_removed_and_cases_can_be_read_by_source(db):
    """本人は正解を外せる。評価は出どころごとに読める（自動の正解は想起の見つけやすい記録に寄るため・決定 (7)）。"""
    conn = db.conn()
    g1 = _obs(conn, "前の話 1", T0)
    g2 = _obs(conn, "前の話 2", T0 + timedelta(hours=1))
    q = _obs(conn, "覚えてないの？", T0 + timedelta(days=1))
    s = _store(db)
    s.add(q, g1, viewpoint=PAPA, source="自動")
    s.add(q, g2, viewpoint=PAPA, source="本人")
    assert [c.golds for c in s.cases(source="本人")[0]] == [frozenset({g2})]
    assert [c.golds for c in s.cases(source="自動")[0]] == [frozenset({g1})]
    assert s.remove(q, g1) is True
    assert s.remove(q, g1) is False
    assert [c.golds for c in s.cases()[0]] == [frozenset({g2})]


def test_the_owner_can_confirm_an_automatic_gold(db):
    """自動で付いた正解を本人が付け直すと、出どころは「本人」になる。**反証の側**：自動が本人を上書きすることはない。"""
    conn = db.conn()
    gold = _obs(conn, "前の話", T0)
    q = _obs(conn, "覚えてないの？", T0 + timedelta(days=1))
    s = _store(db)
    s.add(q, gold, viewpoint=PAPA, source="自動")
    assert s.add(q, gold, viewpoint=PAPA, source="本人") is True
    assert [src for _, src in s.golds_of(q)] == ["本人"]
    assert s.add(q, gold, viewpoint=PAPA, source="自動") is False
    assert [src for _, src in s.golds_of(q)] == ["本人"]


def _label_module(monkeypatch):
    import importlib.util
    import sys
    from pathlib import Path

    monkeypatch.setenv("HOLD_MIGRATIONS", "")
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location(
        "label_ki_an", Path(__file__).parent.parent / "scripts" / "label_ki_an.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_label_page_writes_and_removes_through_its_handler(db, monkeypatch):
    """ページの受け手ごと、書く道を通す。「これが正解」で本人の組が入り、「外す」で消える。**反証の側**：違う合言葉では
    何も書かない。"""
    import http.client
    import threading
    from urllib.parse import urlencode

    from familiar_agent.store.recall_eval import Record

    mod = _label_module(monkeypatch)
    conn = db.conn()
    gold = _obs(conn, "前の話", T0)
    query = _obs(conn, "覚えてないの？", T0 + timedelta(days=1))
    app = mod.App([Record(query, T0 + timedelta(days=1), "覚えてないの？")], "tok")
    server = mod.Server(("127.0.0.1", 0), mod._handler(app))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def post(path: str, token: str, g: "str | None" = None) -> int:
        c = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
        body = urlencode({"i": "0", "g": gold if g is None else g, "w": ""})
        c.request(
            "POST", f"{path}?t={token}", body, {"Content-Type": "application/x-www-form-urlencoded"}
        )
        status = c.getresponse().status
        c.close()
        return status

    try:
        assert post("/pick", "wrong") == 404
        assert _count(db) == 0
        assert post("/pick", "tok") == 303
        assert [src for _, src in _store(db).golds_of(query)] == ["本人"]
        assert post("/remove", "tok") == 303
        assert _count(db) == 0
        assert post("/mark", "tok", g="記録に無い") == 303
        assert _store(db).verdict_of(query) == "記録に無い"
        assert post("/unmark", "tok") == 303
        assert _count(db) == 0
    finally:
        server.shutdown()
        server.server_close()


def test_a_silent_connection_does_not_hold_the_next_request(monkeypatch):
    """ブラウザが先に開いて黙っている接続があっても、次の頼みに答える（頼みごとをスレッドで受ける・見直しの指摘）。
    **反証の側**：1 本ずつ答える作りなら、黙った接続のあいだ次の頼みが待たされ、時間切れで落ちる。"""
    import http.client
    import socket
    import threading

    mod = _label_module(monkeypatch)
    server = mod.Server(("127.0.0.1", 0), mod._handler(mod.App([], "tok")))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    idle = socket.create_connection(("127.0.0.1", server.server_port))
    try:
        c = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
        c.request("GET", "/?t=wrong")
        assert c.getresponse().status == 404
        c.close()
    finally:
        idle.close()
        server.shutdown()
        server.server_close()


def test_the_owner_can_mark_a_query_without_a_gold(db):
    """本人は、正解の無い問いに判定（記録に無い・指摘ではない）を残せる。判定の問いは評価に入らず、自動の集めも飛ばす。
    判定を付けると正解は外れ、正解を付けると判定は外れる（1 つの問いに両方は残らない）。"""
    conn = db.conn()
    gold = _obs(conn, "前の話", T0)
    q = _obs(conn, "覚えてないの？", T0 + timedelta(days=1))
    s = _store(db)
    assert s.verdict_of(q) is None
    s.add(q, gold, viewpoint=PAPA, source="自動")
    s.mark(q, "記録に無い", viewpoint=PAPA)
    assert s.verdict_of(q) == "記録に無い"
    assert s.golds_of(q) == []
    assert s.cases(source=None) == ([], 0)
    assert s.has_pairs(q) is True  # 自動の集めはこの問いを飛ばす
    s.mark(q, "指摘ではない", viewpoint=PAPA)
    assert s.verdict_of(q) == "指摘ではない"
    assert _count(db) == 1
    s.add(q, gold, viewpoint=PAPA, source="本人")
    assert s.verdict_of(q) is None
    assert [src for _, src in s.golds_of(q)] == ["本人"]
    with pytest.raises(
        ValueError
    ):  # 本人の正解がある問いには判定を付けない（誤って押して正解を消さないため）
        s.mark(q, "指摘ではない", viewpoint=PAPA)
    assert [src for _, src in s.golds_of(q)] == ["本人"]
    assert s.remove(q, gold) is True
    s.mark(q, "指摘ではない", viewpoint=PAPA)
    assert s.unmark(q) is True
    assert s.verdict_of(q) is None and _count(db) == 0
    with pytest.raises(ValueError):
        s.mark(q, "わからない", viewpoint=PAPA)
