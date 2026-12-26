"""記憶の保存と読み出しの端（出-ep 第 6 段・`設計方針_守るべき振る舞いの検証` §4.2）。

変異テストで、間違いを入れても気づかれなかった所を見る。DB は試験用。埋め込みは偽物で、本物の模型は読まない。
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import numpy as np
import psycopg2
import psycopg2.extras
import pytest

from familiar_agent.tools.memory import ObservationMemory, _EmbeddingModel

_NOW = datetime(2026, 6, 1, 3, 4, 5, tzinfo=timezone.utc)


def _vec(i: int) -> "list[float]":
    v = np.zeros(1024, dtype=np.float32)
    v[i] = 1.0
    return v.tolist()


@pytest.fixture
def mem(monkeypatch):
    """偽の埋め込みを持つ記憶。渡された文を `seen` に残す。"""
    seen: list[str] = []

    def encode(_self, texts):
        seen.extend(texts)
        return [_vec(sum(t.encode()) % 1024) for t in texts]

    monkeypatch.setattr(_EmbeddingModel, "encode_document", encode)
    monkeypatch.setattr(_EmbeddingModel, "encode_query", encode)
    with patch.object(_EmbeddingModel, "pre_warm"):
        m = ObservationMemory()
    m.seen = seen
    # 関係は試験のあいだで消えない。前に回した分の「隠した」が、同じ id の記録に効かないようにする
    _sql("DELETE FROM relation_members")
    return m


def _sql(q: str, *args) -> "list[dict]":
    conn = psycopg2.connect(
        os.environ["DATABASE_URL"], cursor_factory=psycopg2.extras.RealDictCursor
    )
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute(q, args)
        rows = [dict(r) for r in cur.fetchall()] if cur.description else []
    conn.close()
    return rows


def _row(content: str, *, minutes: int = 0, direction: str = "発話", **cols) -> str:
    oid = uuid.uuid4().hex
    d = {
        "id": oid,
        "content": content,
        "timestamp": _NOW + timedelta(minutes=minutes),
        "direction": direction,
        "emotion": "happy",
        # 列の既定は 0.5 なので、測っていないことを書いておく
        "emotion_p": None,
        "emotion_pn": None,
        "emotion_dom": None,
        **cols,
    }
    names = ", ".join(d)
    _sql(f"INSERT INTO observations ({names}) VALUES ({', '.join(['%s'] * len(d))})", *d.values())
    return oid


def _person() -> str:
    pid = uuid.uuid4().hex
    _sql(
        "INSERT INTO persons (id, name, display_name, created_at, updated_at) "
        "VALUES (%s, %s, 'x', now(), now())",
        pid,
        pid,
    )
    return pid


# ── 埋め込みが使えないときの読み出し ──────────────────────────────


@pytest.mark.parametrize(
    "query, method, confidence", [("りんご", "keyword", 0.45), ("あ", "recency", 0.3)]
)
def test_the_fallback_returns_every_field(mem, query, method, confidence) -> None:
    oid = _row("りんご を買った", image_path="/tmp/x.jpg")
    assert mem._observations.keyword_fallback(query, 5) == [
        {
            "memory_id": oid,
            "timestamp": _NOW,
            "summary": "りんご を買った",
            "date": "2026-06-01",
            "time": "12:04",
            "direction": "発話",
            "emotion": "happy",
            "image_path": "/tmp/x.jpg",
            "confidence": confidence,
            "retrieval_method": method,
        }
    ]


def test_the_word_fallback_uses_two_letter_words_and_at_most_four(mem) -> None:
    ids = {
        w: _row(f"{w}の話", minutes=i)
        for i, w in enumerate(["りす", "うま", "しか", "くま", "さる"])
    }
    _row("か だけ", minutes=9)
    got = mem._observations.keyword_fallback("か りす うま しか くま さる", 10)
    assert [r["memory_id"] for r in got] == [ids[w] for w in ("くま", "しか", "うま", "りす")]


@pytest.mark.parametrize("query", ["りんご", "あ"])
def test_the_fallback_keeps_the_newest_up_to_n(mem, query) -> None:
    ids = [_row(f"りんご {i}", minutes=i) for i in range(4)]
    got = mem._observations.keyword_fallback(query, 2)
    assert [r["memory_id"] for r in got] == [ids[3], ids[2]]


# ── 書き足し ────────────────────────────────────────────────


def _saved(mem, content: str, **kw) -> str:
    oid, ok = mem.save_with_id(content, direction=kw.pop("direction", "発話"), **kw)
    assert ok
    return oid


def _content(oid: str) -> str:
    return _sql("SELECT content FROM observations WHERE id = %s", oid)[0]["content"]


def test_an_added_note_is_embedded_with_the_text(mem) -> None:
    who = _person()
    oid = _saved(mem, "りんごを買った", participants=[who])
    other = _saved(mem, "みかんを買った")
    before = _sql(
        "SELECT content, vector::text AS v FROM situated_memories WHERE obs_id = %s", other
    )
    mem.seen.clear()
    assert mem._observations.append_and_reembed(oid, "赤いのを選んだ") is True
    text = "りんごを買った\n赤いのを選んだ"
    assert _content(oid) == text
    assert mem.seen == [text]
    blob = _sql("SELECT vector FROM obs_embeddings WHERE obs_id = %s", oid)[0]["vector"]
    assert np.frombuffer(bytes(blob), dtype=np.float32).tolist() == _vec(sum(text.encode()) % 1024)
    faces = _sql("SELECT content, vector::text AS v FROM situated_memories WHERE obs_id = %s", oid)
    assert {f["content"] for f in faces} == {None, f"[そばに居た] {text}"}
    want = _vec(sum(text.encode()) % 1024)
    assert all([float(x) for x in f["v"].strip("[]").split(",")] == want for f in faces)
    assert before == _sql(
        "SELECT content, vector::text AS v FROM situated_memories WHERE obs_id = %s", other
    )


def test_the_same_note_is_added_once(mem) -> None:
    oid = _saved(mem, "約束した")
    assert mem._observations.append_and_reembed(oid, "明日行く") is True
    first = _content(oid)
    assert "明日" not in first
    assert mem._observations.append_and_reembed(oid, "明日行く") is False
    # 変える前の文がもう本文にあれば、日付に変えた文が無くても足さない
    raw = _row("明日行く と言った")
    assert mem._observations.append_and_reembed(raw, "明日行く") is False
    assert _content(oid) == first and _content(raw) == "明日行く と言った"


def test_a_note_for_a_missing_record_is_refused(mem) -> None:
    assert mem._observations.append_and_reembed("無い", "x") is False
    assert mem._observations.add_about("無い", mem._person_id, tag="") is False


# ── 根づき・感情・思い出した時 ─────────────────────────────────


def _face(oid: str, person: str, n: int = 0) -> None:
    _sql(
        "INSERT INTO situated_memories (id, obs_id, person_id, relation_key, vector, groundedness_n) "
        "VALUES (%s, %s, %s, 'participant', %s::vector, %s)",
        uuid.uuid4().hex,
        oid,
        person,
        str(_vec(0)),
        n,
    )


def _n(oid: str) -> "list[int]":
    return [
        r["groundedness_n"]
        for r in _sql(
            "SELECT groundedness_n FROM situated_memories WHERE obs_id = %s ORDER BY person_id", oid
        )
    ]


def test_verdicts_move_only_what_they_name(mem) -> None:
    ids = {v: _row(v) for v in ("important", "useless", "referred", "unused", "ほか")}
    for o in ids.values():
        _face(o, mem._ctx.viewpoint, 3)
    store = mem._observations
    assert store.apply_verdicts({}) == 0
    assert store.apply_verdicts({ids["unused"]: "unused"}) == 0
    assert store.apply_verdicts({o: v for v, o in ids.items() if v != "ほか"}) == 3
    assert {v: _n(o) for v, o in ids.items()} == {
        "important": [4],
        "useless": [2],
        "referred": [3],
        "unused": [3],
        "ほか": [3],
    }
    used = _sql("SELECT obs_id FROM situated_memories WHERE last_referred_at IS NOT NULL")
    assert {r["obs_id"] for r in used} == {ids["important"], ids["referred"]}


def test_touching_marks_only_the_named_records(mem) -> None:
    a, b = _row("a"), _row("b")
    _face(a, mem._ctx.viewpoint)
    _face(b, mem._ctx.viewpoint)
    assert mem._observations.touch_recalled([]) == 0
    assert mem._observations.touch_recalled(["", a]) == 1
    got = _sql("SELECT obs_id FROM situated_memories WHERE last_recalled_at IS NOT NULL")
    assert a in {r["obs_id"] for r in got}


def test_embeddings_give_time_and_vector(mem) -> None:
    oid = _saved(mem, "りんごを買った")
    ts = _sql("SELECT timestamp FROM observations WHERE id = %s", oid)[0]["timestamp"]
    got = mem._observations.embeddings([oid, _row("埋め込みなし")])
    assert list(got) == [oid]
    assert got[oid][0] == ts
    assert np.asarray(got[oid][1]).tolist() == _vec(sum("りんごを買った".encode()) % 1024)
    assert mem._observations.embeddings([]) == {}


# ── 保存の本体 ──────────────────────────────────────────────


def _put(mem, payload: dict, oid: "str | None" = None, **kw) -> "str | None":
    return mem._observations.materialize_save_event(oid or uuid.uuid4().hex, payload, **kw)


def _obs(oid: str) -> dict:
    return _sql("SELECT * FROM observations WHERE id = %s", oid)[0]


def test_an_empty_record_is_not_written(mem) -> None:
    assert _put(mem, {"content": "  "}) is None
    assert _put(mem, {}) is None
    assert _sql("SELECT id FROM observations") == []


def test_every_field_of_a_record_is_written(mem, tmp_path) -> None:
    from PIL import Image

    Image.new("RGB", (2000, 1000), (255, 0, 0)).save(tmp_path / "a.png")
    parent = _row("親")
    pad = {"p": 0.8, "pn": 0.15, "a": 0.55, "dom": 0.6}
    oid = _put(
        mem,
        {
            "content": " りんごを買った ",
            "direction": "発話",
            "emotion": "happy",
            "image_path": str(tmp_path / "a.png"),
            "emotion_pad": pad,
            "parent_id": parent,
            "at": "2026-06-01T03:04:05+00:00",
        },
        "e1",
    )
    assert oid == "e1"
    r = _obs("e1")
    assert (r["content"], r["direction"], r["emotion"]) == ("りんごを買った", "発話", "happy")
    assert (r["timestamp"], r["parent_id"]) == (_NOW, parent)
    assert r["image_path"] == str(tmp_path / "a.png")
    assert [r[f"emotion_{k}"] for k in ("p", "pn", "a", "dom")] == [0.8, 0.15, 0.55, 0.6]
    from familiar_agent.emotion_pad import pad_to_search_vector

    want = pad_to_search_vector((0.8, 0.15, 0.55, 0.6))
    got = [float(x) for x in str(r["emotion_vec"]).strip("[]").split(",")]
    assert got == pytest.approx(list(want), abs=1e-5)
    # 写真は、縦横の比を保って小さくした JPEG で残る
    import base64
    import io

    raw = base64.b64decode(r["image_data"])
    with Image.open(io.BytesIO(raw)) as img:
        assert img.format == "JPEG"
        assert img.width < 2000 and img.width == 2 * img.height
    blob = _sql("SELECT vector FROM obs_embeddings WHERE obs_id = 'e1'")[0]["vector"]
    assert np.frombuffer(bytes(blob), dtype=np.float32).tolist() == _vec(
        sum("りんごを買った".encode()) % 1024
    )
    assert len(_sql("SELECT obs_id FROM obs_ruri_embeddings WHERE obs_id = 'e1'")) == 1


def test_a_record_told_nothing_gets_the_plain_values(mem) -> None:
    r = _obs(_put(mem, {"content": "x"}))
    assert (r["direction"], r["emotion"], r["image_path"], r["image_data"]) == (
        "unknown",
        "neutral",
        None,
        None,
    )
    assert (r["parent_id"], r["emotion_p"], r["emotion_pn"], r["emotion_dom"]) == (None,) * 4
    assert r["emotion_vec"] is None
    # 似た記憶が足りないときの既定 0.5 と、その 1.5 倍
    assert (r["emotion_a"], r["groundedness_g0"]) == (0.5, 0.75)


def test_a_broken_picture_does_not_stop_the_record(mem) -> None:
    r = _obs(_put(mem, {"content": "x", "image_path": "/無い.png"}))
    assert (r["image_path"], r["image_data"]) == ("/無い.png", None)


@pytest.mark.parametrize("arousal, kept", [(0.3, 0.3), (7, 1.0), (-1, 0.0)])
def test_the_measured_arousal_wins_and_stays_in_range(mem, arousal, kept) -> None:
    pad = {"p": 0.8, "pn": 0.15, "a": 0.55, "dom": 0.6}
    r = _obs(_put(mem, {"content": "x", "arousal": arousal, "emotion_pad": pad}))
    assert r["emotion_a"] == pytest.approx(kept)


def test_the_first_grounding_follows_the_novelty(mem) -> None:
    kw = dict(novelty_default=0.4, novelty_w_n=2.0)
    r = _obs(_put(mem, {"content": "a"}, **kw))
    assert (r["groundedness_g0"], r["emotion_a"]) == (pytest.approx(0.8), pytest.approx(0.4))
    r = _obs(_put(mem, {"content": "b"}, novelty_a0_cap=0.5, **kw))
    assert r["groundedness_g0"] == pytest.approx(0.5)


def test_novelty_counts_the_neighbours_it_is_told_to(mem) -> None:
    for i in range(3):
        _saved(mem, "同じ", direction=f"d{i}")
    assert _obs(_put(mem, {"content": "同じ"}, novelty_k=4))["emotion_a"] == 0.5
    near = _obs(_put(mem, {"content": "同じ", "direction": "z"}, novelty_k=3))["emotion_a"]
    assert near == pytest.approx(0.0, abs=1e-5)


def test_a_record_already_written_is_left_alone(mem) -> None:
    _put(mem, {"content": "前"}, "e1")
    assert _put(mem, {"content": "後"}, "e1") == "e1"
    assert _content("e1") == "前"


def _today() -> "tuple[datetime, str]":
    from familiar_agent.store import clock

    now = clock.now_utc()
    return now, now.astimezone(clock.local_tz()).date().isoformat()


def test_a_dated_record_sits_at_the_end_of_its_day_but_not_in_the_future(mem) -> None:
    old = _obs(_put(mem, {"content": "x", "override_date": "2026-06-01"}))["timestamp"]
    assert old.astimezone(timezone(timedelta(hours=9))).isoformat()[:16] == "2026-06-01T23:59"
    now, today = _today()
    got = _obs(_put(mem, {"content": "y", "override_date": today}))["timestamp"]
    assert abs((got - now).total_seconds()) < 60


@pytest.mark.parametrize(
    "extra, day",
    [
        ({"written_on": "2026-06-01"}, "6月2日"),
        ({"written_on": "2026-06-01", "at": "2026-07-10T03:00:00+00:00"}, "7月11日"),
        ({"written_on": "2026-06-01", "override_date": "2026-07-20"}, "7月21日"),
    ],
)
def test_tomorrow_is_counted_from_the_day_of_the_record(mem, extra, day) -> None:
    text = _content(_put(mem, {"content": "明日行く", **extra}))
    assert "明日" not in text and day in text


def test_only_the_same_words_by_the_same_writer_are_a_repeat(mem) -> None:
    from familiar_agent.person_memory_manager import AGENT_SELF_ID, DEFAULT_PERSON_ID

    p = {"content": "おはよう", "direction": "発話"}
    kw = dict(dedup_window_secs=600)
    first = _put(mem, p, "e1", writer_id=AGENT_SELF_ID, **kw)
    # 話した人が分からない記録の書き手は、自分の面に立つ
    assert _put(mem, p, "e2", writer_id=DEFAULT_PERSON_ID, **kw) == first
    other = _person()
    assert _put(mem, p, "e3", writer_id=other, **kw) == "e3"
    assert _put(mem, {**p, "direction": "内省"}, "e4", writer_id=AGENT_SELF_ID, **kw) == "e4"
    assert _put(mem, p, "e5", writer_id=AGENT_SELF_ID, dedup_window_secs=0) == "e5"
    _sql("UPDATE observations SET timestamp = now() - interval '700 seconds'")
    assert _put(mem, p, "e6", writer_id=AGENT_SELF_ID, **kw) == "e6"


def test_a_hidden_record_is_not_the_one_to_return(mem) -> None:
    from tests.hidden_helper import hide

    # 隠した関係は試験のあいだで残るので、名前は毎回変える
    seen, gone = uuid.uuid4().hex, uuid.uuid4().hex
    p = {"content": "おはよう"}
    _put(mem, p, seen)
    _put(mem, p, gone, dedup_window_secs=0)
    conn = psycopg2.connect(os.environ["DATABASE_URL"])
    with conn, conn.cursor() as cur:
        hide(cur, gone, seen)
    conn.close()
    assert _put(mem, p, "e3", dedup_window_secs=600) == seen


def test_the_people_there_get_their_own_face(mem) -> None:
    other = _person()
    _put(mem, {"content": "話"}, "e1", participants=[other])
    faces = _sql("SELECT person_id, relation_key, content FROM situated_memories")
    assert {"person_id": other, "relation_key": "present", "content": "[そばに居た] 話"} in faces
    assert "actor" in {f["relation_key"] for f in faces}


# ── 人ごとの要約（言葉の遠さのもと） ─────────────────────────────


def _person_face(content: str, person: str, axis: "list[float]", *, said: bool = False, **cols):
    """その人の面を、向きを決めた数値で 1 つ立てる。"""
    oid = _row(content, direction=cols.pop("direction", "発話" if said else "最終版"), **cols)
    v = (axis + [0.0] * 1024)[:1024]
    _sql(
        "INSERT INTO situated_memories (id, obs_id, person_id, relation_key, vector) "
        "VALUES (%s, %s, %s, %s, %s::vector)",
        uuid.uuid4().hex,
        oid,
        person,
        "actor" if said else "present",
        str(v),
    )
    return oid


def _profile(mem, person: str):
    with mem._db_lock:
        return mem._observations.person_profile(person, mem._ctx.conn())


def test_the_profile_is_the_mean_and_the_usual_distance(mem) -> None:
    who = mem._ctx.viewpoint
    from familiar_agent.mood_register import MoodPAD

    base = MoodPAD()
    calm = dict(emotion_p=base.p, emotion_pn=base.pn, emotion_dom=base.dom)
    for i in range(10):
        axis = [1.0, 0.0] if i < 5 else [0.0, 1.0]
        pad = dict(emotion_p=0.9, emotion_pn=0.1, emotion_dom=0.7) if i == 0 else calm
        _person_face(f"w{i}", who, axis, said=True, **pad)
    _person_face("測っていない", who, [1.0, 0.0])
    _person_face("測った", who, [1.0, 0.0], emotion_p=0.5, emotion_pn=0.3, emotion_dom=0.1)
    _person_face("内省は入れない", who, [0.0, 0.0, 1.0], direction="内省")
    got = _profile(mem, who)
    assert got["n"] == 12
    c = np.array([7 / 12, 5 / 12])
    assert got["centroid"][:3].tolist() == pytest.approx([*c, 0.0], abs=1e-6)
    cos = [c[0] / np.linalg.norm(c)] * 5 + [c[1] / np.linalg.norm(c)] * 5
    assert got["usual"] == pytest.approx(np.mean(cos), abs=1e-6)
    assert got["spread"] == pytest.approx(np.std(cos), abs=1e-6)
    p = got["pad"]
    assert (p.p, p.pn, p.dom) == pytest.approx((0.7, 0.2, 0.4))


def test_the_profile_needs_two_memories_and_ten_said_words(mem) -> None:
    from familiar_agent.mood_register import MoodPAD

    who = mem._ctx.viewpoint
    _person_face("w0", who, [1.0], said=True)
    assert _profile(mem, who) is None
    for i in range(1, 9):
        _person_face(f"w{i}", who, [1.0], said=True)
    got = _profile(mem, who)
    assert (got["n"], got["usual"], got["spread"]) == (9, 0.0, 0.0)
    calm = MoodPAD()
    assert (got["pad"].p, got["pad"].pn, got["pad"].dom) == (calm.p, calm.pn, calm.dom)


def test_words_folded_away_still_count_for_the_usual_distance(mem) -> None:
    from tests.hidden_helper import hide

    who = mem._ctx.viewpoint
    ids = [_person_face(f"w{i}", who, [1.0], said=True) for i in range(10)]
    keep = [_person_face(f"k{i}", who, [1.0]) for i in range(2)]
    conn = psycopg2.connect(os.environ["DATABASE_URL"])
    with conn, conn.cursor() as cur:
        for o in ids:
            hide(cur, o, keep[0])
    conn.close()
    got = _profile(mem, who)
    assert (got["n"], got["usual"]) == (2, pytest.approx(1.0))


def test_closeness_is_the_cosine_and_zero_for_nothing(mem) -> None:
    store = mem._observations
    with mem._db_lock:
        conn = mem._ctx.conn()
        a = np.asarray(_vec(0), dtype=np.float32)
        assert store.closeness(a, [3.0, 4.0] + [0.0] * 1022, conn) == pytest.approx(0.6)
        # 平均の長さは 1 より短い
        assert store.closeness(a, [0.3, 0.4] + [0.0] * 1022, conn) == pytest.approx(0.6)
        assert store.closeness(a, [0.0] * 1024, conn) == 0.0


# ── 想起の軸ごとの読み出し ──────────────────────────────────────


def _ruri(i: int, w: float = 1.0) -> str:
    v = [0.0] * 768
    v[i], v[767] = w, float(np.sqrt(1 - w * w))
    return str(v)


def _recallable(mem, i: int) -> str:
    """どの軸からも、`i` が小さいほど問いに近い記録。"""
    w = 1.0 - i * 0.1
    oid = _person_face(
        f"りんご{i}",
        mem._ctx.viewpoint,
        [w, float(np.sqrt(1 - w * w))],
        minutes=-i,
        emotion_vec=str([float(i), 0.0, 0.0, 0.0]),
    )
    _sql(
        "INSERT INTO obs_ruri_embeddings (obs_id, vector) VALUES (%s, %s::vector)", oid, _ruri(0, w)
    )
    _sql(
        "INSERT INTO obs_fact_keys (obs_id, side, sentence, vector) VALUES (%s, '答え', 'k', %s::vector)",
        oid,
        _ruri(0, w),
    )
    return oid


_AXES = {
    "by_vector": lambda s, n, ex: s.by_vector(str(_vec(0)), n, exclude_ids=ex),
    "by_words": lambda s, n, ex: s.by_words(["りんご"], n, exclude_ids=ex),
    "by_time": lambda s, n, ex: s.by_time(_NOW.timestamp(), n, exclude_ids=ex),
    "by_emotion": lambda s, n, ex: s.by_emotion("[0,0,0,0]", n, exclude_ids=ex),
    "by_ruri": lambda s, n, ex: s.by_ruri(_ruri(0), str(_vec(0)), n, exclude_ids=ex),
    "by_fact_keys": lambda s, n, ex: s.by_fact_keys(_ruri(0), str(_vec(0)), n, exclude_ids=ex),
}


@pytest.mark.parametrize("axis", _AXES)
def test_each_axis_gives_the_nearest_without_the_excluded(mem, axis) -> None:
    ids = [_recallable(mem, i) for i in range(5)]
    read = _AXES[axis]
    store = mem._observations
    assert [r["id"] for r in read(store, 9, None)] == ids
    assert [r["id"] for r in read(store, 2, None)] == ids[:2]
    assert [r["id"] for r in read(store, 2, [ids[0], ids[2]])] == [ids[1], ids[3]]


def test_the_time_axis_takes_both_sides_by_distance(mem) -> None:
    who = mem._ctx.viewpoint
    at = {m: _person_face(f"t{m}", who, [1.0], minutes=m) for m in (-30, -10, 5, 20)}
    got = mem._observations.by_time(_NOW.timestamp(), 3)
    assert [r["id"] for r in got] == [at[5], at[-10], at[20]]


@pytest.mark.parametrize("axis", ["by_ruri", "by_fact_keys"])
def test_a_record_is_shown_by_the_face_nearest_to_the_question(mem, axis) -> None:
    oid = _recallable(mem, 0)
    near = uuid.uuid4().hex
    _sql(
        "INSERT INTO situated_memories (id, obs_id, person_id, relation_key, vector) "
        "VALUES (%s, %s, %s, 'about', %s::vector)",
        near,
        oid,
        mem._ctx.viewpoint,
        str(_vec(5)),
    )
    read = getattr(mem._observations, axis)
    assert [r["facet_id"] for r in read(_ruri(0), str(_vec(5)), 3)] == [near]
    assert [r["relation_key"] for r in read(_ruri(0), str(_vec(0)), 3)] == ["present"]


@pytest.mark.parametrize("call", ["by_ruri", "by_fact_keys", "ruri_cosines", "fact_key_cosines"])
def test_a_failed_second_head_says_which_one(mem, caplog, call) -> None:
    second = ["x"] if call.endswith("cosines") else str(_vec(0))
    args = ("壊れた", second) if call.endswith("cosines") else ("壊れた", second, 3)
    assert not getattr(mem._observations, call)(*args)
    assert [r.getMessage().split()[0] for r in caplog.records if r.levelname == "WARNING"] == [call]


def test_word_counts_of_nothing_are_zero(mem) -> None:
    assert mem._observations.word_counts(["りんご"]) == ({"りんご": 0}, 0)


def test_several_faces_are_read_by_the_nearest_one(mem) -> None:
    from familiar_agent.person_memory_manager import DEFAULT_PERSON_ID

    oid = _row("x")
    for person, axis in ((mem._ctx.viewpoint, [1.0]), (DEFAULT_PERSON_ID, [0.6, 0.8])):
        _sql(
            "INSERT INTO situated_memories (id, obs_id, person_id, relation_key, vector) "
            "VALUES (%s, %s, %s, 'present', %s::vector)",
            uuid.uuid4().hex,
            oid,
            person,
            str((axis + [0.0] * 1024)[:1024]),
        )
    cos = mem._observations.situated_cosines
    q = str(_vec(0))
    assert cos(q, [oid], DEFAULT_PERSON_ID) == {oid: pytest.approx(0.6)}
    assert cos(q, [oid], [DEFAULT_PERSON_ID, mem._ctx.viewpoint]) == {oid: pytest.approx(1.0)}


def test_touching_nothing_that_is_there_counts_zero(mem) -> None:
    assert mem._observations.touch_recalled(["無い"]) == 0


def test_the_reason_for_hiding_is_kept(mem) -> None:
    old, new = _row("古い"), _row("新しい")
    assert mem._observations.mark_superseded(old, new, "改訂") is True
    # `relations` は試験のあいだで空にならないので、この記録の関係だけを見る
    kinds = _sql(
        "SELECT r.kind FROM relations r JOIN relation_members m ON m.relation_id = r.id "
        "WHERE m.obs_id = %s",
        old,
    )
    assert kinds == [{"kind": "改訂"}]
    assert mem._observations.mark_superseded(old, new, "改訂") is False


def test_an_about_to_check_carries_who_is_done(mem) -> None:
    start = _row("公園に行った")
    final = _row("公園の話", direction="最終版", parent_id=start)
    got = mem._observations.about_pending(5, since=_NOW - timedelta(days=1))
    assert got == [
        {"obs_id": final, "content": "公園に行った", "actor": None, "done": [], "heard": False}
    ]


def test_a_record_with_a_broken_second_head_is_still_written(mem, monkeypatch) -> None:
    monkeypatch.setattr(mem._observations, "_ruri_sql", lambda _t: "壊れた")
    assert _content(_put(mem, {"content": "x"}, "e1")) == "x"
    assert _sql("SELECT obs_id FROM obs_ruri_embeddings") == []


def test_novelty_is_one_minus_the_mean_closeness_within_zero_and_one(mem) -> None:
    who = mem._ctx.viewpoint
    for axis in ([1.0], [0.6, 0.8]):
        _person_face("近い", who, axis)
    v = np.asarray(_vec(0), dtype=np.float32)
    with mem._db_lock:
        conn = mem._ctx.conn()
        got = mem._observations.content_novelty(v, conn, k=2, default=0.9)
        assert got == pytest.approx(1 - (1.0 + 0.6) / 2)
        far = mem._observations.content_novelty(-v, conn, k=2, default=0.9)
        assert far == 1.0


def test_a_picture_is_kept_as_a_small_light_jpeg(mem, tmp_path) -> None:
    import base64
    import io

    from PIL import Image

    from familiar_agent.store import observations as o

    noise = np.random.default_rng(0).integers(0, 255, (900, 1200, 4), dtype=np.uint8)
    noise[..., 3] = 255
    Image.fromarray(noise, "RGBA").save(tmp_path / "a.png")
    want = Image.open(tmp_path / "a.png")
    want.thumbnail(o._THUMB_SIZE, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    want.convert("RGB").save(buf, format="JPEG", quality=60)
    assert base64.b64decode(o._encode_image(str(tmp_path / "a.png"))) == buf.getvalue()


# ── 休むときに読み書きする所 ─────────────────────────────────────


def test_the_materials_to_fold_are_the_live_light_ones_before_the_start(mem) -> None:
    from tests.hidden_helper import hide

    who = mem._ctx.viewpoint
    late = _row("始まったあと", minutes=10)
    old = _row("先", minutes=-5)
    faced = _person_face("後", who, [1.0], direction="観察", minutes=-2)
    _sql("UPDATE observations SET groundedness_g0 = 0.4 WHERE id = %s", faced)
    core = _person_face("核", who, [1.0], said=True, minutes=-3)
    _sql("UPDATE situated_memories SET groundedness_n = 1 WHERE obs_id = %s", core)
    folded = _row("畳んだ", minutes=-4)
    _row("ほかの向き", minutes=-4, direction="内省")
    conn = psycopg2.connect(os.environ["DATABASE_URL"])
    with conn, conn.cursor() as cur:
        hide(cur, folded, late)
    conn.close()
    store = mem._observations
    assert store.fold_materials((), before=_NOW) == []
    got = store.fold_materials(("発話", "観察"), before=_NOW)
    assert [r["id"] for r in got] == [old, faced]
    assert {k: got[1][k] for k in ("content", "direction", "emotion", "groundedness_n")} == {
        "content": "後",
        "direction": "観察",
        "emotion": "happy",
        "groundedness_n": 0,
    }
    assert got[1]["groundedness_g0"] == pytest.approx(0.4)


def test_the_people_a_record_is_about_are_listed_in_order(mem) -> None:
    oid = _saved(mem, "三人の話")
    people = sorted(_person() for _ in range(3))
    for p in reversed(people):
        assert mem._observations.add_about(oid, p, tag="[自分のこと] ") is True
    assert mem._observations.about_persons(oid) == people
    assert mem._observations.about_persons(_row("ほか")) == []


def test_a_core_record_names_the_people_who_hold_it(mem) -> None:
    oid = _row("核の話")
    a, b = _person(), _person()
    _face(oid, a, 1)
    _face(oid, b, 5)
    (got,) = [r for r in mem._observations.core_records() if r["obs_id"] == oid]
    assert got["person_ids"] == [b, a]
    assert got["groundedness_n"] == 5
    assert got["vector"] == _vec(0)


def test_writes_to_a_missing_record_count_zero(mem) -> None:
    store = mem._observations
    assert store.set_groundedness("無い", 2) == 0
    assert store.set_groundedness("無い", 2, by=True) == 0
    assert store.set_emotion("無い", 0.1, 0.2, 0.3) is None
    assert store.decay_groundedness(1) == 0


def test_a_flat_arousal_stays_flat_when_the_feeling_is_measured(mem) -> None:
    oid = _put(mem, {"content": "x", "arousal": 0.0})
    pad = mem._observations.set_emotion(oid, 0.8, 0.2, 0.6)
    assert (pad.p, pad.pn, pad.a, pad.dom) == (0.8, 0.2, 0.0, 0.6)
    assert _obs(oid)["emotion_a"] == 0.0


def test_the_core_wears_down_one_step_at_a_time(mem) -> None:
    oid = _row("x")
    _face(oid, mem._ctx.viewpoint, 3)
    assert mem._observations.decay_groundedness(0) == 0
    assert mem._observations.decay_groundedness(1) == 1
    assert _n(oid) == [2]


def test_an_added_note_drops_only_its_own_replacements(mem) -> None:
    from familiar_agent.store.relations import KIND_REPLACE, RelationStore

    a, b, c = (_saved(mem, t) for t in ("一つ目", "二つ目", "三つ目"))
    rel = RelationStore(mem._ctx)
    gone = rel.add(KIND_REPLACE, [(a, "旧い事実", 1), (b, "新しい事実", 2)])
    kept = rel.add(KIND_REPLACE, [(b, "旧い事実", 3), (c, "新しい事実", 4)])
    assert mem._observations.append_and_reembed(a, "足した") is True
    left = {r["id"] for r in _sql("SELECT id FROM relations WHERE id IN (%s, %s)", gone, kept)}
    assert left == {kept}


def test_told_nothing_it_looks_back_thirty_seconds_and_at_seven_neighbours(mem) -> None:
    """やり直しの列は幅も件数も渡さずに書く。"""
    for i in range(7):
        _put(mem, {"content": "x", "direction": f"d{i}"}, f"e{i}")
    assert _obs("e6")["emotion_a"] == 0.5
    assert _obs(_put(mem, {"content": "x", "direction": "z"}))["emotion_a"] == pytest.approx(0)
    _sql("UPDATE observations SET timestamp = now() - interval '30.5 seconds'")
    assert _put(mem, {"content": "x", "direction": "d0"}, "new") == "new"
    assert _put(mem, {"content": "x", "direction": "d0"}, "again") == "new"


def test_a_window_of_one_second_still_looks_for_a_repeat(mem) -> None:
    _put(mem, {"content": "x"}, "e1")
    _sql("UPDATE observations SET timestamp = now() + interval '1 hour'")
    assert _put(mem, {"content": "x"}, "e2", dedup_window_secs=1) == "e1"


def test_a_second_head_that_cannot_even_step_back_does_not_stop_the_record(mem) -> None:
    from unittest.mock import MagicMock

    cur = MagicMock()
    cur.execute.side_effect = RuntimeError("書けない")
    mem._observations._write_ruri(cur, "e1", "[1]")
    assert [c.args[0] for c in cur.execute.call_args_list] == [
        "SAVEPOINT ruri_write",
        "ROLLBACK TO SAVEPOINT ruri_write",
    ]
