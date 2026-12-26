"""思い出すとき、どの口へ何を渡して引くか（出-ep 第 7 段・`設計方針_守るべき振る舞いの検証` §4.2）。

記録の置き場は偽物にして、渡したものと返りを見る。似ている順や時刻順そのものは、置き場の試験が DB で見る。
"""

from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from familiar_agent import diffuse_store
from familiar_agent.config import MemoryConfig, RecallWeights
from familiar_agent.core.keyword_rules import rank_boost
from familiar_agent.db import vec_to_sql
from familiar_agent.emotion_pad import pad_to_search_vector
from familiar_agent.person_memory_manager import AGENT_SELF_ID, DEFAULT_PERSON_ID
from familiar_agent.store.situated import _situated_vector
from familiar_agent.tools import memory as memory_mod
from familiar_agent.tools.memory import ObservationMemory

_NOW = datetime(2026, 6, 1, 3, 0, tzinfo=timezone.utc)
_MU = np.full(1024, 0.02, dtype=np.float32)
_Q = np.zeros(1024, dtype=np.float32)
_Q[3] = 1.0
_MOOD = SimpleNamespace(p=0.6, pn=0.3, a=0.4, dom=0.5)


def _row(oid: str, **kw) -> dict:
    return {
        "id": oid,
        "score": 0.5,
        "person_id": "p1",
        "relation_key": "present",
        "timestamp": _NOW,
        "last_recalled_at": None,
        "groundedness_g0": 0.5,
        "groundedness_n": 0,
        "content": f"{oid} の中身",
        "direction": "発話",
        "emotion": "happy",
        "image_path": None,
        "parent_id": None,
        "emotion_p": None,
        "emotion_pn": None,
        "emotion_a": 0.5,
        "emotion_dom": None,
        **kw,
    }


@pytest.fixture
def world(monkeypatch):
    """どの軸も空を返す記憶。試験ごとに、見たい軸にだけ記録を置く。"""
    monkeypatch.setenv("DIFFUSE_RECALL", "0")
    monkeypatch.setattr(memory_mod, "load_current_mood", lambda: _MOOD)
    m = ObservationMemory.__new__(ObservationMemory)
    m._person_id = "p1"
    m._embedder = MagicMock()
    m._embedder.encode_query.return_value = [_Q.tolist()]
    m._ruri = MagicMock()
    m._ruri.encode_query.return_value = [[0.5, 0.25]]
    m._situated = MagicMock()
    m._situated._embedding_mu.return_value = _MU
    s = m._observations = MagicMock()
    for axis in ("by_vector", "by_time", "by_ids", "by_emotion", "by_words", "by_ruri"):
        getattr(s, axis).return_value = []
    s.by_fact_keys.return_value = []
    s.word_counts.return_value = ({}, 0)
    s.situated_cosines.return_value = {}
    s.ruri_cosines.return_value = {}
    s.fact_key_cosines.return_value = {}
    return m, s


_QSQL = vec_to_sql(_situated_vector(_Q, _MU).tolist())
_RSQL = vec_to_sql([0.5, 0.25])
_MOOD_SQL = "[" + ",".join(f"{v:.6f}" for v in pad_to_search_vector((0.6, 0.3, 0.4, 0.5))) + "]"


def test_every_axis_gets_the_cue_the_size_and_what_to_leave_out(world) -> None:
    m, s = world
    n = MemoryConfig().recall_primary_n
    s.word_counts.return_value = ({"キャンプ": 1}, 100)
    m.recall("キャンプ", exclude_ids=["x"], time_ref=123.0)
    m._embedder.encode_query.assert_called_once_with(["キャンプ"])
    m._ruri.encode_query.assert_called_once_with(["キャンプ"])
    s.by_vector.assert_called_once_with(_QSQL, n, exclude_ids=["x"])
    s.by_time.assert_called_once_with(123.0, n, exclude_ids=["x"])
    s.by_emotion.assert_called_once_with(_MOOD_SQL, n, exclude_ids=["x"])
    s.word_counts.assert_called_once_with(["キャンプ"])
    s.by_words.assert_called_once_with(["キャンプ"], n, exclude_ids=["x"])
    cfg = MemoryConfig()
    s.by_ruri.assert_called_once_with(_RSQL, _QSQL, cfg.ruri_primary_n, exclude_ids=["x"])
    s.by_fact_keys.assert_called_once_with(_RSQL, _QSQL, cfg.fact_keys_primary_n, exclude_ids=["x"])


def test_a_long_cue_is_cut_for_the_vector_but_not_for_the_words(world) -> None:
    from familiar_agent.config import AgentConfig

    m, s = world
    top = AgentConfig().completion_content_max
    cue = ("本を読んだ。" * top)[:top]
    m.recall(cue + "。キャンプ")
    m._embedder.encode_query.assert_called_once_with([cue])
    m._ruri.encode_query.assert_called_once_with([cue])
    assert "キャンプ" in s.word_counts.call_args.args[0]


def test_common_words_are_not_searched(world) -> None:
    m, s = world
    s.word_counts.return_value = ({"キャンプ": 100}, 100)
    m.recall("キャンプ")
    s.by_words.assert_not_called()
    m.recall("")
    s.word_counts.assert_called_once()


def test_axes_with_no_weight_or_no_material_are_skipped(world, monkeypatch, caplog) -> None:
    m, s = world
    monkeypatch.setenv("RECALL_W_T", "0")
    monkeypatch.setenv("RECALL_W_E", "0")
    m._ruri.encode_query.return_value = None
    m.recall("x")
    for axis in (s.by_time, s.by_emotion, s.by_ruri, s.by_fact_keys):
        axis.assert_not_called()
    monkeypatch.setenv("RECALL_W_T", "0.5")
    monkeypatch.setenv("RECALL_W_E", "0.5")
    m.recall("x")
    s.by_time.assert_called_once()
    s.by_emotion.assert_called_once()

    def unreadable():
        raise RuntimeError("x")

    monkeypatch.setattr(memory_mod, "load_current_mood", unreadable)
    m.recall("x")
    s.by_emotion.assert_called_once()
    assert [r.levelname for r in caplog.records if r.levelname != "INFO"] == ["WARNING"]


def test_the_time_axis_starts_from_now_unless_told(world) -> None:
    m, s = world
    before = datetime.now(timezone.utc).timestamp()
    m.recall("x")
    assert before <= s.by_time.call_args.args[0] <= datetime.now(timezone.utc).timestamp()


@pytest.mark.parametrize(
    "axis", ["by_vector", "by_time", "by_emotion", "by_words", "by_ruri", "by_fact_keys"]
)
def test_a_record_found_on_any_one_axis_is_recalled(world, axis) -> None:
    m, s = world
    s.word_counts.return_value = ({"キャンプ": 1}, 100)
    getattr(s, axis).return_value = [_row("a", score=0.4)]
    s.situated_cosines.return_value = {"a": 0.4}
    (got,) = m.recall("キャンプ", time_ref=_NOW.timestamp())
    assert got["memory_id"] == "a" and got["confidence"] == pytest.approx(0.7)
    if axis == "by_vector":
        s.situated_cosines.assert_not_called()
    else:
        s.situated_cosines.assert_called_once_with(_QSQL, ["a"], ["p1"])
    s.ruri_cosines.assert_called_once_with(_RSQL, ["a"])
    s.fact_key_cosines.assert_called_once_with(_RSQL, [] if axis == "by_fact_keys" else ["a"])
    s.touch_recalled.assert_called_once_with(["a"])


def test_what_is_recalled_carries_every_field(world) -> None:
    m, s = world
    when = _NOW - timedelta(days=1)
    felt = {"emotion_p": 0.1, "emotion_pn": 0.2, "emotion_a": 0.3, "emotion_dom": 0.4}
    s.by_vector.return_value = [
        _row(
            "a",
            facet_id="f1",
            timestamp=when,
            last_recalled_at=_NOW,
            groundedness_n=2,
            image_path="絵",
            parent_id="親",
            **felt,
        )
    ]
    (got,) = m.recall("x", time_ref=_NOW.timestamp())
    pad = got.pop("emotion_pad")
    assert (pad.p, pad.pn, pad.a, pad.dom) == (0.1, 0.2, 0.3, 0.4)
    assert got.pop("fit") > 0
    assert got.pop("groundedness") == memory_mod._derive_groundedness(0.5, 2)
    assert got == {
        "memory_id": "a",
        "facet_id": "f1",
        "person_id": "p1",
        "relation_key": "present",
        "timestamp": when,
        "summary": "a の中身",
        "groundedness_g0": 0.5,
        "groundedness_n": 2,
        "last_recalled_at": _NOW,
        "date": memory_mod._ts_to_date(when),
        "time": memory_mod._ts_to_time(when),
        "direction": "発話",
        "emotion": "happy",
        "image_path": "絵",
        "parent_id": "親",
        "confidence": 0.75,
        "retrieval_method": "semantic",
    }


def test_the_fit_is_the_score_plus_the_ranks_and_stops_at_one(world) -> None:
    m, s = world
    cfg = MemoryConfig()
    a, b = (
        _row("a", score=0.8, emotion_p=0.6, emotion_pn=0.3, emotion_dom=0.5),
        _row("b", score=0.2),
    )
    s.by_vector.return_value = [a, b]
    s.by_time.return_value = [b, a]
    s.by_ruri.return_value = [_row("b", score=0.9)]
    s.by_fact_keys.return_value = [_row("a", score=0.95)]
    s.ruri_cosines.return_value = {"b": 0.9, "a": 0.8}
    ref = _NOW + timedelta(days=2)
    w = RecallWeights(0.9, 0.8, 0.7, 0.6, 0.5)
    got = {r["memory_id"]: r["fit"] for r in m.recall("x", time_ref=ref.timestamp(), weights=w)}

    def score(row, ruri, ranks):
        parts = memory_mod._score_breakdown(
            row["score"],
            _NOW,
            None,
            0.5,
            0,
            obs_pad=memory_mod._obs_pad_of(row),
            mood_pad=(0.6, 0.3, 0.4, 0.5),
            half_life_days=cfg.recall_half_life_days,
            reference_epoch=ref.timestamp(),
            floor=cfg.recall_time_floor,
            c_lo=cfg.recall_c_lo,
            c_hi=cfg.recall_c_hi,
            w_r=0.9,
            w_t=0.8,
            w_e=0.7,
            w_g=0.6,
            w_p=0.5,
            sigma=cfg.recall_emotion_sigma,
            ruri_cosine=ruri,
            ruri_c_lo=cfg.ruri_c_lo,
            ruri_c_hi=cfg.ruri_c_hi,
        )
        return parts.fit + rank_boost(ranks)

    # 鍵の文が本文より近ければ、近いほうを使う。Ruri と鍵の文の順位は 1 本にまとめて 1 回だけ足す
    assert got == {
        "a": pytest.approx(score(a, 0.95, [1, 2, 1])),
        "b": pytest.approx(score(b, 0.9, [2, 1, 2])),
    }
    s.by_vector.return_value = [_row("c", score=1.0, groundedness_g0=1.0)]
    s.by_time.return_value = []
    (top,) = [r for r in m.recall("x", time_ref=_NOW.timestamp()) if r["memory_id"] == "c"]
    assert top["fit"] <= 1.0


def test_the_nearer_of_the_text_and_its_facts_is_used(world) -> None:
    m, s = world
    s.by_vector.return_value = [_row(k, score=0.1) for k in "abc"]
    s.ruri_cosines.return_value = {"a": 0.95, "b": 0.8}
    s.fact_key_cosines.return_value = {"a": 0.8, "b": 0.95, "c": 0.95}
    fits = {r["memory_id"]: r["fit"] for r in m.recall("x", time_ref=_NOW.timestamp())}
    assert fits["a"] - rank_boost([1]) == pytest.approx(fits["b"] - rank_boost([2]))
    assert fits["c"] - rank_boost([3]) == pytest.approx(fits["b"] - rank_boost([2]))


def test_the_ends_and_the_width_of_the_settings_are_used(world, monkeypatch) -> None:
    m, s = world
    row = _row("a", score=0.5, emotion_p=0.9, emotion_pn=0.1, emotion_dom=0.5)
    s.by_vector.return_value = [row]

    def fit() -> float:
        return m.recall("x", time_ref=_NOW.timestamp())[0]["fit"]

    base = fit()
    for name, value, up in (
        ("RECALL_C_LO", "0.4", False),
        ("RECALL_C_HI", "0.6", True),
        ("RECALL_EMOTION_SIGMA", "9", True),
    ):
        with monkeypatch.context() as env:
            env.setenv(name, value)
            assert (fit() > base) is up and fit() != pytest.approx(base), name


def test_only_the_nearest_fifty_by_ruri_are_lifted(world) -> None:
    m, s = world
    n = MemoryConfig().ruri_primary_n
    s.by_ruri.return_value = [_row(f"r{i}", score=0.99 - i / 1000) for i in range(n)]
    s.by_fact_keys.return_value = [_row("k", score=0.1)]
    fits = {r["memory_id"]: r["fit"] for r in m.recall("x", n=n * 2, time_ref=_NOW.timestamp())}
    assert len(fits) == n + 1 and fits["k"] == 0.0
    assert fits[f"r{n - 1}"] == pytest.approx(rank_boost([n]))


def test_the_kind_of_recall_sets_the_weights_and_the_half_life(world) -> None:
    m, s = world
    s.by_vector.return_value = [_row("a", score=1.0)]
    ref = (_NOW + timedelta(days=2)).timestamp()
    only_time = RecallWeights(0.0, 1.0, 0.0, 0.0, 0.0)
    m._ruri.encode_query.return_value = None
    lift = rank_boost([1])

    def fit(**kw):
        return m.recall("x", time_ref=ref, **kw)[0]["fit"] - lift

    base = fit(weights=only_time, time_span_days=2.0)
    assert base == pytest.approx(0.5, abs=0.2)
    assert fit(pick=lambda: (only_time, 2.0)) == pytest.approx(base)
    assert fit(pick=lambda: (only_time, 200.0), time_span_days=2.0) == pytest.approx(base)
    plain = fit(weights=only_time)
    assert plain == pytest.approx(fit(pick=lambda: (only_time, None)))
    assert plain != pytest.approx(base)
    s.by_vector.return_value = []
    pick = MagicMock()
    m.recall("x", pick=pick)
    pick.assert_not_called()


def test_the_floor_drops_a_weak_record_but_never_an_open_one(world) -> None:
    m, s = world
    s.by_vector.return_value = [
        _row("強い", score=0.9),
        _row("弱い", score=0.0),
        _row("版", score=0.0),
    ]
    got = m.recall("x", min_score=0.1, open_ids=["版"], n=5)
    assert [r["memory_id"] for r in got] == ["版", "強い"]
    exact = next(r["fit"] for r in m.recall("x", n=5, time_ref=0.0) if r["memory_id"] == "弱い")
    assert "弱い" in {r["memory_id"] for r in m.recall("x", min_score=exact, n=5, time_ref=0.0)}
    assert len(m.recall("x")) == 3
    s.by_vector.return_value = [_row(str(i)) for i in range(5)]
    assert len(m.recall("x")) == 3


def test_an_open_version_is_brought_in_by_name(world) -> None:
    m, s = world
    s.by_vector.return_value = [_row("a")]
    s.by_ids.return_value = [
        _row("版", direction="求め", parent_id="親"),
        _row("言葉", direction="求め"),
        _row("印", direction="観察", parent_id="親"),
    ]
    got = m.recall("x", open_ids=["a", "版", "除く"], exclude_ids=["除く"], n=5)
    s.by_ids.assert_called_once_with(["版"])
    s.situated_cosines.assert_called_once_with(_QSQL, ["版"], ["p1"])
    assert [r["memory_id"] for r in got] == ["a", "版"]
    # 開いた記録は根づきを下限まで持ち上げる
    plain = {r["memory_id"]: r["fit"] for r in m.recall("x", n=5, time_ref=0.0)}
    held = {r["memory_id"]: r["fit"] for r in m.recall("x", n=5, time_ref=0.0, open_ids=["a"])}
    assert held["a"] > plain["a"]


def test_the_people_there_are_searched_and_weighed(world, monkeypatch) -> None:
    m, s = world
    s.by_vector.side_effect = [[_row("a")], [_row("b")], [_row("a"), _row("c")]]
    s.situated_cosines.side_effect = lambda q, ids, who: (
        {i: 0.3 for i in ids}
        if isinstance(who, list)
        else {"b": 0.6}
        if who == "q1"
        else {"b": 0.5}
    )
    got = m.recall("x", present_others=["q1", "q2"], exclude_ids=["x"], n=5)
    n = MemoryConfig().recall_primary_n
    assert [(c.args, c.kwargs) for c in s.by_vector.call_args_list] == [
        ((_QSQL, n), {"exclude_ids": ["x"]})
    ] * 3
    assert {r["memory_id"] for r in got} == {"a", "b", "c"}
    assert [c.args for c in s.situated_cosines.call_args_list] == [
        (_QSQL, ["b", "c"], ["p1"]),
        (_QSQL, ["a", "b", "c"], "q1"),
        (_QSQL, ["a", "b", "c"], "q2"),
    ]
    fits = {r["memory_id"]: r["fit"] for r in got}
    # b と c は言葉の近さも順位もほぼ同じで、違いは居る人との近さだけ
    assert fits["b"] > fits["c"] * 1.2
    monkeypatch.setenv("RECALL_PRESENCE_EXPAND", "0")
    s.by_vector.reset_mock(side_effect=True)
    s.by_vector.return_value = [_row("a")]
    m.recall("x", present_others=["q1"])
    s.by_vector.assert_called_once()


def test_company_is_joined_so_that_each_adds_a_little(world) -> None:
    m, s = world
    s.situated_cosines.side_effect = lambda q, ids, who: {"q1": {"a": 0.6}, "q2": {"a": 0.5}}[who]
    got = m._presence_correlation(_Q, ["a", "b"], ["q1", "q2"], c_lo=0.0, c_hi=1.0)
    assert got == {"a": pytest.approx(0.8), "b": 0.0}
    assert s.situated_cosines.call_args.args == (_QSQL, ["a", "b"], "q2")
    got = m._presence_correlation(_Q, ["a"], ["q1"], c_lo=0.5, c_hi=0.7)
    assert got == {"a": pytest.approx(0.5)}
    assert m._presence_correlation(_Q, [], ["q1"], c_lo=0.0, c_hi=1.0) == {}
    assert m._presence_correlation(_Q, ["a"], [], c_lo=0.0, c_hi=1.0) == {}


def test_everyone_who_spoke_is_searched_but_counted_once(world) -> None:
    m, s = world
    m._others = ("p2",)
    n = MemoryConfig().recall_primary_n
    s.by_vector.return_value = [_row("a", person_id="p2"), _row("b"), _row("a", content="自分の面")]
    s.by_time.return_value = [_row("c", person_id="p2")]
    got = {r["memory_id"]: r for r in m.recall("x", n=5)}
    assert s.by_vector.call_args.args == (_QSQL, n * 2)
    assert s.by_time.call_args.args[1] == s.by_emotion.call_args.args[1] == n * 2
    assert got["a"]["summary"] == "自分の面"
    s.situated_cosines.assert_called_once_with(_QSQL, ["c"], ["p1", "p2"])
    s.by_vector.return_value = [_row(f"r{i}") for i in range(n + 5)]
    s.by_time.return_value = []
    assert len(m.recall("x", n=n * 3)) == n


def test_nothing_found_falls_back_to_the_words_only_without_a_floor(world, caplog) -> None:
    m, s = world
    assert m.recall("x", n=4) is s.keyword_fallback.return_value
    s.keyword_fallback.assert_called_once_with("x", 4)
    assert m.recall("x", min_score=0.1) == []
    s.by_vector.side_effect = RuntimeError("DB")
    assert m.recall("x") == []
    s.keyword_fallback.assert_called_once()
    s.by_vector.side_effect = TypeError("署名")
    with pytest.raises(TypeError):
        m.recall("x")


def test_the_log_counts_which_head_won(world, caplog) -> None:
    m, s = world
    caplog.set_level("INFO", logger="familiar_agent.tools.memory")
    s.by_vector.return_value = [_row("a", score=0.9), _row("b", score=0.1), _row("c", score=0.9)]
    s.ruri_cosines.return_value = {"b": 0.99}
    m.recall("x", n=5)
    m._ruri.encode_query.return_value = None
    s.by_vector.return_value = [_row(str(i), score=1.0001) for i in range(12)]
    assert m.recall("x", n=12)[0]["confidence"] == 1.0
    assert [r.getMessage() for r in caplog.records] == [
        "想起 上位 3 件の頭：bge-m3 2・Ruri 1",
        "想起 上位 10 件の頭：bge-m3 10（Ruri 休み）",
    ]


# ── 連想で足す記憶 ────────────────────────────────────────


@pytest.fixture
def web(world, monkeypatch):
    """つながりの置き場を偽物にした連想。何を渡したかを `asked` に残す。"""
    m, _ = world
    asked: dict[str, list] = {}
    m._db_lock, m._db, m._ctx = nullcontext(), MagicMock(), object()
    conn = m._db.conn.return_value
    links = MagicMock()
    first: "list[list[str]]" = []  # 渡した並びは後で伸びるので、写しを残す
    links.cooccurring.side_effect = lambda known, **kw: first.append(list(known)) or ["共起"]
    links.first = first
    links.succession_neighbors.return_value = ["前後"]
    links.experience_neighbors.return_value = ["経験"]
    monkeypatch.setattr(memory_mod, "RelationStore", lambda ctx: links if ctx is m._ctx else None)

    def fake(name, answer):
        def f(c, *a, **kw):
            assert c is conn
            asked.setdefault(name, []).append((a, kw))
            return answer(*a)

        monkeypatch.setattr(diffuse_store, name, f)

    faces = [
        {"person_id": p, "relation_key": "about"}
        for p in (AGENT_SELF_ID, DEFAULT_PERSON_ID, "p1", "p2", "q1", "q2", "q3", "q4", "q5")
    ]
    fake("fetch_relation_persons", lambda ids: faces)
    fake("recall_by_person", lambda pid: [f"{pid} の話"])
    fake("shared_memory_ids", lambda who: ["共通"])
    fake("order_ids_by_farthest", lambda ids, seed: list(ids))
    fake("order_ids_by_stalest", lambda ids, who: list(reversed(ids)))
    fake("fetch_diffuse_rows", lambda ids: [{"memory_id": i} for i in ids])
    return m, links, asked, conn


def _cfg(**kw):
    d = {"diffuse_max_add": 4, "diffuse_max_depth": 1, "diffuse_far_share": 0.5}
    return SimpleNamespace(**{**d, **kw})


def test_links_are_followed_from_what_was_recalled(web) -> None:
    m, links, asked, conn = web
    m._others = ("p2",)
    got = m._diffuse_extend([{"memory_id": "種"}], _cfg(), seed_vec=_Q, present_others=["q1", "p1"])
    known = links.cooccurring.call_args.args[0]
    assert links.first == [["種"]]
    links.cooccurring.assert_called_once_with(known, min_shared=2, limit=16, conn=conn)
    links.succession_neighbors.assert_called_once_with(known, conn=conn)
    links.experience_neighbors.assert_called_once_with(known, limit=4, conn=conn)
    assert asked["fetch_relation_persons"] == [((known,), {})]
    assert asked["recall_by_person"] == [((q,), {"limit": 4}) for q in ("q1", "q2", "q3", "q4")]
    assert asked["shared_memory_ids"] == [((["p1", "q1"],), {"limit": 4})]
    found = ["共起", *(f"q{i} の話" for i in (1, 2, 3, 4)), "共通", "前後", "経験"]
    ((ids, seed), _), ((ids2, who), _) = (
        asked["order_ids_by_farthest"][0],
        asked["order_ids_by_stalest"][0],
    )
    assert (ids, ids2, who) == (found, found, ["p1", "p2"]) and seed is _Q
    # 遠い順と、思い出していない順から、交互に取る
    assert [r["memory_id"] for r in got] == ["共起", "経験", "q1 の話", "前後"]


def test_the_share_the_depth_and_the_count_are_the_settings(web) -> None:
    m, links, asked, _ = web

    def ids(**kw):
        got = m._diffuse_extend([{"memory_id": "種"}], _cfg(**kw), seed_vec=_Q)
        return [r["memory_id"] for r in got]

    assert ids(diffuse_far_share=1.0) == ["共起", "p2 の話", "q1 の話", "q2 の話"]
    assert ids(diffuse_max_add=0) == ["経験"]  # 0 でも 1 件は足す
    links.cooccurring.reset_mock()
    links.cooccurring.side_effect = lambda known, **kw: [f"{len(known)} 件目"]
    links.succession_neighbors.return_value = links.experience_neighbors.return_value = []
    for name in ("fetch_relation_persons", "shared_memory_ids"):
        setattr(diffuse_store, name, lambda *a, **kw: [])
    assert ids(diffuse_max_depth=0) == ["1 件目"]
    assert ids(diffuse_max_depth=3) == ["1 件目", "2 件目", "3 件目"]


def test_without_a_seed_the_order_is_as_found_and_a_failure_adds_nothing(web, caplog) -> None:
    m, links, asked, _ = web
    m._person_id = DEFAULT_PERSON_ID
    got = m._diffuse_extend(
        [{"memory_id": "種"}], _cfg(diffuse_far_share=1.0), present_others=[AGENT_SELF_ID, "q1", ""]
    )
    assert [r["memory_id"] for r in got] == ["共起", "p1 の話", "p2 の話", "q1 の話"]
    assert "order_ids_by_farthest" not in asked
    assert asked["shared_memory_ids"][0][0] == (["q1"],)
    links.cooccurring.side_effect = RuntimeError("x")
    assert m._diffuse_extend([{"memory_id": "種"}], _cfg()) == []
    assert [r.levelname for r in caplog.records if r.levelname != "INFO"] == ["WARNING"]


def test_the_linked_records_follow_the_recalled_ones(world, monkeypatch) -> None:
    m, s = world
    s.by_vector.return_value = [_row("a")]
    m._diffuse_extend = MagicMock(return_value=[{"memory_id": "b"}])
    assert [r["memory_id"] for r in m.recall("x")] == ["a"]
    m._diffuse_extend.assert_not_called()
    monkeypatch.setenv("DIFFUSE_RECALL", "1")
    got = m.recall("x", present_others=["q1"])
    assert [r["memory_id"] for r in got] == ["a", "b"]
    (seeds, cfg), kw = m._diffuse_extend.call_args
    assert seeds[0]["memory_id"] == "a" and cfg.diffuse_max_add == MemoryConfig().diffuse_max_add
    assert kw["present_others"] == ["q1"] and kw["seed_vec"].tolist() == _Q.tolist()
    assert s.touch_recalled.call_args.args == (["a", "b"],)
