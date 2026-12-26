"""思い出す側の端（出-ep 第 7 段・`設計方針_守るべき振る舞いの検証` §4.2）。

変異テストで、間違いを入れても気づかれなかった所を見る。DB は使わず、記憶の置き場は偽物にする。
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest

from familiar_agent.config import MemoryConfig
from familiar_agent.core.final_version import DIRECTION
from familiar_agent.store import clock
from familiar_agent.store.relations import KIND_EXCHANGE
from familiar_agent.tools import memory as memory_mod
from familiar_agent.tools.memory import ABOUT_TAG, MemoryTool, ObservationMemory

_NOW = datetime(2026, 6, 1, 3, 0, tzinfo=timezone.utc)


# ── 思い出した記憶の一覧の文 ─────────────────────────────────────


def _bare(replaced=None) -> ObservationMemory:
    m = ObservationMemory.__new__(ObservationMemory)
    m.replacements_of = MagicMock(return_value=replaced or {})
    return m


def _mem(**kw) -> dict:
    return {
        "memory_id": "0123-4567-89ab-cdef",
        "date": "2026-06-01",
        "time": "12:04",
        "fit": 0.456,
        "confidence": 0.55,
        "emotion": "happy",
        "direction": "発話",
        "actor_name": "パパ",
        "summary": "あ" * 200,
        **kw,
    }


_HEAD = "[過去の記憶（証拠つき）: conf<0.55 は不確か]:"


def test_a_recalled_memory_is_one_line_with_its_proof() -> None:
    m = _bare()
    assert m.format_for_context([]) == ""
    assert m.format_for_context(
        [_mem(), _mem(confidence=0.54, emotion="neutral", summary="い")]
    ) == (
        f"{_HEAD}\n"
        "- 2026-06-01 12:04 id:0123456789ab (適合度:0.46) conf:0.55 パパが言った [happy]: "
        + "あ"
        * 120
        + "\n- 2026-06-01 12:04 id:0123456789ab (適合度:0.46) conf:0.54 low-confidence"
        " パパが言った: い"
    )
    m.replacements_of.assert_called_once_with(["0123-4567-89ab-cdef"] * 2)


def test_a_memory_with_nothing_known_still_gets_a_line() -> None:
    m = _bare()
    assert m.format_for_context([{"summary": "x"}]) == (
        f"{_HEAD}\n- ? ? id:? conf:0.00 low-confidence 記録: x"
    )
    m.replacements_of.assert_not_called()


def test_a_replaced_fact_carries_its_note(monkeypatch, caplog) -> None:
    from familiar_agent.core import fact_replace

    monkeypatch.setattr(fact_replace, "note", lambda found, tz: f"〔{found}・{tz}〕")
    m = _bare({"a": ["置き換え"]})
    lines = m.format_for_context([_mem(memory_id="a"), _mem(memory_id="b")]).split("\n")
    tz = clock.local_tz()
    assert lines[1].endswith(f"〔['置き換え']・{tz}〕") and lines[2].endswith(f"〔[]・{tz}〕")
    m.replacements_of.side_effect = RuntimeError("読めない")
    assert m.format_for_context([_mem(memory_id="a")]).endswith(f"〔[]・{tz}〕")
    assert [r.levelname for r in caplog.records] == ["WARNING"]


# ── 道具の recall ───────────────────────────────────────────


class _Space:
    def __init__(self, *rows: dict) -> None:
        self.rows, self.asked = rows, []

    async def recall_async(self, query, *, n, exclude_ids):
        self.asked.append((query, n, exclude_ids))
        return [dict(r) for r in self.rows]


def _hit(text: str, fit: "float | None", **kw) -> dict:
    d = {
        "date": "2026-06-01",
        "time": "12:00",
        "timestamp": _NOW,
        "emotion": "happy",
        "summary": text,
        **kw,
    }
    return d if fit is None else {**d, "fit": fit}


@pytest.fixture
def house(monkeypatch):
    monkeypatch.setattr(clock, "now_utc", lambda: _NOW + timedelta(hours=2))
    me = _Space(_hit("自分の話", 0.5), _hit("点の無い話", None))
    papa = _Space(_hit("[自分のこと] 走った", 0.9, relation_key="about"), _hit("本を読んだ", 0.7))
    mama = _Space(_hit("[自分のこと] そのまま", 0.6, relation_key="present"))
    man = MagicMock()
    man.get_agent_memory.return_value = me
    man.get_all_present_memories.return_value = [("p1", papa)]
    man.get_memory_for.side_effect = {"p1": papa, "p2": mama}.__getitem__
    man.get_person_name.side_effect = {"p1": "パパ", "p2": "ママ"}.__getitem__
    return MemoryTool(man), me, papa, mama


@pytest.mark.asyncio
async def test_the_tool_gives_the_best_of_everyone_there(house) -> None:
    tool, me, papa, mama = house
    ago = clock.since(_NOW, _NOW + timedelta(hours=2))
    assert ago
    text, image = await tool.call("recall", {"query": "話", "n": 3}, exclude_ids=["x"])
    assert image is None
    assert text.split("\n") == [
        f"[パパ] 2026-06-01 12:00{ago} (0.90) [happy]: [パパのこと] 走った",
        f"[パパ] 2026-06-01 12:00{ago} (0.70) [happy]: 本を読んだ",
        f"[自分] 2026-06-01 12:00{ago} (0.50) [happy]: 自分の話",
    ]
    assert me.asked == papa.asked == [("話", 3, ["x"])]
    assert mama.asked == []


@pytest.mark.asyncio
async def test_the_tool_asks_only_the_people_it_is_given(house) -> None:
    tool, me, papa, mama = house
    text, _ = await tool.call("recall", {"query": "話"}, people=["p2"])
    ago = clock.since(_NOW, _NOW + timedelta(hours=2))
    assert text.split("\n") == [
        f"[ママ] 2026-06-01 12:00{ago} (0.60) [happy]: [自分のこと] そのまま",
        f"[自分] 2026-06-01 12:00{ago} (0.50) [happy]: 自分の話",
        f"[自分] 2026-06-01 12:00{ago} [happy]: 点の無い話",
    ]
    assert papa.asked == []
    assert mama.asked == [("話", MemoryConfig().recall_k, None)]


@pytest.mark.asyncio
async def test_the_tool_cuts_a_long_memory_and_says_when_there_is_none(house) -> None:
    tool, me, papa, _ = house
    me.rows, papa.rows = (_hit("あ" * 200, 0.5),), ()
    text, _ = await tool.call("recall", {"query": "話"})
    assert text.endswith("]: " + "あ" * 130)
    me.rows = ()
    assert await tool.call("recall", {"query": "話"}) == ("関連する記憶はありません。", None)
    assert await tool.call("ほか", {}) == ("Unknown memory tool: ほか", None)


# ── 1 件の点 ─────────────────────────────────────────────

_DAY = 86400.0
_EPOCH = _NOW.timestamp()


def _parts(cosine: float = 0.5, **kw):
    d = {"half_life_days": 2.0, "floor": 0.0, "reference_epoch": _EPOCH + 2 * _DAY, **kw}
    ts = d.pop("ts", _NOW)
    return memory_mod._score_breakdown(cosine, ts, None, d.pop("g0", 0.0), d.pop("n", 0), **d)


def test_a_time_is_read_as_utc_unless_it_says_otherwise() -> None:
    f = memory_mod._to_epoch
    assert f(None) is None and f("いつか") is None
    assert f(_NOW) == f(_NOW.replace(tzinfo=None)) == f("2026-06-01T03:00:00") == _EPOCH
    assert f("2026-06-01T12:00:00+09:00") == _EPOCH


def test_nearness_is_stretched_between_its_two_ends() -> None:
    f = memory_mod._stretch_relevance
    assert [f(c, c_lo=0.2, c_hi=0.6) for c in (0.1, 0.2, 0.3, 0.6, 0.9)] == pytest.approx(
        [0, 0, 0.25, 1, 1]
    )
    assert [f(c, c_lo=0.5, c_hi=0.5) for c in (0.49, 0.5)] == [0.0, 1.0]


def test_the_score_is_nearness_times_the_weighted_mean() -> None:
    old = _parts(w_t=1.0, w_g=3.0, g0=1.0)
    assert old.t == pytest.approx(0.5)
    assert old.m == pytest.approx((old.t + 3 * old.g) / 4)
    assert old.fit == pytest.approx(0.5 * old.m)
    assert _parts(w_r=2.0).fit == pytest.approx(0.25 * _parts().m)
    assert (old.e, old.p, old.head, old.r_ruri) == (None, None, "bge-m3", None)
    assert _parts(w_t=0.0, w_g=0.0).m == 1.0
    assert _parts(g_floor=0.9).g == 0.9 and _parts(g0=1.0, g_floor=0.0).g == old.g


def test_told_nothing_the_score_uses_the_plain_weights() -> None:
    near, far = (0.5,) * 4, (0.8, 0.5, 0.5, 0.5)
    felt = {"obs_pad": near, "mood_pad": far, "p": 0.3, "g0": 1.0}
    plain = {"w_r": 1.0, "w_t": 1.0, "w_e": 1.0, "w_g": 1.5, "w_p": 0.0, "sigma": 1.0}
    assert _parts(**felt).m == pytest.approx(_parts(**felt, **plain).m)
    assert _parts(**felt, sigma=5.0).e > _parts(**felt).e
    assert _parts(floor=0.9).t > _parts().t


def test_mood_and_company_join_the_mean_only_when_known() -> None:
    near = (0.5, 0.5, 0.5, 0.5)
    base = {"w_t": 1.0, "w_g": 1.0, "w_e": 2.0, "w_p": 4.0}
    plain = _parts(**base)
    assert plain.m == pytest.approx((plain.t + plain.g) / 2)
    felt = _parts(**base, obs_pad=near, mood_pad=near)
    assert felt.e == 1.0 and felt.m == pytest.approx((plain.t + plain.g + 2) / 4)
    assert _parts(**base, obs_pad=near).m == _parts(**base, mood_pad=near).m == plain.m
    there = _parts(**base, p=0.5)
    assert there.p == 0.5 and there.m == pytest.approx((plain.t + plain.g + 2) / 6)
    assert _parts(**{**base, "w_p": 0.0}, p=0.5).m == plain.m
    assert _parts(**{**base, "w_p": 0.5}, p=1.0).m == pytest.approx((plain.t + plain.g + 0.5) / 2.5)


def test_the_nearer_head_decides_and_a_tie_stays_with_the_first() -> None:
    r = {"ruri_c_lo": 0.8, "ruri_c_hi": 0.9}
    won = _parts(0.4, ruri_cosine=0.85, **r)
    assert (won.head, won.r, won.r_ruri) == ("Ruri", pytest.approx(0.5), pytest.approx(0.5))
    lost = _parts(0.7, ruri_cosine=0.85, **r)
    assert (lost.head, lost.r, lost.r_ruri) == ("bge-m3", 0.7, pytest.approx(0.5))
    assert _parts(1.0, ruri_cosine=0.95, **r).head == "bge-m3"
    for missing in ({"ruri_c_lo": 0.8}, {"ruri_c_hi": 0.9}):
        with pytest.raises(
            ValueError, match="^ruri_cosine を渡すときは ruri_c_lo と ruri_c_hi も渡す$"
        ):
            _parts(ruri_cosine=0.85, **missing)


def test_a_record_without_a_time_counts_as_new() -> None:
    now = datetime.now(timezone.utc).timestamp()
    assert _parts(ts=None, reference_epoch=now).t == pytest.approx(1.0, abs=1e-3)
    two_days = datetime.now(timezone.utc) - timedelta(days=2)
    assert _parts(ts=two_days, reference_epoch=None).t == pytest.approx(0.5, abs=1e-3)


def test_the_short_form_gives_the_same_score() -> None:
    kw = {
        "obs_pad": (0.9, 0.2, 0.5, 0.5),
        "mood_pad": (0.6, 0.3, 0.4, 0.5),
        "half_life_days": 3.0,
        "floor": 0.2,
        "c_lo": 0.1,
        "c_hi": 0.8,
        "w_r": 1.3,
        "w_t": 0.7,
        "w_e": 0.9,
        "w_g": 0.4,
        "sigma": 1.7,
    }
    when = datetime.now(timezone.utc) - timedelta(days=5)
    assert memory_mod._compute_final_score(0.5, when, None, 0.6, 2, **kw) == pytest.approx(
        memory_mod._score_breakdown(0.5, when, None, 0.6, 2, **kw).fit, rel=1e-6
    )


def test_feelings_match_by_their_distance() -> None:
    import math

    f = memory_mod._emotion_match
    mid = (0.5, 0.5, 0.5, 0.5)
    one = math.log(0.8 / 0.2) ** 2
    assert f(mid, mid) == 1.0
    for i in range(4):
        far = tuple(0.8 if j == i else 0.5 for j in range(4))
        assert f(far, mid) == pytest.approx(math.exp(-one / 2))
        assert f(mid, far, sigma=2.0) == pytest.approx(math.exp(-one / 8))
        assert f(far, mid, lambdas=(3.0,) * 4) == pytest.approx(math.exp(-3 * one / 2))
    # 端の値は 0.001 と 0.999 に寄せる
    end = 2 * math.log(0.999 / 0.001)
    got = f((0.0, 0.5, 0.5, 0.5), (1.0, 0.5, 0.5, 0.5), sigma=10.0)
    assert got == pytest.approx(math.exp(-(end**2) / 200))


def test_a_feeling_is_used_only_when_all_of_it_was_measured() -> None:
    row = {"emotion_p": 0.1, "emotion_pn": 0.2, "emotion_a": 0.3, "emotion_dom": 0.4}
    assert memory_mod._obs_pad_of(row) == (0.1, 0.2, 0.3, 0.4)
    pad = memory_mod._mood_pad_of(row)
    assert (pad.p, pad.pn, pad.a, pad.dom) == (0.1, 0.2, 0.3, 0.4)
    for k in ("emotion_p", "emotion_pn", "emotion_dom"):
        assert memory_mod._obs_pad_of({**row, k: None}) is None
        assert memory_mod._mood_pad_of({**row, k: None}) is None


# ── 並びをまとめる ─────────────────────────────────────────


def _r(oid: str, who: str = "me", score: float = 0.0) -> dict:
    return {"id": oid, "person_id": who, "score": score}


def test_one_record_keeps_its_place_and_the_speakers_face() -> None:
    a, b, mine, other = _r("a", "x"), _r("b"), _r("a"), _r("b", "x")
    assert memory_mod._once_each([a, b, mine, other], "me") == [mine, b]
    assert memory_mod._once_each([a, _r("a", "y")], "me") == [a]


def test_two_axes_become_one_by_the_nearer_score() -> None:
    a1, b, a2, c = _r("a", score=0.1), _r("b", score=0.5), _r("a", score=0.9), _r("c", score=0.3)
    assert memory_mod._nearest_first([a1, b], [a2, c], n=5) == [a2, b, c]
    assert memory_mod._nearest_first([a2], [_r("a", "後", 0.9)], n=5) == [a2]
    assert memory_mod._nearest_first([a1, b], [a2, c], n=2) == [a2, b]


def test_open_records_sit_first_and_the_rest_fill_the_seats() -> None:
    rows = [{"memory_id": k, "fit": f} for k, f in zip("abcd", (0.9, 0.1, 0.2, 0.5))]

    def seat(ids, n):
        got = memory_mod._seat_open_records(rows, open_ids=ids, n=n)
        return "".join(r["memory_id"] for r in got)

    assert seat({"b", "c"}, 3) == "cba"
    assert seat({"b", "c"}, 1) == "c"
    assert seat(set(), 2) == "ad"
    assert seat({"b"}, 4) == "badc"


def test_a_line_says_whose_record_it_is() -> None:
    f = memory_mod.subject_line
    assert [f("発話", "パパ"), f("謎", "パパ"), f("発話", None), f("", None)] == [
        "パパが言った",
        "パパの記録",
        "発話",
        "記録",
    ]
    assert memory_mod.name_about("[自分のこと] 走った", None) == "[自分のこと] 走った"
    assert memory_mod._first_alias(" パパ 、お父さん") == "パパ"
    assert memory_mod._first_alias("パパ,お父さん、父") == "パパ"


# ── 記憶の口が、渡されたものをそのまま渡すこと ───────────────────────

_SINCE, _UNTIL = _NOW, _NOW + timedelta(days=1)

#: (呼ぶ口, 引数, 名前つきの引数, 受ける側の口, 受け取る引数, 受け取る名前つきの引数)
_TO_RELATIONS = [
    ("link", ("k", (1, 2)), {"at": _NOW}, "add", ("k", [1, 2]), {"at": _NOW}),
    ("extend", ("7", (1, 2)), {}, "extend", (7, [1, 2]), {}),
    ("relink", ("k", "7", (1, 2)), {}, "replace_members", ("k", 7, [1, 2]), {}),
    ("unlink", ("k", "7"), {}, "remove", ("k", 7), {}),
    ("replacements_of", (("a",),), {}, "replacements_of", (["a"],), {}),
    (
        "record_replacement",
        ("a", "b", "c", "d"),
        {"valid_at": _NOW},
        "record_replacement",
        ("a", "b", "c", "d"),
        {"valid_at": _NOW},
    ),
    (
        "experience_material",
        (_SINCE,),
        {},
        "experience_material",
        (_SINCE,),
        {"final_direction": DIRECTION},
    ),
    ("exchange_roles_of", (("a",),), {}, "roles_of", (["a"], KIND_EXCHANGE), {}),
    (
        "latest_exchange_origins",
        ("3",),
        {"before": _NOW},
        "latest_origins",
        (3, KIND_EXCHANGE),
        {"before": _NOW},
    ),
    (
        "recent_finals",
        (_SINCE, _UNTIL),
        {"exclude_id": "x"},
        "recent_finals",
        (_SINCE, _UNTIL),
        {"exclude_id": "x", "direction": DIRECTION},
    ),
    ("bodies", (("a",),), {}, "bodies", (["a"],), {}),
    ("thread", ("a",), {"before": 1, "after": 2}, "thread", ("a",), {"before": 1, "after": 2}),
    ("id_from_short", ("a",), {}, "id_from_short", ("a",), {}),
    ("recent_exchanges", ("a",), {}, "recent_exchanges", ("a",), {}),
]

_TO_RECORDS = [
    ("mark_superseded", ("a", "b", "k"), {}, "mark_superseded", ("a", "b", "k"), {}),
    (
        "about_pending",
        ("3",),
        {"since": _SINCE, "until": _UNTIL, "obs_id": "a"},
        "about_pending",
        (3,),
        {"since": _SINCE, "until": _UNTIL, "obs_id": "a"},
    ),
    ("about_persons", ("a",), {}, "about_persons", ("a",), {}),
    ("add_about", ("a", "p"), {}, "add_about", ("a", "p"), {"tag": ABOUT_TAG}),
    ("embeddings_of", (("a",),), {}, "embeddings", (["a"],), {}),
    (
        "observations_fold_materials",
        (["会話"],),
        {"before": _NOW},
        "fold_materials",
        (("会話",),),
        {"before": _NOW},
    ),
    (
        "tree_summaries",
        ("d", _SINCE, _UNTIL),
        {"person_id": "p"},
        "tree_summaries",
        ("d", _SINCE, _UNTIL),
        {"person_id": "p"},
    ),
    ("tree_months", ("d",), {"person_id": "p"}, "tree_months", ("d",), {"person_id": "p"}),
    (
        "set_groundedness",
        ("a", "3"),
        {},
        "set_groundedness",
        ("a", 3),
        {"lower": False, "by": False},
    ),
    (
        "set_groundedness",
        ("a", 3),
        {"lower": True, "by": True},
        "set_groundedness",
        ("a", 3),
        {"lower": True, "by": True},
    ),
    ("set_emotion", ("a", 0.1, 0.2, 0.3), {}, "set_emotion", ("a", 0.1, 0.2, 0.3), {}),
    ("decay_groundedness", ("2",), {}, "decay_groundedness", (2,), {}),
    ("apply_verdicts", ({"a": "参照"},), {}, "apply_verdicts", ({"a": "参照"},), {}),
]

_TO_QUEUE = [
    ("claim_pending_jobs", (4,), {}, "claim_pending_jobs", (4,), {}),
    ("claim_pending_jobs", (), {}, "claim_pending_jobs", (10,), {}),
    ("mark_job_done", ("j",), {}, "mark_job_done", ("j",), {}),
    ("mark_job_failed", ("j", "e"), {}, "mark_job_failed", ("j", "e", 10.0, 3), {}),
    ("mark_job_failed", ("j", "e", 1.0, 2), {}, "mark_job_failed", ("j", "e", 1.0, 2), {}),
    ("materialize_event", ("e",), {}, "materialize_event", ("e",), {}),
    (
        "append_memory_event",
        ("t", {}),
        {},
        "append_memory_event",
        ("t", {}, True, "materialize_observation"),
        {},
    ),
]

_TO_PERSONS = [
    ("register_person", ("n", "d", "p"), {}, "register_person", ("n", "d", "p"), {}),
    ("register_person", ("n",), {}, "register_person", ("n", "", None), {}),
    ("update_display_name", ("p", "d"), {}, "update_display_name", ("p", "d"), {}),
]


@pytest.mark.parametrize(
    ("where", "case"),
    [
        (w, c)
        for w, cases in (
            ("relations", _TO_RELATIONS),
            ("_observations", _TO_RECORDS),
            ("_jobs", _TO_QUEUE),
            ("_persons_store", _TO_PERSONS),
        )
        for c in cases
    ],
    ids=lambda v: v if isinstance(v, str) else v[0],
)
def test_the_memory_hands_over_what_it_was_given(monkeypatch, where, case) -> None:
    name, args, kwargs, target, got_args, got_kwargs = case
    m, store = _bare(), MagicMock()
    m.__dict__.pop("replacements_of")
    m._ctx = object()
    if where == "relations":
        monkeypatch.setattr(
            memory_mod, "RelationStore", lambda ctx: store if ctx is m._ctx else None
        )
    else:
        setattr(m, where, store)
    out = getattr(m, name)(*args, **kwargs)
    assert out is getattr(store, target).return_value
    getattr(store, target).assert_called_once_with(*got_args, **got_kwargs)


def test_facts_waiting_and_their_rivals_are_asked_of_the_store(monkeypatch) -> None:
    m, store = _bare(), MagicMock()
    m._ctx = object()
    monkeypatch.setattr(memory_mod, "fact_keys_store", store)
    assert m.fact_pending(3) is store.pending.return_value
    store.pending.assert_called_once_with(m._ctx, 3)
    assert (
        m.replace_candidates(_NOW, per_key=2, min_cos=0.5) is store.replace_candidates.return_value
    )
    store.replace_candidates.assert_called_once_with(m._ctx, _NOW, per_key=2, min_cos=0.5)


def test_a_lookup_is_noted_once_on_its_words(caplog) -> None:
    m = _bare()
    m._observations = MagicMock()
    assert m.note_lookup_started("") is False
    m._observations.append_and_reembed.assert_not_called()
    assert m.note_lookup_started("a") is m._observations.append_and_reembed.return_value
    m._observations.append_and_reembed.assert_called_once_with("a", "検索を始めた")
    m._observations.append_and_reembed.side_effect = RuntimeError("x")
    assert m.note_lookup_started("a") is False
    assert [r.levelname for r in caplog.records] == ["ERROR"]


@pytest.mark.asyncio
async def test_the_waiting_forms_give_the_same_answer() -> None:
    from unittest.mock import AsyncMock

    m = _bare()
    m._jobs = MagicMock(append_memory_event_async=AsyncMock(return_value="済"))
    assert await m.append_memory_event_async("t", {}, queue_job=False) == "済"
    m._jobs.append_memory_event_async.assert_awaited_once_with("t", {}, queue_job=False)
    m.save_with_id = MagicMock(return_value=("a", True))
    assert await m.save_async_with_id("x", direction="発話") == ("a", True)
    m.save_with_id.assert_called_once_with("x", direction="発話")
    m._person_view = MagicMock(return_value="見え方")
    assert await m.person_view_async("x", "p") == "見え方"
    m._person_view.assert_called_once_with("x", "p")
    m._content_novelty = MagicMock(return_value=0.5)
    assert await m.content_novelty_async("x") == 0.5
    m._content_novelty.assert_called_once_with("x")


# ── いま届いた言葉を、記憶から見る ───────────────────────────────


def _listening() -> ObservationMemory:
    from contextlib import nullcontext

    m = _bare()
    m._db_lock = nullcontext()
    m._ctx = MagicMock()
    m._embedder = MagicMock()
    m._embedder.encode_document.return_value = [[0.25, 0.5]]
    m._observations = MagicMock()
    m._observations.person_profile.return_value = {
        "n": 3,
        "pad": "感情",
        "usual": 0.4,
        "spread": 0.1,
        "centroid": "中心",
    }
    m._observations.closeness.return_value = 0.7
    return m


def test_words_are_seen_from_the_persons_memory_and_the_summary_is_kept(monkeypatch) -> None:
    import time

    clock_now = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock_now[0])
    m = _listening()
    conn = m._ctx.conn.return_value
    v = m._person_view(" 走った ", "p1")
    assert (v.n, v.pad, v.closeness, v.usual, v.spread) == (3, "感情", 0.7, 0.4, 0.1)
    m._embedder.encode_document.assert_called_once_with(["走った"])
    vec, centroid, used = m._observations.closeness.call_args.args
    assert (vec.tolist(), str(vec.dtype), centroid, used) == ([0.25, 0.5], "float32", "中心", conn)
    ask = m._observations.person_profile
    clock_now[0] += 3600.0
    m._person_view("x", "p1")
    ask.assert_called_once_with("p1", conn)
    m._person_view("x", "p2")
    assert ask.call_count == 2
    clock_now[0] += 0.5
    m._person_view("x", "p1")
    m._person_view("x", "p1")
    assert ask.call_count == 3


def test_words_cannot_be_seen_without_words_a_person_or_memories(caplog) -> None:
    m = _listening()
    assert m._person_view(" ", "p") is m._person_view(None, "p") is m._person_view("x", "") is None
    m._embedder.encode_document.assert_not_called()
    m._observations.person_profile.return_value = None
    assert m._person_view("x", "p") is None
    m._observations.closeness.assert_not_called()
    assert caplog.records == []
    m._embedder.encode_document.side_effect = RuntimeError("x")
    assert m._person_view("x", "p") is None
    assert [r.levelname for r in caplog.records] == ["WARNING"]


def test_how_new_the_words_are(caplog) -> None:
    m, cfg = _listening(), MemoryConfig()
    ask = m._observations.content_novelty
    assert m._content_novelty(" ") == m._content_novelty(None) == cfg.novelty_default
    m._embedder.encode_document.assert_not_called()
    assert m._content_novelty(" 走った ") is ask.return_value
    m._embedder.encode_document.assert_called_once_with(["走った"])
    vec, conn = ask.call_args.args
    assert (vec.tolist(), str(vec.dtype)) == ([0.25, 0.5], "float32")
    assert conn is m._ctx.conn.return_value
    assert ask.call_args.kwargs == {"k": cfg.novelty_k, "default": cfg.novelty_default}
    m._embedder.encode_document.side_effect = RuntimeError("x")
    assert m._content_novelty("x") == cfg.novelty_default
    assert [r.levelname for r in caplog.records] == ["WARNING"]


def test_the_tool_is_described_to_the_model() -> None:
    (tool,) = MemoryTool(MagicMock()).get_tool_definitions()
    assert tool == {
        "name": "recall",
        "description": "長期記憶を検索する。その場にいる全員の記憶を横断して探す。",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}, "n": {"type": "integer"}},
            "required": ["query"],
        },
    }


# ── 誰が誰に言ったか ────────────────────────────────────────


def test_who_said_it_and_who_heard_it() -> None:
    from familiar_agent.person_memory_manager import AGENT_SELF_ID as me

    m = _bare()
    m._situated = MagicMock()
    m._situated.actors_of.return_value = {"a": me, "b": "p1", "c": "知らない人", "d": "p2"}
    m._situated.present_of.return_value = {"a": ["p1", me, "知らない人", "p2"], "b": [me]}
    m.list_persons = MagicMock(
        return_value=[
            {"id": "p1", "name": "p-1", "display_name": "パパ、お父さん"},
            {"id": "p2", "name": "ママ", "display_name": ""},
        ]
    )
    assert m.voices_of(["a", "b"]) == {
        "a": (me, ["パパ", "ママ"]),
        "b": ("パパ", []),
        "d": ("ママ", []),
    }
    m._situated.actors_of.assert_called_once_with(["a", "b"])
    m._situated.present_of.assert_called_once_with(["a", "b"])
    assert m.person_names(["p1", "知らない人"]) == {"p1": "パパ"}
    m.list_persons.reset_mock()
    assert m.person_names([]) == {}
    m.list_persons.assert_not_called()
    m._situated.actors_of.return_value = {}
    assert m.voices_of(["a"]) == {}
    m._situated.present_of.assert_called_once()


# ── 鍵の文を書く ──────────────────────────────────────────


def test_each_fact_is_written_with_its_own_vector(monkeypatch, caplog) -> None:
    from familiar_agent.core.fact_keys import Fact
    from familiar_agent.store.fact_keys import FactSource, KeyRow

    m = _bare()
    m._ctx, m._ruri = object(), MagicMock()
    m._ruri.encode_document.side_effect = lambda texts: [(float(i),) for i in range(len(texts))]
    write = MagicMock(return_value=({"a1", "b"}, 9))
    monkeypatch.setattr(memory_mod.fact_keys_store, "write", write)
    src = [
        FactSource("甲", ("a1", "a2")),
        FactSource("乙", ("x",)),
        FactSource("丙", ("b",)),
        FactSource("丁", ("c",)),
        FactSource("戊", ("d",)),
    ]
    f1, f2, f3 = Fact("犬", "名前", "ポチ"), Fact("", "日", "月曜"), Fact("猫", "色", "白")
    keys = [[*f1.keys(), *f2.keys()], [], f3.keys(), [], f2.keys()]
    assert m.write_fact_keys(src, [[f1, f2], None, [f3], [], [f2]], model="型") == (2, 9)
    said = [sentence for ks in keys for _, sentence in ks]
    m._ruri.encode_document.assert_called_once_with(said)

    def points(ks, start):
        return [(side, text, [float(start + i)]) for i, (side, text) in enumerate(ks)]

    write.assert_called_once_with(
        m._ctx,
        [
            KeyRow("a1", "甲", 2, points(keys[0], 0)),
            KeyRow("a2", "甲", 2, points(keys[0], 0)),
            KeyRow("b", "丙", 1, points(keys[2], 4)),
            KeyRow("c", "丁", 0, []),
            KeyRow("d", "戊", 1, points(keys[4], 6)),
        ],
        "型",
    )
    m._ruri.encode_document.reset_mock()
    m.write_fact_keys(src[3:4], [[]], model="型")
    m._ruri.encode_document.assert_not_called()
    write.reset_mock()
    m._ruri.encode_document.side_effect = [None, [(0.0,)]]
    assert m.write_fact_keys(src[:1], [[f1]], model="型") is None
    assert m.write_fact_keys(src[:1], [[f1]], model="型") is None
    write.assert_not_called()
    assert [r.levelname for r in caplog.records] == ["WARNING"] * 2


# ── 保存の口 ────────────────────────────────────────────


def _saver(event_id="e1") -> ObservationMemory:
    m = _bare()
    m.append_memory_event = MagicMock(return_value=(event_id, True))
    m._observations = MagicMock()
    m._observations.materialize_save_event.return_value = "書いた id"
    return m


def test_a_save_told_nothing_writes_the_plain_values(monkeypatch) -> None:
    from datetime import date

    monkeypatch.setattr(clock, "today_local", lambda: date(2026, 6, 1))
    m = _saver()
    assert m.save_with_id("x") == ("書いた id", True)
    payload = {
        "content": "x",
        "direction": "unknown",
        "emotion": "neutral",
        "image_path": None,
        "override_date": None,
        "emotion_pad": None,
        "arousal": None,
        "parent_id": None,
        "at": None,
        "written_on": "2026-06-01",
    }
    m.append_memory_event.assert_called_once_with(
        "memory.save", payload, queue_job=True, job_type="materialize_observation"
    )
    m._observations.materialize_save_event.assert_called_once_with(
        "e1",
        payload,
        dedup_window_secs=MemoryConfig().dedup_window_secs,
        writer_id=None,
        participants=None,
    )


def test_a_save_passes_on_all_it_was_told() -> None:
    m, pad = _saver(), MagicMock()
    told = {
        "direction": "発話",
        "emotion": "happy",
        "image_path": "絵",
        "override_date": "2026-05-01",
        "arousal": 0.7,
        "parent_id": "親",
    }
    m.save_with_id(
        "x", **told, emotion_pad=pad, at=_NOW, retry_later=False, writer_id="w", participants=["p"]
    )
    sent = m.append_memory_event.call_args
    assert sent.kwargs["queue_job"] is False
    assert {k: sent.args[1][k] for k in told} == told
    assert sent.args[1]["at"] == _NOW.isoformat()
    assert sent.args[1]["emotion_pad"] is pad.to_json_dict.return_value
    kw = m._observations.materialize_save_event.call_args.kwargs
    assert (kw["writer_id"], kw["participants"]) == ("w", ["p"])


def test_a_save_can_wait_in_the_queue_and_says_when_it_failed(caplog) -> None:
    m = _saver()
    write = m._observations.materialize_save_event
    assert m.save_with_id("x", materialize_now=False) == ("e1", True)
    write.assert_not_called()
    # 列に残せなかったら、待たずにその場で書く
    lost = _saver(event_id=None)
    assert lost.save_with_id("x", materialize_now=False) == ("書いた id", True)
    assert len(lost._observations.materialize_save_event.call_args.args[0]) == 36
    write.return_value = None
    assert m.save_with_id("x") == (None, False)
    write.side_effect = RuntimeError("x")
    assert m.save_with_id("x") == (None, False)
    assert [r.levelname for r in caplog.records] == ["ERROR"]


def test_a_plain_connection_is_wrapped_as_it_is() -> None:
    m = _bare()
    m._db = MagicMock(spec=["execute"])
    m._ensure_connected().execute("SELECT 1")
    m._db.execute.assert_called_once()


# ── 組み立て ────────────────────────────────────────────


@pytest.mark.parametrize(
    ("setting", "early"),
    [(None, True), ("1", True), ("0", False), ("False", False), ("no", False), ("OFF", False)],
)
def test_the_models_are_read_early_unless_told_not_to(monkeypatch, setting, early) -> None:
    text, ruri = MagicMock(), MagicMock()
    monkeypatch.setattr(memory_mod, "get_db", MagicMock())
    monkeypatch.setattr(memory_mod, "_EmbeddingModel", text)
    monkeypatch.setattr(memory_mod, "_RuriModel", ruri)
    if setting is None:
        monkeypatch.delenv("FAMILIAR_EMBEDDING_PREWARM", raising=False)
    else:
        monkeypatch.setenv("FAMILIAR_EMBEDDING_PREWARM", setting)
    m = ObservationMemory(model_name="型", person_id="p1")
    text.assert_called_once_with("型")
    assert text.return_value.pre_warm.called is ruri.return_value.pre_warm.called is early
    other = m.for_person("p2")
    assert (other._person_id, other._ruri, other._embedder) == ("p2", m._ruri, m._embedder)
    assert (other._db, other._db_lock, other._others) == (m._db, m._db_lock, ())
    both = m.with_others(["p2", "p3"])
    assert (both._person_id, both._others, m._others) == ("p1", ("p2", "p3"), ())
