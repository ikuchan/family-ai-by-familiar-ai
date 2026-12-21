"""声で話者を見分けることが、設計文書の約束を守るか（出-eo 第 14 段・`設計方針_守るべき振る舞いの検証` §4.17）。

law は `設計方針_声で話者を見分ける` §2（保存）・§4（話者の決まり）・§6（名乗り）の文から起こす。境目の扱い（閾値ちょうど、
付け替えが続けるより先、今日の声に足す発話、既定の人のまま、名乗りは本人だけを見る、上限の数え方）は、コードの動きを読んで
先に同じ文書に書いた。

- 決まりは純関数（`core/voice_speaker.decide`・`scores`）に、いまの話者と人ごとの似かたを生成して当てる。
- 門を通った声の照らし（`InformationProcessing._match_voice`）には、本物の話者の帳面（`PersonRegistry`）と本物の顔ぶれ表
  （`PersonMemoryManager`）を持つ器を渡し、似かたと在席と器の失敗を生成して、発話の列を流す。
- 名乗り（`_apply_speaker_claim`）は、名乗った名前と声の有無と似かたを生成し、本人の基準だけで照らすかを見る。
- 特徴の器（`RecognitionEmbeddingStore`）は、テスト DB に足す・捨てるの列を流す。

名前は作り名で、声の特徴は小さな整数の並びである。マイクにも本番の DB にも触らない。
"""

from __future__ import annotations

import asyncio
import os
import uuid
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from unittest import mock

import numpy as np
import psycopg2
import psycopg2.extras
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from familiar_agent import person_memory_manager as pmm_mod
from familiar_agent.agent import EmbodiedAgent
from familiar_agent.config import RecognitionConfig
from familiar_agent.core import voice_speaker
from familiar_agent.loop import event_loop as el_mod
from familiar_agent.loop.event_loop import InformationProcessing
from familiar_agent.person_memory_manager import PersonMemoryManager
from familiar_agent.relationship import PersonRegistry
from familiar_agent.store.recognition_embeddings import RecognitionEmbeddingStore

LAWFUL = settings(
    max_examples=300,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)

#: 文書の値（§4 の表・§6・§2 の上限）。下の試験で設定の既定と同じかを確かめる。
DOC_LOOSE = 0.25
DOC_SWITCH = 0.35
DOC_ALONE = 0.45
DOC_CLAIM = 0.30
DOC_REGISTERED_MAX = 30
DOC_TODAY_MAX = 10

FAMILY = {"ゆめこ": "p-yumeko", "カキク": "p-kakiku", "パスタ": "p-pasta"}
FAMILY_MD = "# 一緒に暮らす人たち\n\n" + "\n".join(
    f"## {n}\n\n- **名前**：{n}\n- **呼び方**：{n}\n- **関係**：家族\n" for n in FAMILY
)
NAME_OF = {pid: n for n, pid in FAMILY.items()}
PIDS = list(FAMILY.values())
DEFAULT = "既定のひと"

#: 似かたの格子。閾値ちょうど（0.25・0.30・0.35・0.45）とその前後を必ず含める。
GRID = [-0.1, 0.0, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.8]


def _config() -> RecognitionConfig:
    keys = [
        "VOICE_THRESHOLD",
        "VOICE_SWITCH_THRESHOLD",
        "VOICE_ALONE_THRESHOLD",
        "VOICE_CLAIM_THRESHOLD",
        "RECOGNITION_REGISTERED_MAX",
        "RECOGNITION_TODAY_MAX",
    ]
    with mock.patch.dict(os.environ):
        for k in keys:
            os.environ.pop(k, None)
        return RecognitionConfig()


def test_the_written_thresholds_and_caps_are_the_defaults():
    """§4 の表の 0.25・0.35・0.45、§6 の 0.30、§2 の上限 30・10 が、設定の既定である。"""
    cfg = _config()
    assert cfg.voice_threshold == DOC_LOOSE
    assert cfg.voice_switch_threshold == DOC_SWITCH
    assert cfg.voice_alone_threshold == DOC_ALONE
    assert cfg.voice_claim_threshold == DOC_CLAIM
    assert cfg.registered_max == DOC_REGISTERED_MAX
    assert cfg.today_max == DOC_TODAY_MAX


# ── 文書の表から起こした模型 ────────────────────────────────────────────────


def expected(current, scores, *, loose, strict):
    """§4 の表と境目の文から、(どうするか, 付けてよい人の集まり, 今日の声に足すか)。"""
    if not scores:
        return ("skip", {None}, False)  # 誰の基準も無い：何もしない
    mine = scores.get(current) if current is not None else None
    others = {p: s for p, s in scores.items() if p != current}
    if others:
        top = max(others.values())
        if top >= strict and (mine is None or top > mine):
            # 別の人が付け替えの閾値以上で、いまの話者より近い：いちばん近い人へ
            return ("switch", {p for p, s in others.items() if s == top}, True)
    if current is not None and mine is None:
        return ("keep", {current}, False)  # 基準の無い話者は続ける。今日の声には足さない
    if current is not None and mine >= loose:
        return ("keep", {current}, mine >= strict)
    return ("unknown", {None}, False)


_scores = st.dictionaries(st.sampled_from(PIDS), st.sampled_from(GRID), max_size=3)
_current = st.one_of(st.none(), st.sampled_from(PIDS))


@LAWFUL
@given(current=_current, scores=_scores, occupied=st.booleans())
def test_the_rule_follows_the_table(current, scores, occupied):
    """§4 の表：続ける・付け替える・既定に戻す・何もしない。行きと帰りで閾値を変える（両向き）。"""
    strict = DOC_SWITCH if occupied else DOC_ALONE
    v = voice_speaker.decide(current, scores, loose=DOC_LOOSE, strict=strict)
    action, allowed, sure = expected(current, scores, loose=DOC_LOOSE, strict=strict)
    assert v.action == action
    assert v.person_id in allowed
    assert v.sure is sure


_vec = st.lists(st.integers(-3, 3), min_size=3, max_size=3)


@LAWFUL
@given(
    voice=_vec,
    registered=st.dictionaries(st.sampled_from(PIDS), _vec, max_size=3),
    today=st.dictionaries(st.sampled_from(PIDS), _vec, max_size=3),
)
def test_the_likeness_is_the_nearer_of_registered_and_today(voice, registered, today):
    """§4：似かたは、人ごとに登録の重心と今日の重心のうち近いほう。長さ 0 の基準は照らさない。"""

    def cos(a, b):
        a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        return None if na == 0 or nb == 0 else float(a @ b / (na * nb))

    got = voice_speaker.scores(
        np.asarray(voice, dtype=np.float32),
        {k: np.asarray(v, dtype=np.float32) for k, v in registered.items()},
        {k: np.asarray(v, dtype=np.float32) for k, v in today.items()},
    )
    want: dict[str, float] = {}
    for refs in (registered, today):
        for pid, ref in refs.items():
            c = cos(voice, ref)
            if c is not None:
                want[pid] = max(want.get(pid, -2.0), c)
    assert set(got) == set(want)
    for pid in want:
        assert abs(got[pid] - want[pid]) < 1e-5


# ── 門を通った声の照らし ────────────────────────────────────────────────────


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def time(self) -> float:
        return self.t


class Body:
    """本物の `EmbodiedAgent` の話者の同期だけを借りる器（話者の帳面と顔ぶれ表は本物）。"""

    _sync_pmm_speaker = EmbodiedAgent._sync_pmm_speaker

    def __init__(self, occupied: list[bool]) -> None:
        self.config = SimpleNamespace(recognition=_config())
        self._persons = PersonRegistry(default_name=DEFAULT)
        self._pmm = PersonMemoryManager(mock.MagicMock(), switch_thresholds={})
        self._pmm._family_md = FAMILY_MD
        self._pmm.list_persons = lambda: [{"id": pid, "name": n} for n, pid in FAMILY.items()]
        self._family_md = FAMILY_MD
        self._occ = occupied

    def _occupancy(self) -> float:
        return 1.0 if self._occ[0] else 0.0


class FakeStore:
    def __init__(self) -> None:
        self.added: list[tuple] = []
        self.dropped: list[date] = []
        self.fail = False
        self.registered: dict = {}
        self.today: dict = {}
        self.centroid_calls: list[tuple] = []

    def drop_old_today(self, today):
        if self.fail:
            raise RuntimeError("器が読めない")
        self.dropped.append(today)
        return 0

    def add(self, pid, kind, origin, vec, *, cap, day=None):
        self.added.append((pid, kind, origin, cap, day))

    def centroids(self, kind, origin, *, day=None):
        # 器が読めないときは、声の点数も読めない。古い声を消す所だけが落ちても照らしは続ける（出-es 第 13 段）ので、
        # 「読めない」は点数を読む所まで落とす
        if self.fail:
            raise RuntimeError("器が読めない")
        self.centroid_calls.append((kind, origin, day))
        return dict(self.registered if origin == "registered" else self.today)


def _ip(body: Body, store: FakeStore) -> InformationProcessing:
    ip = InformationProcessing.__new__(InformationProcessing)
    ip._agent = body
    ip._voice_store = lambda: store
    return ip


STEP = st.tuples(_scores, st.booleans(), st.booleans())  # 似かた・在席・器の失敗


@LAWFUL
@given(start=_current, steps=st.lists(STEP, min_size=3, max_size=12))
def test_a_heard_voice_moves_the_speaker_as_written(start, steps):
    """§4：門を通った声ごとに、表のとおりに話者を続ける・付け替える・既定に戻す。

    - 付け替えの閾値は、在席があれば 0.35、無ければ 0.45。
    - 付け替えたら話者の帳面と顔ぶれ表の話者がその人になり、顔ぶれに入る。既定に戻したら、帳面は既定の人に、顔ぶれ表の
      話者は外れる。続けたら、その人の顔ぶれの持ち時間を数え直す。
    - 付け替えの閾値以上で当たった発話だけを、その人の今日の声（上限 10・今日の日付）に足す。登録の声には足さない。
    - 器が読めなければ、何も変えない（会話は続ける）。
    """
    clock = Clock()
    fake_time = SimpleNamespace(time=clock.time)

    async def go() -> None:
        with mock.patch.object(pmm_mod, "time", fake_time):
            occ = [False]
            body = Body(occ)
            store = FakeStore()
            ip = _ip(body, store)
            current = start
            if start is not None:
                body._persons.set_active(NAME_OF[start])
                await body._pmm.set_speaker(start, source="text")
            for scores, occupied, fail in steps:
                clock.t += 1.0
                occ[0] = occupied
                store.fail = fail
                store.added.clear()
                store.dropped.clear()
                before_last = {k: r.last_signal_at for k, r in body._pmm._present.items()}
                store.centroid_calls.clear()
                # 似かたを測る口（`_voice_scores`）は本物を通し、重心からの計算だけを生成した似かたにする
                with mock.patch.object(voice_speaker, "scores", lambda *_a, s=scores: dict(s)):
                    await ip._match_voice(np.ones(3, dtype=np.float32))
                if fail:
                    # 器が読めない：何も変えない
                    assert body._pmm._speaker_id == current
                    assert store.added == []
                    assert {
                        k: r.last_signal_at for k, r in body._pmm._present.items()
                    } == before_last
                    continue
                # 照らす前に、前の日までの今日の声を捨てる（§2「前の日までの分は照らすたびに捨てる」）
                assert store.dropped == [el_mod.clock.today_local()]
                # 登録の声は日を問わず、今日の声は今日の分だけ引く（§2）
                assert store.centroid_calls == [
                    ("voice", "registered", None),
                    ("voice", "today", el_mod.clock.today_local()),
                ]
                strict = DOC_SWITCH if occupied else DOC_ALONE
                action, allowed, sure = expected(current, scores, loose=DOC_LOOSE, strict=strict)
                if action == "switch":
                    (who,) = {body._pmm._speaker_id}
                    assert who in allowed
                    assert body._persons.active_name == NAME_OF[who]
                    assert body._persons.active_is_explicit
                    assert who in body._pmm.present_keys()
                    current = who
                elif action == "unknown":
                    assert not body._persons.active_is_explicit
                    assert body._persons.active_name == DEFAULT
                    assert body._pmm._speaker_id is None
                    current = None
                else:  # keep・skip
                    assert body._pmm._speaker_id == current
                    if current is not None:
                        assert body._persons.active_name == NAME_OF[current]
                        assert body._persons.active_is_explicit
                    else:
                        assert not body._persons.active_is_explicit
                if action == "keep":
                    assert body._pmm._present[current].last_signal_at == clock.t
                elif action == "skip" and current is not None:
                    assert body._pmm._present[current].last_signal_at == before_last[current]
                want_added = [
                    (current, "voice", "today", DOC_TODAY_MAX, el_mod.clock.today_local())
                ]
                assert store.added == (want_added if sure else [])

    asyncio.run(go())


# ── 名乗り ──────────────────────────────────────────────────────────────────


@LAWFUL
@given(
    claim=st.sampled_from([*FAMILY, "だれか", ""]),
    has_voice=st.booleans(),
    registered=st.dictionaries(st.sampled_from(PIDS), st.sampled_from(GRID), max_size=3),
    today=st.dictionaries(st.sampled_from(PIDS), st.sampled_from(GRID), max_size=3),
)
def test_a_claim_counts_only_when_the_voice_is_the_claimed_persons(
    claim, has_voice, registered, today
):
    """§6：名乗りは、名乗った本人の声とだけ照らし、0.30 以上なら話者に付けて、登録の声と今日の声に足す。

    本人の基準が無い・声の特徴が無い・家族に無い名前・届かないときは何もしない。ほかの人のほうが近くても、本人の似かた
    だけを見る（両向き）。
    """
    seen: list[tuple[dict, dict]] = []

    def fake_scores(voice, reg, tod):
        seen.append((dict(reg), dict(tod)))
        out: dict[str, float] = {}
        for pid in set(reg) | set(tod):
            out[pid] = max(
                registered.get(pid, -2.0) if pid in reg else -2.0,
                today.get(pid, -2.0) if pid in tod else -2.0,
            )
        return out

    async def go() -> None:
        body = Body([False])
        store = FakeStore()
        store.registered = {p: np.ones(3) for p in registered}
        store.today = {p: np.ones(3) for p in today}
        ip = _ip(body, store)
        ip._req = SimpleNamespace(voice=np.ones(3, dtype=np.float32) if has_voice else None)
        with mock.patch.object(voice_speaker, "scores", fake_scores):
            await ip._apply_speaker_claim(SimpleNamespace(speaker_claim=claim))
        pid = FAMILY.get(claim)
        own = [s for s in (registered.get(pid), today.get(pid)) if s is not None] if pid else []
        ok = bool(pid) and has_voice and bool(own) and max(own) >= DOC_CLAIM
        if ok:
            assert body._pmm._speaker_id == pid
            assert body._persons.active_name == claim
            day = el_mod.clock.today_local()
            assert store.added == [
                (pid, "voice", "registered", DOC_REGISTERED_MAX, None),
                (pid, "voice", "today", DOC_TODAY_MAX, day),
            ]
        else:
            assert body._pmm._speaker_id is None
            assert not body._persons.active_is_explicit
            assert store.added == []
        # 照らしたなら、本人の基準だけを渡している
        for reg, tod in seen:
            assert set(reg) <= {pid} and set(tod) <= {pid}
        # 今日の声は今日の分だけ引く（§2）
        for _kind, origin, day in store.centroid_calls:
            assert day == (el_mod.clock.today_local() if origin == "today" else None)

    asyncio.run(go())


# ── 特徴の器 ────────────────────────────────────────────────────────────────

TODAY = date(2026, 10, 2)
T0 = datetime(2026, 10, 2, 9, 0, tzinfo=timezone.utc)
CAPS = {
    "registered": 3,
    "today": 2,
}  # 上限に届く列にするため小さく渡す（文書の 30・10 は上で確かめた）

ADD = st.tuples(
    st.just("add"),
    st.tuples(
        st.integers(0, 1),  # 人
        st.sampled_from(["registered", "today"]),
        _vec,
        st.integers(0, 2),  # 時刻の進み（0 なら同じ時刻）
        st.sampled_from([TODAY, TODAY - timedelta(days=1), None]),
    ),
)
DROP = st.tuples(st.just("drop"), st.none())


@LAWFUL
@given(ops=st.lists(st.one_of(ADD, ADD, ADD, DROP), min_size=5, max_size=25))
def test_the_store_keeps_the_newest_up_to_the_cap_and_gives_centroids(ops):
    """§2：上限を超えたら古いものから捨てる（人・種類・出どころごと）。照らすのは正規化した平均。今日の声は今日の分だけ引き、
    前の日の分は捨てる。"""
    from familiar_agent.db import get_db

    get_db()  # マイグレーションを当てておく
    conn = psycopg2.connect(
        os.environ["DATABASE_URL"], cursor_factory=psycopg2.extras.RealDictCursor
    )
    conn.autocommit = True
    pids = [str(uuid.uuid4()), str(uuid.uuid4())]
    try:
        with conn.cursor() as cur:
            for i, pid in enumerate(pids):
                cur.execute(
                    "INSERT INTO persons (id, name, display_name, created_at, updated_at) VALUES (%s,%s,'',%s,%s)",
                    (pid, f"作り名{i}-{pid[:8]}", T0.isoformat(), T0.isoformat()),
                )
        store = RecognitionEmbeddingStore(conn)
        rows: list[dict] = []  # 模型：残っている行（足した順）
        added: list[datetime] = []  # 足した時刻（行の番号ごと）
        now = T0
        for op, arg in ops:
            if op == "add":
                who, origin, vec, step, day = arg
                now = now + timedelta(seconds=step)
                pid = pids[who]
                store.add(
                    pid,
                    "voice",
                    origin,
                    np.asarray(vec, dtype=np.float32),
                    cap=CAPS[origin],
                    day=day,
                    now=now,
                )
                rows.append({"n": len(added), "pid": pid, "origin": origin, "vec": vec, "day": day})
                added.append(now)
                mine = [r for r in rows if r["pid"] == pid and r["origin"] == origin]
                # 新しい順（同じ時刻なら後に足したほうが新しい）に上限まで残す
                keep = {
                    r["n"]
                    for r in sorted(mine, key=lambda r: (added[r["n"]], r["n"]))[::-1][
                        : CAPS[origin]
                    ]
                }
                rows = [
                    r
                    for r in rows
                    if not (r["pid"] == pid and r["origin"] == origin) or r["n"] in keep
                ]
            else:
                store.drop_old_today(TODAY)
                rows = [
                    r
                    for r in rows
                    if not (r["origin"] == "today" and (r["day"] is None or r["day"] < TODAY))
                ]
            for pid in pids:
                for origin in ("registered", "today"):
                    n = sum(1 for r in rows if r["pid"] == pid and r["origin"] == origin)
                    assert store.count(pid, "voice", origin) == n
            for origin, day in (("registered", None), ("today", TODAY)):
                got = {
                    k: v for k, v in store.centroids("voice", origin, day=day).items() if k in pids
                }
                want: dict[str, np.ndarray] = {}
                for pid in pids:
                    vs = [
                        np.asarray(r["vec"], dtype=np.float64) / np.linalg.norm(r["vec"])
                        for r in rows
                        if r["pid"] == pid
                        and r["origin"] == origin
                        and (day is None or r["day"] == day)
                        and np.linalg.norm(r["vec"]) > 0
                    ]
                    if vs:
                        want[pid] = np.mean(vs, axis=0)
                assert set(got) == set(want)
                for pid in want:
                    assert np.allclose(got[pid], want[pid], atol=1e-5)
    finally:
        try:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM recognition_embeddings WHERE person_id = ANY(%s)", (pids,))
                cur.execute("DELETE FROM persons WHERE id = ANY(%s)", (pids,))
        finally:
            conn.close()
