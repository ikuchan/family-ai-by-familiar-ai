"""続いている会話（窓）で話した人全員の記憶を思い出し、その中から選ぶ（記-ao・`設計方針_話した人全員の記憶`、2026-12-24 本人）。

想起はいまの話者 1 人の面だけを引いていたので、2 人で相談しているとき、もう 1 人とだけ話した記憶は候補にも入らなかった。
"""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from familiar_agent.io.oif import OIF, Cue, Verdict, View
from familiar_agent.person_memory_manager import AGENT_SELF_ID
from familiar_agent.tools import memory as M
from tests._db import autocommit_conn


def _unit(seed: int) -> "list[float]":
    v = np.random.default_rng(seed).standard_normal(1024)
    return (v / np.linalg.norm(v)).tolist()


@pytest.fixture
def home():
    """パパとだけ話した記録・ママとだけ話した記録・2 人が居た記録を、本物の DB に 1 件ずつ書く。"""
    with patch.object(M._EmbeddingModel, "pre_warm"):
        mem = M.ObservationMemory()
    mem._ruri = None
    tag = uuid.uuid4().hex
    papa, mama = (mem.register_person(f"{n}{tag}") for n in ("パパ", "ママ"))
    q = _unit(int(tag[:8], 16))
    ids = {}
    with patch.object(M._EmbeddingModel, "encode_document", return_value=[q]):
        for key, writer, near in (
            ("papa", papa, []),
            ("mama", mama, []),
            ("both", papa, [mama]),
        ):
            ids[key], _ = mem.save_with_id(
                f"キャンプの話 {key} {tag}", writer_id=writer, participants=near, direction="発話"
            )
    return SimpleNamespace(mem=mem, oif=OIF(mem), papa=papa, mama=mama, ids=ids, q=q, tag=tag)


def _recall(home, viewpoint, k: int = 7):
    with patch.object(M._EmbeddingModel, "encode_query", return_value=[home.q]):
        got = asyncio.run(
            home.oif.recall(Cue(text=f"キャンプ {home.tag}"), View(viewpoint=viewpoint, k=k))
        )
    return [r.mi.obs_id for r in got]


def _faces(obs_id: str) -> dict:
    conn = autocommit_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT person_id, groundedness_n, last_recalled_at FROM situated_memories "
                "WHERE obs_id = %s",
                (obs_id,),
            )
            return {
                r["person_id"]: (r["groundedness_n"], r["last_recalled_at"]) for r in cur.fetchall()
            }
    finally:
        conn.close()


def test_a_memory_shared_only_with_the_other_speaker_is_recalled(home):
    alone = _recall(home, home.mama)
    assert home.ids["mama"] in alone and home.ids["papa"] not in alone  # 1 人のときは今のまま
    assert set(home.ids.values()) <= set(_recall(home, (home.mama, home.papa)))


def test_an_unknown_voice_reaches_the_memories_of_those_who_spoke(home):
    """先頭がパジュ自身の面でも、続く人の面が引ける。"""
    assert home.ids["papa"] not in _recall(home, AGENT_SELF_ID)
    assert set(home.ids.values()) <= set(_recall(home, (AGENT_SELF_ID, home.mama, home.papa)))


def test_a_memory_of_both_counts_once(home, monkeypatch):
    """2 人ともに関わる記憶が、面の数だけ順位の加点を受けない。"""
    seen: list = []
    real = M.rank_boost
    monkeypatch.setattr(M, "rank_boost", lambda ranks: seen.append(list(ranks)) or real(ranks))
    _recall(home, home.mama)
    most = max(map(len, seen))
    seen.clear()
    got = _recall(home, (home.mama, home.papa))
    assert max(map(len, seen)) <= most
    assert got.count(home.ids["both"]) == 1


def test_the_better_place_is_kept_for_a_memory_of_both():
    a_papa, b, a_mama = (
        {"id": i, "person_id": p} for i, p in (("a", "パパ"), ("b", "パパ"), ("a", "ママ"))
    )
    rows = [a_papa, b, a_mama]
    assert M._once_each(rows, "パパ") == [a_papa, b]
    # 点は同じなので、根づきと言葉は、いまの話者の面のものを使う（どちらになるかを DB の返す順に任せない）
    assert M._once_each(rows, "ママ") == [a_mama, b]


def test_the_face_of_a_memory_of_both_is_the_current_speakers(home):
    for faces in ((home.mama, home.papa), (home.papa, home.mama)):
        with patch.object(M._EmbeddingModel, "encode_query", return_value=[home.q]):
            got = asyncio.run(
                home.oif.recall(Cue(text=f"キャンプ {home.tag}"), View(viewpoint=faces))
            )
        assert [r.mi.person_id for r in got if r.mi.obs_id == home.ids["both"]] == [faces[0]]


def test_the_number_placed_does_not_grow(home):
    assert len(_recall(home, (home.mama, home.papa), k=1)) <= 1 + M.MemoryConfig().diffuse_max_add


def test_verdicts_and_recall_times_reach_the_other_persons_face(home):
    faces = (home.mama, home.papa)
    _recall(home, faces)
    assert _faces(home.ids["papa"])[home.papa][1] is not None  # 思い出した時
    home.oif.feedback({home.ids["papa"]: Verdict.IMPORTANT}, viewpoint=faces)
    assert _faces(home.ids["papa"])[home.papa][0] == 1


# ── 誰の面から引くか ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("speaker", "now", "spoke", "want"),
    [
        ("id-ママ", "ママ", ("ママ", "ママ"), "id-ママ"),  # 1 人なら今と同じ形
        ("id-ママ", "ママ", ("ママ", "パパ", "パパ"), ("id-ママ", "id-パパ")),
        ("id-ママ", "ママ", ("ママ", "", "だれか"), "id-ママ"),  # 分からない人は足さない
        (None, "", ("",), AGENT_SELF_ID),  # 誰の声か分からず、ほかに話した人もいない
        (None, "", ("", "パパ"), (AGENT_SELF_ID, "id-パパ")),  # 分からなくても、話した人は入れる
    ],
)
def test_the_faces_are_those_who_spoke_in_this_request(speaker, now, spoke, want):
    from tests.test_deep_research import _ip

    ip = _ip()
    ip._speaker_id = lambda: speaker
    ip._current_speaker_name = lambda: now
    ip._request_speakers = lambda: spoke
    ip._agent._pmm = MagicMock()
    ip._agent._pmm.find_person_id_by_name = lambda n: f"id-{n}" if n in ("パパ", "ママ") else None
    assert ip._recall_faces() == want


def _ip_in_a_window(lines, *, session: int = 1, now: str = "ママ"):
    """窓の会話に `lines`（言った人の名前）の行があり、いま `now` が話している求め。"""
    from datetime import datetime

    from tests.test_deep_research import _ip

    ip = _ip()
    ip._speaker_id = lambda: f"id-{now}"
    ip._current_speaker_name = lambda: now
    ip._agent._pmm = MagicMock()
    ip._agent._pmm.find_person_id_by_name = lambda n: (
        f"id-{n}" if n in ("パパ", "ママ", "相手", ip._me()) else None
    )
    ip._wake_window().session = 1
    ip._req.window_session = session
    for who in lines:
        ip._window_talk().add(datetime.now(), ip._me() if who == "me" else who, "週末どうしよう")
    return ip


def test_those_who_spoke_earlier_in_the_same_window_are_included():
    """パパが話し、パジュが答え、続けてママが聞く。求めは別でも、同じ会話なのでパパの面も引く（本人「窓単位でいいです」）。"""
    ip = _ip_in_a_window(["パパ", "me", "相手", "ママ"])
    ip._window_talk().add(ip._window_talk().opened_at, ip._me("パパ"), "いいね")
    assert ip._recall_faces() == ("id-ママ", "id-パパ")  # パジュ自身と、誰か分からない人は足さない


def test_an_unknown_voice_recalls_those_who_spoke_in_the_window():
    """パパとママの相談の続きに、誰の声か分からない一言が来た。2 人の面も引く（2026-12-26 本人「B」）。"""
    ip = _ip_in_a_window(["パパ", "ママ", "me", "相手"], now="")
    ip._speaker_id = lambda: None
    assert ip._recall_faces() == (AGENT_SELF_ID, "id-パパ", "id-ママ")


def test_an_unknown_voice_in_a_new_window_recalls_no_one_else():
    ip = _ip_in_a_window(["パパ", "ママ"], session=0, now="")
    ip._speaker_id = lambda: None
    assert ip._recall_faces() == AGENT_SELF_ID


def test_an_unknown_voice_does_not_open_personal_records():
    ip = _ip_in_a_window(["パパ", "ママ"], now="")
    ip._speaker_id = lambda: None
    assert not any(ip._record_askers())


def test_those_of_another_window_are_not_included():
    assert _ip_in_a_window(["パパ", "ママ"], session=0)._recall_faces() == "id-ママ"


def test_the_window_does_not_change_who_may_open_personal_records():
    """窓で広げるのはパジュ自身の記憶だけ。個人の記録を開く判定は、いまの求めを頼んだ人で見る（決定 (2)）。"""
    ip = _ip_in_a_window(["パパ", "ママ"])
    ip._req.asker = "ママ"
    assert ip._record_askers() == ("ママ",)


def test_a_failed_lookup_of_the_other_speaker_does_not_lose_the_answer():
    from tests.test_deep_research import _ip

    ip = _ip()
    ip._speaker_id = lambda: "id-ママ"
    ip._current_speaker_name = lambda: "ママ"
    ip._request_speakers = lambda: ("ママ", "パパ")
    ip._agent._pmm = MagicMock()
    ip._agent._pmm.find_person_id_by_name.side_effect = RuntimeError("DB が切れた")
    assert ip._recall_faces() == "id-ママ"


def test_a_device_request_recalls_only_the_person_who_pressed():
    from tests.test_deep_research import _ip

    ip = _ip()
    ip._speaker_id = lambda: "id-ママ"
    ip._req_device = lambda: "phone"
    assert ip._recall_faces() == "id-ママ"
