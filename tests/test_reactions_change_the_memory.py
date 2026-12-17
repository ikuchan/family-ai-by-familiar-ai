"""反応で、話した声の記憶の感情と重みを付け直し、その場の気分を寄せる（記-al 段 2・2026-12-13 本人の決定）。

本人「その時話したことの感情評価を変えてほしい」「感情と同じく、重要さも変える仕組み作りましたよね？」、その場の気分は
「すぐ動かす」。声ごとに Jev へ会話の終わりと反応を見せ、快・不快・掌握と覚えておく値打ちを 1 回で聞く。感情は声の行に
書き（高ぶりは機械値のまま）、値打ちが大事なら根づき +1、不要なら −1（全部の面）。書けた感情で気分を 1 回寄せる。
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

from familiar_agent.backends.jev import JevAnswer
from familiar_agent.core import jev_judges
from familiar_agent.core import reaction as rx
from familiar_agent.core import window_talk as wt
from familiar_agent.mood_register import MoodPAD
from familiar_agent.person_memory_manager import AGENT_SELF_ID, DEFAULT_PERSON_ID
from tests.test_a_named_request_reopens_the_window import _closed_ip
from tests.test_rest_info_decay import _conn, _facet, _facet_row, _memory, _plant


def _client(answers=None, *, ok=True):
    c = MagicMock()
    c.available = True
    c.ask = AsyncMock(return_value=JevAnswer(ok=ok, answers=answers or {}))
    return c


def _outcome(client):
    return asyncio.run(
        jev_judges.judge_outcome(
            client, talk="パジュ：いま話していい？", outcome="誰も返事をしなかった", min_conf=0.6
        )
    )


_SCORES = {
    "p": {"type": "score", "score": 0.0},
    "pn": {"type": "score", "score": 3.0},
    "dom": {"type": "score", "score": 1.0},
}


# --- Jev に 1 回で聞く ---


def test_one_question_gives_the_feeling_and_the_worth():
    got = _outcome(_client({**_SCORES, "keep": {"choice": "important", "confidence": 0.8}}))
    assert got == ((0.0, 0.75, 0.25), "important", None, None)


def test_the_same_call_asks_whether_the_reaction_was_welcome():
    """その場の判定（設計方針_自尊と期待 の決定 105・第 1 段）。試した問いの文のまま、同じ呼び出しで聞く。"""
    c = _client(
        {**_SCORES, "keep": {"choice": "ordinary", "confidence": 0.8}, "good": {"noul": 0.88}}
    )
    got = asyncio.run(
        jev_judges.judge_outcome(
            c, talk="パジュ：晴れだよ", outcome="家族が返事をした", min_conf=0.6, me="パジュ"
        )
    )
    assert got == ((0.0, 0.75, 0.25), "ordinary", 0.88, None)
    questions = c.ask.await_args.args[1]
    assert questions["good"] == {
        "type": "noul",
        "instructions": "このパジュの声への反応は、パジュの声を快く受け止めた反応か",
    }
    assert c.ask.await_count == 1


def test_the_welcome_question_leaves_the_feeling_questions_as_they_were():
    """**反証の側**：判定を足しても、快・不快・掌握と値打ちの問いは今のまま。"""
    c = _client(ok=False)
    asyncio.run(jev_judges.judge_outcome(c, talk="t", outcome="o", min_conf=0.6, me="パジュ"))
    questions = c.ask.await_args.args[1]
    assert set(questions) == {"p", "pn", "dom", "keep", "good"}
    assert (
        questions["dom"]["instructions"]
        == "この声への反応で、パジュ自身が感じた、状況を掌握している度合い"
    )


def test_an_unsure_worth_moves_nothing():
    """**反証の側**：確信度の低い値打ちは使わない（間違った「大事」は根づきを誤って動かす）。感情は使う。"""
    got = _outcome(_client({**_SCORES, "keep": {"choice": "important", "confidence": 0.3}}))
    assert got == ((0.0, 0.75, 0.25), None, None, None)


def test_a_failed_jev_changes_nothing():
    assert _outcome(_client(ok=False)) == (None, None, None, None)


def test_a_long_voice_keeps_the_reaction_visible():
    """長い答えでも、後ろに置いた反応（返事・返事なし）が Jev に届く。"""
    long = "晴れ" * 200 + "傘、持っていく？"
    text = rx.outcome_text(rx.Outcome(rx.REPLY, "s1", long, reply_id="f1", reply_text="ありがとう"))
    assert text.endswith("「ありがとう」と返事をした")
    assert "傘、持っていく？」" in text  # 声の終わりの問いも残る
    assert len(text) < 200
    c = _client(ok=False)
    asyncio.run(jev_judges.judge_outcome(c, talk=long, outcome=text, min_conf=0.6))
    assert c.ask.await_args.args[0].endswith("「ありがとう」と返事をした")


def test_jev_sees_the_end_of_the_talk_and_the_reaction():
    turns = [wt.Turn(paju=True, obs_id="s1", text="晴れだよ"), wt.Turn(False, "f1", "ありがとう")]
    assert rx.talk_text(turns, "パジュ") == "パジュ：晴れだよ\n家族：ありがとう"
    reply = rx.Outcome(rx.REPLY, "s1", "晴れだよ", reply_id="f1", reply_text="ありがとう")
    assert rx.outcome_text(reply) == "「晴れだよ」に、家族が「ありがとう」と返事をした"
    assert "誰も返事をしなかった" in rx.outcome_text(
        rx.Outcome(rx.NO_REPLY, "s1", "いま話していい？")
    )
    assert "誰も答えないまま" in rx.outcome_text(rx.Outcome(rx.FADED, "s1", "お出かけ？"))


# --- 声の記憶と気分を付け直す ---


def _reappraise(monkeypatch, judged, gaps=None):
    ip = _closed_ip(monkeypatch, named=False)
    monkeypatch.setattr(
        "familiar_agent.store.expectation_gaps.open_store", lambda: gaps or MagicMock()
    )
    ip._agent._jev = object()
    oif = ip._agent._oif = MagicMock()
    pad = MoodPAD(p=0.0, pn=0.75, a=0.4, dom=0.25)
    oif.set_emotion = MagicMock(return_value=pad)
    oif.set_groundedness = MagicMock(return_value=2)
    monkeypatch.setattr(jev_judges, "judge_outcome", AsyncMock(return_value=judged))
    nudge = MagicMock()
    monkeypatch.setattr("familiar_agent.mood_register.nudge_current_mood", nudge)
    turns = [wt.Turn(paju=True, obs_id="s1", text="いま話していい？", asks=True)]
    asyncio.run(ip._reappraise(turns, rx.outcomes(turns)))
    return oif, nudge, pad


def test_a_failure_rewrites_the_voice_and_moves_the_mood(monkeypatch):
    oif, nudge, pad = _reappraise(monkeypatch, ((0.0, 0.75, 0.25), "important", None, None))
    oif.set_emotion.assert_called_once_with("s1", 0.0, 0.75, 0.25)
    oif.set_groundedness.assert_called_once_with("s1", 1, by=True)
    nudge.assert_called_once_with([(pad, 1.0)])


def test_the_judgment_is_kept_and_moves_nothing_else(monkeypatch):
    """その場の判定は表に残すだけ（`設計方針_自尊と期待` の第 1 段）。声の記憶の感情と気分の寄せは、判定が無いときと同じ。"""
    gaps = MagicMock()
    oif, nudge, pad = _reappraise(monkeypatch, ((0.0, 0.75, 0.25), "important", 0.07, None), gaps)
    gaps.add.assert_called_once()
    args, kw = gaps.add.call_args
    assert args == ("s1",)
    assert kw["kind"] == rx.NO_REPLY and kw["judged"] == 0.07
    assert kw["state"].startswith("[会話の終わり]\n") and "誰も返事をしなかった" in kw["state"]
    oif.set_emotion.assert_called_once_with("s1", 0.0, 0.75, 0.25)
    nudge.assert_called_once_with([(pad, 1.0)])


def test_no_answer_from_jev_still_keeps_the_reaction(monkeypatch):
    """Jev が答えなくても、反応の行は書く（判定は空・夜の 1 行の分母には入らない）。"""
    gaps = MagicMock()
    _reappraise(monkeypatch, (None, None, None, None), gaps)
    gaps.add.assert_called_once()
    assert gaps.add.call_args.kwargs["judged"] is None


def test_a_worthless_voice_is_weighed_down(monkeypatch):
    oif, _, _ = _reappraise(monkeypatch, ((0.5, 0.0, 0.5), "useless", None, None))
    oif.set_groundedness.assert_called_once_with("s1", -1, by=True)


def test_no_answer_from_jev_leaves_the_memory_and_the_mood(monkeypatch):
    """**反証の側**：Jev が答えなければ、感情も重みも気分も動かさない（気分で埋めない・050）。"""
    oif, nudge, _ = _reappraise(monkeypatch, (None, None, None, None))
    oif.set_emotion.assert_not_called()
    oif.set_groundedness.assert_not_called()
    nudge.assert_not_called()


# --- 本物の DB で書く ---


def test_the_feeling_and_the_weight_land_in_the_db():
    obs_id = str(uuid.uuid4())
    other = DEFAULT_PERSON_ID  # 人物表にいつもある面（試験の DB でも）
    conn = _conn()
    try:
        with conn.cursor() as cur:
            _plant(cur, obs_id, "自分が答えた：いま話していい？", datetime.now(timezone.utc))
            cur.execute("UPDATE observations SET emotion_a = 0.4 WHERE id = %s", (obs_id,))
            _facet(cur, obs_id, AGENT_SELF_ID, n=0)
            _facet(cur, obs_id, other, n=2)
    finally:
        conn.close()
    mem = _memory()
    pad = mem.set_emotion(obs_id, 0.0, 0.75, 0.25)
    assert pad == MoodPAD(p=0.0, pn=0.75, a=0.4, dom=0.25)  # 高ぶりは行の値のまま
    assert mem.set_groundedness(obs_id, 1, by=True) == 2  # 全部の面
    assert _facet_row(obs_id)["groundedness_n"] == 1
    assert _facet_row(obs_id, other)["groundedness_n"] == 3
    conn = _conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT emotion_p, emotion_pn, emotion_a, emotion_dom, emotion_vec IS NOT NULL AS v, "
                "emotion AS label "
                "FROM observations WHERE id = %s",
                (obs_id,),
            )
            row = dict(cur.fetchone())
    finally:
        conn.close()
    assert (row["emotion_p"], row["emotion_pn"], row["emotion_a"], row["emotion_dom"]) == (
        0.0,
        0.75,
        0.4,
        0.25,
    )
    assert row["v"]
    assert row["label"] != "neutral"  # W に載る札も作り直す
    assert mem.set_emotion(str(uuid.uuid4()), 0.1, 0.1, 0.1) is None  # 行が無ければ書かない


def test_satisfaction_keeps_a_row_and_moves_neither_the_voice_nor_the_mood(monkeypatch):
    """満足は Jev に聞かず、反応の行だけ残す。声の感情も重みも気分も動かさない（決定 150）。"""
    ip = _closed_ip(monkeypatch, named=False)
    gaps = MagicMock()
    monkeypatch.setattr("familiar_agent.store.expectation_gaps.open_store", lambda: gaps)
    ip._agent._jev = object()
    oif = ip._agent._oif = MagicMock()
    judge = AsyncMock(return_value=((0.0, 0.75, 0.25), "important", 0.07, None))
    monkeypatch.setattr(jev_judges, "judge_outcome", judge)
    nudge = MagicMock()
    monkeypatch.setattr("familiar_agent.mood_register.nudge_current_mood", nudge)
    turns = [
        wt.Turn(paju=False, obs_id="f1", text="晴れる？"),
        wt.Turn(paju=True, obs_id="s1", text="晴れだよ"),
    ]
    asyncio.run(ip._reappraise(turns, rx.outcomes(turns)))
    judge.assert_not_awaited()
    oif.set_emotion.assert_not_called()
    oif.set_groundedness.assert_not_called()
    nudge.assert_not_called()
    kw = gaps.add.call_args.kwargs
    assert kw["kind"] == rx.SATISFIED and kw["judged"] is None
    assert "それ以上何も言わずに" in kw["state"]


def test_satisfaction_is_kept_even_without_jev(monkeypatch):
    """満足の行は Jev に頼らないので、Jev が無くても残す（結び目も無いので、ここで書かないと消える）。"""
    ip = _closed_ip(monkeypatch, named=False)
    gaps = MagicMock()
    monkeypatch.setattr("familiar_agent.store.expectation_gaps.open_store", lambda: gaps)
    ip._agent._jev = None
    turns = [
        wt.Turn(paju=False, obs_id="f1", text="晴れる？"),
        wt.Turn(paju=True, obs_id="s1", text="晴れだよ"),
    ]
    asyncio.run(ip._reappraise(turns, rx.outcomes(turns)))
    assert gaps.add.call_args.kwargs["kind"] == rx.SATISFIED


def test_without_jev_every_reaction_keeps_its_row(monkeypatch):
    """Jev が無くても、満足だけでなく全部の反応の行を残す（満足だけ残すと率が偏る）。気分は動かさない。"""
    ip = _closed_ip(monkeypatch, named=False)
    gaps = MagicMock()
    monkeypatch.setattr("familiar_agent.store.expectation_gaps.open_store", lambda: gaps)
    ip._agent._jev = None
    nudge = MagicMock()
    monkeypatch.setattr("familiar_agent.mood_register.nudge_current_mood", nudge)
    turns = [wt.Turn(paju=True, obs_id="s1", text="いま話していい？", asks=True)]
    asyncio.run(ip._reappraise(turns, rx.outcomes(turns)))
    assert gaps.add.call_args.kwargs["kind"] == rx.NO_REPLY
    nudge.assert_not_called()
