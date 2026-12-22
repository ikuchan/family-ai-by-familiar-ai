"""やり取りの感情の見立て（情-t・2026-12-20・`設計方針_感情の見立て` の決定 (1)〜(9)）。

ベース（W の感情の平均と平静を Safety で混ぜる）に、文の読み、その人の記憶との距離、情動の表を足し、自尊の倍率を
掛ける純関数 `core.turn_emotion.turn_emotion` の試験。試験は決定の表の行ごとに置く。
"""

from __future__ import annotations

import pytest

from familiar_agent.config import TurnEmotionConfig
from familiar_agent.core.turn_emotion import PersonView, Scene, turn_emotion
from familiar_agent.drive_register import AiDrivers
from familiar_agent.mood_register import MoodPAD

CALM = MoodPAD()  # 平静（快 0.10、不快 0.10、掌握 0.50）
K = TurnEmotionConfig()
MID = AiDrivers(seeking=0.5, rest=0.0, bond=0.0, safety=0.0)


def _e(*, text=None, w=None, person=None, scene=Scene(), drives=MID, esteem=0.5, talked=True):
    return turn_emotion(
        talked=talked,
        text=text or CALM,
        w=w,
        person=person,
        scene=scene,
        drives=drives,
        esteem=esteem,
        arousal=0.4,
        k=K,
    )


def _person(*, n=100_000, p=0.1, pn=0.1, closeness=0.5, usual=0.5, spread=0.1):
    return PersonView(
        n=n, pad=MoodPAD(p=p, pn=pn, dom=0.5), closeness=closeness, usual=usual, spread=spread
    )


def test_nothing_happens_when_everything_is_calm():
    e = _e()
    assert (e.p, e.pn, e.dom) == pytest.approx((CALM.p, CALM.pn, CALM.dom))
    assert e.a == pytest.approx(0.4)  # 高ぶりは渡したまま（いまの驚きのまま変えない）


# (4) ベースは W の感情の平均と平静を、Safety の高さ（2 乗して読む・`safety_power`）でなめらかに混ぜる
@pytest.mark.parametrize(("safety", "want"), [(0.0, 0.10), (0.5, 0.225), (1.0, 0.60)])
def test_the_base_moves_from_calm_to_w_with_safety(safety, want):
    w = MoodPAD(p=0.6, pn=0.1, dom=0.5)
    e = _e(w=w, drives=AiDrivers(seeking=0.5, safety=safety))
    assert e.p == pytest.approx(want)


# (8) いまの文の読みは、ベースを動かす項の一つとして残す
def test_the_text_reading_moves_the_base():
    e = _e(text=MoodPAD(p=0.5, pn=0.1, dom=0.5))
    assert e.p == pytest.approx(CALM.p + K.text * (0.5 - CALM.p))


# (2) 距離は強さ、向きは情動で決める：Seeking は快と掌握、Safety は不快と掌握の低下
def test_a_far_word_pleases_a_curious_mind_and_worries_an_uneasy_one():
    far = _person(closeness=0.3, usual=0.5, spread=0.1)  # ふだんの平均から 2 散らばり遠い
    curious = _e(person=far, drives=AiDrivers(seeking=1.0, safety=0.0))
    uneasy = _e(person=far, drives=AiDrivers(seeking=0.5, safety=1.0))
    assert curious.p > CALM.p and curious.dom > CALM.dom
    assert uneasy.pn > CALM.pn and uneasy.dom < CALM.dom
    near = _e(person=_person(closeness=0.5), drives=AiDrivers(seeking=1.0))
    assert near.p == pytest.approx(CALM.p)  # いつもどおりの話では距離は効かない


# (5) Seeking：高いと、質問と新しいことで快と掌握。低いと、質問されたときだけ不快と掌握の低下
def test_seeking_high_likes_questions_and_learning():
    for scene in (Scene(asked=True), Scene(learned=True)):
        e = _e(scene=scene, drives=AiDrivers(seeking=1.0))
        assert e.p > CALM.p and e.dom > CALM.dom


def test_seeking_low_dislikes_questions_but_not_news():
    asked = _e(scene=Scene(asked=True), drives=AiDrivers(seeking=0.0))
    assert asked.pn > CALM.pn and asked.dom < CALM.dom
    news = _e(scene=Scene(learned=True), drives=AiDrivers(seeking=0.0))
    assert (news.p, news.pn, news.dom) == pytest.approx((CALM.p, CALM.pn, CALM.dom))


# (6) Rest：一定を超えると、家族から話しかけられるだけで不快。一定以下は何もしない
def test_rest_over_the_gate_dislikes_being_spoken_to():
    tired = _e(scene=Scene(spoken=True), drives=AiDrivers(seeking=0.5, rest=1.0))
    assert tired.pn == pytest.approx(CALM.pn + K.rest * 0.5)
    fine = _e(scene=Scene(spoken=True), drives=AiDrivers(seeking=0.5, rest=K.rest_gate))
    assert fine.pn == pytest.approx(CALM.pn)
    i_started = _e(scene=Scene(), drives=AiDrivers(seeking=0.5, rest=1.0))
    assert i_started.pn == pytest.approx(CALM.pn)


# (7) Bond：高いと、会話をするだけで快。低いときは何も足さない
def test_bond_makes_any_talk_pleasant():
    lonely = _e(drives=AiDrivers(seeking=0.5, bond=1.0))
    assert lonely.p == pytest.approx(CALM.p + K.bond * 0.5)  # 話し手が分からない回の効きは 0.5
    full = _e(drives=AiDrivers(seeking=0.5, bond=0.0))
    assert full.p == pytest.approx(CALM.p)


# (3) その人の記憶：感情の平均で情動の効きを変え、量で効き全体を変え、ベースにも混ぜる
def test_warm_memories_of_the_person_make_bond_stronger():
    lonely = AiDrivers(seeking=0.5, bond=1.0)
    warm = _e(person=_person(p=0.6, pn=0.1), drives=lonely)
    cold = _e(person=_person(p=0.1, pn=0.6), drives=lonely)
    assert warm.p > cold.p


def test_a_little_known_person_moves_me_less():
    lonely = AiDrivers(seeking=0.5, bond=1.0)
    known = _e(person=_person(n=100_000), drives=lonely)
    new = _e(person=_person(n=10), drives=lonely)
    assert known.p > new.p > CALM.p


def test_the_persons_feelings_join_the_base_when_safety_is_high():
    w = MoodPAD(p=0.1, pn=0.1, dom=0.5)
    e = _e(w=w, person=_person(p=0.7), drives=AiDrivers(seeking=0.5, safety=1.0))
    assert e.p > CALM.p


# (9) 自尊：高いと感情の動き自体が小さく、低いと大きい
def test_low_esteem_moves_more_than_high_esteem():
    lonely = AiDrivers(seeking=0.5, bond=1.0)
    low = _e(drives=lonely, esteem=0.0)
    high = _e(drives=lonely, esteem=1.0)
    assert low.p - CALM.p > high.p - CALM.p > 0


def test_the_values_stay_between_zero_and_one():
    e = _e(
        text=MoodPAD(p=1.0, pn=1.0, dom=1.0),
        scene=Scene(asked=True, learned=True, spoken=True),
        drives=AiDrivers(seeking=1.0, rest=1.0, bond=1.0, safety=1.0),
        esteem=0.0,
        w=MoodPAD(p=1.0, pn=1.0, dom=1.0),
    )
    assert all(0.0 <= v <= 1.0 for v in (e.p, e.pn, e.dom))


# ── 場面は Jev に、感情の問いと同じ 1 回で聞く（決定 (8)・待ちを増やさない）───────────────────────────
def _jev(answers, *, ok=True):
    import asyncio  # noqa: F401
    from unittest.mock import AsyncMock, MagicMock

    from familiar_agent.backends.jev import JevAnswer

    c = MagicMock()
    c.available = True
    c.ask = AsyncMock(return_value=JevAnswer(ok=ok, answers=answers))
    return c


_PAD_ANSWERS = {
    "p": {"type": "score", "score": 2.0},
    "pn": {"type": "score", "score": 0.0},
    "dom": {"type": "score", "score": 2.0},
}


def _judge(c, *, heard="今日なに食べた？", arousal=0.6):
    import asyncio

    from familiar_agent.core import jev_judges

    return asyncio.run(
        jev_judges.judge_turn(
            c, text="カレーだよ", heard=heard, arousal=arousal, a_gate=0.25, me="ルル"
        )
    )


def test_the_scenes_are_asked_in_the_same_call_as_the_feelings():
    c = _jev(
        {**_PAD_ANSWERS, "asked": {"noul": 0.9}, "learned": {"noul": 0.2}, "spoken": {"noul": 0.8}}
    )
    pad, scene, a = _judge(c)
    assert c.ask.await_count == 1
    _state, q = c.ask.await_args.args
    assert {"p", "pn", "dom", "asked", "learned"} <= set(q) and "spoken" not in q
    assert pad.p == pytest.approx(0.5) and a == pytest.approx(0.6)
    assert scene == Scene(asked=True, learned=False, spoken=True)


def test_spoken_comes_from_whether_the_family_said_something():
    c = _jev({**_PAD_ANSWERS, "asked": {"noul": 0.1}, "learned": {"noul": 0.1}})
    _pad, scene, _a = _judge(c, heard=None)
    assert scene.spoken is False


def test_without_an_answer_the_turn_is_not_measured():
    pad, scene, _a = _judge(_jev({}, ok=False))
    assert pad is None and scene is None


def test_a_quiet_turn_is_not_asked():
    c = _jev(_PAD_ANSWERS)
    pad, scene, a = _judge(c, arousal=0.1)
    assert pad is None and scene is None and a == pytest.approx(0.1)
    c.ask.assert_not_awaited()


# ── W の感情の平均（決定 (4)）：根づきで重みを付けた平均。測った記憶が無ければ None ──────────────────
def test_the_w_mean_weighs_by_groundedness():
    from familiar_agent.core.turn_emotion import w_mean

    got = w_mean([(MoodPAD(p=0.6, pn=0.1, dom=0.5), 3.0), (MoodPAD(p=0.2, pn=0.5, dom=0.1), 1.0)])
    assert (got.p, got.pn, got.dom) == pytest.approx((0.5, 0.2, 0.4))
    assert w_mean([]) is None


# ── 評価器：材料（TurnContext）があれば、場面つきで Jev に聞き、決定の式で感情を作る ────────────────
@pytest.mark.asyncio
async def test_the_evaluator_builds_the_feeling_from_the_context(monkeypatch):
    from familiar_agent.core import jev_judges
    from familiar_agent.core.turn_emotion import TurnContext
    from familiar_agent.loop.evaluator import Evaluator

    async def fake_turn(client, **kw):
        return MoodPAD(p=0.1, pn=0.1, dom=0.5, a=kw["arousal"]), Scene(spoken=True), kw["arousal"]

    monkeypatch.setattr(jev_judges, "judge_turn", fake_turn)
    ev = Evaluator(utility_backend=object(), backend=object())
    ctx = TurnContext(
        w=None, person=None, drives=AiDrivers(seeking=0.5, bond=1.0), esteem=0.5, talked=True
    )
    pad, a, _label = await ev.emotion_for_turn(
        "おめでとう", arousal=0.6, heard="勝ったよ", context=ctx
    )
    assert pad.p == pytest.approx(CALM.p + K.bond * 0.5) and a == pytest.approx(
        0.6
    )  # 話し手が分からない回の効きは 0.5


@pytest.mark.asyncio
async def test_the_evaluator_leaves_an_unmeasured_turn_unmeasured(monkeypatch):
    from familiar_agent.core import jev_judges
    from familiar_agent.core.turn_emotion import TurnContext
    from familiar_agent.loop.evaluator import Evaluator

    async def fake_turn(client, **kw):
        return None, None, kw["arousal"]

    monkeypatch.setattr(jev_judges, "judge_turn", fake_turn)
    ev = Evaluator(utility_backend=object(), backend=object())
    ctx = TurnContext(w=None, person=None, drives=AiDrivers(bond=1.0), esteem=0.5)
    pad, _a, label = await ev.emotion_for_turn("x", arousal=0.6, context=ctx)
    assert pad is None and label == "neutral"


# ── 自分から話した回（家族の言葉が無い回）は会話ではないので、情動の表を引かない（見直し・2026-12-20）────
def test_a_turn_i_started_alone_is_not_a_conversation():
    e = _e(
        talked=False,
        scene=Scene(asked=True, learned=True, spoken=True),
        drives=AiDrivers(seeking=1.0, rest=1.0, bond=1.0),
    )
    assert (e.p, e.pn, e.dom) == pytest.approx((CALM.p, CALM.pn, CALM.dom))


def test_an_unknown_speaker_counts_as_half_known():
    """話し手が分からない回は、その人の記憶の量の効きを 0.5 にする（仮）。よく知る人より弱く、知らない人より強い。"""
    lonely = AiDrivers(seeking=0.5, bond=1.0)
    unknown = _e(person=None, drives=lonely)
    assert unknown.p == pytest.approx(CALM.p + K.bond * 0.5)
