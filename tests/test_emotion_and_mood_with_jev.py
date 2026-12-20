"""感情の評価と気分の見立てを Jev が決める（出-au 段 5-6・2026-09-27・`設計方針_判定の段` §2.2.3）。

- **感情の評価**：Score を 3 問（P 快・Pn 不快・Dom 掌握）、各 5 段で 1 回に聞く。返る値（段の番号を確率で重みづけた
  0〜4）を 0〜1 に直す。平静の位置といまの気分は送らない（答えがそこへ引かれる・情-t 2026-11-24）。高ぶり（A）が
  しきい値未満なら聞かない。Jev が使えない・失敗・3 つそろわなければ「未測定」（気分で埋めない・050）。
  確信度では倒さない（Score は迷いが真ん中寄りの値に表れる）。
- **気分の見立て**：Choice（engaged／tired／frustrated／absent／happy）。確信度では倒さない。Jev が使えないときは
  見立てずに既定の `absent`（本人の決定 2026-09-27）。
- 軽量LLM の口（指示文 2 つ・`_evaluate_emotion_pad`）と、語で見る機械の判定は外した。
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from familiar_agent.backends.jev import JevAnswer
from familiar_agent.core import jev_judges
from familiar_agent.mood_register import MoodPAD


def _client(answers=None, *, ok=True):
    c = MagicMock()
    c.available = True
    c.ask = AsyncMock(return_value=JevAnswer(ok=ok, answers=answers or {}))
    return c


_MOOD = MoodPAD(p=0.1, pn=0.1, a=0.5, dom=0.5)


def _emotion(client, arousal=0.6):
    return asyncio.run(
        jev_judges.judge_emotion(client, text="パパ：ありがとう！", arousal=arousal, a_gate=0.25)
    )


def test_three_scores_become_the_pad():
    c = _client(
        {
            "p": {"type": "score", "score": 3.0},
            "pn": {"type": "score", "score": 0.0},
            "dom": {"type": "score", "score": 2.0},
        }
    )
    pad, a = _emotion(c)
    assert (pad.p, pad.pn, pad.dom, pad.a) == pytest.approx((0.75, 0.0, 0.5, 0.6))
    state, questions = c.ask.await_args.args
    assert set(questions) == {"p", "pn", "dom"}
    assert all(q["type"] == "score" and len(q["criteria"]) == 5 for q in questions.values())
    assert "ありがとう" in state
    # 情-t（2026-11-24・本人「もっと振れるように」）：いまの気分と平静の位置は送らない。送ると答えがそこへ引かれ、
    # 嬉しい話でも快が 0.22〜0.39 にとどまった（送らなければ 0.54〜0.84・jev-1.14.0・作り物の 8 例）。
    assert "気分" not in state and "0.10" not in state and "0.50" not in state
    # 不快は嫌さだけでなく、悲しさ・つらさも聞く（嫌さだけだと悲しい話の不快が 0.04〜0.39 にとどまった）。
    assert (
        "悲しさ" in questions["pn"]["instructions"] and "つらさ" in questions["pn"]["instructions"]
    )


def test_low_arousal_is_not_asked():
    c = _client()
    pad, a = _emotion(c, arousal=0.1)
    assert pad is None and a == pytest.approx(0.1)
    c.ask.assert_not_awaited()


def test_failure_or_missing_scores_are_unmeasured():
    assert _emotion(_client(ok=False))[0] is None
    assert _emotion(_client({"p": {"score": 1.0}}))[0] is None
    assert _emotion(None)[0] is None


def _mood(client, text="今日はもう疲れたよ"):
    return asyncio.run(jev_judges.judge_companion_mood(client, text=text))


def test_the_companion_mood_is_chosen_without_a_confidence_cut():
    assert _mood(_client({"mood": {"choice": "tired", "confidence": 0.3}})) == "tired"


def test_without_jev_the_default_is_absent():
    assert _mood(None) == "absent"
    assert _mood(_client(ok=False)) == "absent"
    assert _mood(_client({"mood": {"choice": "angry", "confidence": 0.9}})) == "absent"


def test_the_evaluator_uses_jev_and_the_light_llm_parts_are_gone():
    from familiar_agent.loop import evaluator

    ev = evaluator.Evaluator(MagicMock(), MagicMock(), jev=_client({"mood": {"choice": "happy"}}))
    assert asyncio.run(ev.infer_companion_mood("やったー！")) == "happy"
    for gone in (
        "_evaluate_emotion_pad",
        "_EMOTION_PAD_PROMPT",
        "_COMPANION_MOOD_PROMPT",
        "_companion_mood_heuristic",
    ):
        assert not hasattr(evaluator, gone), gone


# ── 情-t（2026-12-19 本人「渡しているプロンプトの問題ではないですか？」）────────────────────────────────
# 段の名前だけ（まったく無い〜とても大きい）だと、「15時20分だよ」のような用件だけの返事も快 0.4 前後に読まれ、
# 嬉しい話（0.55〜0.6）との差が小さかった。段ごとに場面を書き、家族の言葉と返事を両方渡すと、作った会話 23 個
# （練るときに見ていない 10 個を含む）で、用件だけは快 0.00〜0.01、嬉しい話は 0.30〜0.64、悲しい話は不快 0.28〜0.50 に分かれた。


def _turn(client, *, heard):
    return asyncio.run(
        jev_judges.judge_emotion(
            client, text="おめでとう！", heard=heard, arousal=0.6, a_gate=0.25, me="ルル"
        )
    )


def test_the_family_words_and_my_reply_are_both_sent():
    c = _client()
    _turn(c, heard="テスト100点だった")
    state, _q = c.ask.await_args.args
    assert "家族：テスト100点だった" in state and "ルル：おめでとう！" in state


def test_a_turn_i_started_sends_only_my_words():
    c = _client()
    _turn(c, heard=None)
    state, _q = c.ask.await_args.args
    assert "家族：" not in state and "おめでとう！" in state


def test_the_levels_of_a_turn_name_the_scenes():
    """会話の回（`judge_turn`）の快と不快の段には場面を書く。"""
    c = _client()
    asyncio.run(
        jev_judges.judge_turn(
            c, text="おめでとう！", heard="u", arousal=0.6, a_gate=0.25, me="ルル"
        )
    )
    _state, q = c.ask.await_args.args
    assert "時刻や天気を答えるだけ" in q["p"]["criteria"][0]
    assert "お礼を言われて役に立てた" in q["p"]["criteria"][2]
    assert "心配な知らせ" in q["pn"]["criteria"][2]
    assert all(len(q[k]["criteria"]) == 5 for k in ("p", "pn"))


def test_the_night_fold_keeps_the_amount_levels():
    """夜の畳みの出来事も測る `judge_emotion` は、量だけの段のまま（会話の場面を書かない・見直し 2026-12-20）。"""
    c = _client()
    _turn(c, heard=None)
    _state, q = c.ask.await_args.args
    assert q["p"]["criteria"] == jev_judges._AMOUNT_LEVELS
    assert q["pn"]["criteria"] == jev_judges._AMOUNT_LEVELS


def test_the_reaction_to_my_voice_keeps_its_levels():
    """声への反応（記-al 段 2）の問いは 12 月 15 日に試したまま変えない。"""
    c = _client()
    asyncio.run(jev_judges.judge_outcome(c, talk="t", outcome="o", min_conf=0.5, me="ルル"))
    _state, q = c.ask.await_args.args
    assert q["p"]["criteria"] == jev_judges._AMOUNT_LEVELS
    assert q["pn"]["criteria"] == jev_judges._AMOUNT_LEVELS
