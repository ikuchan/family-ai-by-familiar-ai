"""自分から話しかけた直後の家族の最初の声は、宛先を聞かずに返事として受ける（出-et・2026-12-17 本人の決定）。

実機 12/16 17:15・17:45：パジュが自分から話しかけた直後の家族の返事を、Jev が「パジュ宛て」0.10〜0.26 と読み、受けなかった。
話しかけた言葉は、判定に渡す直前のやりとりに入っていた（前の見立ては外れ）。聞かずに受けるのは、家族の声と分かる最初の声だけ。
"""

from __future__ import annotations

import asyncio

from familiar_agent.core.window_talk import Turn
from tests.test_addressee_by_probability import _client, _robot, _window

FAMILY = {"p1": 0.66, "p2": 0.12}  # 実機 17:15:19 の点数
NOBODY = {
    "p1": 0.28,
    "p2": 0.11,
}  # 付け替えの閾値 0.35 に届かない（パジュ自身の声の終わり・テレビ）


def _after_paju(*, asks: bool, then_family: bool = False):
    ip, a = _window()
    text = "今日は寒かったね"
    ip._talk_line(
        ip._me(), text, turn=Turn(paju=True, obs_id="", text=text, asks=asks, talking=asks)
    )
    if then_family:
        ip._talk_line("パパ", "そうだね", turn=Turn(paju=False, obs_id="", text="そうだね"))
    a._jev = _client(_robot(0.1))
    ip._voice_scores = lambda v: FAMILY
    a.config.recognition.voice_switch_threshold = 0.35  # config.py の既定
    return ip, a


def _hear(ip, text, *, session=None):
    from familiar_agent.loop.event_loop import Trigger

    t = Trigger(
        kind="会話入力",
        query=text,
        source="voice",
        voice=object(),
        window_session=ip._req.window_session if session is None else session,
    )
    return asyncio.run(ip._between_family(t))


def test_the_first_family_voice_after_paju_talks_is_heard_without_asking():
    ip, a = _after_paju(asks=True)
    assert _hear(ip, "ほんとだね、雪も降るかな") is False
    a._jev.ask.assert_not_awaited()


def test_only_the_first_voice_is_heard_even_before_it_becomes_a_line():
    """**反証の側**：家族の声が切れて続けて届くと、最初の声が会話の行になる前に次の声が来る。次の声はいまどおり聞く。"""
    ip, a = _after_paju(asks=True)
    assert _hear(ip, "ほんとだね") is False
    assert _hear(ip, "明日どうしようか") is True
    a._jev.ask.assert_awaited_once()


def test_a_voice_dropped_by_a_family_call_uses_up_the_first_voice():
    """**反証の側**：続柄で呼んで捨てた声も最初の声。その次の家族どうしの声は、いまどおり聞く。"""
    ip, a = _after_paju(asks=True)
    assert _hear(ip, "ママ、ジュース取って") is True
    a._jev.ask.assert_not_awaited()
    assert _hear(ip, "うん、いいよ") is True
    a._jev.ask.assert_awaited_once()


def test_a_voice_that_is_not_a_family_member_is_judged():
    """**反証の側**：家族の誰にも当たらない声（パジュ自身の声の終わり・テレビ）は、いまどおり聞く。"""
    ip, a = _after_paju(asks=True)
    ip._voice_scores = lambda v: NOBODY
    assert _hear(ip, "はい") is True
    a._jev.ask.assert_awaited()


def test_after_an_answer_the_voice_is_still_judged():
    """**反証の側**：家族の言葉への答え（返事を求めない声）のあとは、いまどおり宛先を聞く。"""
    ip, a = _after_paju(asks=False)
    assert _hear(ip, "ほんとだね") is True
    a._jev.ask.assert_awaited()


def test_once_the_family_replied_the_next_voice_is_judged():
    """**反証の側**：家族が返したあとの声は、いまどおり宛先を聞く。"""
    ip, a = _after_paju(asks=True, then_family=True)
    assert _hear(ip, "ところでママ、明日どうする") is True
    a._jev.ask.assert_awaited()


def test_paju_talking_again_gives_a_new_first_voice():
    """パジュがもう一度話しかけたら、そのあとの最初の家族の声もまた聞かずに受ける。"""
    ip, a = _after_paju(asks=True)
    assert _hear(ip, "ほんとだね") is False
    text = "明日は晴れるって"
    ip._talk_line(
        ip._me(), text, turn=Turn(paju=True, obs_id="", text=text, asks=True, talking=True)
    )
    assert _hear(ip, "よかった") is False
    a._jev.ask.assert_not_awaited()


def test_a_voice_from_another_window_is_judged():
    """**反証の側**：前の窓の番号を持つ声は、いまの窓の話しかけを見ない。"""
    ip, a = _after_paju(asks=True)
    assert _hear(ip, "ほんとだね", session=0) is True


def test_filling_the_record_id_does_not_give_a_new_first_voice():
    """**反証の側**：パジュの声の記録が書けて id が埋まっても（`fill` が声を作り直す）、次の声は最初の声ではない。"""
    ip, a = _after_paju(asks=True)
    assert _hear(ip, "ほんとだね") is False
    talk = ip._window_talk()
    talk.fill(talk.turns[-1], "said-1")
    assert _hear(ip, "明日どうしようか") is True
    a._jev.ask.assert_awaited_once()


def test_a_voice_that_is_not_a_family_member_does_not_use_up_the_first_voice():
    """**反証の側**：家族と分からない声（パジュ自身の声の終わり）のあとに来た家族の返事は、まだ最初の声として受ける。"""
    ip, a = _after_paju(asks=True)
    ip._voice_scores = lambda v: NOBODY
    assert _hear(ip, "ね") is True
    ip._voice_scores = lambda v: FAMILY
    assert _hear(ip, "ほんとだね") is False
    a._jev.ask.assert_awaited_once()
