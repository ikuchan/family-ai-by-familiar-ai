"""記-al 決定 137〜139：気分が沈んでいるときは、家族の言葉への短い返事を黙り、機械が「話したくない」と言う。

調停が軽く返す・聞き返すと決めた家族の言葉に、Jev へ「いまのロボットは返事をせず黙っていたくなるか」を聞き、はいの確率が
境目（`AgentConfig.arbiter_mood_quiet_min`・0.5）以上なら、書いた文を捨てて「話したくない」と言う。2026-12-20 から、基準として
晩ごとに測る掌握の下側 5％点（`UsualRange.quiet_dom`）を `quiet_line` で渡す（決定 158・本人「基準を決めるのが先ほどの仕組みで、
それに対して今の値をjevに渡して、考えさせてください」）。
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from familiar_agent.backends.jev import JevAnswer
from familiar_agent.loop.arbiter import MOOD_QUIET_WORDS
from tests._arbiter_fakes import decide, writer_says

MOOD = "快 0.10・不快 0.09・高ぶり 0.52・掌握 0.38（ふだんの幅 快 0.08〜0.17・不快 0.06〜0.11・高ぶり 0.50〜0.57・掌握 0.45〜0.58）"
REPLY = "おかえりなさい。ゆっくり休んでね。"


def _jev_says(quiet: "float | None", *, ok: bool = True) -> MagicMock:
    """意味は「その他」・動作は「軽く返す」、黙るかの問いには `quiet`（はいの確率）を答える偽の Jev。"""
    answers: dict = {
        "meaning": {"choice": "other", "confidence": 0.9, "probabilities": {"other": 0.9}},
        "action_other": {
            "choice": "reply_light",
            "confidence": 0.9,
            "probabilities": {"reply_light": 0.9},
        },
    }
    if quiet is not None:
        answers["mood_quiet"] = {"type": "noul", "noul": quiet}
    jev = MagicMock()
    jev.available = True
    jev.ask = AsyncMock(return_value=JevAnswer(ok=ok, answers=answers))
    return jev


LINE = "掌握 0.44"


def _decide(jev, **inp):
    inp.setdefault("mood_ctx", MOOD)
    inp.setdefault("quiet_line", LINE)
    return asyncio.run(
        decide(
            jev=jev, writer=writer_says({"text": REPLY}), utterance="ただいま。疲れたよ。", **inp
        )
    )


def _asked(jev) -> bool:
    return any("mood_quiet" in c.args[1] for c in jev.ask.await_args_list)


def test_a_sunken_mood_says_it_does_not_want_to_talk():
    jev = _jev_says(0.56)
    d = _decide(jev)
    assert (d.branch, d.text) == ("light", MOOD_QUIET_WORDS)
    assert MOOD_QUIET_WORDS == "話したくない"
    state, _questions = next(c.args for c in jev.ask.await_args_list if "mood_quiet" in c.args[1])
    assert MOOD in state and "ただいま。疲れたよ。" in state
    assert LINE in state  # 基準の線も渡す（決定 158）


def test_the_boundary_counts_as_quiet():
    """ちょうど境目（0.5）は黙る（`>=`）。"""
    assert _decide(_jev_says(0.5)).text == MOOD_QUIET_WORDS


def test_just_below_the_boundary_replies():
    """**反証の側**：境目のすぐ下（0.49）は、書いた文をそのまま言う。"""
    d = _decide(_jev_says(0.49))
    assert (d.branch, d.text) == ("light", REPLY)


def test_a_question_can_also_be_left_unanswered():
    """問いかけにも黙ることがある（決定 136）。"""
    jev = _jev_says(0.9)
    d = asyncio.run(
        decide(
            jev=jev,
            writer=writer_says({"text": REPLY}),
            utterance="ねえパジュ、明日の朝ごはん何がいいと思う？",
            mood_ctx=MOOD,
            quiet_line=LINE,
        )
    )
    assert d.text == MOOD_QUIET_WORDS


def test_typed_words_are_judged_too():
    """仮（決定 139）：キーボードで打った言葉にも同じく聞く。"""
    jev = _jev_says(0.9)
    assert _decide(jev, typed=True).text == MOOD_QUIET_WORDS
    assert _asked(jev)


def test_without_a_mood_it_is_not_asked():
    """**反証の側**：気分が読めなかった（空）なら聞かず、いまどおり返す。"""
    jev = _jev_says(0.9)
    d = _decide(jev, mood_ctx="")
    assert d.text == REPLY
    assert not _asked(jev)


def test_without_a_line_it_is_not_asked():
    """**反証の側**：基準の線が読めなかった（空）なら聞かず、いまどおり返す。"""
    jev = _jev_says(0.9)
    assert _decide(jev, quiet_line="").text == REPLY
    assert not _asked(jev)


def test_self_driven_talk_is_not_asked():
    """**反証の側**：自分から話しかける回（情動）は対象の外（黙りやすさは自尊・決定 116）。"""
    jev = _jev_says(0.9)
    asyncio.run(
        decide(
            jev=jev,
            writer=writer_says({"text": REPLY}),
            utterance="つながりたい気持ちが湧いている",
            origin="情動",
            mood_ctx=MOOD,
            quiet_line=LINE,
        )
    )
    assert not _asked(jev)


def _fails_on_the_mood(failure) -> MagicMock:
    jev = _jev_says(None)
    meaning = jev.ask.return_value

    async def ask(state, questions):
        if "mood_quiet" not in questions:
            return meaning
        if isinstance(failure, Exception):
            raise failure
        return failure

    jev.ask = AsyncMock(side_effect=ask)
    return jev


@pytest.mark.parametrize(
    "make",
    [
        lambda: _jev_says(None),  # 答えに欄が無い
        lambda: _fails_on_the_mood(JevAnswer(ok=False, error="HTTP 500")),
        lambda: _fails_on_the_mood(TimeoutError()),
    ],
)
def test_without_an_answer_it_replies(make):
    """**反証の側**：答えが無い・失敗・例外なら、いまどおり書いた文を言う。"""
    d = _decide(make())
    assert (d.branch, d.text) == ("light", REPLY)


# ── 調停の材料：家族の言葉の回だけ、気分の数字とふだんの幅を渡す ─────────────


def _input(monkeypatch, kind: str):
    from familiar_agent import mood_register
    from familiar_agent.core.inner_state import UsualRange
    from tests.test_search_twice_then_answer import _ip

    monkeypatch.setattr(
        mood_register,
        "load_current_mood",
        lambda: mood_register.MoodPAD(p=0.1, pn=0.09, a=0.52, dom=0.38),
    )
    monkeypatch.setattr(mood_register, "load_current_usual_range", lambda: UsualRange())
    ip = _ip()
    ip._req.trigger_kind = kind
    return ip._arbiter_input(utterance="x", workspace_ctx="", present_ctx="")


def test_the_input_carries_the_mood_for_family_words(monkeypatch):
    got = _input(monkeypatch, "発話")
    assert "掌握 0.38" in got.mood_ctx and "ふだんの幅" in got.mood_ctx
    assert got.quiet_line == "掌握 0.45"  # 晩ごとの掌握の p05（初めの値・4 週間）
    assert got.hold_now == "0.38"  # 返すか黙るかの判定に渡す、いまの掌握（決定 157）


def test_the_input_has_no_mood_for_self_driven_talk(monkeypatch):
    """**反証の側**：情動の回には渡さない（読みに行かない）。"""
    got = _input(monkeypatch, "情動")
    assert got.mood_ctx == "" and got.quiet_line == "" and got.hold_now == ""


# ── 見直しの指摘（2026-12-16） ─────────────────────────────────────


def test_a_slow_jev_does_not_hold_the_reply():
    """**反証の側**：Jev が遅いときは、調停の時間切れ（ここでは 0.2 秒）で見切り、書いた文をそのまま言う。"""
    import time

    jev = _jev_says(None)
    meaning = jev.ask.return_value

    async def ask(state, questions):
        if "mood_quiet" in questions:
            await asyncio.sleep(5)
        return meaning

    jev.ask = AsyncMock(side_effect=ask)
    started = time.monotonic()
    d = asyncio.run(
        decide(
            jev=jev,
            writer=writer_says({"text": REPLY}),
            utterance="ただいま。疲れたよ。",
            mood_ctx=MOOD,
            quiet_line=LINE,
            timeout=0.2,
        )
    )
    assert (d.branch, d.text) == ("light", REPLY)
    assert time.monotonic() - started < 2.0


def test_a_hearing_check_is_not_asked(monkeypatch):
    """**反証の側**：聞き取りの確認を付ける聞き返し（見立てつき）には聞かない。「話したくない」に確認が付くと、
    次の言葉を確認の答えと読んで見立ての動作を走らせうる（見直しの指摘）。"""
    from familiar_agent.store import arbiter_records
    from tests.test_arbiter_utterance_by_meaning import _a, _jev

    monkeypatch.setattr(arbiter_records, "record", lambda **kw: None)
    ask = {
        "choice": "ask_back",
        "confidence": 0.75,
        "probabilities": {"ask_back": 0.75, "set_timer": 0.2, "silent": 0.05},
    }
    jev = _jev(
        {
            "meaning": _a("time", 0.5),
            "action_time": ask,
            "mood_quiet": {"type": "noul", "noul": 0.9},
        }
    )
    d = asyncio.run(
        decide(
            jev=jev,
            writer=writer_says({"text": "3分のタイマーのこと？"}),
            utterance="3分測って",
            mood_ctx=MOOD,
            quiet_line=LINE,
        )
    )
    assert (d.branch, d.text) == ("light", "3分のタイマーのこと？")
    assert d.heard_check == {"action": "set_timer", "utterance": "3分測って"}
    assert not _asked(jev)


def test_an_unmeasured_mood_is_not_passed(monkeypatch):
    """**反証の側**：気分が測れていない（None）なら、気分の文を空にして沈んで黙るかを聞かない（見直しの指摘）。
    「気分は測れていない」の文を渡すと、測っていない気分で「話したくない」と言いうる。"""
    from familiar_agent import mood_register
    from familiar_agent.core.inner_state import UsualRange
    from tests.test_search_twice_then_answer import _ip

    monkeypatch.setattr(mood_register, "load_current_mood", lambda: None)
    monkeypatch.setattr(mood_register, "load_current_usual_range", lambda: UsualRange())
    ip = _ip()
    ip._req.trigger_kind = "発話"
    got = ip._arbiter_input(utterance="x", workspace_ctx="", present_ctx="")
    assert got.mood_ctx == "" and got.hold_now == ""
