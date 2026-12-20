"""記-al 決定 137〜139：気分が沈んでいるときは、家族の言葉への短い返事を黙り、機械が「話したくない」と言う。

沈んでいるかは、掌握が、晩ごとに測る掌握の下側 5％点（`UsualRange.quiet_dom`）を下回ったかで、コードが決める（2026-12-20
本人「不快で黙らないのはいいけど掌握に対応してほしい」「毎晩調節できますか？90％タイル。片側五％にしきいちを」）。それまでは
Jev に「黙っていたくなるか」を聞いていたが、Jev 1.16 では掌握が大きく下がった場面を 12 回中 11 回見逃し、不快だけが高い
場面で 3 回黙った（環-bi・2026-12-20）。この道では、不快が高いだけでは黙らない（お礼とあいさつを気分で黙る、返すか黙るかの
判定の「気分で黙る」は 2026-12-19 の別の決まりで、快と不快を見る）。
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

from familiar_agent.backends.jev import JevAnswer
from familiar_agent.loop.arbiter import MOOD_QUIET_WORDS
from tests._arbiter_fakes import decide, writer_says

MOOD = "快 0.10・不快 0.09・高ぶり 0.52・掌握 0.38（ふだんの幅 快 0.08〜0.17・不快 0.06〜0.11・高ぶり 0.50〜0.57・掌握 0.45〜0.58）"
REPLY = "おかえりなさい。ゆっくり休んでね。"


def _jev() -> MagicMock:
    """意味は「その他」・動作は「軽く返す」と答える偽の Jev。"""
    answers: dict = {
        "meaning": {"choice": "other", "confidence": 0.9, "probabilities": {"other": 0.9}},
        "action_other": {
            "choice": "reply_light",
            "confidence": 0.9,
            "probabilities": {"reply_light": 0.9},
        },
    }
    jev = MagicMock()
    jev.available = True
    jev.ask = AsyncMock(return_value=JevAnswer(ok=True, answers=answers))
    return jev


def _decide(jev=None, **inp):
    inp.setdefault("mood_ctx", MOOD)
    inp.setdefault("mood_quiet", True)
    inp.setdefault("utterance", "ただいま。疲れたよ。")
    return asyncio.run(decide(jev=jev or _jev(), writer=writer_says({"text": REPLY}), **inp))


def test_a_sunken_mood_says_it_does_not_want_to_talk():
    jev = _jev()
    d = _decide(jev)
    assert (d.branch, d.text) == ("light", MOOD_QUIET_WORDS)
    assert MOOD_QUIET_WORDS == "話したくない"
    # Jev には黙るかを聞かない（コードが掌握で決める）。
    assert not any("mood_quiet" in c.args[1] for c in jev.ask.await_args_list)


def test_a_mood_above_the_line_replies():
    """**反証の側**：掌握が境目より下でなければ、書いた文をそのまま言う。"""
    assert _decide(mood_quiet=False).text == REPLY


def test_a_question_can_also_be_left_unanswered():
    """問いかけにも黙ることがある（決定 136）。"""
    assert _decide(utterance="ねえパジュ、明日の朝ごはん何がいいと思う？").text == MOOD_QUIET_WORDS


def test_typed_words_are_judged_too():
    """仮（決定 139）：キーボードで打った言葉も同じ。"""
    assert _decide(typed=True).text == MOOD_QUIET_WORDS


def test_without_a_mood_it_replies():
    """**反証の側**：気分が読めなかった（空）なら、いまどおり返す。"""
    assert _decide(mood_ctx="").text == REPLY


def test_self_driven_talk_is_not_quieted():
    """**反証の側**：自分から話しかける回（情動）は対象の外（黙りやすさは自尊・決定 116）。"""
    d = _decide(utterance="つながりたい気持ちが湧いている", origin="情動")
    assert d.text != MOOD_QUIET_WORDS


# ── 調停の材料：家族の言葉の回だけ、掌握が境目より下かをコードで決める ─────────────


def _input(monkeypatch, kind: str, *, dom: float = 0.38, pn: float = 0.09):
    from familiar_agent import mood_register
    from familiar_agent.core.inner_state import UsualRange
    from tests.test_search_twice_then_answer import _ip

    monkeypatch.setattr(
        mood_register,
        "load_current_mood",
        lambda: mood_register.MoodPAD(p=0.1, pn=pn, a=0.52, dom=dom),
    )
    monkeypatch.setattr(mood_register, "load_current_usual_range", lambda: UsualRange())
    ip = _ip()
    ip._req.trigger_kind = kind
    return ip._arbiter_input(utterance="x", workspace_ctx="", present_ctx="")


def test_the_input_carries_the_mood_for_family_words(monkeypatch):
    got = _input(monkeypatch, "発話")
    assert "掌握 0.38" in got.mood_ctx and "ふだんの幅" in got.mood_ctx
    assert got.mood_quiet  # 0.38 は初めの境目 0.44 より下


def test_the_line_itself_is_not_quiet(monkeypatch):
    """**反証の側**：ちょうど境目（0.44）は、下側 5％の外ではないので黙らない（`<`）。"""
    assert not _input(monkeypatch, "発話", dom=0.44).mood_quiet
    assert _input(monkeypatch, "発話", dom=0.43).mood_quiet


def test_high_displeasure_alone_does_not_quiet(monkeypatch):
    """**反証の側**：不快が大きく高くても、掌握がふだんなら黙らない（本人「不快で黙らないのはいい」）。"""
    assert not _input(monkeypatch, "発話", dom=0.50, pn=0.30).mood_quiet


def test_the_input_has_no_mood_for_self_driven_talk(monkeypatch):
    """**反証の側**：情動の回には渡さない（読みに行かない）。"""
    got = _input(monkeypatch, "情動")
    assert got.mood_ctx == "" and not got.mood_quiet


def test_a_hearing_check_is_not_quieted(monkeypatch):
    """**反証の側**：聞き取りの確認を付ける聞き返し（見立てつき）は黙らない。「話したくない」に確認が付くと、
    次の言葉を確認の答えと読んで見立ての動作を走らせうる（見直しの指摘）。"""
    from familiar_agent.store import arbiter_records
    from tests.test_arbiter_utterance_by_meaning import _a, _jev as jev_of

    monkeypatch.setattr(arbiter_records, "record", lambda **kw: None)
    ask = {
        "choice": "ask_back",
        "confidence": 0.75,
        "probabilities": {"ask_back": 0.75, "set_timer": 0.2, "silent": 0.05},
    }
    d = asyncio.run(
        decide(
            jev=jev_of({"meaning": _a("time", 0.5), "action_time": ask}),
            writer=writer_says({"text": "3分のタイマーのこと？"}),
            utterance="3分測って",
            mood_ctx=MOOD,
            mood_quiet=True,
        )
    )
    assert (d.branch, d.text) == ("light", "3分のタイマーのこと？")
    assert d.heard_check == {"action": "set_timer", "utterance": "3分測って"}
