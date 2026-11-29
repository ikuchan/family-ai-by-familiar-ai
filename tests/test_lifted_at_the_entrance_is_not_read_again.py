"""出-dz：入口で黙るのを解いた言葉は、調停の意味の道へ回さず、軽く返すだけにする（2026-11-29・本人の決定 A）。

11/29 20:46 に「パジュ、話していいよ」を入口の Jev が許しと読んで解いたあと、同じ求めを調停が「話しかけ方の依頼」と読み、
（解いたあとなので選択肢に「解く」が無く）「黙る」を選んで、3 回続けてまた 30 分黙った。
"""

from __future__ import annotations

import asyncio

from familiar_agent.loop.event_loop import Trigger
from tests._arbiter_fakes import decide, writer_says
from tests.test_a_named_release_is_asked_of_jev import _Jev, _say, _silenced
from tests.test_arbiter_utterance_by_meaning import _a, _jev

# --- 1. 入口で解いたら、その言葉に印が付く ---


def _say_trigger(ip, text):
    async def go():
        fut = asyncio.get_running_loop().create_future()
        t = Trigger(
            kind="会話入力", query=text, future=fut, source="voice", no_speech=0.01, logprob=-0.2
        )
        passed = not await ip._swallow_if_unheard(t)
        return passed, t

    return asyncio.run(go())


def test_a_lifted_utterance_is_marked():
    ip = _silenced(_Jev(0.9))
    passed, t = _say_trigger(ip, "パジュ、話していいよ")
    assert passed is True and t.lifted is True


def test_an_utterance_that_did_not_lift_is_not_marked():
    """**反証の側**：Jev が許しと読まなかった名前つきの言葉は解かず、印も付かない（黙ったまま控える）。"""
    ip = _silenced(_Jev(0.1))
    passed, t = _say_trigger(ip, "パジュ、ママと話してもいい？")
    assert passed is False and t.lifted is False
    passed, _req = _say(ip, "パジュ")
    assert _req is not None


# --- 2. 調停は印の付いた言葉を意味で読み直さず、軽く返す ---

_QUIET = {
    "meaning": _a("speaking", 0.9),
    "action_speaking": _a("quiet", 0.9),
    "quiet_minutes": _a("30", 0.9),
}


def test_the_arbiter_replies_lightly_and_does_not_hush_again():
    jev = _jev(_QUIET)
    d = asyncio.run(
        decide(
            jev=jev,
            writer=writer_says({"text": "うん、また話すね"}),
            utterance="パジュ、話していいよ",
            origin="発話",
            lifted=True,
        )
    )
    assert (d.branch, d.text) == ("light", "うん、また話すね")
    assert not d.silence_minutes
    meaning_asked = [c for c in jev.ask.call_args_list if "meaning" in c.args[1]]
    assert meaning_asked == []


def test_without_the_mark_the_same_answer_hushes():
    """**反証の側**：印が無ければ、いままでどおり意味で読み、黙る依頼を受ける（この試験の偽の Jev が効いている）。"""
    d = asyncio.run(
        decide(
            jev=_jev(_QUIET),
            writer=writer_says({"text": "30 分しずかにするね"}),
            utterance="パジュ、しばらく黙って",
            origin="発話",
        )
    )
    assert d.silence_minutes == 30


def test_the_reply_to_a_lift_is_not_judged_silent(monkeypatch):
    """解いた言葉には必ず返す（「返すか黙るか」で黙ると、解けたか分からない）。"""
    from familiar_agent.loop import arbiter as arb

    judged: list = []

    async def stays_silent(*a, **k):
        judged.append(1)
        return True

    monkeypatch.setattr(arb, "_stays_silent", stays_silent)
    d = asyncio.run(
        decide(
            jev=_jev(_QUIET),
            writer=writer_says({"text": "うん、また話すね"}),
            utterance="パジュ、話していいよ",
            origin="発話",
            lifted=True,
        )
    )
    assert (d.branch, d.text) == ("light", "うん、また話すね") and judged == []


def test_with_things_heard_while_silent_the_main_llm_replies():
    """黙っていたあいだに聞いたことがあれば、まとめの求めなので主LLM（full）が返す（溜まった問いに道具が要ることがある）。"""
    d = asyncio.run(
        decide(
            jev=_jev(_QUIET),
            writer=writer_says({"text": "うん、また話すね"}),
            utterance="パジュ、話していいよ",
            origin="発話",
            lifted=True,
            heard_while_silent=2,
        )
    )
    assert d.branch == "full" and not d.silence_minutes
