"""呼んでいないと言われたら、黙る依頼にせず返さずに流す（出-eb・2026-11-30・本人の決定 A）。

11/29 20:45:52、パジュの「はい、なんでしょう？」に家族が「こっちは聞いてねえ」と返し、調停が「話しかけ方の依頼」の
黙る依頼と読んで 30 分黙った。黙る依頼の動作に「流す」（`pass`）を足した。記録 3367 の状態で jev-1.14.0 に聞くと、
この言葉は pass 0.92、「しばらく黙ってて」「静かにして」「ちょっと話しかけないで」「うるさい、黙って」は quiet 0.71〜0.89
（pass 0.17 以下）だった。説明に「黙る」の字を使わない（出-cn：字面が合って黙る依頼より選ばれた）。
"""

from __future__ import annotations

import asyncio

from familiar_agent.core import utterance_meaning as um
from familiar_agent.store import arbiter_records
from tests._arbiter_fakes import decide, writer_says
from tests.test_arbiter_utterance_by_meaning import _jev


def _p(choice: str, **probs: float) -> dict:
    return {"choice": choice, "confidence": probs[choice], "probabilities": probs}


def test_pass_is_offered_with_speaking_and_does_not_say_hush():
    assert "pass" in um.ACTIONS_BY_MEANING["speaking"]
    desc = um.ACTIONS["pass"]
    assert "呼んでいない" in desc and "黙" not in desc


def test_pass_lets_it_go_without_hushing(monkeypatch):
    monkeypatch.setattr(arbiter_records, "record", lambda **kw: None)
    writer = writer_says({"text": "30 分しずかにするね"})
    jev = _jev(
        {
            "meaning": _p("speaking", speaking=0.48, other=0.3),
            "action_speaking": {
                "choice": "pass",
                "confidence": 0.9,
                "probabilities": {"pass": 0.92, "quiet": 0.05, "ask_back": 0.03},
            },
            "quiet_minutes": _p("default", default=0.9),
        }
    )
    d = asyncio.run(decide(jev=jev, writer=writer, utterance="こっちは聞いてねえ", origin="発話"))
    assert (d.branch, d.text) == ("light", "")
    assert not d.silence_minutes
    writer.complete.assert_not_called()


def test_a_real_hush_still_hushes(monkeypatch):
    """**反証の側**：quiet がまされば、いままでどおり黙る依頼（この試験の偽の Jev が効いている）。"""
    monkeypatch.setattr(arbiter_records, "record", lambda **kw: None)
    jev = _jev(
        {
            "meaning": _p("speaking", speaking=0.99),
            "action_speaking": {
                "choice": "quiet",
                "confidence": 0.8,
                "probabilities": {"quiet": 0.86, "pass": 0.03, "ask_back": 0.11},
            },
            "quiet_minutes": _p("default", default=0.9),
        }
    )
    d = asyncio.run(
        decide(
            jev=jev,
            writer=writer_says({"text": "しずかにするね"}),
            utterance="静かにして",
            origin="発話",
        )
    )
    assert d.silence_minutes == -1


def test_pass_is_never_the_guess_of_an_ask_back():
    """聞き返しの見立てに「流す」を出さない（「はい」で投げる道具が無い・見直しの指摘）。次に高い動作を見立てにする。"""
    meaning = _p("speaking", speaking=0.5, other=0.3)
    action = {
        "choice": "pass",
        "confidence": 0.4,
        "probabilities": {"pass": 0.4, "quiet": 0.25, "ask_back": 0.35},
    }
    assert um.guess_action(meaning, action) == "quiet"
    assert um.ACTIONS["pass"] not in um.guess(meaning, action)
