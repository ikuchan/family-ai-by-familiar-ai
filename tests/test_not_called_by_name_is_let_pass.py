"""パジュのことを言って、誰の否定か分からない否定は、呼んでいないと読んで流す（出-ed・2026-12-09 本人「直す」）。

出-eb の試しで、記録 3367 の状態のまま「パジュに言ったんじゃないよ」に言葉だけ差し替えて jev-1.14.0 に聞くと、意味は
「名乗りの否定」0.85〜0.87、否定の相手は「どの呼び方を否定したか分からない」0.92 だった。この形は顔ぶれを変えず軽く返す
ので、呼んでいないと言われたのに 1 回返事をした。意味の問いの説明を変える試しは、どちらも分かれ方がはっきりしなかった。
言葉がパジュに向けたのではないと打ち消していて（「パジュに言ったんじゃない」「パジュじゃなくて」・`says_not_to_paju`）、
否定した呼び方のいちばん上が「分からない」なら、パジュへの呼びかけを打ち消したと読んで、出-eb の「流す」と同じく返さずに流す。呼びかけ（「パジュ、ちがうよ」）、家族の
呼び方を挙げた否定（「パパじゃないよ」）、名前を言わない否定は、いままでどおり。呼ばれた印（`named`）では決めない
（仮の呼びかけの続きや端末でも立つ・見直しの指摘）。
"""

from __future__ import annotations

import asyncio

from familiar_agent.core import utterance_meaning as um
from familiar_agent.store import arbiter_records
from tests._arbiter_fakes import decide, writer_says
from tests.test_arbiter_utterance_by_meaning import _jev


_FAMILY = "## パパ\n- **名前**: パパ\n\n## ママ\n- **名前**: ママ\n"


def _p(choice: str, **probs: float) -> dict:
    return {"choice": choice, "confidence": probs[choice], "probabilities": probs}


def _deny(target: str, p: float = 0.92) -> dict:
    rest = (1.0 - p) / 2
    return {
        "meaning": _p("deny", deny=0.86, other=0.14),
        "action_deny": {
            "choice": target,
            "confidence": p,
            "probabilities": {target: p, **{k: rest for k in ("パパ", "other") if k != target}},
        },
    }


def _run(monkeypatch, got: dict, *, utterance: str, named: bool = True, typed: bool = False):
    monkeypatch.setattr(arbiter_records, "record", lambda **kw: None)
    writer = writer_says({"text": "ごめんね"})
    d = asyncio.run(
        decide(
            jev=_jev(got),
            writer=writer,
            utterance=utterance,
            origin="発話",
            named=named,
            typed=typed,
            family_md=_FAMILY,
            agent_names=("パジュ", "パジュー"),
        )
    )
    return d, writer


def test_a_denial_about_paju_of_no_one_is_let_pass(monkeypatch):
    for words in (
        "パジュに言ったんじゃないよ",
        "いまのはパジュじゃなくて",
        "パジューには言ってない",
    ):
        d, writer = _run(monkeypatch, _deny("other"), utterance=words)
        assert (d.branch, d.text) == ("light", ""), words
        assert not getattr(d, "not_person", "")
        writer.complete.assert_not_called()


def test_a_typed_denial_about_paju_is_let_pass_too(monkeypatch):
    d, _ = _run(monkeypatch, _deny("other"), utterance="パジュに言ったんじゃないよ", typed=True)
    assert d.text == ""


def test_calling_paju_and_denying_no_one_still_gets_a_light_reply(monkeypatch):
    """**反証の側**：「パジュ、ちがうよ」は呼びかけで、パジュのことを言っていない（見直しの指摘）。いままでどおり軽く返す。"""
    d, _ = _run(monkeypatch, _deny("other"), utterance="パジュ、ちがうよ")
    assert d.text == "ごめんね"


def test_a_denial_without_the_name_still_gets_a_light_reply(monkeypatch):
    """**反証の側**：呼ばれた印が立っていても（仮の呼びかけの続き）、言葉にパジュが無ければ流さない（見直しの指摘）。"""
    d, _ = _run(monkeypatch, _deny("other"), utterance="ちがうよ", named=True)
    assert d.text == "ごめんね"


def test_a_denial_of_a_family_call_name_is_unchanged(monkeypatch):
    """**反証の側**：「パジュ、パパじゃないよ」は、いままでどおりパパを外して軽く返す。"""
    d, _ = _run(monkeypatch, _deny("パパ"), utterance="パジュ、パパじゃないよ")
    assert d.not_person == "パパ" and d.text == "ごめんね"


def test_the_rule_is_in_decide():
    deny, action = _p("deny", deny=0.9, other=0.1), _deny("other")["action_deny"]
    assert um.decide(deny, action, about_paju=True).final == "silent"
    assert um.decide(deny, action).final == "deny"


def test_saying_it_was_not_to_paju_is_told_from_other_words():
    names = ("パジュ",)
    for yes in (
        "パジュに言ったんじゃないよ",
        "いまのはパジュじゃなくて",
        "パジュには言ってない",
        "ぱじゅ に言ったんじゃないよ",  # ひらがな・空白の書き起こし
    ):
        assert um.says_not_to_paju(yes, names), yes
    for no in (
        "パジュ、ちがうよ",  # 呼びかけ
        "ちがう、パジュに言ってるんだよ",  # 打ち消していない（見直しの指摘）
        "パジュってば、ちがうよ",  # 強めた呼びかけ（見直しの指摘）
        "パジュ、ちがうよ。ママがパジュに頼んだの",  # 後ろの節の「パジュに」（見直しの指摘）
        "パジュ",
        "ちがうよ",
    ):
        assert not um.says_not_to_paju(no, names), no


def test_a_split_denial_about_paju_is_let_pass_without_asking_back():
    """否定の相手のいちばん上が「分からない」なら、割れていても聞き返さない（流すと言われたのに誰かを聞かない・見直しの指摘）。"""
    deny = _p("deny", deny=0.9, other=0.1)
    split = {
        "choice": "other",
        "confidence": 0.22,
        "probabilities": {"other": 0.22, "パパ": 0.2, "ママ": 0.2, "子1": 0.19, "子2": 0.19},
    }
    assert um.decide(deny, split, about_paju=True).final == "silent"
    assert um.decide(deny, split).final == "ask_back"
