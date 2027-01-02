"""気分を聞かれたら、主LLM が言葉と数字と理由でくわしく答える（出-fn・2027-01-02 本人「細かく答えてほしい」「数字も足す」）。

短く返す書き手には気分の数字が渡っておらず、主LLM には「自分の調子のことは口にしない」決まりがあった。
"""

from __future__ import annotations

import asyncio

import pytest

from familiar_agent.core.inner_state import asks_mood
from familiar_agent.loop.prompt import MOOD_TELL, MOOD_TONE, rules_for_checker
from tests._arbiter_fakes import decide, writer_says
from tests.test_arbiter_utterance_by_meaning import _a, _jev
from tests.test_event_prompt import _PI, build_event_system_prompt

_LIGHT = {"meaning": _a("other", 0.9), "action_other": _a("reply_light", 0.9)}


@pytest.mark.parametrize(
    "text",
    [
        "パジュ、今の気分は",
        "いまどんな気分？",
        "機嫌どう",
        "パジュ、調子どう？",
        "元気？",
        "どういう気持ちか教えて",
        "気分はいかが",
        "ご機嫌いかがですか",
        "元気ですか",
        "元気にしてる？",
        "元気だった？",
        "パジュ元気",
        "調子いい？",
        "気分を数字で教えて",
        "気分をくわしく教えて",
        "気分は今日どう",
    ],
)
def test_a_question_about_the_mood_is_read(text):
    assert asks_mood(text)


@pytest.mark.parametrize(
    "text",
    [
        "明日の天気は？",
        "今日は気分がいいな",
        "元気だよ",
        "ありがとう",
        "",
        "どうも調子が悪い",
        "今日はどうも気分が乗らない",
        "何か気分転換したい",
        "気持ちいい？",
        "感情って何？",
        "調子どうしても出ない",
        "気分転換にどうかな",
    ],
)
def test_other_words_are_not(text):
    assert not asks_mood(text)


def test_the_main_llm_answers_it():
    d = asyncio.run(
        decide(
            jev=_jev(_LIGHT),
            writer=writer_says({"text": "元気だよ"}),
            utterance="パジュ、今の気分は？",
            origin="発話",
        )
    )
    assert d.branch == "full"
    d = asyncio.run(
        decide(
            jev=_jev(_LIGHT),
            writer=writer_says({"text": "やあ"}),
            utterance="パジュ、やあ",
            origin="発話",
        )
    )
    assert (d.branch, d.text) == ("light", "やあ")


def test_a_gloomy_paju_does_not_ask_back_or_hush():
    """聞き返しに決まっても主LLM が答える。沈んでいても「話したくない」で終えない（決定 172）。"""
    answers = {"meaning": _a("other", 0.9), "action_other": _a("ask_back", 0.9)}
    d = asyncio.run(
        decide(
            jev=_jev(answers),
            writer=writer_says({"text": "なあに？"}),
            utterance="パジュ、今の気分は？",
            origin="発話",
        )
    )
    assert d.branch == "full"


def _asked(utterance, *added):
    from tests.test_reaction_cues import _ip

    ip = _ip(source="voice")
    ip._req.utterance = utterance
    ip._req.added = [("id", text) for text in added]
    return ip


def test_words_added_while_looking_something_up_count():
    assert _asked("明日の天気を調べて", "ところで今の気分は？")._mood_asked()
    assert not _asked("明日の天気を調べて", "週末も")._mood_asked()


def test_the_main_llm_is_told_to_tell_its_mood(monkeypatch):
    """本物の組み立てを通す。気分を聞かれた回だけ、くわしく話す決まりが載る。"""
    from familiar_agent.loop import event_loop as el

    monkeypatch.setattr(el, "_pi_ctx", lambda _req: _PI)
    kw = dict(present_ctx="", workspace_ctx="", iter_ctx="")
    assert MOOD_TELL in "\n".join(_asked("今の気分は？")._build_system(**kw))
    assert MOOD_TELL not in "\n".join(_asked("明日の天気は？")._build_system(**kw))


def test_the_rule_says_what_to_do_when_the_mood_is_not_measured():
    assert "測れていない" in MOOD_TELL


def _built(**kw):
    return build_event_system_prompt(
        self_understanding="[ME]",
        family_md="[FAMILY]",
        present_ctx="(present)",
        pi_ctx=_PI,
        workspace_ctx="[想起]",
        origin="発話",
        **kw,
    )[-1]


def test_the_rule_to_tell_comes_last_only_when_asked():
    assert _built(mood_asked=True).endswith(f"{MOOD_TONE}\n\n{MOOD_TELL}")
    assert MOOD_TELL not in _built()


def test_the_speech_check_lets_the_numbers_through_when_asked():
    assert "気分を尋ねたとき" in rules_for_checker()


def test_the_speech_check_sees_the_mood_only_when_asked(monkeypatch):
    """言った数字が本当の値と合うかを、検査が確かめられる。"""
    from familiar_agent.loop import event_loop as el
    from tests.test_reaction_cues import _ip

    monkeypatch.setattr(el, "_mood_ctx", lambda: "快 0.27・不快 0.13")
    ip = _ip(source="voice")
    ip._req.utterance = "パジュ、今の気分は？"
    facts = ip._checker_facts([])
    assert "快 0.27・不快 0.13" in facts and "掌握＝自信" in facts
    ip._req.utterance = "パジュ、明日の天気は？"
    assert "快 0.27" not in ip._checker_facts([])
