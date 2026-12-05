"""返事は頼まれたことに先に答え、同じことを繰り返さない（12/05 09:13〜09:15 の会話・本人「全部」直す・④⑤）。

09:14:43 の「覚えておきなさい」に、主LLM は頼まれていないアラームを理由も言わずに止め、予定を繰り返した。軽い返事は
「ピアノは11時45分から」を 1 分で 3 回、「準備を」を 4 回言い、「げんきー」には 79 字・12 秒で返し、誰の声か分からないのに
子ども 2 人を名前で呼んだ。
"""

from __future__ import annotations

from familiar_agent.loop import arbiter
from familiar_agent.loop.prompt import rule_list


def test_the_main_llm_answers_what_was_asked_first():
    rules = rule_list()
    assert "まずそれに答える" in rules["answer-the-request-first"]
    assert "なぜしたか" in rules["say-why-for-unasked-actions"]
    assert "繰り返さない" in rules["do-not-repeat-yourself"]


def test_the_light_writer_keeps_greetings_short_and_does_not_repeat():
    text = arbiter._FIELD_TEXT["text"]
    assert "あいさつには短く" in text and "相づちには一言" in text
    assert "繰り返さない" in text
    assert "名前で呼ばない" in text


def test_the_new_rules_are_not_given_to_the_speech_check():
    """**反証の側**：発話前の検査の規則は増やさない（検査が厳しくなり、差し戻しが増える）。"""
    from familiar_agent.loop.prompt import CHECKER_RULE_IDS

    assert not {
        "answer-the-request-first",
        "say-why-for-unasked-actions",
        "do-not-repeat-yourself",
    } & set(CHECKER_RULE_IDS)
