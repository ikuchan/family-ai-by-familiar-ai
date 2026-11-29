"""情動で話しかけるときは、独り言ではなく話しかけとして、まず話してよいかを尋ねる（出-at・2026-09-30）。

声にする情動は bond・esteem だけ（出-as §2.1）。ところが長さの行は軸に関わらず「[独り言]…誰にも向けない」で、
bond の内声「居れば声をかける」と食い違っていた。話しかけ方（驚かせない・丁寧に・短く・許可を尋ねる）の
指示もどこにも無かった。主LLM の長さの行と、調停が light で閉じるときの軽量LLM の書き方の両方に渡す
（片方だけだと、調停が light を選んだときに長いまま話しかける）。seeking・safety・rest は独り言のまま。
"""

from __future__ import annotations

import asyncio
from unittest.mock import patch

from familiar_agent.core.drive_autonomy import TALKING_AXES
from familiar_agent.loop import reply_budget
from familiar_agent.loop.event_loop import InformationProcessing
from tests._arbiter_fakes import decide, jev_says, prompt_of, writer_says
from tests.test_event_loop import _agent

ASK_FIRST = "まず話してよいかを尋ねる一言"


def test_only_bond_and_esteem_talk():
    assert TALKING_AXES == frozenset({"bond", "esteem"})


def test_a_talking_drive_gets_a_talking_line():
    b = reply_budget.decide(effort="low", researched=False, w_count=3, origin="情動", talking=True)
    assert b.line().startswith("[話しかけ]"), b.line()
    assert "目標 20 字・40 字以内" in b.line()
    assert "驚かない" in b.line() and ASK_FIRST in b.line()
    assert "誰にも向けない" not in b.line()


def test_other_drives_stay_a_soliloquy():
    b = reply_budget.decide(effort="low", researched=False, w_count=3, origin="情動")
    assert b.line().startswith("[独り言]") and "誰にも向けない" in b.line()


def _budget_talking_for(axis: str) -> bool:
    a = _agent(stream_returns=[])
    a._jev = jev_says("full")

    async def scenario():
        ip = InformationProcessing(a)
        ip._req.trigger_kind = "情動"
        ip._req.fired_axis = axis
        ip._req.cue = "誰かと居たい気持ちが湧いている。"
        with patch.object(reply_budget, "decide", wraps=reply_budget.decide) as spy:
            await ip._iterate()
        await ip.close()
        return spy.call_args.kwargs.get("talking", False)

    return asyncio.run(scenario())


def test_the_iteration_tells_the_budget_when_the_drive_talks():
    assert _budget_talking_for("bond") is True
    assert _budget_talking_for("esteem") is True
    assert _budget_talking_for("seeking") is False


def _light_prompt(*, talking: bool) -> str:
    writer = writer_says({"text": "いま、少しいい？"})
    asyncio.run(
        decide(
            # 段 5e から情動は軸で決める（軸の無い情動は古い問いに落ちていた）。bond で軽く話しかけると決まった場面。
            jev=jev_says("light", action="talk_light"),
            writer=writer,
            utterance="誰かと居たい気持ちが湧いている。",
            origin="情動",
            fired_axis="bond",
            talking=talking,
        )
    )
    return prompt_of(writer)


def test_the_arbiter_writes_a_talk_when_the_drive_talks():
    prompt = _light_prompt(talking=True)
    assert ASK_FIRST in prompt and "驚かない" in prompt


def test_the_arbiter_keeps_the_self_line_otherwise():
    prompt = _light_prompt(talking=False)
    assert ASK_FIRST not in prompt
    assert "自分から言うなら短いひとこと" in prompt


# ── 内声（出-at 段 2・本人の決定ア-2）───────────────────────────────────────

MANNER = "居れば、驚かせないよう丁寧に、短く話しかける。まず話してよいかを尋ねる一言から"


def test_the_talking_voices_carry_the_manner(monkeypatch):
    # 情-e は内声を「湧いた気持ちだけ」に絞ったが、話しかける軸には話しかけ方を含めてよいと改めた。
    # 「話してよいか」は相手への礼儀として尋ねるもので、自分が動くための許可ではない。理由は求めない。
    from familiar_agent.config import DriveConfig

    for key in ("VOICE_BOND", "VOICE_ESTEEM", "VOICE_SEEKING", "VOICE_SAFETY", "VOICE_REST"):
        monkeypatch.delenv(key, raising=False)
    cfg = DriveConfig()
    for axis in ("bond", "esteem"):
        assert MANNER in getattr(cfg, f"voice_{axis}"), axis
    for axis in ("seeking", "safety", "rest"):
        assert MANNER not in getattr(cfg, f"voice_{axis}"), axis


# ── 尋ねる一言に、何の話かを添える（出-ea・2026-11-30・本人の決定 A）────────────
# 11/29 20:45 に bond で「お疲れさまです。少しだけお話ししてもいいですか？」とだけ話しかけ、「なんですか」に
# 「はい、なんでしょう？」と返した。尋ね方の指示しか無く、何を話すつもりかを持っていなかった。

TOPIC = "何の話かを一言添える"


def test_the_light_talk_names_its_topic():
    prompt = _light_prompt(talking=True)
    assert TOPIC in prompt and "中身の無い前置きだけにしない" in prompt
    # 話題は書き手に渡した材料からだけ選び、無ければ黙る（作り話の予定を言わない・見直しの指摘）。
    assert "載っていないことは作らない" in prompt and "添える話題が無ければ空にして黙る" in prompt
    assert "いつも通りなら空にして黙る" in prompt


def test_the_self_line_does_not_get_the_topic_rule():
    """**反証の側**：話しかけない情動の独り言には付けない（この試験が頼みの文を見分けている）。"""
    assert TOPIC not in _light_prompt(talking=False)


def test_the_main_llm_talk_line_names_its_topic():
    b = reply_budget.decide(effort="low", researched=False, w_count=3, origin="情動", talking=True)
    assert TOPIC in b.line()


def test_the_talking_voices_stay_a_feeling(monkeypatch):
    """内声は Jev が読む気持ちの文なので、書き方の決まり（話題を添える）は入れない（頼みの文と長さの行にだけ置く）。"""
    from familiar_agent.config import DriveConfig

    for key in ("VOICE_BOND", "VOICE_ESTEEM"):
        monkeypatch.delenv(key, raising=False)
    cfg = DriveConfig()
    assert TOPIC not in cfg.voice_bond and TOPIC not in cfg.voice_esteem
