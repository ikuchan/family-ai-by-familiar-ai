"""自尊がふるまいに効く（`設計方針_自尊と期待` の決定 90、91、118、123・2026-12-17 本人「仮決定してとっとと実装をつづけて」）。

- 自尊の段（高い、ふつう、低い）で、出来事が気分を引く強さを変える：快を上げる引きは弱く、不快を上げる引きは強く。高いは今と同じ。
- 自尊が低いときだけ、調停の Jev に自尊の行と整理ヘの文を見せる（bond の求めと結果の問い）。高い、ふつうは今のまま。
- 自尊は読むだけ。無い、読めないときは高い（今のパジュ）として扱う。
"""

from __future__ import annotations

import asyncio
import uuid
from unittest.mock import AsyncMock, MagicMock

from familiar_agent.backends.jev import JevAnswer
from familiar_agent.core import expectation as ex
from familiar_agent.loop import arbiter as ar
from familiar_agent.loop.arbiter import Arbiter, ArbiterInput
from familiar_agent.mood_register import MoodPAD, nudge_toward
from tests._arbiter_fakes import decide, writer_says


def test_the_bands_of_esteem():
    assert ex.esteem_band(ex.ESTEEM_TOP) == "高い"
    assert ex.esteem_band(ex.ESTEEM_HIGH) == "高い"
    assert ex.esteem_band(ex.ESTEEM_HIGH - 0.01) == "ふつう"
    assert ex.esteem_band(ex.ESTEEM_LOW) == "ふつう"
    assert ex.esteem_band(ex.ESTEEM_LOW - 0.01) == "低い"
    assert ex.RISK_AVERSION["高い"] == 0.0


MOOD = MoodPAD(p=0.3, pn=0.2, a=0.3, dom=0.5)


def test_high_esteem_moves_the_mood_as_today():
    """**反証の側**：自尊が高い（慎重さ 0）なら、今と同じに動く（決定 118）。"""
    target = MoodPAD(p=0.6, pn=0.5, a=0.4, dom=0.2)
    assert nudge_toward(MOOD, target, risk=0.0) == nudge_toward(MOOD, target)


def test_lower_esteem_lifts_less_and_sinks_more():
    target = MoodPAD(p=0.6, pn=0.5, a=0.4, dom=0.2)
    today = nudge_toward(MOOD, target)
    careful = nudge_toward(MOOD, target, risk=0.3)
    assert careful.p < today.p  # 嬉しいことで快が上がりにくい
    assert careful.pn > today.pn  # 嫌なことで不快が上がりやすい
    assert (careful.a, careful.dom) == (today.a, today.dom)  # 高ぶりと掌握は変えない


def test_lower_esteem_does_not_change_falling_moves():
    """**反証の側**：下げる引き（快が下がる、不快が下がる）は変えない（嫌なことのときだけ深く沈む・決定 89）。"""
    target = MoodPAD(p=0.1, pn=0.05, a=0.4, dom=0.5)
    assert nudge_toward(MOOD, target, risk=0.3) == nudge_toward(MOOD, target)


def test_the_stronger_pull_does_not_overshoot():
    target = MoodPAD(p=0.3, pn=0.5, a=0.95, dom=0.5)
    got = nudge_toward(MOOD, target, risk=0.3)
    assert got.pn <= target.pn + 1e-9


def _own_key(monkeypatch):
    from familiar_agent.loop import rest_gaps

    key = f"self_esteem_test_{uuid.uuid4().hex}"
    monkeypatch.setattr(ex, "ESTEEM_KEY", key)
    monkeypatch.setattr(rest_gaps, "ESTEEM_KEY", key)
    return rest_gaps


def _stored(key: str) -> int:
    from familiar_agent.db import get_db

    db = get_db()
    with db.lock:
        with db.conn().cursor() as cur:
            cur.execute("SELECT count(*) FROM agent_state WHERE state_key = %s", (key,))
            return int(cur.fetchone()[0])


def test_esteem_is_read_without_writing(monkeypatch):
    from familiar_agent.mood_register import load_current_esteem

    rest_gaps = _own_key(monkeypatch)
    assert load_current_esteem() == ex.ESTEEM_TOP  # 無ければ高い
    assert _stored(ex.ESTEEM_KEY) == 0  # 読むだけで書かない
    rest_gaps._put_state(ex.ESTEEM_KEY, {"value": 0.3})
    assert load_current_esteem() == 0.3
    rest_gaps._put_state(ex.ESTEEM_KEY, {"value": "おかしい"})
    assert load_current_esteem() == ex.ESTEEM_TOP
    rest_gaps._save_esteem(None)


def test_a_failed_read_counts_as_high(monkeypatch):
    from familiar_agent import db as db_mod
    from familiar_agent.mood_register import load_current_esteem

    def broken():
        raise RuntimeError("切れた")

    monkeypatch.setattr(db_mod, "get_db", broken)
    assert load_current_esteem() == ex.ESTEEM_TOP


def _inp(**kw):
    return ArbiterInput(
        utterance="[内的な促し:bond] 誰かと居たい", workspace_ctx="W の中身", origin="情動", **kw
    )


def test_the_esteem_line_only_when_low():
    a = Arbiter(jev=MagicMock(), writer=MagicMock())
    assert a._state(_inp()) == a._state(_inp(esteem_low=False))
    low = a._state(_inp(esteem_low=True))
    assert "[いまの作業状態]\n[内部状態(PI)] 自尊 低い\n\nW の中身" in low
    assert "自尊" not in a._state(_inp())


def test_the_esteem_line_survives_a_trimmed_workspace():
    """W が収まらず削られても、自尊の行は W の外に置くので残る（行が無いと、文は「書かれていないなら無視」になる）。"""
    a = Arbiter(jev=MagicMock(), writer=MagicMock())
    inp = _inp(esteem_low=True, jev_workspace=lambda room: "削った W", jev_max_chars=5000)
    state = a._jev_state(inp, "情動")
    assert state is not None and "[内部状態(PI)] 自尊 低い\n\n削った W" in state


def _jev_picks(choice: str) -> MagicMock:
    jev = MagicMock()
    jev.available = True
    jev.ask = AsyncMock(
        return_value=JevAnswer(ok=True, answers={"action": {"choice": choice, "confidence": 0.5}})
    )
    return jev


def _bond(jev, **kw):
    return asyncio.run(
        decide(
            jev=jev,
            writer=writer_says({"text": "少しお話ししてもいいですか？"}),
            utterance="[内的な促し:bond] 誰かと居たい",
            origin="情動",
            fired_axis="bond",
            talking=True,
            **kw,
        )
    )


def test_the_bond_question_gets_the_note_only_when_low():
    jev = _jev_picks("talk_light")
    _bond(jev, esteem_low=True)
    assert ar._ESTEEM_LOW_NOTE in jev.ask.await_args.args[1]["action"]["instructions"]
    jev = _jev_picks("talk_light")
    _bond(jev)
    assert ar._ESTEEM_LOW_NOTE not in jev.ask.await_args.args[1]["action"]["instructions"]


def test_the_result_question_gets_the_note_only_when_low():
    def ask(low):
        jev = _jev_picks("reply_light")
        asyncio.run(
            decide(
                jev=jev,
                writer=writer_says({"text": "わかったよ。"}),
                utterance="調べた結果",
                present_ctx="パパ",
                current_speaker="パパ",
                # 検索の帰りはいつも主LLM（2026-12-21）なので、軽く返すが残る思い出すの帰りで試す。
                returned=(("recall", False, "x"),),
                tool_return=True,
                esteem_low=low,
            )
        )
        asked = [c.args[1] for c in jev.ask.await_args_list if "action" in c.args[1]]
        assert asked, [list(c.args[1]) for c in jev.ask.await_args_list]
        return asked[-1]["action"]["instructions"]

    assert ar._ESTEEM_LOW_NOTE in ask(True)
    assert ar._ESTEEM_LOW_NOTE not in ask(False)


def test_a_turn_without_events_is_not_careful(monkeypatch):
    """**反証の側**：思い出した記録もその回の感情も無い回は、自尊が低くても今と同じに動く（沈んだあとの戻りを遅らせない）。"""
    from familiar_agent import mood_register as mr

    seen = []
    real = mr.nudge_toward

    def spy(mood, n_pad, *, risk=0.0):
        seen.append(risk)
        return real(mood, n_pad, risk=risk)

    monkeypatch.setattr(mr, "load_current_esteem", lambda: 0.1)
    monkeypatch.setattr(mr, "nudge_toward", spy)
    mr.nudge_current_mood([])
    mr.nudge_current_mood([(MoodPAD(p=0.1, pn=0.6, a=0.5, dom=0.4), 1.0)])
    assert seen == [0.0, ex.RISK_AVERSION["低い"]]
