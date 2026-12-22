"""判断は Gemini Decision 2 に聞き、聞けなければ Jev に聞く（環-bi・2026-12-17 本人「全部替える。失敗したら Jev」）。"""

from __future__ import annotations

import asyncio

from familiar_agent.backends.gemini_decision import URL, GeminiDecisionClient
from familiar_agent.backends.jev import JevAnswer, JevClient, choice, noul
from familiar_agent.backends.judge import JudgeClient, make_judge


class _Fake:
    def __init__(self, status=200, body=None, delay=0.0):
        self.status, self.body, self.delay = status, body, delay
        self.calls: list = []

    async def __call__(self, url, headers, payload, timeout):
        self.calls.append((url, headers, payload, timeout))
        if self.delay:
            await asyncio.sleep(self.delay)
        return self.status, self.body


_GEMINI_OK = {
    "answers": {
        "q0": {"type": "noul", "noul": 0.8},
        "to_whom": {"type": "choice", "choice": "robot", "probabilities": {"robot": 0.9}},
    },
    "usage": {"total_input_tokens": 300},
}


def _gemini(fake, key="g-test", timeout=2.0):
    return GeminiDecisionClient(api_key=key, timeout=timeout, post=fake)


def test_gemini_gets_ascii_question_ids_and_answers_come_back_under_the_own_names():
    """Gemini は問いの名前に [A-Za-z0-9_-] しか受けない（2026-12-17 に「action_家族の情報源」が断られた）。"""
    fake = _Fake(body=_GEMINI_OK)
    qs = {
        "action_家族の情報源": noul("家族の情報源か"),
        "to_whom": choice("誰宛てか", {"robot": "ロボット"}),
    }
    got = asyncio.run(_gemini(fake).ask("材料", qs))
    url, headers, payload, _ = fake.calls[0]
    assert url == URL
    assert headers == {"x-goog-api-key": "g-test"}
    assert payload["model"] == "gemini-decision-2"
    assert payload["input"] == "材料"
    assert set(payload["questions"]) == {"q0", "to_whom"}
    assert got.ok
    assert got.answers["action_家族の情報源"]["noul"] == 0.8
    assert got.answers["to_whom"]["choice"] == "robot"
    assert got.model == "gemini-decision-2"
    assert got.input_tokens == 300


def test_gemini_failures_are_answers_not_exceptions():
    assert not asyncio.run(_gemini(_Fake(), key="").ask("x", {"a": noul("a")})).ok
    bad = asyncio.run(_gemini(_Fake(status=429, body={"error": "busy"})).ask("x", {"a": noul("a")}))
    assert not bad.ok and "429" in bad.error
    slow = asyncio.run(
        _gemini(_Fake(body=_GEMINI_OK, delay=0.5), timeout=0.05).ask("x", {"a": noul("a")})
    )
    assert not slow.ok


class _Stub:
    """判断の口の偽物。`with_timeout` で受けた秒を覚える。"""

    def __init__(self, answer: JevAnswer, available=True):
        self.answer, self.available = answer, available
        self.timeout = 0.0
        self.asked: list = []

    def with_timeout(self, seconds):
        self.timeout = seconds
        return self

    async def ask(self, state, questions):
        self.asked.append(self.timeout)
        return self.answer


def test_the_judge_asks_gemini_and_does_not_ask_jev_when_gemini_answers():
    g = _Stub(JevAnswer(ok=True, answers={"a": {}}, model="gemini-decision-2"))
    j = _Stub(JevAnswer(ok=True, model="jev-1.14.0"))
    got = asyncio.run(JudgeClient(g, j, timeout=2.0).ask("x", {"a": noul("a")}))
    assert got.model == "gemini-decision-2"
    assert j.asked == []
    assert 0 < g.asked[0] < 2.0  # Gemini の持ち分は全体の秒より短い（Jev に倒す時間を残す）


def test_the_judge_falls_back_to_jev_with_the_full_wait():
    """**反証の側**：Gemini が答えなければ Jev に聞き、Jev は前と同じくまるごとの秒を使う（大きな材料で 0.9〜1.8 秒・見直し）。"""
    g = _Stub(JevAnswer(ok=False, error="HTTP 503"))
    j = _Stub(JevAnswer(ok=True, model="jev-1.14.0"))
    got = asyncio.run(JudgeClient(g, j, timeout=2.0).ask("x", {"a": noul("a")}))
    assert got.model == "jev-1.14.0"
    assert j.asked == [2.0]


def test_without_a_jev_key_gemini_gets_the_full_wait():
    g = _Stub(JevAnswer(ok=False, error="HTTP 503"))
    j = _Stub(JevAnswer(ok=True, model="jev-1.14.0"), available=False)
    got = asyncio.run(JudgeClient(g, j, timeout=2.0).ask("x", {"a": noul("a")}))
    assert not got.ok
    assert g.asked == [2.0]
    assert j.asked == []


def test_without_a_gemini_key_the_judge_asks_jev_only():
    g = _Stub(JevAnswer(ok=True, model="gemini-decision-2"), available=False)
    j = _Stub(JevAnswer(ok=True, model="jev-1.14.0"))
    judge = JudgeClient(g, j, timeout=2.0)
    assert judge.available and judge.primary == "jev"
    assert asyncio.run(judge.ask("x", {"a": noul("a")})).model == "jev-1.14.0"


def test_the_night_gets_its_long_wait_through_the_judge():
    """夜の問いは長く待つ（`rest_gaps.night_client`）。包みでも、Jev だけでも、長い秒の写しになる。"""
    from familiar_agent.config import MemoryConfig
    from familiar_agent.loop.rest_gaps import night_client

    night = float(MemoryConfig().gap_night_timeout_sec)
    judge = JudgeClient(_gemini(_Fake()), JevClient(api_key="j", timeout=2.0), timeout=2.0)
    assert night_client(judge).timeout == night
    assert judge.timeout == 2.0  # 元の口（話す前の検査が使う）は変えない
    assert night_client(JevClient(api_key="j", timeout=2.0)).timeout == night


def test_the_switch_is_one_default_in_config():
    """判断の口は Jev 1.16（2026-12-18 本人「1.16にしておいて」）。**反証の側**：既定を "gemini" に戻せば Gemini→Jev。"""
    from familiar_agent.config import AgentConfig

    c = AgentConfig()
    assert c.judge_model == "jev"
    judge = make_judge(c)
    assert isinstance(judge, JevClient)
    assert judge.model == "jev-1.16.0"  # jev-latest はまだ 1.14.0 を指すので、版を名指しする
    c.judge_model = "gemini"
    assert isinstance(make_judge(c), JudgeClient)


def _entrance_answer(robot: float, model: str) -> JevAnswer:
    return JevAnswer(
        ok=True,
        answers={
            "to_whom": {"choice": "family", "probabilities": {"robot": robot, "family": 1 - robot}}
        },
        model=model,
    )


def test_the_addressee_line_follows_the_model_that_answered():
    """窓の中の名前の無い声の線は、答えたモデルで選ぶ（環-bi）。Gemini は 0.10、Jev 1.16 は 0.4（2026-12-22 本人
    「0.4で」・作った 44 場面で口をはさむ 8→5）、それ以外（Jev 1.14 など）は 0.3。**反証の側**：線を渡さない道は、どのモデルでも 0.3。"""
    from familiar_agent.core.jev_judges import NOT_TO_PAJU, TO_PAJU, WINDOW_LINES, _to_paju

    def read(robot: float, model: str, **kw) -> str:
        return _to_paju(_entrance_answer(robot, model), drop_unanswered=False, **kw)

    g = {"window_lines": WINDOW_LINES}
    assert read(0.15, "gemini-decision-2", **g) == TO_PAJU
    assert read(0.05, "gemini-decision-2", **g) == NOT_TO_PAJU
    assert read(0.39, "jev-1.16.0", **g) == NOT_TO_PAJU
    assert read(0.40, "jev-1.16.0", **g) == TO_PAJU
    assert read(0.40, "jev-1.14.0", **g) == TO_PAJU
    assert read(0.15, "jev-1.14.0", **g) == NOT_TO_PAJU
    # 線を渡さない道（1 字違いの名前・仮の呼びかけの続き・窓の中の操作の言葉）は、どのモデルでも 0.3（見直しの指摘）
    assert read(0.15, "gemini-decision-2") == NOT_TO_PAJU
    assert read(0.40, "jev-1.16.0") == TO_PAJU
    # タイマーの決まりの道は 1.16 の線を測っていないので 0.3（見直しの指摘）
    from familiar_agent.core.jev_judges import WINDOW_LINES_TIMER

    assert read(0.40, "jev-1.16.0", window_lines=WINDOW_LINES_TIMER) == TO_PAJU
    assert read(0.15, "gemini-decision-2", window_lines=WINDOW_LINES_TIMER) == TO_PAJU
    # 答えにモデル名が無ければ 0.3 で読む（警告をログに出す）
    assert read(0.40, "", **g) == TO_PAJU


def test_the_promise_question_for_gemini_says_the_robot_does_nothing_after():
    """Gemini には「この一言のあと何もしない」の問い（問い C・環-bi）。Jev には今の問い。"""
    from familiar_agent.loop.arbiter import (
        _PROMISE_QUESTION,
        _PROMISE_QUESTION_GEMINI,
        Arbiter,
        ArbiterInput,
        _promises,
    )
    from unittest.mock import AsyncMock, MagicMock

    def sent(primary: str, origin: str = "発話") -> str:
        jev = MagicMock()
        jev.available = True
        jev.primary = primary
        jev.ask = AsyncMock(return_value=JevAnswer(ok=True, answers={"promise": {"noul": 0.1}}))
        arbiter = Arbiter(jev=jev, writer=MagicMock(), timeout=2.0)
        i = ArbiterInput(utterance="もう一度調べてみて", workspace_ctx="", origin=origin)
        asyncio.run(_promises(arbiter, i, "分かったよ"))
        return jev.ask.call_args.args[1]["promise"]["instructions"]

    assert sent("gemini") == _PROMISE_QUESTION_GEMINI
    assert "何もしない" in _PROMISE_QUESTION_GEMINI
    assert sent("jev") == _PROMISE_QUESTION
    # 情動の道は問い C を試していないので、前の問い（見直しの指摘）
    from familiar_agent.loop.arbiter import _PROMISE_QUESTION_AFTER

    assert sent("gemini", origin="情動") == _PROMISE_QUESTION_AFTER


def test_after_gemini_fails_the_judge_asks_jev_directly_for_a_while(monkeypatch):
    """**反証の側**（見直しの指摘）：試用版が詰まったときに、返事の前の判断が続けて Gemini の持ち分を待たない。"""
    from familiar_agent.backends import judge as jm

    now = [100.0]
    monkeypatch.setattr(jm.time, "monotonic", lambda: now[0])
    g = _Stub(JevAnswer(ok=False, error="時間切れ（1.2 秒）"))
    j = _Stub(JevAnswer(ok=True, model="jev-1.14.0"))
    judge = JudgeClient(g, j, timeout=2.0)
    asyncio.run(judge.ask("x", {"a": noul("a")}))
    asyncio.run(judge.with_timeout(20.0).ask("x", {"a": noul("a")}))  # 夜の写しも同じ期限を見る
    assert len(g.asked) == 1 and len(j.asked) == 2
    now[0] += jm.SKIP_AFTER_FAILURE_SEC + 1
    asyncio.run(judge.ask("x", {"a": noul("a")}))
    assert len(g.asked) == 2


def test_the_decision_client_leaves_the_credit_alerts_alone(monkeypatch):
    """**反証の側**（見直しの指摘）：「gemini」の知らせは主LLM・声の合成のもの。判断の成功で消さず、402 でも立てない。"""
    from familiar_agent.core import credit

    seen: list = []
    monkeypatch.setattr(credit, "note_success", lambda name: seen.append(("ok", name)))
    monkeypatch.setattr(credit, "note_failure", lambda name, err: seen.append(("ng", name)))
    asyncio.run(_gemini(_Fake(body=_GEMINI_OK)).ask("x", {"to_whom": noul("a")}))
    asyncio.run(_gemini(_Fake(status=402, body={})).ask("x", {"to_whom": noul("a")}))
    assert seen == []
