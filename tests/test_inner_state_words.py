"""内部状態（気分・欲求）を主LLM へ渡す言葉（情-f・2026-09-14・記-al 決定 128 で気分を数字に）。

**気分は 4 軸の数字と、家のふだんの幅**（記-al 決定 128〜130）。5 段の言葉には、平静のすぐ下で
「とても低い」になる癖があった（境目が重なる軸）。数字と幅なら、どの軸もふだんより上か下かがそのまま伝わる。

**欲求は発火した軸を明示し、ほかは p70 超だけ弱く**。固定の 0.5／0.75 では REST が常に「高」、
BOND・ESTEEM が常に「低」で情報が無かった。
"""

from __future__ import annotations

from familiar_agent.core import inner_state
from familiar_agent.core.inner_state import DriveP70, UsualRange
from familiar_agent.drive_register import AiDrivers
from familiar_agent.mood_register import MoodPAD

_USUAL = UsualRange(p=(0.08, 0.17), pn=(0.06, 0.11), a=(0.50, 0.57), dom=(0.45, 0.58))
_P70 = DriveP70(seeking=0.66, rest=0.95, bond=0.03, safety=0.75, esteem=0.07)


def test_the_mood_is_four_numbers_with_the_usual_range():
    # 試し（決定 128、131）で使った書き方そのまま。主LLM の調子は、この書き方で確かめた。
    words = inner_state.mood_words(MoodPAD(p=0.10, pn=0.12, a=0.52, dom=0.5), _USUAL)
    assert words == (
        "快 0.10・不快 0.12・高ぶり 0.52・掌握 0.50"
        "（ふだんの幅 快 0.08〜0.17・不快 0.06〜0.11・高ぶり 0.50〜0.57・掌握 0.45〜0.58）"
    )


def test_an_unmeasured_mood_says_so():
    assert inner_state.mood_words(None, _USUAL) == "気分は測れていない"


def test_the_fired_drive_comes_first_and_others_only_when_above_their_p70():
    drives = AiDrivers(seeking=0.9, rest=0.95, bond=0.01, safety=0.8, esteem=0.06)
    words = inner_state.drive_words(drives, fired="seeking", p70=_P70)
    assert words.startswith("発火：SEEKING（探索したい）")
    assert "（ほかに 安心したさ がやや）" in words
    assert "REST" not in words and "休みたさ" not in words  # 0.95 は自分の p70 を超えない


def test_no_firing_and_nothing_above_p70():
    drives = AiDrivers(seeking=0.3, rest=0.9, bond=0.0, safety=0.2, esteem=0.05)
    assert inner_state.drive_words(drives, fired="", p70=_P70) == "発火：なし"


def test_the_prompt_line_has_the_mood_and_the_drive():
    line = inner_state.pi_line(
        MoodPAD(p=0.30, pn=0.10, a=0.50, dom=0.62),
        AiDrivers(seeking=0.9, rest=0.95, bond=0.01, safety=0.8, esteem=0.06),
        fired="seeking",
        usual=_USUAL,
        p70=_P70,
    )
    assert line.startswith("[内部状態(PI)] 気分：快 0.30・不快 0.10")
    assert line.endswith(" / 発火：SEEKING（探索したい）（ほかに 安心したさ がやや）")


# ── ループ側：発火した軸を求めが持ち、`_pi_ctx` が言葉にし、数値は計測ログへ ──────


def _agent_with_state(monkeypatch, tmp_path, *, mood=None, drives=None):
    from unittest.mock import MagicMock

    from familiar_agent.core import measure

    measure.setup(base_dir=tmp_path)
    monkeypatch.setattr(
        "familiar_agent.mood_register.load_current_mood",
        lambda: mood if mood is not None else MoodPAD(p=0.30, pn=0.10, a=0.50, dom=0.62),
    )
    monkeypatch.setattr(
        "familiar_agent.drive_register.load_current_drives",
        lambda: (
            drives
            if drives is not None
            else AiDrivers(seeking=0.9, rest=0.95, bond=0.01, safety=0.8, esteem=0.06)
        ),
    )
    a = MagicMock()
    return a, tmp_path / "rest_logs" / "measure.log"


def test_the_request_remembers_which_drive_fired():
    from familiar_agent.loop.request import Request

    req = Request()
    assert req.fired_axis == ""


def test_pi_ctx_shows_the_numbers_and_writes_them_to_the_measure_log(monkeypatch, tmp_path):
    from familiar_agent.loop.generator import _pi_ctx
    from familiar_agent.loop.request import Request

    _a, path = _agent_with_state(monkeypatch, tmp_path)
    monkeypatch.setattr("familiar_agent.mood_register.load_current_usual_range", lambda: _USUAL)
    req = Request()
    req.fired_axis = "seeking"
    line = _pi_ctx(req)
    assert line.startswith(
        "[内部状態(PI)] 気分：快 0.30・不快 0.10・高ぶり 0.50・掌握 0.62（ふだんの幅 快 0.08〜0.17"
    )
    assert "発火：SEEKING（探索したい）" in line and "安心したさ がやや" in line
    assert "0.9" not in line  # 欲求の数字は見せない
    logged = path.read_text(encoding="utf-8")
    assert " 気分 P=0.30" in logged and "Dom=0.62" in logged
    assert " 欲求 SEEKING=0.90" in logged and "発火=seeking" in logged


def test_a_conversation_turn_says_no_firing(monkeypatch, tmp_path):
    from familiar_agent.loop.generator import _pi_ctx
    from familiar_agent.loop.request import Request

    monkeypatch.setattr("familiar_agent.mood_register.load_current_usual_range", lambda: _USUAL)
    _agent_with_state(
        monkeypatch,
        tmp_path,
        drives=AiDrivers(seeking=0.3, rest=0.95, bond=0.0, safety=0.2, esteem=0.05),
    )
    assert "発火：なし" in _pi_ctx(Request())


def test_the_fired_axis_is_set_by_the_affect_entry_and_cleared_at_close():
    import asyncio

    from familiar_agent.backends import ToolCall
    from familiar_agent.loop.event_loop import InformationProcessing
    from tests.test_event_loop import _agent, _turn

    a = _agent(stream_returns=[_turn([ToolCall(id="s", name="say", input={"text": "うん"})])])
    ip = InformationProcessing(a)
    seen: list[str] = []
    original = ip._iterate

    async def spy():
        seen.append(ip._req.fired_axis)
        return await original()

    ip._iterate = spy  # type: ignore[method-assign]

    async def scenario():
        ip.push_affect("seeking", "探索したい気持ちが湧いている")
        ip.start()
        for _ in range(400):
            if a._run_post_response_pipeline.called:  # 求めが閉じた（`_finish` まで来た）
                break
            await asyncio.sleep(0.005)
        await ip.close()

    asyncio.run(scenario())
    assert seen and seen[0] == "seeking"
    assert ip._req.fired_axis == ""


def test_the_old_fixed_bands_are_gone():
    import familiar_agent.core.drive_autonomy as da
    from familiar_agent.config import DriveConfig

    assert not hasattr(da, "drive_snapshot") and not hasattr(da, "qualitative_level")
    assert not hasattr(DriveConfig(), "drive_level_mid")


def test_the_five_step_mood_bands_are_gone():
    """気分の 5 段の境目は撤去した（記-al 決定 128）。欲求の p70 は残る。"""
    from familiar_agent.config import InnerStateConfig
    from familiar_agent.core import settings

    assert not hasattr(inner_state, "MoodBands") and not hasattr(inner_state, "level")
    assert not any(n.startswith("mood_") for n in vars(InnerStateConfig()))
    assert not [s for s in settings.REGISTRY if "InnerStateConfig.mood_" in s.field]
    assert hasattr(InnerStateConfig(), "drive_p70_bond")
