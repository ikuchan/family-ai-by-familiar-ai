"""Tests for the EmbodiedAgent ReAct loop (run() method)."""

from __future__ import annotations

from familiar_agent.io.oif import OIF
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from familiar_agent.backends import TurnResult
from familiar_agent.io.aif import AIF
from familiar_agent.mood_register import MoodPAD


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _turn(stop: str, text: str = "", tool_calls: list | None = None) -> TurnResult:
    return TurnResult(
        stop_reason=stop,
        text=text,
        tool_calls=tool_calls or [],
        input_tokens=100,
        output_tokens=50,
    )


def _make_agent(*, with_tts: bool = False, with_camera: bool = False, with_mcp: bool = False):
    """Minimal EmbodiedAgent with all heavy dependencies mocked out."""
    from familiar_agent.agent import EmbodiedAgent

    agent = EmbodiedAgent.__new__(EmbodiedAgent)
    agent.config = MagicMock()
    agent.config.max_tokens = 1000
    agent.config.agent_name = "Kokone"
    agent.config.companion_name = "Kouta"

    agent._session_input_tokens = 0
    agent._session_output_tokens = 0
    agent._background_tasks = set()
    agent._cached_plan_ctx = ""
    agent._cached_workspace_ctx = ""
    agent._cached_temporal_ctx = None
    agent._cached_companion_mood = "engaged"
    agent._started_at = 0.0
    agent.messages = []
    agent._me_md = ""
    agent._family_md = ""
    agent._presence_watcher = None

    # Backend: make_tool_results must accept (tool_calls, results) and return a list
    backend = MagicMock()
    backend.complete = AsyncMock(return_value="")
    backend.make_user_message = lambda t: {"role": "user", "content": t}
    backend.make_assistant_message = lambda result, raw: {
        "role": "assistant",
        "content": result.text,
    }
    backend.make_tool_results = MagicMock(return_value=[{"role": "tool", "content": "ok"}])
    agent.backend = backend
    agent._utility_backend = backend

    # Memory
    mem = MagicMock()
    mem.is_embedding_ready = MagicMock(return_value=True)
    mem.recall_async = AsyncMock(return_value=[])
    mem.format_for_context = MagicMock(return_value="")
    mem.format_feelings_for_context = MagicMock(return_value="")
    mem.format_day_summaries_for_context = MagicMock(return_value="")
    mem.format_curiosities_for_context = MagicMock(return_value="")
    mem.save_async = AsyncMock()
    mem.save_async_with_id = AsyncMock(return_value=(None, True))
    mem.content_novelty_async = AsyncMock(return_value=0.5)
    mem.get_dates_with_observations = MagicMock(return_value=[])
    agent._memory = mem
    agent._oif = OIF(mem)  # 関係も書き込みも口を通る（環-e-い）

    mem_tool = MagicMock()
    mem_tool.get_tool_definitions = MagicMock(return_value=[])
    mem_tool.call = AsyncMock(return_value=("remembered", None))
    agent._memory_tool = mem_tool

    coding = MagicMock()
    coding.get_tool_definitions = MagicMock(return_value=[])
    coding.call = AsyncMock(return_value=("code result", None))
    agent._coding = coding

    agent._camera = None
    agent._mcp = None

    if with_tts:
        tts_tool = MagicMock()
        tts_tool.get_tool_definitions = MagicMock(return_value=[{"name": "say"}])
        tts_tool.call = AsyncMock(return_value=("spoken", None))
        agent._tts = tts_tool
    else:
        agent._tts = None

    if with_camera:
        cam = MagicMock()
        cam.get_tool_definitions = MagicMock(return_value=[{"name": "see"}, {"name": "look"}])
        cam.call = AsyncMock(return_value=("I see a room", "base64img"))
        agent._camera = cam

    if with_mcp:
        mcp_client = MagicMock()
        mcp_client.get_tool_definitions = MagicMock(return_value=[])
        mcp_client.call = AsyncMock(return_value=("mcp result", None))
        mcp_client.is_started = True
        agent._mcp = mcp_client

    deferred = MagicMock()
    deferred.get_tool_definitions = MagicMock(return_value=[])
    deferred.call = AsyncMock(return_value=("search started", None))
    deferred.pending_context = MagicMock(return_value="")
    deferred.has_pending = False
    deferred.is_running = False
    deferred.has_user_initiated_pending = False
    deferred.set_user_turn = MagicMock()
    agent._deferred_search = deferred

    deferred_fetch = MagicMock()
    deferred_fetch.get_tool_definitions = MagicMock(return_value=[])
    deferred_fetch.call = AsyncMock(return_value=("fetch started", None))
    deferred_fetch.pending_context = MagicMock(return_value="")
    deferred_fetch.has_pending = False
    deferred_fetch.is_running = False
    deferred_fetch.has_user_initiated_pending = False
    deferred_fetch.set_user_turn = MagicMock()
    agent._deferred_fetch = deferred_fetch

    mock_pmm = MagicMock()
    mock_pmm.get_speaker_memory = MagicMock(return_value=None)
    mock_pmm.get_agent_memory = MagicMock(return_value=mem)
    mock_pmm.current_speaker_id = None
    mock_pmm.get_present_ids = MagicMock(return_value=[])
    mock_pmm.find_person_id_by_name = MagicMock(return_value=None)
    mock_pmm.set_speaker = AsyncMock()
    agent._pmm = mock_pmm

    import time as _time

    agent._self_state = MagicMock()
    agent._self_state.snapshot = MagicMock(return_value={"unresolved_tension": 0.2})
    # T との行き来の口（`設計図` ③-2）。実物は `__init__` が持たせるが、この
    # ヘルパーは `__new__` で組み立てるので、ここでも持たせる。
    agent._aif = AIF(None)
    agent._memory_worker = MagicMock()
    agent._memory_worker.is_running = True
    agent._mood = "neutral"
    agent._mood_intensity = 0.0
    agent._mood_set_at = _time.time()

    return agent


# Patches that suppress heavy async sub-calls in run()
_HEAVY_PATCHES = {
    "familiar_agent.agent.EmbodiedAgent._emotion_for_turn": AsyncMock(
        return_value=(MoodPAD(), 0.5, "neutral")
    ),
    "familiar_agent.agent.EmbodiedAgent._summarize_exchange": AsyncMock(return_value="summary"),
    "familiar_agent.agent.EmbodiedAgent._run_post_response_pipeline": AsyncMock(),
    "familiar_agent.agent.generate_plan": AsyncMock(return_value=""),
    "familiar_agent.agent.check_plan_blocked": AsyncMock(return_value=False),
}


def _patch_heavy(extra: dict | None = None):
    """Apply all heavy patches; returns a list of patch objects (must be started/stopped by caller)."""
    patches = dict(_HEAVY_PATCHES)
    if extra:
        patches.update(extra)
    return [patch(target, new) for target, new in patches.items()]


# ---------------------------------------------------------------------------
# Tests: basic single-turn end_turn
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Tests: tool_use → end_turn sequence
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Tests: 発話は say() だけが担う（auto-say 撤去）
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Tests: one-time say() nudge at end_turn (Step 3 of silence-control)
# ---------------------------------------------------------------------------


def _nudge_messages(agent) -> list:
    """Return user messages that look like the say() nudge."""
    out = []
    for m in agent.messages:
        content = m.get("content") if isinstance(m, dict) else None
        if (
            isinstance(content, str)
            and m.get("role") == "user"
            and "say()" in content
            and "声に出して" in content
        ):
            out.append(m)
    return out


# ---------------------------------------------------------------------------
# Tests: morning reconstruction on first turn
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Tests: online temporal self + adaptive values
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Tests: empty / edge cases
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_post_response_pipeline_runs_without_the_removed_engines():
    from familiar_agent.agent import EmbodiedAgent

    agent = _make_agent()
    agent._emotion_for_turn = AsyncMock(return_value=(MoodPAD(), 0.5, "tender"))
    agent._summarize_exchange = AsyncMock(return_value="summary")

    await EmbodiedAgent._run_post_response_pipeline(
        agent,
        user_input="どう見えた？",
        final_text="窓の光が少し気になってる。",
        camera_used=True,
    )

    # 気がかり（ConcernEngine）・価値の適応（legacy 表）・好奇心の抽出（旧欲求）は環-d で撤去。
    # 残るのは関係の記録（会話があった）だけ。
    # 関係の追跡（`relationship_state`）も環-d で撤去。pipeline は要約と共起の記録だけ。
    agent._summarize_exchange.assert_awaited_once()


@pytest.mark.asyncio
async def test_the_turn_emotion_hears_what_the_family_said():
    """家族が話した回は、その言葉も感情の見立てに渡す（情-t・2026-12-19）。"""
    from familiar_agent.agent import EmbodiedAgent

    agent = _make_agent()
    agent._emotion_for_turn = AsyncMock(return_value=(MoodPAD(), 0.5, "tender"))
    agent._summarize_exchange = AsyncMock(return_value="summary")

    await EmbodiedAgent._run_post_response_pipeline(
        agent, user_input="勝ったよ", heard="勝ったよ", final_text="おめでとう", camera_used=False
    )

    assert agent._emotion_for_turn.await_args.kwargs["heard"] == "勝ったよ"


@pytest.mark.asyncio
async def test_the_turn_emotion_gets_w_the_person_the_drives_and_esteem():
    """会話の回は、W の感情の平均、話し手の記憶から見た言葉、情動、自尊を材料に渡す（情-t・2026-12-20）。"""
    from types import SimpleNamespace

    from familiar_agent.agent import EmbodiedAgent
    from familiar_agent.core.turn_emotion import PersonView
    from familiar_agent.drive_register import AiDrivers

    agent = _make_agent()
    agent._emotion_for_turn = AsyncMock(return_value=(MoodPAD(), 0.5, "tender"))
    agent._summarize_exchange = AsyncMock(return_value="summary")
    view = PersonView(n=10, pad=MoodPAD(), closeness=0.5, usual=0.5, spread=0.1)
    agent._memory.person_view_async = AsyncMock(return_value=view)
    recalled = [
        SimpleNamespace(mi=SimpleNamespace(pad=MoodPAD(p=0.6)), groundedness=1.0),
        SimpleNamespace(mi=SimpleNamespace(pad=None), groundedness=5.0),  # 未測定は入れない（050）
    ]
    drives = AiDrivers(seeking=0.2, bond=0.9)
    with (
        patch("familiar_agent.agent.load_current_drives", return_value=drives),
        patch("familiar_agent.agent.load_current_esteem", return_value=0.4),
    ):
        await EmbodiedAgent._run_post_response_pipeline(
            agent,
            user_input="勝ったよ",
            heard="勝ったよ",
            person_id="pid-1",
            final_text="おめでとう",
            camera_used=False,
            memories=recalled,
        )

    ctx = agent._emotion_for_turn.await_args.kwargs["context"]
    assert ctx.w.p == pytest.approx(0.6)
    assert ctx.person is view and ctx.drives == drives and ctx.esteem == pytest.approx(0.4)
    agent._memory.person_view_async.assert_awaited_once_with("勝ったよ", "pid-1")


@pytest.mark.asyncio
async def test_a_turn_i_started_has_no_person():
    """自分から話した回（家族の言葉が無い）は、話し手の記憶を引かない（期待との差は 0）。"""
    from familiar_agent.agent import EmbodiedAgent

    agent = _make_agent()
    agent._emotion_for_turn = AsyncMock(return_value=(MoodPAD(), 0.5, "tender"))
    agent._summarize_exchange = AsyncMock(return_value="summary")
    agent._memory.person_view_async = AsyncMock()
    with (
        patch("familiar_agent.agent.load_current_drives", return_value=None),
        patch("familiar_agent.agent.load_current_esteem", return_value=0.85),
    ):
        await EmbodiedAgent._run_post_response_pipeline(
            agent,
            user_input="cue",
            heard="",
            person_id="pid-1",
            final_text="やあ",
            camera_used=False,
        )
    ctx = agent._emotion_for_turn.await_args.kwargs["context"]
    assert ctx.person is None and ctx.w is None
    agent._memory.person_view_async.assert_not_awaited()


# ---------------------------------------------------------------------------
# Tests: deferred search result delivery inner_voice injection
# ---------------------------------------------------------------------------


def _system_text(system: str | tuple) -> str:
    """Flatten the (stable, variable) tuple returned by _system_prompt() into one string."""
    if isinstance(system, tuple):
        return "\n\n---\n\n".join(s for s in system if s)
    return system


# ---------------------------------------------------------------------------
# Quiet-hours bypass for share_search_result (user-initiated)
# ---------------------------------------------------------------------------


def _make_quiet_rule():
    rule = MagicMock()
    rule.is_quiet = MagicMock(return_value=True)
    rule.start_hour = 21
    rule.end_hour = 5
    return rule


# ---------------------------------------------------------------------------
# 静穏時間の判定に使う共通ヘルパー
# ---------------------------------------------------------------------------


def _make_active_rule():
    """A schedule rule that is never in quiet hours."""
    rule = MagicMock()
    rule.is_quiet = MagicMock(return_value=False)
    rule.start_hour = 23
    rule.end_hour = 7
    return rule


class TestInQuietHoursHelper:
    def test_true_when_schedule_rule_is_quiet(self):
        from familiar_agent.agent import EmbodiedAgent

        agent = EmbodiedAgent.__new__(EmbodiedAgent)
        agent._schedule_rule = _make_quiet_rule()
        assert agent._in_quiet_hours() is True

    def test_false_when_schedule_rule_not_quiet(self):
        from familiar_agent.agent import EmbodiedAgent

        agent = EmbodiedAgent.__new__(EmbodiedAgent)
        agent._schedule_rule = _make_active_rule()
        assert agent._in_quiet_hours() is False

    def test_false_when_no_schedule_rule(self):
        from familiar_agent.agent import EmbodiedAgent

        agent = EmbodiedAgent.__new__(EmbodiedAgent)
        assert agent._in_quiet_hours() is False


# ---------------------------------------------------------------------------
# Internal desire turns pass Anthropic-format messages to utility backend
# (format conversion is handled inside each backend's stream_turn, not at agent level)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pipeline_records_the_exchange_without_camera():
    """イベントループのターン（camera_used=False）でもターンの後始末が走る。

    以前は supersede をカメラ分岐の中に置いていたため、イベントループのターンでは一度も
    走らなかった（実機で観測）。段 3 で畳むのをやめたあとも、やりとりを残す側が同じ穴に
    落ちないことを、カメラ無しの経路で確かめる。
    """
    from familiar_agent.agent import EmbodiedAgent

    agent = _make_agent()
    agent._emotion_for_turn = AsyncMock(return_value=(MoodPAD(), 0.5, "tender"))
    agent._summarize_exchange = AsyncMock(return_value="summary")
    agent._active_memory = MagicMock(return_value=agent._memory)
    agent._memory.save_async_with_id = AsyncMock(return_value=("conv-1", True))
    agent._memory.mark_superseded = MagicMock()
    agent._memory.record_exchange = MagicMock(return_value=1)

    await EmbodiedAgent._run_post_response_pipeline(
        agent,
        user_input="昨日の天気覚えてる？",
        final_text="晴れてたよ",
        camera_used=False,
        exchange_id=9,
    )

    # 関係は口を通る（環-e-い）。やりとりの関係は閉じるときに書かれており、背景は
    # 要約をその末尾へ足す（`extend`）。
    rid, members = agent._memory.extend.call_args.args
    assert rid == 9 and members == [("conv-1", "要約", None)]
    # 畳まない（段 3）。逐語が消えると細部のベクトルが無くなる。
    agent._memory.mark_superseded.assert_not_called()
