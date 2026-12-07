"""完了（自分の動作の結果が届いた）を、機械が「何が起きたか」に分ける（出-ay 段 4-2・2026-10-09・`設計方針_判定の段` §2.2.5）。

道具の名前・失敗の印・結果の文・求めの起点から、種類と、2 回目に並べる動作を決める（本人の表）。選択肢が 1 つなら Jev に
聞かない。失敗で特別に扱うのは 2 つだけ：「別の曲が鳴っている」→ かけ直す、検索の結果が空 → 記憶か調べ直すかを Jev に聞く。
ほかの失敗（使えない・見つからない・時間切れ・知らない文）は、どれも軽く伝える。
"""

from __future__ import annotations

import pytest

from familiar_agent.core.completion_kind import kind_of


@pytest.mark.parametrize(
    "action, origin, actions",
    [
        ("search_deferred", "発話", ("reply_full", "reply_light", "search_deferred")),
        ("fetch_deferred", "発話", ("reply_full", "reply_light", "search_deferred")),
        ("recall", "発話", ("reply_full", "reply_light", "search_deferred")),
        ("recall_when", "発話", ("reply_full", "reply_light", "search_deferred")),
        ("family_schedule", "発話", ("reply_full", "reply_light", "search_deferred")),
        ("ask_vault_ichiro", "発話", ("reply_full", "reply_light", "search_deferred")),
        ("play_music", "発話", ("silent",)),
        ("stop_music", "発話", ("silent",)),  # 2026-10-09 本人：止めたも黙る（正解の 6）
        ("next_track", "発話", ("silent",)),
        ("music_volume", "発話", ("silent",)),
        ("set_timer", "発話", ("tell_light",)),
        ("set_alarm", "発話", ("tell_light",)),
        ("cancel_timer", "発話", ("tell_light",)),
        ("pause_timer", "発話", ("tell_light",)),
        ("resume_timer", "発話", ("tell_light",)),
        ("cancel_alarm", "発話", ("tell_light",)),
        ("start_stopwatch", "発話", ("tell_light",)),
        ("stop_stopwatch", "発話", ("tell_light",)),
        ("confirm", "発話", ("tell_light",)),
        ("decline", "発話", ("tell_light",)),
        ("look", "発話", ("reply_light", "look")),
        ("see", "発話", ("reply_light", "look")),
        ("look", "情動", ("look", "talk_light", "silent")),
        ("see", "情動", ("look", "talk_light", "silent")),
        ("search_deferred", "情動", ("silent", "talk_light", "search_deferred")),
        # 自分から見た天気予報は、検索で調べ直さない（知-bx・天気は検索に任せない）。
        ("get_weather", "情動", ("silent", "talk_light")),
    ],
)
def test_a_success_is_sorted_by_the_tool_and_who_started_it(action, origin, actions):
    got = kind_of(action, failed=False, result="結果", origin=origin)
    assert got is not None and got[1] == actions


@pytest.mark.parametrize(
    "result",
    [
        "「ヨルシカ」は見つからなかったので、かけられない",
        "かけられなかった（音の出口が見つからない）",
        "MCP tool 'tavily-search' timed out after 30s",
        "なにか知らない失敗",
    ],
)
def test_other_failures_are_told_lightly(result):
    assert kind_of("play_music", failed=True, result=result, origin="発話")[1] == ("tell_light",)


def test_the_wrong_song_is_played_again():
    got = kind_of(
        "play_music",
        failed=True,
        result="「夜に駆ける」をかけようとしたが、別の曲が鳴っている",
        origin="発話",
    )
    assert got[1] == ("play_music",)


@pytest.mark.parametrize("result", ["", "   ", None])
def test_an_empty_search_asks_memory_or_search_again(result):
    got = kind_of("search_deferred", failed=False, result=result, origin="発話")
    assert got[1] == ("recall", "search_deferred")


def test_an_unknown_tool_is_left_to_the_old_judge():
    # 表に無い道具（外部の道具など）。すすめた曲への返事は段 4-4f で表に入った。
    assert kind_of("some_external_tool", failed=False, result="x", origin="発話") is None


# ── 確認待ちを置いた掛ける道具は黙る（2026-10-13 19:19）────────────────────────
# 確認の問いは機械が読み上げる（出-ag-ろ）。完了を「掛けた」と分けると、軽量LLM が同じ問いをもう一度言った。


@pytest.mark.parametrize("action", ["set_timer", "set_alarm"])
def test_a_confirmation_question_is_not_said_twice(action):
    asked = (
        "まだ掛けていない。本人に一度聞く：「3 分のタイマーね。その間は黙って聞かないよ、いい？」"
    )
    assert kind_of(action, failed=False, result=asked, origin="発話") == (
        "確認の問いを出した",
        ("silent",),
    )


def test_a_set_timer_is_still_told():
    """**反証の側**：本当に掛けたら、今のまま軽く伝える。"""
    done = "パパに頼まれて、19:22 に「パパの3分」のタイマーを掛けた"
    assert kind_of("set_timer", failed=False, result=done, origin="発話") == (
        "タイマー・アラームを掛けた",
        ("tell_light",),
    )


def test_the_tools_open_their_confirmation_with_the_mark():
    """道具の確認待ちの返りは、仕分けが見る書き出しで始まる（文言を変えたら気づく）。"""
    import inspect

    from familiar_agent.core.completion_kind import NOT_SET_YET
    from familiar_agent.tools import alarm, timer

    for module, n in ((timer, 2), (alarm, 1)):
        assert inspect.getsource(module).count(f'return f"{NOT_SET_YET}。') == n
