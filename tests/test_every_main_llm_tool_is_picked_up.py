"""主LLM に渡す道具は、呼ばれたらループが拾う（出-el・2026-12-09）。

ループが主LLM の返りから拾う道具は `_LOOKUP_ACTIONS` の名前だけで、ほかは捨てる（`_apply_decision`）。思い出し方を変える
6 つの道具（`recall_when` など・出-ah）は主LLM に渡していたのに載っておらず、12/04 13:39 と 13:47 に家族に直に聞かれた問いで
主LLM が `recall_when` を呼ぶと、呼び出しが捨てられて返事の無いまま黙った。家族の予定（2026-09-13）と音楽（2026-10-07）も
同じ形で捨てられていたので、名前を 1 つずつ確かめるのでなく、渡す道具の全部で確かめる。
"""

from __future__ import annotations

from familiar_agent.loop.actions import (
    _FULL_ACTIONS,
    _LOOKUP_ACTIONS,
    _WIDEN_ACTIONS,
    _query_label,
)


def test_every_tool_given_to_the_main_llm_is_picked_up_when_called() -> None:
    # `say` は返事そのもので、調べものではない（別の道で声になる）。
    dropped = set(_FULL_ACTIONS) - set(_LOOKUP_ACTIONS) - {"say"}
    assert not dropped, f"主LLM に渡すのに、呼ばれても拾われない道具：{sorted(dropped)}"


def test_the_tools_that_change_how_to_recall_are_picked_up() -> None:
    assert set(_WIDEN_ACTIONS) <= set(_LOOKUP_ACTIONS)


def test_a_recall_when_call_alone_is_started_not_closed_in_silence() -> None:
    from familiar_agent.backends import ToolCall
    from tests.test_act_on_decision import _ip, _run, _turn

    ip, _a = _ip()
    out = _run(
        ip,
        _turn(
            ToolCall(
                "t", "recall_when", {"query": "大きな音", "date": "2026-12-04", "span_days": 1}
            )
        ),
    )
    assert out == ""
    ip._start_lookup.assert_called_once()
    assert ip._start_lookup.call_args.kwargs["action"] == "recall_when"
    assert ip._start_lookup.call_args.args[1] == {
        "query": "大きな音",
        "date": "2026-12-04",
        "span_days": 1,
    }
    ip._finish.assert_not_awaited()  # 沈黙で閉じない（12/04 は「結末=沈黙」で閉じた）


# 見出しは、同じ求めで同じ調べものを二度しないための鍵（「すでに調べた」）。拾うようにしたら、見出しが衝突しないことも要る
# （出-el の見直し）。手がかりの言葉だけだと、言葉の同じ `recall` のあとの引き直しが止まり、言葉を持たない道具は 2 回目から止まる。


def test_recalling_again_with_the_same_words_is_not_taken_as_already_done() -> None:
    q = "夏の旅行"
    first = _query_label("recall", {"query": q})
    assert _query_label("recall_when", {"query": q, "date": "2025-08-01"}) != first
    assert _query_label("recall_deeper", {"query": q, "n": 20}) != first
    assert _query_label("recall_as", {"query": q, "person": "パパ"}) != first
    assert _query_label("recall_when", {"query": q, "date": "2025-08-01"}) != _query_label(
        "recall_when", {"query": q, "date": "2025-07-01"}
    )


def test_tools_without_words_get_their_own_label_each_time() -> None:
    year = _query_label("recall_tree", {"nodes": ["2025"]})
    month = _query_label("recall_tree", {"nodes": ["2025-08"]})
    assert year and month and year != month
    assert _query_label("recall_recent", {"minutes": 30}) not in (year, month, "")
    assert _query_label("recall_thread", {"id": "abc", "before": 2, "after": 2}) != _query_label(
        "recall_thread", {"id": "def", "before": 2, "after": 2}
    )
    # 同じ入力なら同じ見出し（同じ引き直しを二度しない）
    assert year == _query_label("recall_tree", {"nodes": ["2025"]})


# 直近を広げた返りは窓の会話に書かない（出-el の見直し）。拾うようにしたので、調べものの「結果を窓の会話に 1 行」の道に乗る。
# `recall_recent` の返りは窓の会話そのもので、書けば重なって O に残る。ほかの思い出し直しは `recall` と同じく 1 行で書く
# （続けて「そのあとは？」と聞かれたとき、何を思い出したかが窓に残る）。


def _intake_with(action: str, query: str, result: str) -> list:
    import asyncio

    from familiar_agent.loop.event_loop import Lookup, Trigger
    from tests.test_search_twice_then_answer import _ip

    ip = _ip()
    ip._req.trigger_kind = "発話"
    lines: list = []
    ip._talk_line = lambda who, text: lines.append(text)
    ip._req.lookups.append(Lookup(index=1, action=action, query=query, generation=0))
    ip._drained_completions.append(Trigger(kind="完了", query=query, result=result, index=1))

    async def scenario():
        await ip._intake()
        await ip.close()

    asyncio.run(scenario())
    return lines


def test_a_widened_recent_window_is_not_written_into_the_window_talk() -> None:
    label = _query_label("recall_recent", {"minutes": 30})
    lines = _intake_with("recall_recent", label, "直近 30 分の窓の会話の写し")
    assert not any("窓の会話の写し" in ln for ln in lines), lines


def test_a_recall_by_date_is_written_into_the_window_talk_like_recall() -> None:
    """**反証の側**：日付で思い出し直した記憶は、ふつうの `recall` と同じく窓の会話に 1 行で足す。"""
    label = _query_label("recall_when", {"query": "大きな音", "date": "2026-12-04"})
    lines = _intake_with("recall_when", label, "朝に物を落とした記録")
    assert any("朝に物を落とした記録" in ln for ln in lines), lines
    lines = _intake_with("recall", "夏の旅行", "海へ行った記録")
    assert any("海へ行った記録" in ln for ln in lines), lines


# 持ち主の英字が付いた道具（`ask_vault_<latin>`・`get_journal_<latin>`）は、主LLM が実の名前で呼ぶ。拾う側が名前どおりに
# 比べていたので、呼べば捨てられて黙りえた（出-el の見直し・2026-12-09 に日次記録の持ち主を設定した）。


def test_a_personal_tool_called_by_its_real_name_is_started() -> None:
    from familiar_agent.backends import ToolCall
    from tests.test_act_on_decision import _ip, _run, _turn

    for name, args in (
        ("get_journal_someone", {"days": 3}),
        ("ask_vault_someone", {"question": "体の調子"}),
    ):
        ip, _a = _ip()
        out = _run(ip, _turn(ToolCall("t", name, args)))
        assert out == ""
        ip._start_lookup.assert_called_once()
        assert ip._start_lookup.call_args.kwargs["action"] == name
        ip._finish.assert_not_awaited()
