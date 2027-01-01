"""家で言う言葉を順に流して見つかった不合格の 3 件（環-bu・2027-01-01・本人「ここまでの不合格直すのが先」）。

- 知-ci：「明日の予定は？」に、予定の道具を今日 1 日ぶんで引いた（書き手が日数を 1 と書いた）。明日の分が届かないので、答えが
  発話前の検査に止められた。日を表す語があれば、その日まで届く日数を下限にする。あわせて、W の頭に毎回載る 7 日分の予定を
  検査に渡していなかったので、そこから正しく答えても「根拠が無い」と止めた。検査にも同じ枠を渡す。
- 知-cj：昼のアラームの言葉が「聞く相手が居ない」で声にならず、音だけ鳴った。音を鳴らしてよいときは、声も門を通す。
- 出-fe：「お皿洗っといて」に、できないと言わずに黙った。できない頼みには「できない」と返すことが返す中身になる。
"""

from __future__ import annotations

import asyncio
import json
from datetime import date, datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from familiar_agent.core.schedule_reach import schedule_days
from familiar_agent.loop import alarm_watch, timer_watch, workspace
from familiar_agent.loop.event_loop import InformationProcessing
from familiar_agent.loop.arbiter import _SILENCE_JUDGE, _silence_question

from familiar_agent.loop.request import Request

from tests._arbiter_fakes import decide
from tests.test_event_loop import _agent
from tests.test_recent_window_is_a_workspace_frame import _oif, _said
from tests.test_light_reply_can_stay_silent import _a, _jev

NOW = datetime(2027, 1, 1, 13, 55, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    ("said", "written", "days"),
    [
        ("明日の予定は？", "1", "2"),
        ("あしたは何がある？", "", "2"),
        ("明後日の予定を教えて", "2", "3"),
        ("あさって何かあったっけ", "1", "3"),
        ("今週の予定は？", "1", "7"),
        ("土曜日は何時から？", "1", "7"),
        ("来週の予定は？", "7", "14"),
        ("今日の予定は？", "1", "1"),
        ("明日の予定は？", "7", "7"),  # 書き手が広く書いたら、狭めない
        ("予定を教えて", "", "1"),
        ("土日の予定は？", "1", "7"),
        ("3日後は何がある？", "1", "4"),
        ("1月5日の予定は？", "1", "5"),
        ("5日は空いてる？", "1", "5"),
        ("1月30日の予定は？", "1", "14"),  # 道具が引ける日数まで
        ("2日間の予定を教えて", "2", "2"),  # 長さは日付ではない
        ("明日1日の予定は？", "1", "2"),  # まる一日も日付ではない
        ("今日1日の予定は？", "1", "1"),
        ("1月1日から来週までの予定", "1", "14"),
        ("5日と10日の予定は？", "1", "10"),
    ],
)
def test_the_schedule_reaches_the_day_that_was_asked(said, written, days) -> None:
    assert schedule_days(said, written, date(2027, 1, 1)) == days


def test_a_date_after_the_new_year_is_read_as_next_year() -> None:
    assert schedule_days("1月3日の予定は？", "1", date(2026, 12, 30)) == "5"
    assert schedule_days("3日は？", "1", date(2026, 12, 30)) == "5"
    assert schedule_days("1月3日は何をした？", "1", date(2027, 1, 5)) == "1"  # 過ぎた日


def test_asking_about_tomorrow_reads_two_days_even_if_the_writer_says_one() -> None:
    writer = MagicMock()
    writer.complete = AsyncMock(return_value=json.dumps({"query": "1"}))
    jev = _jev({"meaning": _a("家族の情報源"), "action_家族の情報源": _a("family_schedule")})
    got = asyncio.run(
        decide(
            jev=jev, writer=writer, utterance="明日の予定は？", extra_actions=("family_schedule",)
        )
    )
    assert (got.action, got.query) == ("family_schedule", "2")


@pytest.mark.parametrize(
    ("watch", "when"), [(alarm_watch, "at"), (timer_watch, "due")], ids=["アラーム", "タイマー"]
)
@pytest.mark.parametrize(
    ("confirmed", "quiet", "heard"),
    [(False, False, True), (True, True, True), (True, False, True), (False, True, False)],
)
def test_the_words_pass_the_gate_whenever_the_sound_may_ring(
    watch, when, confirmed, quiet, heard
) -> None:
    row = {"id": 1, "label": "休憩", when: NOW, "asked_by": "", "passes_quiet": confirmed}
    store = MagicMock()
    store.due_now = MagicMock(return_value=[row])
    store.mark_fired = MagicMock(return_value=True)
    dif = MagicMock()
    watch.fire_due(store, dif, now=NOW, ring_sec=30.0, quiet=quiet)
    assert dif.device.call_args.kwargs["passes_gate"] is heard
    assert dif.ring.called is heard


def test_saying_it_cannot_do_it_counts_as_something_to_say() -> None:
    """黙る判定の決まりは、判断の口と軽量LLM の両方に、できない頼みの 1 行を渡す。"""
    for text in (_SILENCE_JUDGE, _silence_question("パジュ")["instructions"]):
        assert "できない頼み" in text and "できないと返すことが中身" in text


@pytest.mark.parametrize(
    ("block", "seen"),
    [("- 01-02（土・明日） 15:00〜16:00 虫歯の検診", True), ("", False)],
    ids=["読めた", "予定の道具が無い"],
)
def test_the_check_sees_the_schedule_the_answer_was_written_from(block, seen) -> None:
    a = _agent(stream_returns=[])
    a.config.speech_check = True
    a._jev = MagicMock(available=True)
    a._jev.ask = AsyncMock(return_value=None)
    a.config.jev_confidence_min = 0.6
    ip = InformationProcessing(a)

    async def scenario():
        ip._req.schedule_block = block
        await ip._speech_check_violation("明日は15時から虫歯の検診だよ", "", [], w_id_map={})
        await ip.close()
        return a._jev.ask.await_args.args[0]

    facts = asyncio.run(scenario()).split("いま言おうとしている返事")[0]
    assert ("虫歯の検診" in facts) is seen
    assert ("家族の予定" in facts) is seen


def test_the_check_gets_the_very_words_the_writer_read() -> None:
    """検査の時刻で組み直すと「あと N 分」がずれ、正しい返事を止めうる（見直しの指摘）。書き手が読んだ文をそのまま渡す。"""
    early = datetime(2026, 12, 5, 8, 50)
    row = "- 12-05（土） 09:00〜10:00 テニス"
    req = Request()
    with (
        patch("familiar_agent.loop.schedule_watch.fresh", return_value=row),
        patch("familiar_agent.loop.workspace._local_now", return_value=early),
    ):
        oif = _oif(["q1"], {"q1": [_said("q1", "げんきー", "起点", 0)]})
        oif.roles = MagicMock(return_value={})
        oif.actors = MagicMock(return_value={})
        oif.recall = AsyncMock(return_value=[])
        ws = asyncio.run(workspace.recall(oif, "げんきー", weights=None, req=req))
        main = ws.sent_to_main()
    with patch(
        "familiar_agent.loop.workspace._local_now", return_value=datetime(2026, 12, 5, 8, 58)
    ):
        _ = ws.for_arbiter, ws.sent_to_writer()  # 書いているあいだに、別の反復が W を組む
    assert "あと 10 分で始まる" in req.schedule_block
    assert req.schedule_block in main
