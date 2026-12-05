"""今日の予定の行を、毎回の W に載せる（12/05 本人の決定ア・出-eg）。

12/05 09:13 の「げんきー」への軽い返事は、09:00 から始まっていたテニスに「間に合うように準備を」と言い、ピアノを
「11時45分から」と言った（予定表は 10:45 と 11:25）。そのときの W には予定表の行が無く、前日の記憶の文「明日は9時から
テニス、10時45分からピアノ」だけだった。1 時間に 1 回先読みしている予定（`schedule_watch.stored`）から今日の行だけを、
いまとの関係（`schedule_now.annotate`）を添えて、W の頭に毎回載せる。あいさつに予定を添えてよい（本人「挨拶には予定入れても
いい」）ので、書き手の決まりも、予定を足さないから、始まった予定を促さないへ直す。
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

from familiar_agent.core.schedule_now import today_block
from familiar_agent.loop import arbiter, workspace
from familiar_agent.loop.request import Request
from tests.test_recent_window_is_a_workspace_frame import _oif, _said

JST = timezone(timedelta(hours=9))
NOW = datetime(2026, 12, 5, 9, 13, tzinfo=JST)
BODY = """- 12-05（土） 09:00〜10:00 テニス
- 12-05（土） 10:45〜11:25 ピアノ
- 12-06（日） 09:00〜10:00 テニス
- 12-05（金） 15:00〜16:00 歯医者
- 12-05（土） 広報誌配布（終日）"""


def test_only_todays_lines_are_kept_with_where_now_is():
    got = today_block(BODY, NOW).splitlines()
    assert got[0].startswith("[今日の予定")
    assert got[1:] == [
        "- 12-05（土） 09:00〜10:00（もう始まっている・あと 47 分で終わる） テニス",
        "- 12-05（土） 10:45〜11:25（あと 1 時間 32 分で始まる） ピアノ",
        "- 12-05（土） 広報誌配布（終日）",
    ]


def test_an_empty_day_says_so_and_an_unread_schedule_says_nothing():
    """**反証の側**：読んだが今日が無い日は「入っていない」と言い（書き手が作らない）、読めていなければ何も足さない。"""
    assert today_block("- 12-06（日） 09:00〜10:00 テニス", NOW).splitlines()[1:] == [
        "今日始まる予定は入っていない。"
    ]
    assert today_block("", NOW).splitlines()[1:] == ["今日始まる予定は入っていない。"]
    assert today_block(None, NOW) == ""


def _recall(stored):
    oif = _oif(["q1"], {"q1": [_said("q1", "げんきー", "起点", 0)]})
    oif.roles = MagicMock(return_value={})
    oif.actors = MagicMock(return_value={})
    oif.recall = AsyncMock(return_value=[])
    with (
        patch("familiar_agent.loop.schedule_watch.fresh", return_value=stored),
        patch("familiar_agent.core.schedule_now._now", return_value=NOW),
    ):
        ws = asyncio.run(workspace.recall(oif, "げんきー", weights=None, req=Request()))
        return ws, ws.for_arbiter, ws.for_main, ws.for_jev_arbiter(28_000)


def test_every_reader_gets_todays_schedule():
    ws, light, main, jev = _recall(BODY)
    line = "- 12-05（土） 09:00〜10:00（もう始まっている・あと 47 分で終わる） テニス"
    for text in (light, main, jev):
        assert line in text
        assert "歯医者" not in text and "12-06" not in text
        assert text.startswith("[今日の予定")  # 頭に置く（道具から返ったものが無いとき）


def test_no_schedule_tool_means_no_block():
    """**反証の側**：予定の道具が無い家（先読みしていない）では、見出しも出さない。"""
    _ws, light, main, jev = _recall(None)
    for text in (light, main, jev):
        assert "[今日の予定" not in text


def test_greetings_may_carry_the_schedule_but_started_ones_are_not_urged():
    """本人「挨拶には予定入れてもいい」。あいさつから予定を除く決まりを外し、始まった・終わった予定を促さない決まりにする。"""
    text = arbiter._FIELD_TEXT["text"]
    assert "聞かれていない予定" not in text
    assert "あいさつ" in text and "予定に触れてよい" in text
    assert "もう始まっている" in text and "促さない" in text


def test_an_old_read_is_not_shown_as_today():
    """**反証の側**（見直しの指摘）：先読みが 3 時間より前で止まっていれば、古い本文を今日の予定として出さない
    （予定表が読めない日が続くと、「入っていない」と言い切ってしまう）。"""
    from familiar_agent.loop import schedule_watch

    schedule_watch._save_state(BODY)
    assert schedule_watch.fresh() == BODY
    later = schedule_watch._now() + timedelta(seconds=schedule_watch.FRESH_SEC + 60)
    with patch("familiar_agent.loop.schedule_watch._now", return_value=later):
        assert schedule_watch.fresh() is None


def test_an_unchanged_read_still_counts_as_fresh():
    """本文が変わらない読みでも、読めた時刻は覚え直す（でないと、予定が変わらない日は古いと見てしまう）。"""
    from familiar_agent.loop import schedule_watch
    from tests.test_schedule_is_read_ahead import _ip

    schedule_watch._save_state(BODY)
    later = schedule_watch._now() + timedelta(seconds=schedule_watch.FRESH_SEC + 60)
    with patch("familiar_agent.loop.schedule_watch._now", return_value=later):
        assert asyncio.run(schedule_watch.check_schedule(_ip("【いま】x\n" + BODY))) is False
        assert schedule_watch.fresh() == BODY
