"""家族の予定を、今日から 7 日ぶん、毎回の W に載せる（12/05 本人の決定ア・出-eg、12/12 本人の決定で 7 日に広げた）。

12/05 09:13 の「げんきー」への軽い返事は、09:00 から始まっていたテニスに「間に合うように準備を」と言い、ピアノを
「11時45分から」と言った（予定表は 10:45 と 11:25）。そのときの W には予定表の行が無く、前日の記憶の文「明日は9時から
テニス、10時45分からピアノ」だけだった。1 時間に 1 回先読みしている予定（`schedule_watch.stored`）から今日の行だけを、
いまとの関係（`schedule_now.annotate`）を添えて、W の頭に毎回載せる。あいさつに予定を添えてよい（本人「挨拶には予定入れても
いい」）ので、書き手の決まりも、予定を足さないから、始まった予定を促さないへ直す。

12/12 本人「予定はいつも渡したい」：今日の行だけでは、20:10 の「明日の予定は」を調べものの道具で引くしかなく、想起にも
予定の記録は上がらなかった（7 日ぶんを 1 つにまとめた長い記録で、言葉の近さが薄い）。先読みの 7 日ぶんをいつも載せ、
明日から先の行には日付の後ろに「明日」「明後日」「N日後」を添える（日の数え違いを書き手に任せない）。
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

from familiar_agent.core.schedule_now import schedule_block
from familiar_agent.loop import arbiter, workspace
from familiar_agent.loop.request import Request
from tests.test_recent_window_is_a_workspace_frame import _oif, _said

JST = timezone(timedelta(hours=9))
NOW = datetime(2026, 12, 5, 9, 13, tzinfo=JST)
BODY = """- 12-05（土） 09:00〜10:00 テニス
- 12-05（土） 10:45〜11:25 ピアノ
- 12-06（日） 09:00〜10:00 テニス
- 12-05（金） 15:00〜16:00 歯医者
- 12-05（土） 広報誌配布（終日）
- 12-11（金） 19:00〜20:00 習字
- 12-12（土） 09:00〜10:00 テニス"""


def test_seven_days_are_kept_and_later_days_say_how_far():
    got = schedule_block(BODY, NOW).splitlines()
    assert (
        got[0].startswith("[家族の予定") and "日・" not in got[0]
    )  # 見出しは日数を言わない（見直しの指摘）
    assert got[1:] == [
        "- 12-05（土） 09:00〜10:00（もう始まっている・あと 47 分で終わる） テニス",
        "- 12-05（土） 10:45〜11:25（あと 1 時間 32 分で始まる） ピアノ",
        "- 12-06（日・明日） 09:00〜10:00 テニス",
        "- 12-05（土） 広報誌配布（終日）",
        "- 12-11（金・6日後） 19:00〜20:00 習字",
    ]


def test_lines_outside_the_seven_days_are_dropped():
    """**反証の側**：曜日の合わない同じ月日（去年の行）と、8 日目（12-12）は載せない。"""
    text = schedule_block(BODY, NOW)
    assert "歯医者" not in text
    assert "12-12" not in text


def test_an_empty_day_says_so_and_an_unread_schedule_says_nothing():
    """**反証の側**：今日が無い日は「今日始まる予定は入っていない」と言い（書き手が作らない）、7 日とも無ければそう言い（日数は言わない）、
    読めていなければ何も足さない。"""
    assert schedule_block("- 12-07（月） 09:00〜10:00 テニス", NOW).splitlines()[1:] == [
        "今日始まる予定は入っていない。",
        "- 12-07（月・明後日） 09:00〜10:00 テニス",
    ]
    assert schedule_block("", NOW).splitlines()[1:] == [
        "今日から先に始まる予定は、読んだ予定表に入っていない。"
    ]
    assert schedule_block("予定は入っていない。", NOW).splitlines()[1:] == [
        "今日から先に始まる予定は、読んだ予定表に入っていない。"
    ]
    assert schedule_block(None, NOW) == ""


def _recall(stored):
    oif = _oif(["q1"], {"q1": [_said("q1", "げんきー", "起点", 0)]})
    oif.roles = MagicMock(return_value={})
    oif.actors = MagicMock(return_value={})
    oif.recall = AsyncMock(return_value=[])
    with (
        patch("familiar_agent.loop.schedule_watch.fresh", return_value=stored),
        patch("familiar_agent.core.schedule_now._now", return_value=NOW),
        patch("familiar_agent.loop.workspace._local_now", return_value=NOW),
    ):
        ws = asyncio.run(workspace.recall(oif, "げんきー", weights=None, req=Request()))
        return ws, ws.for_arbiter, ws.for_main, ws.for_jev_arbiter(28_000)


def test_every_reader_gets_todays_schedule():
    ws, light, main, jev = _recall(BODY)
    line = "- 12-05（土） 09:00〜10:00（もう始まっている・あと 47 分で終わる） テニス"
    for text in (light, main, jev):
        assert line in text
        assert "- 12-06（日・明日） 09:00〜10:00 テニス" in text
        assert "歯医者" not in text and "12-12" not in text
        assert text.startswith("[家族の予定")  # 頭に置く（道具から返ったものが無いとき）


def test_no_schedule_tool_means_no_block():
    """**反証の側**：予定の道具が無い家（先読みしていない）では、見出しも出さない。"""
    _ws, light, main, jev = _recall(None)
    for text in (light, main, jev):
        assert "[家族の予定" not in text


def test_greetings_may_carry_the_schedule_but_started_ones_are_not_urged():
    """本人「挨拶には予定入れてもいい」。あいさつから予定を除く決まりを外し、始まった・終わった予定を促さない決まりにする。"""
    text = arbiter._FIELD_TEXT["text"]
    assert "聞かれていない予定" not in text
    assert "あいさつ" in text and "予定に触れてよい" in text
    assert "もう始まっている" in text and "促さない" in text


def test_an_old_read_is_not_shown_as_today():
    """**反証の側**（見直しの指摘）：先読みが 3 時間より前で止まっていれば、古い本文を予定として出さない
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


def test_the_block_is_made_when_w_is_rendered_not_when_recalled():
    """見直しの指摘：想起のあとで 0 時をまたいでも、明日だった行は今日の行として、いまとの関係つきで渡る。"""
    late = datetime(2026, 12, 5, 23, 59, tzinfo=JST)
    oif = _oif(["q1"], {"q1": [_said("q1", "げんきー", "起点", 0)]})
    oif.roles = MagicMock(return_value={})
    oif.actors = MagicMock(return_value={})
    oif.recall = AsyncMock(return_value=[])
    with (
        patch("familiar_agent.loop.schedule_watch.fresh", return_value=BODY),
        patch("familiar_agent.core.schedule_now._now", return_value=late),
        patch("familiar_agent.loop.workspace._local_now", return_value=late),
    ):
        ws = asyncio.run(workspace.recall(oif, "げんきー", weights=None, req=Request()))
    after = late + timedelta(minutes=2)
    with (
        patch("familiar_agent.core.schedule_now._now", return_value=after),
        patch("familiar_agent.loop.workspace._local_now", return_value=after),
    ):
        text = ws.for_main
    assert "- 12-06（日） 09:00〜10:00（あと 8 時間 59 分で始まる） テニス" in text
    assert "（日・明日）" not in text
