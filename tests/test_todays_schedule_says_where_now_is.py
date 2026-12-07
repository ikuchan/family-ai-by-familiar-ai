"""今日の予定の行に、いまとの関係をコードで書き添える（12/05 本人の承認・出-eg ⑦）。

12/05 09:14 に、予定表は 10:45 と 11:25 のピアノだったのに、軽い返事は「ピアノは11時45分から」と言い、11:45 にアラームを
掛けた。09:13 には、09:00 から始まっていたテニスに「間に合うように準備を」と言った。時刻の引き算を書き手に任せず、
W を組むときに今日の行へ「もう始まっている・あと N 分で終わる」「あと N 分で始まる」「もう終わった」を添える。
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from familiar_agent.core.schedule_now import annotate

JST = timezone(timedelta(hours=9))
NOW = datetime(2026, 12, 5, 9, 13, tzinfo=JST)
TODAY = """【いま】2026-12-05 土曜日 09:14（JST）
- 12-05（土） 09:00〜10:00 テニス
- 12-05（土） 10:45〜11:25 ピアノ
- 12-05（土） 07:00〜08:00 朝の散歩
- 12-05（土） 19:15 夕ごはん
- 12-06（日） 09:00〜10:00 テニス"""


def test_each_line_of_today_says_where_now_is():
    out = annotate(TODAY, NOW).splitlines()
    assert out[1] == "- 12-05（土） 09:00〜10:00（もう始まっている・あと 47 分で終わる） テニス"
    assert out[2] == "- 12-05（土） 10:45〜11:25（あと 1 時間 32 分で始まる） ピアノ"
    assert out[3] == "- 12-05（土） 07:00〜08:00（もう終わった） 朝の散歩"
    assert out[4] == "- 12-05（土） 19:15（あと 10 時間 2 分で始まる） 夕ごはん"


def test_other_days_and_other_lines_are_left_as_they_are():
    """**反証の側**：明日の予定と予定でない行には添えない。"""
    out = annotate(TODAY, NOW).splitlines()
    assert out[0] == TODAY.splitlines()[0]
    assert out[5] == "- 12-06（日） 09:00〜10:00 テニス"


def test_a_started_event_without_an_end_says_it_started():
    assert (
        annotate("- 12-05（土） 08:30 出発", NOW)
        == "- 12-05（土） 08:30（もう始まった・43 分前） 出発"
    )


def test_an_event_past_midnight_is_not_over_yet():
    late = NOW.replace(hour=23, minute=0)
    assert "あと 2 時間で終わる" in annotate("- 12-05（土） 22:00〜01:00 夜行バス", late)


def test_last_years_same_day_is_left_alone():
    """**反証の側**：去年の 12-05 は金曜。曜日が違えば添えない。"""
    assert annotate("- 12-05（金） 15:00〜16:00 歯医者", NOW) == "- 12-05（金） 15:00〜16:00 歯医者"


def test_a_copied_note_is_replaced_not_stacked():
    old = "- 12-05（土） 09:00〜10:00（あと 47 分で始まる） テニス"
    later = NOW.replace(hour=10, minute=30)
    assert annotate(old, later) == "- 12-05（土） 09:00〜10:00（もう終わった） テニス"


def test_the_workspace_adds_it_for_every_reader():
    """W を組む 1 か所（`render`）で添えるので、Jev・軽い返事・主LLM のどれにも届く。"""
    import inspect

    from familiar_agent.loop import workspace

    # 日付の書き換え（出-ek）と一緒に `_as_of_now` で通す。
    assert "_as_of_now(" in inspect.getsource(workspace.Workspace.render)
    assert "_as_of_now(" in inspect.getsource(workspace.Workspace.set_window)
    assert "schedule_now.annotate(" in inspect.getsource(workspace._as_of_now)
