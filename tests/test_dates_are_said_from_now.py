"""W の日付を、いまから見た言い方にして、日付は文末に添える（出-ek・2026-12-07 本人の決定ア・「文末に付加的に」）。

12/07 17:36、親愛の気持ちで話しかけた軽い返事が、パパに「今夜の試合の結果を先に調べておこうか」と言った。記憶にあったのは
「次の試合は 12 月 10 日（木）午前 5 時」で、「今夜」と書いた記憶は 0 件だった。日付の引き算を書き手に任せず、W を組むときに
「3日後の午前5時」のように書き換え、もとの日付は文の終わりに「（12月10日・木）」と添える。記憶そのものは書き換えない。
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from familiar_agent.core import dates_from_now


def rewrite(text: str, now: datetime) -> str:
    return dates_from_now.rewrite(text, now, max_days=31)


JST = timezone(timedelta(hours=9))
NOW = datetime(2026, 12, 7, 17, 36, tzinfo=JST)  # 月曜


def test_a_future_date_is_said_from_now_and_the_date_goes_to_the_end():
    text = "次の試合は12月10日（木）午前5時から。楽しみにしている。"
    assert rewrite(text, NOW) == "次の試合は3日後の午前5時から（12月10日・木）。楽しみにしている。"


def test_past_dates_and_the_slash_form():
    assert rewrite("12/06 に 0 対 3 で負けた", NOW) == "昨日 に 0 対 3 で負けた（12月6日・日）"
    assert rewrite("12月5日の練習", NOW) == "一昨日の練習（12月5日・土）"
    assert rewrite("12月1日に話した", NOW) == "6日前に話した（12月1日・火）"


def test_today_tomorrow_and_the_day_after():
    assert rewrite("12月7日の夜", NOW) == "今日の夜（12月7日・月）"
    assert rewrite("12月8日は休み", NOW) == "明日は休み（12月8日・火）"
    assert rewrite("12月9日（水）", NOW) == "明後日（12月9日・水）"


def test_two_dates_in_one_sentence_share_one_note():
    out = rewrite("12/06 に負けて、次は12月10日（木）。", NOW)
    assert out == "昨日 に負けて、次は3日後（12月6日・日、12月10日・木）。"


def test_a_day_with_a_weekday_finds_its_month():
    assert rewrite("10日（木）の朝", NOW) == "3日後の朝（12月10日・木）"


def test_a_relative_word_written_with_the_date_is_replaced_too():
    """12/04 に書いた「明日12/5（土）は 9 時から」は、12/07 には一昨日の話（12/05 09:13 の取り違えの形）。"""
    line = "- 2026-12-04 21:00（2 日前） id:3 [会話] 明日12/5（土）は9時からテニス"
    assert rewrite(line, NOW).endswith("一昨日は9時からテニス（12月5日・土）")


def test_the_year_is_the_nearest_one():
    """年の無い 1 月 5 日は、12 月から見て来年のほう。"""
    jan = rewrite("1月5日に始まる", NOW)
    assert jan == "29日後に始まる（1月5日・火）"


def test_a_wrong_weekday_or_far_date_is_left_as_it_is():
    """**反証の側**：曜日が合わない日・31 日より離れた日・無い日・分数・和暦や 2 桁の年の日付は書き換えない（見直しの指摘）。"""
    for text in (
        "12月10日（金）の試合",
        "10月1日の運動会",
        "2月30日",
        "50/50 の割合",
        "09:00〜10:00",
        "v1/2/3",
    ):
        assert rewrite(text, NOW) == text


def test_lines_the_w_already_marks_are_left_alone():
    """**反証の側**：W の行の頭の時刻（ISO の形）と予定表の行（`12-05（土）`）は別の仕組みが添えるので触らない。"""
    for text in (
        "- 2026-12-06 09:00（1 日前） id:12 [会話] こんにちは",
        "- 12-05（土） 09:00〜10:00 テニス",
    ):
        assert rewrite(text, NOW) == text


def test_rewriting_twice_does_not_stack():
    """窓の会話は先に書き換えられ、W の全体でもう一度通る。添えた日付を、もう一度書き換えない。"""
    once = rewrite("次は12月10日（木）。", NOW)
    assert rewrite(once, NOW) == once


def test_each_line_is_its_own_sentence():
    out = rewrite("次は12月10日\n明日も話す", NOW)
    assert out == "次は3日後（12月10日・木）\n明日も話す"


def test_the_workspace_rewrites_for_every_reader():
    """W を組む 1 か所（`render`）と窓の会話（`set_window`）で通すので、Jev・軽い返事・主LLM のどれにも届く。"""
    import inspect

    from familiar_agent.loop import workspace

    assert "_as_of_now(" in inspect.getsource(workspace.Workspace.render)
    assert "_as_of_now(" in inspect.getsource(workspace.Workspace.set_window)
    assert "dates_from_now.rewrite(" in inspect.getsource(workspace._as_of_now)
    assert "_as_of_now(" in inspect.getsource(workspace.Workspace.recent_for_checker)


def test_an_old_memory_keeps_its_own_year():
    """**見直しの指摘**：去年の記憶の「12月10日」は、去年の 12 月 10 日（いまから離れているので書き換えない）。"""
    line = "- 2025-12-01 09:00（371 日前） id:5 [会話] 12月10日の試合は残念だった"
    assert rewrite(line, NOW) == line
    recent = "- 2026-12-06 09:00（1 日前） id:6 [会話] 次は12月10日の試合"
    assert rewrite(recent, NOW).endswith("次は3日後の試合（12月10日・木）")


def test_a_relative_word_for_another_day_is_kept():
    """**見直しの指摘**：書いた日から見て、その言葉が日付と同じ日を指すときだけ置き換える。"""
    line = "- 2026-12-04 20:00（3 日前） id:7 [会話] 明日は12/5（土）9時から"
    assert rewrite(line, NOW).endswith("一昨日の9時から（12月5日・土）")
    talk = "- 2026-12-07 08:00（9 時間前） id:8 [会話] 昨日は12/5の話をした"
    assert rewrite(talk, NOW).endswith("昨日は一昨日の話をした（12月5日・土）")


def test_a_score_after_a_date_is_not_joined_as_a_time():
    """**見直しの指摘**：時刻のときだけ「の」でつなぐ。"""
    assert rewrite("12月6日 0対3で負けた", NOW) == "昨日 0対3で負けた（12月6日・日）"


def test_zero_days_turns_it_off():
    assert dates_from_now.rewrite("12月10日", NOW, max_days=0) == "12月10日"
