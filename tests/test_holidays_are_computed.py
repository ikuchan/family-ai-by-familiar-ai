"""祝日を日付から計算する（候補 2・2026-12-10 本人「候補１も２もやりましょう」）。

暦や祝日の問いを検索に任せていた。暦の行（`[いまの季節とまわり]`）に、今日の祝日と次の祝日を足す。
正しさは、内閣府の「国民の祝日」の一覧（2026・2027 年・2026-12-10 に取得）と全件で照らす。
"""

from __future__ import annotations

from datetime import date

from familiar_agent.core import holidays as hd

OFFICIAL = {
    date(2026, 1, 1): "元日",
    date(2026, 1, 12): "成人の日",
    date(2026, 2, 11): "建国記念の日",
    date(2026, 2, 23): "天皇誕生日",
    date(2026, 3, 20): "春分の日",
    date(2026, 4, 29): "昭和の日",
    date(2026, 5, 3): "憲法記念日",
    date(2026, 5, 4): "みどりの日",
    date(2026, 5, 5): "こどもの日",
    date(2026, 5, 6): "休日",
    date(2026, 7, 20): "海の日",
    date(2026, 8, 11): "山の日",
    date(2026, 9, 21): "敬老の日",
    date(2026, 9, 22): "休日",
    date(2026, 9, 23): "秋分の日",
    date(2026, 10, 12): "スポーツの日",
    date(2026, 11, 3): "文化の日",
    date(2026, 11, 23): "勤労感謝の日",
    date(2027, 1, 1): "元日",
    date(2027, 1, 11): "成人の日",
    date(2027, 2, 11): "建国記念の日",
    date(2027, 2, 23): "天皇誕生日",
    date(2027, 3, 21): "春分の日",
    date(2027, 3, 22): "休日",
    date(2027, 4, 29): "昭和の日",
    date(2027, 5, 3): "憲法記念日",
    date(2027, 5, 4): "みどりの日",
    date(2027, 5, 5): "こどもの日",
    date(2027, 7, 19): "海の日",
    date(2027, 8, 11): "山の日",
    date(2027, 9, 20): "敬老の日",
    date(2027, 9, 23): "秋分の日",
    date(2027, 10, 11): "スポーツの日",
    date(2027, 11, 3): "文化の日",
    date(2027, 11, 23): "勤労感謝の日",
}


def test_every_holiday_of_two_years_matches_the_official_list():
    """振替休日（2026-05-06）と、祝日に挟まれた休日（2026-09-22）を含む。"""
    got = {**hd.holidays(2026), **hd.holidays(2027)}
    # 内閣府の一覧は振替休日も国民の休日も「休日」と書く
    assert {d: ("休日" if n in hd.RESTS else n) for d, n in got.items()} == OFFICIAL
    assert got[date(2026, 5, 6)] == "振替休日" and got[date(2026, 9, 22)] == "国民の休日"


def test_the_calendar_line_says_today_and_the_next_holiday():
    from familiar_agent.core.season_env import calendar_line

    assert "次の祝日は1/1（金）元日" in calendar_line(date(2026, 12, 10))
    line = calendar_line(date(2026, 11, 3))
    assert "今日は祝日（文化の日）" in line and "次の祝日は11/23（月）勤労感謝の日" in line
    # 振替休日は祝日と呼ばない
    assert "今日は休日（振替休日）" in calendar_line(date(2026, 5, 6))
    # **反証の側**：祝日でない日に「今日は祝日」と言わない
    assert "今日は祝日" not in calendar_line(date(2026, 12, 10))
