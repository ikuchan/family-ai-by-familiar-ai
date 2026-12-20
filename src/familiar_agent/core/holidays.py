"""国民の祝日を日付から計算する（候補 2・2026-12-10 本人「候補１も２もやりましょう」・`設計方針_季節の層`）。純関数。

暦や祝日の問いを検索に任せていた。祝日は法律で決まるので、調べずに計算する。いまの法律（2020 年から）の決まりだけを持ち、
過去の特例の年には答えない。春分の日と秋分の日は、国立天文台の計算に基づき前の年の 2 月に官報で決まる。ここでは
近似の式（1980〜2099 年に合う）で出す。内閣府の一覧（2026・2027 年）と全件で照らした（`tests/test_holidays_are_computed.py`）。
使うのは今日と来年だけ。2022 年より前（天皇誕生日の日付やオリンピックの年の特例）と 2100 年より後は合わない。
内閣府の一覧はどちらも「休日」と書くが、ここでは振替休日と国民の休日（祝日に挟まれた日）を分けて名付ける。
"""

from __future__ import annotations

from datetime import date, timedelta

#: 毎年同じ日の祝日。
_FIXED: "tuple[tuple[int, int, str], ...]" = (
    (1, 1, "元日"),
    (2, 11, "建国記念の日"),
    (2, 23, "天皇誕生日"),
    (4, 29, "昭和の日"),
    (5, 3, "憲法記念日"),
    (5, 4, "みどりの日"),
    (5, 5, "こどもの日"),
    (8, 11, "山の日"),
    (11, 3, "文化の日"),
    (11, 23, "勤労感謝の日"),
)
#: 祝日ではない休み（法律の祝日ではないが、休みになる日）。
RESTS = frozenset({"振替休日", "国民の休日"})
#: 第 N 月曜日の祝日（月, N, 名前）。
_MONDAYS: "tuple[tuple[int, int, str], ...]" = (
    (1, 2, "成人の日"),
    (7, 3, "海の日"),
    (9, 3, "敬老の日"),
    (10, 2, "スポーツの日"),
)


def _nth_monday(year: int, month: int, n: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(7 - first.weekday()) % 7 + 7 * (n - 1))


def _equinox(year: int, base: float) -> int:
    """春分・秋分の日の近似（1980〜2099 年）。"""
    return int(base + 0.242194 * (year - 1980) - (year - 1980) // 4)


def holidays(year: int) -> "dict[date, str]":
    """その年の祝日（振替休日と、祝日に挟まれた国民の休日を含む・2022〜2099 年）。"""
    out: dict[date, str] = {date(year, m, d): n for m, d, n in _FIXED}
    out.update({_nth_monday(year, m, k): n for m, k, n in _MONDAYS})
    out[date(year, 3, _equinox(year, 20.8431))] = "春分の日"
    out[date(year, 9, _equinox(year, 23.2488))] = "秋分の日"
    # 祝日に挟まれた平日は休日（国民の休日）。
    for d in sorted(out):
        mid = d + timedelta(days=1)
        if mid not in out and mid + timedelta(days=1) in out and mid.weekday() != 6:
            out[mid] = "国民の休日"
    # 日曜の祝日のあと、最初の祝日でない日が振替休日。
    for d in sorted(out):
        if d.weekday() == 6:
            sub = d + timedelta(days=1)
            while sub in out:
                sub += timedelta(days=1)
            out[sub] = "振替休日"
    return dict(sorted(out.items()))


def holiday_of(day: date) -> str:
    """その日の祝日の名前（祝日でなければ空）。"""
    return holidays(day.year).get(day, "")


def next_holiday(day: date) -> "tuple[date, str]":
    """その日より後の、最初の国民の祝日。振替休日と国民の休日は祝日と呼ばないので選ばない（暦の行の言い方・2026-12-21
    見直しの指摘。5 月 5 日に「次の祝日は5/6（水）振替休日」と言っていた）。"""
    for y in (day.year, day.year + 1):
        for d, n in holidays(y).items():
            if d > day and n not in RESTS:
                return d, n
    raise ValueError("祝日が見つからない")  # 毎年 1 月 1 日があるので来ない
