"""気分のふだんの幅（記-al 決定 128〜130、133）。

主LLM へは、気分の数字と、家のふだんの幅を見せる。ふだんの幅は、計測ログの 1 週間ぶんの気分の行から、軸ごとに
上下 1 割を除いた範囲（p10〜p90）で、REST が晩に測り直す。測れないとき（行が少ない、幅がほぼ 0）は、最後に
測れた幅を使い続ける。一度も測れていないうちは、入れる時点で家で測った幅を使う。
"""

from __future__ import annotations

import asyncio
import os
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import psycopg2

from familiar_agent import mood_register
from familiar_agent.core import inner_state
from familiar_agent.core.inner_state import UsualRange
from familiar_agent.core.measure import Row
from familiar_agent.loop import rest_settings


def _db_conn():
    conn = psycopg2.connect(os.environ["DATABASE_URL"])
    conn.autocommit = True
    return conn


def _mood_rows(n: int, *, flat: bool = False) -> list[Row]:
    rows = []
    for i in range(n):
        k = 0 if flat else i % 11  # 0〜10 を繰り返す（p10 は 1、p90 は 9 の値）
        rows.append(
            Row(
                when=datetime(2026, 12, 10, 12, 0) + timedelta(minutes=i),
                kind="気分",
                fields={
                    "P": f"{0.05 + 0.01 * k:.2f}",
                    "Pn": f"{0.05 + 0.01 * k:.2f}",
                    "A": f"{0.45 + 0.01 * k:.2f}",
                    "Dom": f"{0.40 + 0.02 * k:.2f}",
                },
            )
        )
    return rows


_LAST = UsualRange(p=(0.07, 0.19), pn=(0.05, 0.12), a=(0.48, 0.58), dom=(0.44, 0.60))


def test_the_usual_range_is_the_middle_eight_tenths_of_each_axis():
    got = inner_state.measure_usual(_mood_rows(44), _LAST)
    assert got == UsualRange(
        p=(0.06, 0.14), pn=(0.06, 0.14), a=(0.46, 0.54), dom=(0.42, 0.58), quiet_dom=0.40
    )


def test_the_quiet_line_is_the_lowest_five_hundredths_of_dom():
    """沈んで黙る境目は、掌握の下側 5％点（p05）で、晩ごとに測り直す（2026-12-20 本人「毎晩調節できますか？90％タイル。
    片側五％にしきいちを」）。**反証の側**：ふだんの幅の下（p10）とは別の値になる。"""
    rows = _mood_rows(40)
    for i, r in enumerate(rows):
        r.fields["Dom"] = f"{0.30 + 0.01 * i:.2f}"
    got = inner_state.measure_usual(rows, _LAST)
    assert got.quiet_dom == 0.32
    assert got.dom[0] == 0.34


def test_the_quiet_line_is_measured_over_four_weeks():
    """線は 4 週間ぶんの行から測る（2026-12-20 本人「直近1週間だけ見るのは短くないですか??」に「4 週間」）。1 週間の 22 行では
    5％点がほぼ最小値になる。ふだんの幅は 1 週間のまま（決定 130）。**反証の側**：線は 1 週間の行からは測らない。"""
    week = _mood_rows(44)  # 掌握 0.40〜0.60
    month = _mood_rows(40)
    for i, r in enumerate(month):
        r.fields["Dom"] = f"{0.30 + 0.01 * i:.2f}"
    got = inner_state.measure_usual(week, _LAST, line_rows=week + month)
    assert got.dom == (0.42, 0.58)  # 幅は 1 週間から
    assert got.quiet_dom == 0.34  # 線は 4 週間（84 行）の p05


def test_rest_reads_four_weeks_for_the_line(monkeypatch):
    asked: list = []
    monkeypatch.setattr(
        rest_settings, "refresh_usual_range", lambda week, month: asked.append((week, month))
    )
    monkeypatch.setattr(rest_settings.measure, "read_rows", lambda: [])
    monkeypatch.setattr(rest_settings.measure, "rotate", lambda: None)
    spans: list = []
    monkeypatch.setattr(
        rest_settings.measure,
        "read_rows_since",
        lambda when, base_dir=None: spans.append(datetime.now() - when) or [],
    )
    monkeypatch.setattr(rest_settings, "adjust_timeout", AsyncMock(return_value=[]))
    agent = MagicMock()
    agent.config.prompt_cache_write_ratio = 1.25
    agent.config.prompt_cache_read_ratio = 0.1
    asyncio.run(rest_settings.adjust_settings(agent))
    assert asked and any(abs(s.days - 28) <= 1 for s in spans)


def test_the_quiet_line_survives_an_old_saved_range():
    """**反証の側**：境目を持たない前の形（12/20 より前に置いた行）も読め、初めの境目を使う。"""
    old = {"p": [0.07, 0.16], "pn": [0.06, 0.12], "a": [0.5, 0.56], "dom": [0.45, 0.58]}
    assert UsualRange.from_json_dict(old).quiet_dom == UsualRange().quiet_dom
    assert UsualRange.from_json_dict(_LAST.to_json_dict()) == _LAST


def test_too_few_rows_cannot_be_measured():
    # 1 週間に 20 行に届かなければ測れない（仮の値・決定 133）。いまの家は 1 週間で 48 行。
    assert inner_state.measure_usual(_mood_rows(inner_state.USUAL_MIN_ROWS - 1), _LAST) is None
    assert inner_state.measure_usual(_mood_rows(inner_state.USUAL_MIN_ROWS), _LAST) is not None


def test_a_flat_axis_keeps_its_last_range_and_the_others_are_measured():
    # 幅が 0.01 に届かない軸（その週ほとんど動かなかった軸）だけ、最後に測れた幅のまま。ほかの軸は測り直す
    # （高ぶりは 0.50 に積み上がりやすい・1 軸のせいで 4 軸とも止まらないように）。
    rows = _mood_rows(44)
    for r in rows:
        r.fields["A"] = "0.50"
    got = inner_state.measure_usual(rows, _LAST)
    assert got == UsualRange(
        p=(0.06, 0.14), pn=(0.06, 0.14), a=_LAST.a, dom=(0.42, 0.58), quiet_dom=0.40
    )
    # 掌握が動かなかった週は、境目も最後に測れた値のまま。
    assert inner_state.measure_usual(_mood_rows(40, flat=True), _LAST) == _LAST


def test_other_rows_do_not_count():
    rows = (
        _mood_rows(inner_state.USUAL_MIN_ROWS - 1)
        + [Row(when=datetime(2026, 12, 10), kind="欲求", fields={"BOND": "0.5"})] * 5
    )
    assert inner_state.measure_usual(rows, _LAST) is None


def test_the_first_range_is_the_one_measured_at_home():
    # 一度も測れていないうちは、入れる時点で家の 1 週間ぶん（48 行）から測った幅（決定 133）。
    assert UsualRange() == UsualRange(
        p=(0.08, 0.17), pn=(0.06, 0.11), a=(0.50, 0.57), dom=(0.45, 0.58), quiet_dom=0.45
    )


def _run_rest(monkeypatch, week: list[Row]) -> None:
    monkeypatch.setattr(rest_settings.measure, "read_rows", lambda: [])
    monkeypatch.setattr(rest_settings.measure, "rotate", lambda: None)
    monkeypatch.setattr(rest_settings.measure, "read_rows_since", lambda when, base_dir=None: week)
    monkeypatch.setattr(rest_settings, "adjust_timeout", AsyncMock(return_value=[]))
    agent = MagicMock()
    agent.config.prompt_cache_write_ratio = 1.25
    agent.config.prompt_cache_read_ratio = 0.1
    asyncio.run(rest_settings.adjust_settings(agent))


def test_the_range_is_kept_in_agent_state_and_rest_measures_it_again(monkeypatch):
    # agent_state の同じ行を読み書きするので、1 つの試験で順に確かめる（並べて走らせると互いに消し合う）。
    conn = _db_conn()
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM agent_state WHERE state_key = %s", (mood_register.USUAL_RANGE_KEY,)
        )
    # 一度も測れていなければ、初めの幅。
    assert mood_register.load_usual_range(conn) == UsualRange()
    # REST が 1 週間ぶんから測り直して置く。
    _run_rest(monkeypatch, _mood_rows(44))
    measured = UsualRange(
        p=(0.06, 0.14), pn=(0.06, 0.14), a=(0.46, 0.54), dom=(0.42, 0.58), quiet_dom=0.40
    )
    assert mood_register.load_usual_range(conn) == measured
    # 測れない晩（行が少ない）は置き直さず、最後に測れた幅が残る。
    _run_rest(monkeypatch, _mood_rows(5))
    assert mood_register.load_usual_range(conn) == measured
    # 置いた幅は、そのまま読み戻せる。
    other = UsualRange(
        p=(0.07, 0.19), pn=(0.05, 0.12), a=(0.48, 0.58), dom=(0.44, 0.60), quiet_dom=0.41
    )
    mood_register.save_usual_range(conn, other)
    assert mood_register.load_usual_range(conn) == other
    conn.close()


def test_a_failed_read_falls_back_to_the_first_range(monkeypatch):
    # 読み損ねても気分の 1 行を落とさない（落とすと文G も消える）。初めの幅で続ける。
    def broken():
        raise RuntimeError("DB に届かない")

    monkeypatch.setattr("familiar_agent.db.get_db", broken)
    assert mood_register.load_current_usual_range() == UsualRange()


def test_values_that_are_not_numbers_are_skipped():
    """数でない値（nan・inf）は数えない（出-es 第 12 段・見直しの指摘 57）。

    `float("nan")` は読めてしまうので、混ざると幅と黙る線が nan になり、比べるといつも偽で、沈んでも黙らなかった。
    """
    rows = _mood_rows(44)
    clean = inner_state.measure_usual(rows, _LAST)
    for r in rows[:3]:
        r.fields.update({"P": "nan", "Pn": "inf", "A": "-inf", "Dom": "nan"})
    got = inner_state.measure_usual(rows + _mood_rows(3), _LAST)
    assert got == clean
