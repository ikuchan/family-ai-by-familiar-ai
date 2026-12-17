"""期待の基準値（`設計方針_自尊と期待` の決定 141）。

期待は 2 項目：返事の率（直近 14 日の反応のうち返事の割合・有無の側）と、返事の温かさ（同じ 14 日の返事の夜の値〔文ニ〕の
平均・中身の側）。休むが毎晩、今日の基準値を計算して残し、反応ごとに、その反応の日の基準値と比べる。
"""

from __future__ import annotations

import asyncio
import uuid

from familiar_agent.core import expectation as ex
from tests.test_expectation_gaps import _FULL, _add, _agent, _day, _store


# --- 比べ方（DB なし） ---


def test_presence_gap_is_reply_minus_rate():
    base = ex.Expectation(reactions=20, replies=13, warmth_sum=6.0, warmth_n=12)
    assert abs(base.reply_rate - 0.65) < 1e-9
    assert abs(base.warmth - 0.5) < 1e-9
    g = ex.compare(kind="返事なし", ni=0.07, base=base)
    assert abs(g.presence - (-0.65)) < 1e-9 and g.content is None  # 返事が無ければ中身は比べない
    g = ex.compare(kind="返事", ni=0.9, base=base)
    assert abs(g.presence - 0.35) < 1e-9 and abs(g.content - 0.4) < 1e-9


def test_a_short_baseline_is_not_compared():
    """**反証の側**：反応 20 件・夜の値のある返事 10 件に満たない項目は比べない。"""
    base = ex.Expectation(reactions=19, replies=19, warmth_sum=4.5, warmth_n=9)
    assert base.reply_rate is None and base.warmth is None
    g = ex.compare(kind="返事", ni=0.9, base=base)
    assert g.presence is None and g.content is None


def test_a_reply_without_a_night_value_has_no_content_gap():
    base = ex.Expectation(reactions=20, replies=13, warmth_sum=6.0, warmth_n=12)
    assert ex.compare(kind="返事", ni=None, base=base).content is None


# --- 表から数える ---


def _night(s, sid, ni, *, at=None):
    """夜の値を書く。`at` を渡せば、その時刻に測ったことにする（既定はいま）。"""
    s.set_night(sid, num=10.0, den=20, night={"ni": ni, "ho": 0.5, "he": 0.5})
    if at is not None:
        from familiar_agent.db import get_db

        conn = get_db().conn()
        with conn.cursor() as cur:
            cur.execute("UPDATE expectation_gaps SET night_at = %s WHERE said_id = %s", (at, sid))
        conn.commit()


def test_the_baseline_counts_the_14_days_before_the_day():
    s = _store()
    tag = str(uuid.uuid4())  # ほかの試験の行と混ざらないよう、遠い日で組む
    base_day = 900 + (uuid.UUID(tag).int % 200) * 20
    for i in range(12):
        sid = _add(s, judged=0.8, at=_day(base_day + 1 + i % 13))
        _night(s, sid, 0.6, at=_day(base_day + 1))
    for i in range(8):
        _add(s, judged=0.1, at=_day(base_day + 1 + i % 13), kind="返事なし")
    _add(s, judged=0.8, at=_day(base_day))  # その日の行は数えない
    _add(s, judged=0.8, at=_day(base_day + 15))  # 15 日前は数えない
    got = s.expectation(_day(base_day), days=14)
    assert (got.reactions, got.replies, got.warmth_n) == (20, 12, 12)
    assert abs(got.reply_rate - 0.6) < 1e-6 and abs(got.warmth - 0.6) < 1e-6


# --- 休むで毎晩 ---


def test_the_rest_keeps_todays_baseline(monkeypatch):
    from familiar_agent.loop import rest_gaps

    kept = {}
    monkeypatch.setattr(rest_gaps, "_save_baseline", lambda base: kept.setdefault("base", base))
    s = _store()
    asyncio.run(rest_gaps.measure_gaps(_agent(_FULL), store=s, only=[]))
    assert isinstance(kept["base"], ex.Expectation)


def test_the_rest_compares_each_measured_row_with_its_days_baseline(monkeypatch, caplog):
    import logging

    from familiar_agent.loop import rest_gaps

    monkeypatch.setattr(rest_gaps, "_save_baseline", lambda base: None)
    s = _store()
    for i in range(20):
        sid = _add(s, judged=0.9, at=_day(2 + i % 13))
        _night(s, sid, 0.5, at=_day(2))
    sid = _add(s, judged=0.1, at=_day(1), kind="返事なし")
    with caplog.at_level(logging.INFO, logger="familiar_agent.loop.rest_gaps"):
        asyncio.run(rest_gaps.measure_gaps(_agent(_FULL), store=s, only=[sid]))
    line = next(r.getMessage() for r in caplog.records if "期待の基準値と比べた" in r.getMessage())
    assert "有無 1 件" in line  # 返事なしの 1 件を、返事の率と比べた


def test_the_baseline_is_kept_even_when_jev_is_unavailable(monkeypatch):
    """**反証の側**：基準値は件数と和だけで作るので、Jev が使えない晩も残す。"""
    from familiar_agent.loop import rest_gaps

    kept = {}
    monkeypatch.setattr(rest_gaps, "_save_baseline", lambda base: kept.setdefault("base", base))
    agent = _agent(_FULL)
    agent._jev.available = False
    asyncio.run(rest_gaps.measure_gaps(agent, store=_store(), only=[]))
    assert "base" in kept


def test_night_values_written_later_do_not_change_a_past_baseline():
    """**反証の側**：その日のあとに書かれた夜の値は、その日の基準値に入れない（Jev が止まって測るのが遅れても、何日あとに
    数えても同じ値になる・見直しの指摘）。"""
    s = _store()
    tag = str(uuid.uuid4())
    base_day = 5000 + (uuid.UUID(tag).int % 200) * 20
    for i in range(12):
        sid = _add(s, judged=0.8, at=_day(base_day + 1 + i % 13))
        _night(s, sid, 0.6, at=_day(base_day - 3))  # その日より 3 日あとに測った
    assert s.expectation(_day(base_day), days=14).warmth_n == 0


def test_a_failed_baseline_read_does_not_stop_the_pass(monkeypatch):
    """**反証の側**：反応ごとの基準値を読み損ねても、今日の基準値は残す。読み損ねた行は閉じずに、その回をやめ、次の回で
    測る（閉じると自尊に数えられないまま残る・決定 153 とコード規約の待ちの列の終わりの形）。"""
    from familiar_agent.loop import rest_gaps

    kept = {}
    monkeypatch.setattr(rest_gaps, "_save_baseline", lambda base: kept.setdefault("base", base))
    s = _store()
    for i in range(20):
        _add(s, judged=0.9, at=_day(2 + i % 13))
    a = _add(s, judged=0.1, at=_day(1), kind="返事なし")
    b = _add(s, judged=0.1, at=_day(1), kind="返事なし")
    real = s.expectation
    calls = {"n": 0}

    def flaky(at, *, days):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("一時的な失敗")
        return real(at, days=days)

    monkeypatch.setattr(s, "expectation", flaky)
    r = asyncio.run(rest_gaps.measure_gaps(_agent(_FULL), store=s, only=[a, b]))
    assert (r.measured, r.failed) == (0, 1)
    assert "base" in kept
    r = asyncio.run(rest_gaps.measure_gaps(_agent(_FULL), store=s, only=[a, b]))
    assert r.measured == 2


def test_satisfaction_counts_as_going_well():
    """満足は返事と同じ「うまくいった」（決定 150）。中身の差は返事だけ。"""
    base = ex.Expectation(reactions=20, replies=13, warmth_sum=6.0, warmth_n=12)
    g = ex.compare(kind="満足", ni=0.9, base=base)
    assert abs(g.presence - 0.35) < 1e-9 and g.content is None


def test_the_baseline_counts_satisfaction_as_a_reply():
    s = _store()
    tag = str(uuid.uuid4())
    base_day = 900 + (uuid.UUID(tag).int % 200) * 20
    for i in range(10):
        _add(s, judged=0.8, at=_day(base_day + 1 + i % 13))
    for i in range(6):
        _add(s, judged=None, at=_day(base_day + 1 + i % 13), kind="満足")
    for i in range(4):
        _add(s, judged=0.1, at=_day(base_day + 1 + i % 13), kind="返事なし")
    got = s.expectation(_day(base_day), days=14)
    assert (got.reactions, got.replies) == (20, 16)
