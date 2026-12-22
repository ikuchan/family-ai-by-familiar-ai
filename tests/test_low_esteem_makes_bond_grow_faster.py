"""自尊が低いほど BOND は速く溜まる（`設計方針_自尊と期待` 決定 18・159、2026-12-22 本人「強いで」）。

言い出すところでのためらい（決定 61・123）は調停の側にあり、ここでは溜まる速さだけを見る。
時間は、ふつうの気分で、誰かが映っている時間で数える。
"""

from __future__ import annotations

import asyncio

import pytest

from familiar_agent.config import DriveConfig
from familiar_agent.core.drive_dynamics import accumulate, g_d
from familiar_agent.drive_register import AiDrivers
from familiar_agent.mood_register import REST_PAD

CFG = DriveConfig()


def _hours(esteem: float | None) -> float:
    gain = g_d(REST_PAD, CFG, esteem=esteem).bond
    return CFG.theta_fire / (CFG.rate * CFG.learn * gain) / 3600


@pytest.mark.parametrize(
    ("esteem", "hours"), [(0.85, 11.1), (0.7, 6.0), (0.5, 3.3), (0.3, 1.8), (0.2, 1.3)]
)
def test_the_times_shown_to_the_family(esteem, hours):
    assert _hours(esteem) == pytest.approx(hours, abs=0.1)


def test_without_esteem_it_is_the_calm_six_hours():
    assert _hours(None) == pytest.approx(6.0, abs=0.1)


def test_it_stops_getting_faster_below_the_range_shown():
    assert _hours(0.0) == pytest.approx(_hours(0.2))


def test_only_bond_moves():
    low, high = g_d(REST_PAD, CFG, esteem=0.3), g_d(REST_PAD, CFG, esteem=0.85)
    assert low.bond > high.bond
    assert (low.seeking, low.safety, low.rest) == (high.seeking, high.safety, high.rest)


def test_it_reaches_the_drive_only_while_someone_is_here():
    def bond(esteem: float, occupied: bool) -> float:
        start = AiDrivers(bond=0.5)
        return accumulate(start, REST_PAD, dt=600.0, cfg=CFG, occupied=occupied, esteem=esteem).bond

    assert bond(0.3, True) > bond(0.85, True) > 0.5
    assert bond(0.3, False) < 0.5


def test_the_tick_passes_the_current_esteem(monkeypatch):
    """T の 1 tick が、いまの自尊を読んで溜める計算へ渡す（係数だけあって届かない、を防ぐ）。"""
    from contextlib import nullcontext
    from types import SimpleNamespace

    from familiar_agent import db
    from familiar_agent.core.solitude import Solitude
    from familiar_agent.loop import tonic

    fake = SimpleNamespace(lock=nullcontext(), conn=lambda: SimpleNamespace(commit=lambda: None))
    monkeypatch.setattr(db, "get_db", lambda: fake)
    monkeypatch.setattr(tonic, "load_current_mood", lambda: REST_PAD)
    monkeypatch.setattr(tonic, "effective_drive_cfg", lambda cfg: cfg)
    monkeypatch.setattr(tonic, "load_drives", lambda conn: AiDrivers())
    monkeypatch.setattr(tonic, "load_solitude", lambda conn: Solitude())
    monkeypatch.setattr(tonic, "save_drives", lambda conn, d: None)
    monkeypatch.setattr(tonic, "save_solitude", lambda conn, s: None)

    def tick(value: float) -> float:
        monkeypatch.setattr(tonic, "load_current_esteem", lambda: value, raising=False)
        return asyncio.run(tonic.step_drives(60.0))[1].bond

    assert tick(0.3) > tick(0.85) > 0.0


def test_a_broken_esteem_warns_once_not_every_tick(monkeypatch, caplog):
    """T は 0.5 秒ごとに読む。読めないあいだ毎回警告すると、ログが埋まる。直ってまた壊れたら、もう一度警告する。"""
    from familiar_agent import db, mood_register
    from familiar_agent.core.expectation import ESTEEM_TOP

    rows = {"value": None}

    def get_db():
        if rows["value"] is None:
            raise RuntimeError("読めない")
        return _FakeDb(rows["value"])

    monkeypatch.setattr(db, "get_db", get_db)
    monkeypatch.setattr(mood_register, "_esteem_unreadable", False, raising=False)

    def warnings() -> int:
        return sum(r.levelname == "WARNING" for r in caplog.records)

    assert [mood_register.load_current_esteem() for _ in range(3)] == [ESTEEM_TOP] * 3
    assert warnings() == 1
    rows["value"] = '{"value": 0.4}'
    assert mood_register.load_current_esteem() == 0.4
    rows["value"] = None
    mood_register.load_current_esteem()
    assert warnings() == 2


class _FakeDb:
    def __init__(self, raw: str) -> None:
        from contextlib import nullcontext

        self.lock = nullcontext()
        self._raw = raw

    def conn(self):
        return self

    def cursor(self):
        from contextlib import nullcontext

        return nullcontext(self)

    def execute(self, *_args) -> None:
        pass

    def fetchone(self):
        return (self._raw,)
