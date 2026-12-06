"""画面の状態の欄は、共有の DB の錠を主のスレッドで待たない（環-be・2026-12-07）。

起動から 3 分後の 07:30:21〜33 に、ループが 12 秒止まった。足した見張りが残した場所は、状態の欄の作り直し（2 秒ごと）→
タイマーの表示（`TimerTool.frame`）→ 共有の DB の錠だった。qasync では主のスレッドがイベントループなので、裏のスレッドが
錠を長く持つと、声も含めてループごと止まる。錠が空いていなければ、その回は作り直さずに前の表示のままにする。
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

from familiar_agent.db import get_db
from familiar_agent.gui import PresencePanel


class _Label:
    def __init__(self) -> None:
        self.text = "前の表示"

    def setText(self, text: str) -> None:  # noqa: N802 Qt の名前に合わせる
        self.text = text


def _panel(read_timer):
    panel = PresencePanel.__new__(PresencePanel)
    pmm = SimpleNamespace(speaker_status=lambda: {}, presence_status=lambda: {})
    panel._get_pmm = lambda: pmm
    panel._fallback = "（不明）"
    for name in ("_speaker_lbl", "_present_lbl", "_timer_lbl", "_sensor_lbl"):
        setattr(panel, name, _Label())
    panel._timer_rows = read_timer  # type: ignore[method-assign]
    panel._sensor_rows = lambda: ["センサ"]  # type: ignore[method-assign]
    return panel


def _held_elsewhere():
    """別のスレッドが共有の DB の錠を持ったままにする（裏の長い DB の仕事）。"""
    got, release = threading.Event(), threading.Event()

    def hold():
        with get_db().lock:
            got.set()
            release.wait(2.0)

    t = threading.Thread(target=hold, daemon=True)
    t.start()
    assert got.wait(1.0)
    return release, t


def test_a_busy_db_leaves_the_panel_as_it_was_without_waiting():
    def read_timer():
        with get_db().lock:  # 本物のタイマーの表示と同じく、DB の錠の中で読む
            return ["タイマー"]

    panel = _panel(read_timer)
    release, t = _held_elsewhere()
    try:
        started = time.monotonic()
        panel._refresh()
        assert time.monotonic() - started < 0.5  # 錠が空くのを待たない
        assert panel._timer_lbl.text == "前の表示"
        assert panel._sensor_lbl.text == "センサ"  # DB を読まない行は、混んでいても作り直す
    finally:
        release.set()
        t.join(1.0)


def test_a_free_db_refreshes_as_before():
    """**反証の側**：錠が空いていれば、いままでどおり作り直す（読む中で同じ錠を入れ子で取っても固まらない）。"""

    def read_timer():
        with get_db().lock:
            return ["タイマー"]

    panel = _panel(read_timer)
    panel._refresh()
    assert panel._timer_lbl.text == "タイマー"
    assert panel._sensor_lbl.text == "センサ"


def test_the_mood_and_drive_panels_do_not_wait_either(monkeypatch):
    """**見直しの指摘**：気分の欄と欲求の欄も、2 秒ごとに主のスレッドで DB を読む。錠が空いていなければ待たない。"""
    from familiar_agent import drive_register, mood_register
    from familiar_agent.gui import DrivePanel, MoodPanel

    def slow_read():
        with get_db().lock:
            raise AssertionError("錠が空いていないのに読みに行った")

    monkeypatch.setattr(mood_register, "load_current_mood", slow_read)
    monkeypatch.setattr(drive_register, "load_current_drives", slow_read)
    mood = MoodPanel.__new__(MoodPanel)
    mood._label, mood._bars = _Label(), {}
    drive = DrivePanel.__new__(DrivePanel)
    drive._bars = {}
    release, t = _held_elsewhere()
    try:
        started = time.monotonic()
        mood._refresh()
        drive._refresh()
        assert time.monotonic() - started < 0.5
        assert mood._label.text == "前の表示"
    finally:
        release.set()
        t.join(1.0)
