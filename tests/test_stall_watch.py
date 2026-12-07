"""主のスレッドが止まったら、止まっている場所を 1 回だけ残す（環-be・2026-12-07）。

起動直後の止まりのうち、見えのエンコーダの待ちで説明できない 10〜17 秒の回（12/05 11:27 など）は、ログの時刻だけでは
原因を決められなかった。止まっている最中に、主のスレッドがいるコードの場所（ファイル・行・関数の名前だけ・家族の言葉は
入らない）を読めば分かる。
"""

from __future__ import annotations

import threading
import time

from familiar_agent.core.stall_watch import StallWatch


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def _stuck_somewhere(entered: threading.Event, release: threading.Event) -> None:
    entered.set()
    release.wait(2.0)


def _watch_a_stuck_thread():
    entered, release = threading.Event(), threading.Event()
    t = threading.Thread(target=_stuck_somewhere, args=(entered, release), daemon=True)
    t.start()
    assert entered.wait(1.0)
    clock = _Clock()
    watch = StallWatch(thread_id=t.ident, threshold_sec=5.0, clock=clock)
    watch.beat()
    return watch, clock, release, t


def test_a_stall_names_where_the_thread_is():
    watch, clock, release, t = _watch_a_stuck_thread()
    try:
        clock.now += 6.0
        where = watch.check()
        assert where is not None and "_stuck_somewhere" in where
    finally:
        release.set()
        t.join(1.0)


def test_a_short_pause_and_a_second_look_say_nothing():
    """**反証の側**：境目に届かない間は何も言わない。同じ止まりは 1 回だけ。打ち直したら、次の止まりはまた言う。"""
    watch, clock, release, t = _watch_a_stuck_thread()
    try:
        clock.now += 4.0
        assert watch.check() is None
        clock.now += 2.0
        assert watch.check() is not None
        clock.now += 3.0
        assert watch.check() is None
        watch.beat()
        clock.now += 6.0
        assert watch.check() is not None
    finally:
        release.set()
        t.join(1.0)


# --- 止まりのあいだの全スレッドの場所（環-be の続き・2026-12-07）---
# 起動直後の 12〜18 秒の止まりでは、見張りのスレッド自身も動けず、解けてから場所を読んでいた（主のスレッドの場所は
# 「qasync run_forever」になる）。`faulthandler` の時計は Python の錠を取らずに書き出すので、止まりの最中の全スレッドの
# 場所が残る。打つたびに時計を掛け直し、打たれないまま `dump_after_sec` 秒たてば書き出す。


def _dump_watch(tmp_path, after: float):
    path = tmp_path / "stall_dumps.log"
    w = StallWatch(thread_id=None, dump_path=path, dump_after_sec=after)
    w.arm()
    return w, path


def test_a_stall_writes_every_threads_place(tmp_path):
    w, path = _dump_watch(tmp_path, 0.2)
    try:
        time.sleep(0.8)  # 打たない（止まっている）
        assert w.dumped()  # 解けたら、書き出したことを 1 回言える
        assert not w.dumped()
    finally:
        w.stop()
    text = path.read_text(encoding="utf-8")
    assert "most recent call first" in text and "test_stall_watch.py" in text


def test_beating_keeps_the_dump_from_firing_and_an_empty_file_is_removed(tmp_path):
    """**反証の側**：打ち続けていれば書き出さない。書き出しが空なら、止めるときにファイルを消す。"""
    w, path = _dump_watch(tmp_path, 1.5)
    try:
        for _ in range(
            40
        ):  # 合わせて 2 秒（時計の 1.5 秒を越える）。1 回の遅れが 1.4 秒までなら揺れない
            time.sleep(0.05)
            w.beat()
        assert not w.dumped()
    finally:
        w.stop()
    assert not path.exists()


def test_arming_twice_keeps_one_file(tmp_path):
    """**見直しの指摘**：2 回掛けても、2 つ目のファイルを開かない。"""
    w, path = _dump_watch(tmp_path, 5.0)
    try:
        first = w._dump_file
        w.arm()
        assert w._dump_file is first
    finally:
        w.stop()
