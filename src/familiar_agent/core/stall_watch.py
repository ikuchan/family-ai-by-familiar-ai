"""主のスレッドが止まったら、止まっている場所を 1 回だけログに残す（環-be・2026-12-07）。

GUI の時計（1 秒ごと）は、主のスレッドが止まっていたことを、止まりが解けてから「何秒止まった」としか言えない。
起動直後の 10〜17 秒の止まりの一部は、ログの時刻だけでは原因を決められなかった。止まっている最中に別のスレッドから
主のスレッドの呼び出しの積み重ね（`sys._current_frames`）を読み、いる場所を残す。

残すのはファイル・行・関数の名前だけで、変数の中身は読まない（家族の言葉はログに入らない）。
"""

from __future__ import annotations

import logging
import sys
import threading
import time
import traceback
from typing import Callable

logger = logging.getLogger(__name__)

#: 残す呼び出しの深さ（内側から）。
_FRAMES = 12


class StallWatch:
    """`beat()` が `threshold_sec` 秒打たれなければ、`thread_id` のスレッドのいる場所を返す（`check`）。

    同じ止まりで言うのは 1 回だけ。`start()` は 1 秒ごとに `check` する見張りのスレッドを立てる。
    """

    def __init__(
        self,
        *,
        thread_id: "int | None",
        threshold_sec: float = 5.0,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._thread_id = thread_id
        self._threshold = threshold_sec
        self._clock = clock
        self._last = clock()
        self._told = False
        self._stop = threading.Event()

    def beat(self) -> None:
        """主のスレッドが回っている印。"""
        self._last = self._clock()
        self._told = False

    def check(self) -> "str | None":
        """止まっていれば、いる場所（内側が最後）を返す。言うのは止まり 1 回につき 1 回。"""
        last = self._last
        if self._told or self._clock() - last < self._threshold:
            return None
        frame = sys._current_frames().get(self._thread_id or -1)
        if frame is None:
            return None
        # 内側から `_FRAMES` 段だけ。ソースの行は読まない（止まっている最中にファイルを開かない）。
        stack = traceback.StackSummary.extract(
            traceback.walk_stack(frame), limit=_FRAMES, lookup_lines=False
        )
        if self._last != last:
            return (
                None  # 読んでいるあいだに解けた（解けたあとの場所を、止まりの場所として残さない）
            )
        self._told = True
        return " ← ".join(f"{_short(f.filename)}:{f.lineno} {f.name}" for f in stack)

    def start(self, interval_sec: float = 1.0) -> None:
        def run() -> None:
            while not self._stop.wait(interval_sec):
                where = self.check()
                if where:
                    logger.warning(
                        "主のスレッドが %.0f 秒止まっている：%s", self._clock() - self._last, where
                    )

        threading.Thread(target=run, daemon=True, name="stall-watch").start()

    def stop(self) -> None:
        self._stop.set()


def _short(path: str) -> str:
    """ログを短くするため、`site-packages/` か `familiar_agent/` より前を落とす。"""
    for mark in ("site-packages/", "familiar_agent/"):
        at = path.find(mark)
        if at >= 0:
            return path[at + len(mark) :] if mark == "site-packages/" else path[at:]
    return path.rsplit("/", 1)[-1]
