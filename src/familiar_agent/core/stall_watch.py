"""主のスレッドが止まったら、止まっている場所を 1 回だけログに残す（環-be・2026-12-07）。

GUI の時計（1 秒ごと）は、主のスレッドが止まっていたことを、止まりが解けてから「何秒止まった」としか言えない。
起動直後の 10〜17 秒の止まりの一部は、ログの時刻だけでは原因を決められなかった。止まっている最中に別のスレッドから
主のスレッドの呼び出しの積み重ね（`sys._current_frames`）を読み、いる場所を残す。

残すのはファイル・行・関数の名前だけで、変数の中身は読まない（家族の言葉はログに入らない）。

**全スレッドの書き出し**（環-be の続き）：起動直後の 12〜18 秒の止まりでは、見張りのスレッド自身も動けず、解けてから
場所を読んでいた（主のスレッドの場所は「qasync run_forever」）。`dump_path` を渡すと、`faulthandler` の時計を
`dump_after_sec` 秒で掛け、打つたびに掛け直す。この時計は Python の錠を取らずに、止まりの最中の全スレッドの場所
（ファイル・行・関数の名前）をそのファイルへ書き出す。**この時計はプロセスに 1 つしかない**ので、書き出す見張りは
1 つだけにする（GUI が持つ）。止めるときに書き出しが空なら、ファイルを消す。
"""

from __future__ import annotations

import faulthandler
import os
from pathlib import Path

import logging
import sys
import threading
import time
import traceback
from typing import Any, Callable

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
        dump_path: "Path | None" = None,
        dump_after_sec: float = 8.0,
    ) -> None:
        self._thread_id = thread_id
        self._dump_path = dump_path
        self._dump_after = dump_after_sec
        self._dump_file: "Any" = None
        self._dump_size = 0
        self._threshold = threshold_sec
        self._clock = clock
        self._last = clock()
        self._told = False
        self._stop = threading.Event()

    def beat(self) -> None:
        """主のスレッドが回っている印。全スレッドの書き出しの時計も掛け直す。"""
        self._last = self._clock()
        self._told = False
        if self._dump_file is not None:
            # 掛け直しの取り消しは、書いている最中の書き出しを待つ。そのあとで大きさを見る（1 つの止まりで 2 回言わない）。
            self._rearm()
            if self.dumped():
                logger.warning("止まりのあいだの全スレッドの場所を書き出した：%s", self._dump_path)

    def arm(self) -> None:
        """全スレッドの書き出しの時計を掛ける（`dump_path` が無ければ何もしない）。"""
        if self._dump_path is None or self._dump_file is not None or self._stop.is_set():
            return  # 書き出さない・もう掛けた・止めたあと
        try:
            self._dump_path.parent.mkdir(parents=True, exist_ok=True)
            self._dump_file = open(self._dump_path, "a", encoding="utf-8")  # noqa: SIM115 時計が書くので開いたまま
            self._dump_size = self._dump_file.tell()
        except OSError:
            logger.warning(
                "止まりの書き出しのファイルを開けなかった（書き出さずに続ける）", exc_info=True
            )
            self._dump_file = None
            return
        self._rearm()

    def _rearm(self) -> None:
        faulthandler.cancel_dump_traceback_later()
        faulthandler.dump_traceback_later(self._dump_after, repeat=False, file=self._dump_file)

    def dumped(self) -> bool:
        """前に見てから、書き出しが増えたか（増えていれば、次に見るときは増えていないとする）。"""
        f = self._dump_file
        if f is None:
            return False
        try:
            size = os.fstat(
                f.fileno()
            ).st_size  # 開いたままの中身を見る（途中でファイルを消されても）
        except (OSError, ValueError):
            return False
        grew, self._dump_size = size > self._dump_size, size
        return grew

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
        if self._dump_file is not None:
            faulthandler.cancel_dump_traceback_later()
            try:
                empty = os.fstat(self._dump_file.fileno()).st_size == 0
            except (OSError, ValueError):
                empty = False
            self._dump_file.close()
            self._dump_file = None
            if empty and self._dump_path is not None:
                self._dump_path.unlink(missing_ok=True)


def _short(path: str) -> str:
    """ログを短くするため、`site-packages/` か `familiar_agent/` より前を落とす。"""
    for mark in ("site-packages/", "familiar_agent/"):
        at = path.find(mark)
        if at >= 0:
            return path[at + len(mark) :] if mark == "site-packages/" else path[at:]
    return path.rsplit("/", 1)[-1]
