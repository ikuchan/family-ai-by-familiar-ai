"""門の判断が着くまで待つ口（環-bn・2026-12-19）。`push_utterance` を確かめる試験が共有する。

以前は各試験が 0.01〜0.05 秒だけ待ち、そのとき終わっていなければ「積まれた」とみなすか、列から声を取り出していた。全体テストで
機械が混むと門が間に合わず、捨てた声を積まれたと読み違えたり、空の列から取り出して落ちたりした（12/17〜18 に 2 回）。
"""

from __future__ import annotations

import asyncio


async def settled(ip, task, limit: float = 5.0) -> bool:
    """門が声を列に積んだら True、捨てて `push_utterance` が返ったら False。時間では打ち切らない。

    積まれた声は必ず `ip._triggers` に入り、列が 1 つ増える。同じ `ip` に続けて渡す試験では前の声が列に残るので、空かどうか
    でなく増えたかで見る。呼ぶのは `push_utterance` の仕事を作った直後、まだ一度も待っていないうち（列の数がまだ変わって
    いない）。`limit` は門が止まったときの安全弁。
    """
    loop = asyncio.get_running_loop()
    end = loop.time() + limit
    before = ip._triggers.qsize()
    while not task.done() and ip._triggers.qsize() == before:
        if loop.time() > end:
            raise AssertionError("門が 5 秒たっても判断しなかった")
        await asyncio.sleep(0.001)
    return not task.done()
