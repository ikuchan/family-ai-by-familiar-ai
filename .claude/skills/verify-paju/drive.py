"""箱の中で本物のパジュを組み、台本の言葉を順に打ち込む（`sandbox.sh` から呼ぶ）。

台本は 1 行に 1 つ。`#` で始まる行は読まない。
    [パパ] パジュ、おはよう   打ち込み、求めが閉じるまで待つ（最大 `ANSWER_SEC` 秒）。窓が閉じていれば名前を呼ぶ
    & [ママ] まって     待たずに次の行へ進む（途中で割り込む）
    ? どうする？        誰の声か分からない一言（声が誰にも当たらなかったときと同じに、話者を空に戻してから渡す）
    ! 12               12 秒待つ
"""

from __future__ import annotations

import asyncio
import faulthandler
import logging
import os
import sys
import time
from pathlib import Path

ANSWER_SEC = 60.0
#: この秒数のうちに求めが始まらなければ、パジュが受けなかった（窓の外、宛てでない、寝ている）とみる。
TAKEN_SEC = 15.0

#: 箱には GPU が無いので、声の書き起こしは必ず読めない。これだけは数えない（声は使わない）。
NO_GPU = "書き起こしのモデルを読み込めない"

#: 作り物の家族（本物の設定ファイルは箱から見えない）。
ME = """名前：パジュ
家族と暮らす相棒。短く、やさしく話す。
"""
FAMILY = """## パパ
大人。
## ママ
大人。
## 子
9 歳。
"""


async def main(script: Path, out: Path) -> None:
    from tests import _db_guard

    _db_guard.install()  # 試験用 DB（5433）より外へは、つなぐ前に止める
    for name, text in (("ME.md", ME), ("FAMILY.md", FAMILY)):
        Path(name).write_text(text, encoding="utf-8")
    log = out / "app.log"
    logging.basicConfig(
        filename=log,
        filemode="w",
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logging.getLogger("familiar_agent.io.oif").setLevel(logging.DEBUG)  # どの面を引いたかを見る
    import quota  # 同じフォルダの部品

    quota.install(int(os.environ.get("REAL_VOICE", "0")), out)  # 声は無音の写し（環-bx）
    from familiar_agent.agent import EmbodiedAgent
    from familiar_agent.config import AgentConfig, DeviceLinkConfig
    from familiar_agent.core.wake_window import KeyText

    began = time.monotonic()

    def show(who: str, text: str) -> None:
        print(f"{time.monotonic() - began:6.1f}s {who} {text}", flush=True)

    config = AgentConfig()
    config.device_link = DeviceLinkConfig(enabled=False)  # 本物のパジュが使っている口とぶつけない
    agent = EmbodiedAgent(config)
    while not agent.is_embedding_ready:
        await asyncio.sleep(0.5)
    for name in ("パパ", "ママ", "子"):
        agent._pmm.register_person(name)
    await agent.start_autonomy()
    show("──", "起動した")

    ip = agent._info_processing
    opened = closed = 0
    begin, finish = ip._begin_request, ip._finish

    def beginning(*a, **kw):
        nonlocal opened
        opened += 1
        return begin(*a, **kw)

    async def finishing(text, memories, outcome, **kw):
        nonlocal closed
        await finish(text, memories, outcome, **kw)
        closed += 1
        show("──", f"求めが閉じた（結末：{outcome}）")

    ip._begin_request, ip._finish = beginning, finishing

    async def until(done, limit: float) -> bool:
        end = time.monotonic() + limit
        while not done() and time.monotonic() < end:
            await asyncio.sleep(0.1)
        return bool(done())

    def stuck() -> None:
        """閉じない求めは、全スレッドの居場所を書き出して台本を終える（止まった所を見るため）。"""
        with (out / "stacks.txt").open("w") as f:
            faulthandler.dump_traceback(file=f, all_threads=True)
        show("××", f"{ANSWER_SEC:.0f} 秒で閉じなかった（止まった所は stacks.txt）")
        os._exit(2)

    async def say(line: str, *, wait: bool) -> None:
        show("人", line)
        before = opened
        try:
            await agent.run(KeyText(line), on_text=lambda t: show("パジュ", t))
        except Exception as e:  # noqa: BLE001 — 落ちたことを記録して台本を続ける
            show("××", f"例外 {type(e).__name__}: {e}")
            return
        if not wait:
            return
        if not await until(lambda: opened > before, TAKEN_SEC):
            show("──", "受けなかった")
        elif not await until(lambda: closed >= opened, ANSWER_SEC):
            stuck()

    for line in script.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        if line.startswith("!"):
            await asyncio.sleep(float(line[1:]))
        elif line.startswith("?"):
            agent._persons.reset_to_default()
            agent._pmm.clear_speaker()
            await say(line[1:].strip(), wait=True)
        elif line.startswith("&"):
            await say(line[1:].strip(), wait=False)
        else:
            await say(line, wait=True)
    if not await until(lambda: closed >= opened, ANSWER_SEC):
        stuck()
    bad = [
        x
        for x in log.read_text(encoding="utf-8").splitlines()
        if ("[ERROR]" in x or "[CRITICAL]" in x) and NO_GPU not in x
    ]
    show(
        "──",
        f"ログの ERROR {len(bad)} 件、試験用でない DB へつなごうとした {len(_db_guard._blocked)} 回",
    )
    for x in bad[:10]:
        print("   ", x[:300])
    os._exit(1 if bad or _db_guard._blocked else 0)


asyncio.run(main(Path(sys.argv[1]), Path(sys.argv[2])))
