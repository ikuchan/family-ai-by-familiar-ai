#!/usr/bin/env python3
"""パジュが止まっていないかを、外から 1 回読んで JSON 1 行で言う（環-bt・`設計方針_機器の見張り` §5）。

    python3 scripts/paju_watch.py            {"ok": true}
                                             {"ok": false, "what": "credit", "since": "2026-12-31T07:52:17+09:00"}
    python3 scripts/paju_watch.py --count    {"cut": 0, "timeout": 0, "blocked": 3}（前の 24 時間）

`what`：credit＝残高切れか利用額の上限で考えられない、down＝パジュが居ない、stuck＝居るのにログが進まない。
読めなければ何も出さず 1 で終わる。標準ライブラリだけで動き、パジュのコードを読み込まない（パジュが壊れていても動く）。
読むだけで、止めも立て直しもしない。ログの行と家族の言葉は出さない。
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

LOG_DIR = Path.home() / ".cache" / "familiar-ai"

#: ログがこれだけ進まなければ止まったとみなす。入れ替えで 4〜5 分止まるので、それより長くする。
QUIET = timedelta(minutes=10)

#: パジュが残高切れの印を置く鍵（`core/credit.KEY`）。起動し直しても残り、その担い手の呼び出しが通ると消える。
KEY = "credit_alerts"

#: 読むだけの役割でつなぐ。
PSQL = (
    "docker exec family-ai-by-familiar-ai-db-1 psql -U familiar_reader -d familiar_ai -At -v ON_ERROR_STOP=1 -c"
).split()

CUT = re.compile(r"event-loop .*により求めを打ち切る")
TIMEOUT = re.compile(r"event-loop 終了: .*時間切れ=はい")


def query(sql: str) -> str:
    done = subprocess.run([*PSQL, sql], capture_output=True, text=True, timeout=5, check=True)
    return done.stdout.strip()


def is_running() -> bool:
    """家のパジュ（`…/.venv/bin/familiar --gui`）が居るか。"""
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = path.read_bytes().decode(errors="replace").split("\0")
        except OSError:
            continue  # 読む前に終わった
        if "--gui" in args and any(a.endswith("/familiar") for a in args):
            return True
    return False


def judge(
    *, now: datetime, last_log: datetime, running: bool, alerts: Callable[[], str]
) -> "dict[str, object]":
    """様子を 1 つに決める。止まっているときは DB を読まない（DB ごと落ちていても言えるように）。"""
    if now - last_log >= QUIET:
        return _bad("stuck" if running else "down", last_log)
    marks = json.loads(alerts() or "{}")
    if marks:
        return _bad("credit", min(datetime.fromisoformat(at) for at in marks.values()))
    return {"ok": True}


def _bad(what: str, since: datetime) -> "dict[str, object]":
    return {"ok": False, "what": what, "since": since.astimezone().isoformat(timespec="seconds")}


def count(now: datetime) -> "dict[str, int]":
    """前の 24 時間の件数。blocked だけは、人が話しかけた会話に絞れる。"""
    start = now - timedelta(days=1)
    begin = f"{start:%Y-%m-%d %H:%M:%S}"
    cut = timeout = 0
    for path in [LOG_DIR / "app.log", *(LOG_DIR / "logs").glob("app.*")]:
        if path.stat().st_mtime < start.timestamp():
            continue
        with path.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                if line[:1] == "2" and line[:19] >= begin:
                    cut += bool(CUT.search(line))
                    timeout += bool(TIMEOUT.search(line))
    blocked = query(
        "SELECT count(*) FROM arbiter_records WHERE at > now() - interval '24 hours'"
        " AND path = '発話前の検査' AND origin = '発話' AND outcome <> '破っていない'"
    )
    return {"cut": cut, "timeout": timeout, "blocked": int(blocked)}


def main(argv: "list[str]") -> int:
    now = datetime.now().astimezone()
    try:
        last_log = datetime.fromtimestamp(os.stat(LOG_DIR / "app.log").st_mtime).astimezone()
        if "--count" in argv:
            said: "dict[str, object]" = {**count(now)}
        else:
            said = judge(
                now=now,
                last_log=last_log,
                running=is_running(),
                alerts=lambda: query(
                    f"SELECT value_json FROM agent_state WHERE state_key = '{KEY}'"
                ),
            )
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        print(f"読めなかった：{type(e).__name__}", file=sys.stderr)
        return 1
    print(json.dumps(said))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
