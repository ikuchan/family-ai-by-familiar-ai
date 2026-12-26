"""ship.sh はパジュを、このセッションとは別の枠（systemd の scope `paju-…`）で起動する（2026-12-08 本人「やって」）。

`setsid` だけでは、パジュは ship.sh を回したシェルの枠（Claude Code の tmux の枠）に入ったままになり、メモリの圧で
systemd-oomd がその枠を止めると、パジュとセッションが一緒に消える（2026-11-10）。試験は起動の関数だけを取り出し、
偽の `setsid` で引数を、偽の `systemctl` でユーザーの systemd に届くかを差し替える。本物のパジュは起動しない。
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHIP = ROOT / "scripts" / "ship.sh"


def _fake(bin_dir: Path, name: str, body: str) -> None:
    f = bin_dir / name
    f.write_text(f"#!/usr/bin/env bash\n{body}\n", encoding="utf-8")
    f.chmod(0o755)


def _launch_args(tmp_path: Path, *, user_systemd: bool) -> list[str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    record = tmp_path / "args"
    _fake(
        bin_dir,
        "setsid",
        f'env | grep -c "^CLAUDE" > "{tmp_path / "claude_vars"}"; printf "%s\\n" "$@" > "{record}"',
    )
    _fake(bin_dir, "systemctl", "exit 0" if user_systemd else "exit 1")
    func = subprocess.run(
        ["sed", "-n", "/^launch_paju() {/,/^}/p", str(SHIP)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert func, "ship.sh に launch_paju が無い"
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "FAMILIAR_LOG_DIR": str(tmp_path),
        # 開発のセッションの変数（ship.sh を回したシェルが持っている形）。
        "CLAUDECODE": "1",
        "CLAUDE_CODE_MESSAGING_TOKEN": "x",
    }
    subprocess.run(
        ["bash", "-c", f"{func}\nlaunch_paju; wait"],
        env=env,
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    for _ in range(50):
        if record.exists():
            break
        time.sleep(0.1)
    return record.read_text(encoding="utf-8").split("\n")[:-1]


def test_paju_starts_in_a_paju_scope(tmp_path):
    args = _launch_args(tmp_path, user_systemd=True)
    assert args[:2] == ["nohup", "systemd-run"]
    assert {"--user", "--scope", "--collect"} <= set(args)
    unit = next(a for a in args if a.startswith("--unit="))
    assert re.fullmatch(r"--unit=paju-\d{8}-\d{6}-\d+", unit)
    assert args[-1] == "./run-gui.sh"


def test_running_out_of_memory_does_not_take_the_restarter_with_it(tmp_path):
    """メモリ不足でパジュが止められても、起動し直す run-gui.sh を残す（2026-12-26 本人の「A」）。

    枠の既定（`OOMPolicy=stop`）だと、中の 1 つが止められたときに枠ごと片付けられ、誰かが起動するまで返事をしない。
    """
    assert "--property=OOMPolicy=continue" in _launch_args(tmp_path, user_systemd=True)
    (desktop,) = (ROOT / "deploy" / "autostart").glob("*.desktop")
    run = [x for x in desktop.read_text(encoding="utf-8").splitlines() if x.startswith("Exec=")]
    assert "--property=OOMPolicy=continue" in run[0].split()


def test_without_user_systemd_paju_still_starts_and_says_why(tmp_path):
    """**見直しの指摘**：ユーザーの systemd に届かないと枠を作れない。黙って起動しないのでなく、前の形で起動して残す。"""
    args = _launch_args(tmp_path, user_systemd=False)
    assert args == ["nohup", "./run-gui.sh"]
    assert "枠を作らずに起動する" in (tmp_path / "restart.log").read_text(encoding="utf-8")


def test_start_paju_launches_only_through_launch_paju():
    """**見直しの指摘**：start_paju が前の起動の一行に戻っても、launch_paju だけの試験は緑のままになる。"""
    ship = SHIP.read_text(encoding="utf-8")
    start = ship[ship.index("start_paju() {") :]
    start = start[: start.index("\n}\n")]
    assert "launch_paju" in start
    assert not re.search(r"^\s*(setsid|nohup|systemd-run)\b", start, re.M)


def test_paju_does_not_inherit_the_dev_session_variables(tmp_path):
    """パジュに開発のセッションの `CLAUDE_*` 変数を渡さない。

    ship.sh を回すのは Claude Code のシェルなので、そのまま起動すると、セッションの印やセッションどうしのやりとりの
    トークンがパジュのプロセスに入る（2026-12-18 に 13 個入っていた）。パジュがそれを使う道は無いが、持たせる理由も無い。
    """
    _launch_args(tmp_path, user_systemd=True)
    assert (tmp_path / "claude_vars").read_text(encoding="utf-8").strip() == "0"
