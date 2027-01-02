"""落ちたパジュを起動し直す（環-ah・2026-10-10・本人の決定）。

`run-gui.sh` は終了コードで「止めた」と「落ちた」を見分ける。0（画面を閉じた）・130（Ctrl+C）・143（`kill <pid>`）は
止めたので終わる。それ以外（例外の 1・メモリ不足で OS に止められた 137・segfault など）は落ちたので、待ってから起動し
直す。待つ時間は 10 秒から始め、落ちるたびに 1.5 倍（上限なし）。10 分以上動いてから落ちたら 10 秒に戻す。落ちた時刻・
終了コード・次に待つ秒数を `restart.log` に残す。毎回 `PYTHONFAULTHANDLER=1` を付け、パジュのエラー出力を `crash.log`
に追記する（Python の外の部品で落ちたときに全スレッドのスタックが残る）。渡した引数（`--debug` など）は毎回渡す。

試験では起動するコマンド・ログの置き場・秒数を環境変数で差し替え、決めた終了コードを順に返す偽のコマンドで本物の
`run-gui.sh` を動かす。DB は使わない。
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "run-gui.sh"

#: 偽のコマンド。`codes` の先頭行（「終了コード」か「終了コード:動く秒」）を取り、呼ばれた引数と環境を `calls` に残す。
_FAKE = r"""#!/usr/bin/env bash
dir="$(dirname "$0")"
line="$(head -n 1 "$dir/codes")"
tail -n +2 "$dir/codes" > "$dir/codes.next" && mv "$dir/codes.next" "$dir/codes"
echo "args=$*|faulthandler=${PYTHONFAULTHANDLER:-}" >> "$dir/calls"
echo "偽のパジュのエラー出力" >&2
code="${line%%:*}"
case "$line" in *:*) sleep "${line#*:}" ;; esac
exit "$code"
"""


def _run(tmp_path: Path, codes: "list[str]", *args: str, stable: str = "600", extra=None):
    fake = tmp_path / "fake.sh"
    fake.write_text(_FAKE, encoding="utf-8")
    fake.chmod(0o755)
    (tmp_path / "codes").write_text("\n".join(codes) + "\n", encoding="utf-8")
    logs = tmp_path / "logs"
    # 守り：`PATH` の先頭に偽の `uv` を置く。差し替え（`FAMILIAR_CMD`）が効かなくても本物のパジュは起動しない
    # （2026-10-10 の RED で、差し替えを読まない run-gui.sh が本物を本番の .env で 3 つ起動し、OOM でパジュが落ちた）。
    guard = tmp_path / "bin"
    guard.mkdir()
    (guard / "uv").write_text(
        f'#!/usr/bin/env bash\necho "本物の uv が呼ばれた $*" >> "{tmp_path}/calls"\nexit 0\n',
        encoding="utf-8",
    )
    (guard / "uv").chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{guard}{os.pathsep}{os.environ.get('PATH', '')}",
        "FAMILIAR_CMD": str(fake),
        "FAMILIAR_LOG_DIR": str(logs),
        "FAMILIAR_RESTART_BASE_SEC": "0.01",
        "FAMILIAR_STABLE_SEC": stable,
        **(extra or {}),
    }
    env.pop("PYTHONFAULTHANDLER", None)
    done = subprocess.run(
        ["bash", str(SCRIPT), *args],
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
    )
    calls_file = tmp_path / "calls"
    calls = calls_file.read_text(encoding="utf-8").splitlines() if calls_file.exists() else []
    return done, calls, logs


def _waits(logs: Path) -> "list[float]":
    text = (logs / "restart.log").read_text(encoding="utf-8")
    return [float(x) for x in re.findall(r"([0-9.]+) 秒待って", text)]


@pytest.mark.parametrize("code", ["0", "130", "143"])
def test_a_stop_is_not_restarted(tmp_path, code):
    done, calls, _ = _run(tmp_path, [code, "0"])
    assert len(calls) == 1
    assert done.returncode == int(code)


def test_a_crash_is_restarted_until_it_stops(tmp_path):
    _, calls, logs = _run(tmp_path, ["1", "137", "0"])
    assert len(calls) == 3
    text = (logs / "restart.log").read_text(encoding="utf-8")
    assert "終了コード 1" in text and "終了コード 137" in text


def test_the_wait_grows_by_half_each_crash(tmp_path):
    _run(tmp_path, ["1", "1", "1", "0"])
    w = _waits(tmp_path / "logs")
    assert len(w) == 3
    assert w[0] == pytest.approx(0.01)
    assert w[1] == pytest.approx(0.015)
    assert w[2] == pytest.approx(0.0225)


def test_a_long_run_resets_the_wait(tmp_path):
    _run(tmp_path, ["1", "1", "1:0.4", "1", "0"], stable="0.3")
    w = _waits(tmp_path / "logs")
    assert w == pytest.approx([0.01, 0.015, 0.01, 0.015])


def test_the_arguments_are_passed_on_every_start(tmp_path):
    _, calls, _ = _run(tmp_path, ["1", "0"], "--debug")
    assert len(calls) == 2
    assert all(c.startswith("args=--debug|") for c in calls)


def test_crashes_leave_a_native_trace_in_the_crash_log(tmp_path):
    _, calls, logs = _run(tmp_path, ["137", "0"])
    assert all(c.endswith("faulthandler=1") for c in calls)
    crash = (logs / "crash.log").read_text(encoding="utf-8")
    assert crash.count("偽のパジュのエラー出力") == 2  # 追記（上書きしない）
    assert crash.count("起動した") == 2  # 起動ごとの区切り
    assert "終了コード 137" in crash  # 落ちた行


# ── パジュは 1 つだけ（2026-12-08 本人「パジュを一つしか起動しないようにできませんか？」）────────────────────
# 12/08 の再起動のあと、ログインの自動起動で動いているところへ手で 2 つ目を起動し、2 つ目が app.log を退避したので、残した
# 1 つ目のログが logs/ の下へずれた。どの入口（自動起動・手・ship.sh）も run-gui.sh を通るので、ここでロックを取る。


def _hold_lock(logs: Path):
    import fcntl

    logs.mkdir(parents=True, exist_ok=True)
    f = open(logs / "paju.lock", "w")  # noqa: SIM115
    fcntl.flock(f, fcntl.LOCK_EX)
    return f


def test_a_second_one_does_not_start_while_one_is_running(tmp_path):
    held = _hold_lock(tmp_path / "logs")
    try:
        done, calls, logs = _run(tmp_path, ["0"], extra={"FAMILIAR_LOCK_WAIT_SEC": "0.5"})
    finally:
        held.close()
    assert done.returncode == 0
    assert calls == []  # 起動しない
    assert "もう 1 つ動いている" in (logs / "restart.log").read_text(encoding="utf-8")


def test_it_starts_once_the_running_one_has_ended(tmp_path):
    """止めた直後の起動し直し（ship.sh）：前の run-gui.sh が終わるのを待ってから起動する。"""
    import threading

    held = _hold_lock(tmp_path / "logs")
    threading.Timer(0.5, held.close).start()
    done, calls, _logs = _run(tmp_path, ["0"], extra={"FAMILIAR_LOCK_WAIT_SEC": "10"})
    assert done.returncode == 0
    assert len(calls) == 1


def test_the_lock_is_not_handed_to_paju(tmp_path):
    """**反証の側**：パジュ（とその子の MCP）にロックを渡すと、run-gui.sh が終わってもロックが残り、次が起動しない。"""
    fake = tmp_path / "fdcheck.sh"
    fake.write_text(
        f'#!/usr/bin/env bash\nls -l /proc/$$/fd | grep -c paju.lock > "{tmp_path}/fds"\nexit 0\n',
        encoding="utf-8",
    )
    fake.chmod(0o755)
    done, _calls, _logs = _run(tmp_path, ["0"], extra={"FAMILIAR_CMD": str(fake)})
    assert done.returncode == 0
    assert (tmp_path / "fds").read_text(encoding="utf-8").strip() == "0"


def test_a_launcher_stopped_while_waiting_to_restart_leaves_the_lock_free(tmp_path):
    """**見直しの指摘**：落ちたあとの待ち（sleep）で止められた run-gui.sh は、ロックを残さない（sleep に渡さない）。"""
    import fcntl
    import signal
    import time

    fake = tmp_path / "crash.sh"
    fake.write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
    fake.chmod(0o755)
    logs = tmp_path / "logs"
    guard = (
        tmp_path / "bin"
    )  # 守り：差し替えが効かなくても本物のパジュを起動しない（`_run` と同じ）
    guard.mkdir()
    (guard / "uv").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    (guard / "uv").chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{guard}{os.pathsep}{os.environ.get('PATH', '')}",
        "FAMILIAR_CMD": str(fake),
        "FAMILIAR_LOG_DIR": str(logs),
        "FAMILIAR_RESTART_BASE_SEC": "30",
    }
    p = subprocess.Popen(["bash", str(SCRIPT)], env=env, stdin=subprocess.DEVNULL)
    try:
        for _ in range(100):
            if (logs / "restart.log").exists():
                break
            time.sleep(0.05)
        p.send_signal(signal.SIGTERM)
        p.wait(timeout=5)
        with open(logs / "paju.lock", "w") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)  # 取れなければ BlockingIOError で落ちる
    finally:
        if p.poll() is None:
            p.kill()


def test_a_lock_that_cannot_be_opened_is_not_called_another_paju(tmp_path):
    """**見直しの指摘**：ロックのファイルを開けないときは「もう 1 つ動いている」と書かない。"""
    (tmp_path / "logs" / "paju.lock").mkdir(parents=True)
    done, calls, logs = _run(tmp_path, ["0"])
    assert done.returncode == 1 and calls == []
    text = (logs / "restart.log").read_text(encoding="utf-8")
    assert "開けない" in text and "もう 1 つ" not in text


#: 1 回目は、別のセッションの部品（`$!`）を残して落ちる。`stubborn` なら TERM を聞かない。2 回目は止めた扱いで終わる。
_LEAVES_A_PART = r"""#!/usr/bin/env bash
dir="$(dirname "$0")"
[ -e "$dir/part" ] && exit 0
[ -e "$dir/stubborn" ] && trap '' TERM
setsid sleep 60 </dev/null >/dev/null 2>&1 &
echo "$!" > "$dir/part"
sleep 0.3
exit 137
"""


@pytest.mark.parametrize(
    "unit, stubborn, left",
    [("paju-test", False, False), ("paju-test", True, False), ("other-test", False, True)],
)
def test_parts_left_by_a_killed_paju_are_ended_before_the_restart(tmp_path, unit, stubborn, left):
    """落ちたパジュの部品（録音など）を、自分の枠（`paju-…`）の中でだけ終わらせてから起動し直す（環-bq）。

    ほかの枠（端末から手で起動したとき）には関係の無いものも居るので、触らない。
    """
    if subprocess.run(["systemctl", "--user", "show-environment"], capture_output=True).returncode:
        pytest.skip("ユーザーの systemd に届かない")
    fake = tmp_path / "fake.sh"
    fake.write_text(_LEAVES_A_PART, encoding="utf-8")
    fake.chmod(0o755)
    if stubborn:
        (tmp_path / "stubborn").touch()
    guard = (
        tmp_path / "bin"
    )  # 守り：差し替えが効かなくても、本物のパジュは起動しない（`_run` と同じ）
    guard.mkdir()
    (guard / "uv").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    (guard / "uv").chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{guard}{os.pathsep}{os.environ.get('PATH', '')}",
        "FAMILIAR_CMD": str(fake),
        "FAMILIAR_LOG_DIR": str(tmp_path / "logs"),
        "FAMILIAR_RESTART_BASE_SEC": "0.5",
    }
    scope = [
        "systemd-run",
        "--user",
        "--scope",
        "--collect",
        f"--unit={unit}-{os.getpid()}-{tmp_path.name}",
    ]
    subprocess.run(
        [*scope, "bash", str(SCRIPT)],
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=30,
        check=True,
    )
    part = int((tmp_path / "part").read_text())
    alive = Path(f"/proc/{part}").exists()
    if alive:
        os.kill(part, 9)
    assert alive is left


@pytest.mark.parametrize(("unit", "limit"), [("paju-test", "3221225472"), ("other-test", "max")])
def test_only_a_part_of_paju_may_be_moved_to_the_disk(tmp_path, unit, limit):
    """自分の枠（`paju-…`）でだけ、ディスクへ追い出してよい量を 3 GiB までにする（環-bv）。ほかの枠は変えない。

    systemd は枠の設定を当て直すことがあり、そのとき自分の知らない上限を消す。当て直したあとの値を見る。
    """
    if subprocess.run(["systemctl", "--user", "show-environment"], capture_output=True).returncode:
        pytest.skip("ユーザーの systemd に届かない")
    fake = tmp_path / "fake.sh"
    seen = tmp_path / "seen"
    fake.write_text(
        "#!/usr/bin/env bash\n"
        "own=$(sed -n 's/^0:://p' /proc/self/cgroup)\n"
        'systemctl --user set-property --runtime "${own##*/}" CPUWeight=100\n'
        f'cat "/sys/fs/cgroup$own/memory.swap.max" > {seen}\n',
        encoding="utf-8",
    )
    fake.chmod(0o755)
    guard = tmp_path / "bin"  # 守り：差し替えが効かなくても、本物のパジュは起動しない
    guard.mkdir()
    (guard / "uv").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    (guard / "uv").chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{guard}{os.pathsep}{os.environ.get('PATH', '')}",
        "FAMILIAR_CMD": str(fake),
        "FAMILIAR_LOG_DIR": str(tmp_path / "logs"),
    }
    scope = ["systemd-run", "--user", "--scope", "--collect"]
    subprocess.run(
        [*scope, f"--unit={unit}-{os.getpid()}-{tmp_path.name}", "bash", str(SCRIPT)],
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=30,
        check=True,
    )
    assert seen.read_text().strip() == limit
