"""パジュの様子を外から 1 回読む命令（環-bt・2027-01-01・`設計方針_機器の見張り` §5）。

実機 2026-12-31 07:52、利用額の上限に当たり、10:15 まで考えて答えられなかった。気づいたのは 17:19 だった。
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from importlib.machinery import SourceFileLoader
from pathlib import Path

import pytest

from familiar_agent.core import credit

ROOT = Path(__file__).resolve().parents[1]
loader = SourceFileLoader("paju_health", str(ROOT / "scripts" / "paju-health"))
watch = importlib.util.module_from_spec(importlib.util.spec_from_loader("paju_health", loader))
loader.exec_module(watch)

NOW = datetime(2026, 12, 31, 7, 53).astimezone()
#: 実機で返った文の形（Anthropic の 400）。
LIMIT = type("BadRequestError", (Exception,), {})(
    "Error code: 400 - {'type': 'error', 'error': {'type': 'invalid_request_error', 'message': "
    "'You have reached your specified API usage limits.'}}"
)


@pytest.fixture
def stored(monkeypatch):
    """パジュが書く印の置き場。DB と同じく JSON の文字で持つ。"""
    row: dict = {"raw": ""}
    monkeypatch.setattr(
        credit.state_json, "read", lambda key: json.loads(row["raw"]) if row["raw"] else None
    )
    monkeypatch.setattr(
        credit.state_json, "write", lambda key, v: row.update(raw=json.dumps(v)) or True
    )
    monkeypatch.setattr(credit.state_json, "clear", lambda key: row.update(raw="") or True)
    credit.forget_cache()
    yield row
    credit.forget_cache()


def _judge(
    raw: str,
    *,
    quiet_min: float = 0,
    running: bool = True,
    restarts: str = "",
    up_min: float = 1,
    missing=None,
) -> dict:
    return watch.judge(
        now=NOW,
        last_log=NOW - timedelta(minutes=quiet_min),
        up=timedelta(minutes=up_min) if running else None,
        restarts=restarts,
        alerts=lambda: raw,
        missing=missing or (lambda up: None),
    )


def test_the_usage_limit_is_told_until_a_call_succeeds(stored):
    assert _judge(stored["raw"]) == {"ok": True}
    credit.note_failure("anthropic", LIMIT)
    said = _judge(stored["raw"])
    assert (said["ok"], said["what"], said["who"]) == (False, "credit", ["anthropic_limit"])
    since = datetime.fromisoformat(said["since"])
    assert since.tzinfo is not None
    written = datetime.fromisoformat(json.loads(stored["raw"])["anthropic_limit"])
    assert since == written.replace(microsecond=0)
    credit.note_success("anthropic")
    assert _judge(stored["raw"]) == {"ok": True}


def test_the_watch_reads_the_same_key_paju_writes():
    assert watch.KEY == credit.KEY


def test_the_oldest_mark_is_the_beginning():
    raw = '{"gemini": "2026-12-30T22:55:00+00:00", "anthropic_limit": "2026-12-30T22:52:17+00:00"}'
    assert datetime.fromisoformat(_judge(raw)["since"]) == datetime.fromisoformat(
        "2026-12-30T22:52:17+00:00"
    )


@pytest.mark.parametrize("running", [True, False])
def test_a_restart_of_a_few_minutes_is_not_told(running):
    assert _judge("", quiet_min=9.9, running=running) == {"ok": True}


def test_a_missing_paju_is_told_after_ten_minutes_and_a_stuck_one_after_twenty():
    def began(minutes: int) -> str:
        return (NOW - timedelta(minutes=minutes)).isoformat(timespec="seconds")

    assert _judge("", quiet_min=10, running=False) == {
        "ok": False,
        "what": "down",
        "since": began(10),
    }
    # カメラの知らせが無い静かな夜は、元気でも 819 秒あいた（2027-01-01）
    assert _judge("", quiet_min=819 / 60) == {"ok": True}
    assert _judge("", quiet_min=20) == {"ok": False, "what": "stuck", "since": began(20)}


def _crash(at: datetime, ran: int, wait: float) -> str:
    return f"{at:%Y-%m-%d %H:%M:%S} 落ちた（終了コード 139・動いた {ran} 秒）。{wait:g} 秒待って起動し直す\n"


def test_dying_at_every_start_is_told_though_the_log_is_fresh():
    first = NOW - timedelta(minutes=5)
    log = _crash(first - timedelta(days=3), 40, 10)
    log += _crash(first, 9000, 10)
    log += _crash(first + timedelta(minutes=1), 20, 10)
    assert _judge("", restarts=log) == {"ok": True}
    log += _crash(first + timedelta(minutes=2), 20, 15)
    told = {"ok": False, "what": "down", "since": first.isoformat(timespec="seconds")}
    assert _judge("", restarts=log) == told
    assert _judge("", restarts=log, running=False) == told


def test_old_crashes_are_forgotten_once_paju_has_run_for_ten_minutes():
    last = NOW - timedelta(seconds=22.5 + 601)
    log = "".join(_crash(last - timedelta(minutes=m), 20, 22.5) for m in (2, 1, 0))
    assert _judge("", restarts=log) == {"ok": True}


def test_one_crash_is_not_joined_to_the_crashes_of_another_day():
    """実物の `restart.log` の形：12/08 に続けて落ち、ふつうに動いた数日のあと、12/12 に 1 回だけ落ちた。"""
    days = NOW - timedelta(days=4)
    log = "".join(_crash(days + timedelta(seconds=s), 8, 10) for s in (0, 18, 44))
    log += _crash(NOW - timedelta(minutes=1), 85, 10)
    assert _judge("", restarts=log) == {"ok": True}


def test_a_fixed_paju_is_well_again_after_ten_minutes_however_long_the_wait_was():
    log = "".join(
        _crash(NOW - timedelta(minutes=m), 8, w) for m, w in ((40, 576), (30, 865), (15, 1297))
    )
    assert _judge("", restarts=log, up_min=9)["what"] == "down"
    assert _judge("", restarts=log, up_min=10) == {"ok": True}


def test_lasting_a_little_under_ten_minutes_each_time_is_still_dying():
    log = "".join(_crash(NOW - timedelta(minutes=m), 570, 10) for m in (21, 11, 1))
    assert _judge("", restarts=log)["what"] == "down"


def test_another_old_paju_window_does_not_hide_the_crashes():
    log = "".join(_crash(NOW - timedelta(minutes=m), 8, 10) for m in (3, 2, 1))
    assert _judge("", restarts=log, up_min=30)["what"] == "down"


def test_how_long_a_process_has_run_is_read_from_the_system(monkeypatch, tmp_path):
    fake = tmp_path / "familiar"
    fake.write_text("import time; time.sleep(30)", encoding="utf-8")
    proc = subprocess.Popen([sys.executable, str(fake), "--gui"])
    try:
        time.sleep(0.5)
        real = Path.glob
        mine = Path(f"/proc/{proc.pid}/cmdline")
        monkeypatch.setattr(
            Path, "glob", lambda self, pat: [mine] if str(self) == "/proc" else real(self, pat)
        )
        up = watch.up_for()
    finally:
        proc.kill()
        proc.wait()
    assert up is not None and timedelta(0) < up < timedelta(seconds=20)


def test_the_restart_line_is_the_one_run_gui_writes():
    assert "落ちた（終了コード ${code}・動いた ${ran} 秒）。${wait_sec} 秒待って起動し直す" in (
        ROOT / "run-gui.sh"
    ).read_text(encoding="utf-8")


def test_a_log_moved_away_while_paju_writes_to_it_still_counts(tmp_path, monkeypatch):
    """別の `familiar` を動かすと `app.log` は `logs/` へ移り、動いているパジュは移った先へ書き続ける。"""
    (tmp_path / "logs").mkdir()
    for name, age in (("app.log", 3600), ("logs/app.2026-12-31_07-00-00.log", 5)):
        (tmp_path / name).write_text("x", encoding="utf-8")
        at = datetime.now().timestamp() - age
        os.utime(tmp_path / name, (at, at))
    monkeypatch.setattr(watch, "LOG_DIR", tmp_path)
    assert datetime.now().astimezone() - watch.last_log_at() < timedelta(seconds=30)


def test_a_dead_paju_is_told_even_if_the_database_is_dead():
    def dead() -> str:
        raise OSError("DB が無い")

    said = watch.judge(
        now=NOW,
        last_log=NOW - timedelta(hours=1),
        up=None,
        restarts="",
        missing=lambda up: None,
        alerts=dead,
    )
    assert said["what"] == "down"


def test_what_cannot_be_read_ends_with_one_and_says_nothing(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(watch, "LOG_DIR", tmp_path)
    assert watch.main([]) == 1
    assert capsys.readouterr().out == ""


def test_the_counts_take_only_the_last_day_and_carry_no_words(monkeypatch, tmp_path, capsys):
    now = datetime.now()
    old, new = now - timedelta(hours=25), now - timedelta(hours=1)
    end = "[v0.x] [INFO] familiar_agent.loop.event_loop: event-loop"

    def line(at: datetime, rest: str) -> str:
        return f"{at:%Y-%m-%d %H:%M:%S},000 {end} {rest}\n"

    over = "終了: 考えた回数=1 結末=発話 上限到達=いいえ 時間切れ=はい text_len=3"
    fine = over.replace("時間切れ=はい", "時間切れ=いいえ")
    cut = "停止 により求めを打ち切る"
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "app.log.2026-12-30").write_text(
        line(old, over) + line(new, over) + line(new, fine), encoding="utf-8"
    )
    (tmp_path / "app.log").write_text(
        line(old, cut) + line(new, cut) + line(new, cut) + "ひみつの言葉\n", encoding="utf-8"
    )
    gone = tmp_path / "logs" / "app.2026-12-01_00-00-00.log"
    gone.write_text(line(new, cut), encoding="utf-8")
    os.utime(gone, (old.timestamp(), old.timestamp()))
    monkeypatch.setattr(watch, "LOG_DIR", tmp_path)
    monkeypatch.setattr(watch, "query", lambda sql: "4")
    assert watch.main(["--count"]) == 0
    assert capsys.readouterr().out == '{"cut": 2, "timeout": 1, "blocked": 4}\n'


def test_paju_still_writes_the_lines_the_watch_counts():
    """ログの文言を変えたら、数える側も変える（黙って 0 件にならないように）。"""
    source = (ROOT / "src/familiar_agent/loop/event_loop.py").read_text(encoding="utf-8")
    ended = '"event-loop 終了: 考えた回数=%d 結末=%s 上限到達=%s 時間切れ=%s text_len=%d"'
    assert ended in source
    assert watch.TIMEOUT.search(ended.replace("時間切れ=%s", "時間切れ=はい"))
    cut = '"event-loop %s により求めを打ち切る"'
    assert cut in source
    assert watch.CUT.search(cut)


def test_paju_still_records_the_words_the_blocked_count_asks_for(monkeypatch):
    source = (ROOT / "src/familiar_agent/loop/event_loop.py").read_text(encoding="utf-8")
    asked: "list[str]" = []
    monkeypatch.setattr(watch, "query", lambda sql: asked.append(sql) or "0")
    monkeypatch.setattr(watch, "log_files", lambda: [])
    watch.count(NOW)
    assert 'outcome=violation or "破っていない"' in source
    assert 'path="発話前の検査"' in source
    assert "path = '発話前の検査'" in asked[0]
    assert "outcome <> '破っていない'" in asked[0]


_MCP = "[v0.1] [WARNING] familiar_agent.mcp_client: MCP: 3/6 server(s) failed to connect: brave-search, tavily, fetch"


def _log(tmp_path, monkeypatch, name: str, *lines: "tuple[datetime, str]") -> None:
    monkeypatch.setattr(watch, "LOG_DIR", tmp_path)
    (tmp_path / "logs").mkdir(exist_ok=True)
    body = "".join(f"{at:%Y-%m-%d %H:%M:%S},000 {text}\n" for at, text in lines)
    (tmp_path / name).write_text(body, encoding="utf-8")


def test_parts_that_never_connected_are_told(tmp_path, monkeypatch):
    """実機 2027-01-01 12:16：回線が止まっている間に起動し、検索の部品 3 つにつながらないまま動いた。見張りは ok と言った。"""
    started = NOW - timedelta(hours=3)
    at = started + timedelta(seconds=100)
    _log(tmp_path, monkeypatch, "app.log", (started, "始め"), (at, _MCP), (NOW, "ふつうの行"))
    got = _judge("", up_min=180, missing=lambda up: watch.parts_missing(NOW - up))
    assert got == {
        "ok": False,
        "what": "parts",
        "since": at.isoformat(timespec="seconds"),
        "who": ["brave-search", "fetch", "tavily"],
    }


def test_parts_of_a_paju_already_restarted_are_forgotten(tmp_path, monkeypatch):
    old, started = NOW - timedelta(hours=3), NOW - timedelta(hours=1)
    _log(tmp_path, monkeypatch, "logs/app.old.log", (old, _MCP))
    _log(tmp_path, monkeypatch, "app.log", (started + timedelta(seconds=30), "つながった"))
    assert watch.parts_missing(started) is None


def test_a_log_moved_away_after_the_start_still_tells_the_parts(tmp_path, monkeypatch):
    started = NOW - timedelta(hours=3)
    _log(tmp_path, monkeypatch, "logs/app.moved.log", (started + timedelta(seconds=90), _MCP))
    _log(tmp_path, monkeypatch, "app.log", (NOW, "別の命令"))
    assert watch.parts_missing(started)[1] == ["brave-search", "fetch", "tavily"]


def test_being_unable_to_think_is_told_before_missing_parts():
    raw = json.dumps({"anthropic_limit": NOW.isoformat()})
    assert _judge(raw, missing=lambda up: (NOW, ["fetch"]))["what"] == "credit"


def test_paju_still_writes_the_line_about_its_parts():
    code = (ROOT / "src/familiar_agent/mcp_client.py").read_text(encoding="utf-8")
    assert '"MCP: %d/%d server(s) failed to connect: %s"' in code
    assert watch.MISSING.search(_MCP)[1] == "brave-search, tavily, fetch"
