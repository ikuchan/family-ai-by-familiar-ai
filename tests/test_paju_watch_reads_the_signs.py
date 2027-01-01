"""パジュの様子を外から 1 回読む命令（環-bt・2027-01-01・`設計方針_機器の見張り` §5）。

実機 2026-12-31 07:52、利用額の上限に当たり、10:15 まで考えて答えられなかった。気づいたのは 17:19 だった。
"""

from __future__ import annotations

import importlib.util
import json
import os
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from familiar_agent.core import credit

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("paju_watch", ROOT / "scripts" / "paju_watch.py")
watch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(watch)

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


def _judge(raw: str, *, quiet_min: float = 0, running: bool = True) -> dict:
    return watch.judge(
        now=NOW, last_log=NOW - timedelta(minutes=quiet_min), running=running, alerts=lambda: raw
    )


def test_the_usage_limit_is_told_until_a_call_succeeds(stored):
    assert _judge(stored["raw"]) == {"ok": True}
    credit.note_failure("anthropic", LIMIT)
    said = _judge(stored["raw"])
    assert (said["ok"], said["what"]) == (False, "credit")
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


def test_ten_quiet_minutes_are_told_as_stuck_or_down():
    began = (NOW - timedelta(minutes=10)).isoformat(timespec="seconds")
    assert _judge("", quiet_min=10) == {"ok": False, "what": "stuck", "since": began}
    assert _judge("", quiet_min=10, running=False) == {"ok": False, "what": "down", "since": began}


def test_a_dead_paju_is_told_even_if_the_database_is_dead():
    def dead() -> str:
        raise OSError("DB が無い")

    said = watch.judge(now=NOW, last_log=NOW - timedelta(hours=1), running=False, alerts=dead)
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
