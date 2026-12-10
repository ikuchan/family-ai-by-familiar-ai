"""タイマーの規則（`core/timer_rules.py`・純関数・知-n）。

- `resolve_due`：「3 分後」を絶対時刻に。
- `needs_confirmation`：鳴る時刻が静穏時間に入る／沈黙の依頼が生きているなら、登録せず一度確かめる。
- `render_frame`：`[タイマー]` の枠（残り／経過・直前に鳴ったもの）。
"""

from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from familiar_agent.core import timer_rules as tr
from familiar_agent.routines import QuietHoursRule

JST = ZoneInfo("Asia/Tokyo")
NOW = datetime(2026, 9, 15, 19, 30, tzinfo=JST)  # 19:30 JST


def test_after_minutes_is_added_to_now():
    assert tr.resolve_due(after_minutes=3, now=NOW) == NOW + timedelta(minutes=3)
    assert tr.resolve_due(after_minutes=0.5, now=NOW) == NOW + timedelta(seconds=30)


def test_a_clock_time_is_not_a_timer():
    """「何時に」はアラーム（`alarm_rules.resolve_at`・2026-09-18・知-q）。タイマーは分数だけ。"""
    import pytest

    with pytest.raises(TypeError):
        tr.resolve_due(after_minutes=None, at="7:00", now=NOW)  # type: ignore[call-arg]


def test_bad_inputs_are_refused_with_a_reason():
    for kw in (dict(after_minutes=None), dict(after_minutes=-1), dict(after_minutes=0)):
        try:
            tr.resolve_due(now=NOW, **kw)
        except ValueError as e:
            assert str(e)
        else:
            raise AssertionError(kw)


def test_confirmation_is_needed_when_the_due_falls_in_quiet_hours_or_a_silence_request_is_alive():
    quiet = QuietHoursRule(start_hour=23, end_hour=7)
    due_day = NOW.replace(hour=21)
    due_night = NOW.replace(hour=23, minute=30)
    due_dawn = (NOW + timedelta(days=1)).replace(hour=6, minute=59)
    assert tr.needs_confirmation(due_day, quiet=quiet, silence_active=False) is None
    assert "静穏" in (tr.needs_confirmation(due_night, quiet=quiet, silence_active=False) or "")
    assert "静穏" in (tr.needs_confirmation(due_dawn, quiet=quiet, silence_active=False) or "")
    assert "黙って" in (tr.needs_confirmation(due_day, quiet=quiet, silence_active=True) or "")


def test_the_frame_shows_remaining_and_recently_fired():
    rows = [
        {
            "id": 3,
            "label": "パスタ",
            "due": NOW + timedelta(minutes=2, seconds=5),
            "started_at": NOW - timedelta(minutes=1),
            "fired_at": None,
        },
    ]  # ストップウォッチは別物（知-u・`stopwatch_rules`）
    fired = [
        {
            "id": 2,
            "label": "お茶",
            "due": NOW - timedelta(minutes=1),
            "started_at": NOW - timedelta(minutes=4),
            "fired_at": NOW - timedelta(minutes=1),
        }
    ]
    text = tr.render_frame(rows, fired, now=NOW)
    assert text.startswith("[タイマー]")
    assert "id=3 パスタ 残り 2:05（19:32 に鳴る）" in text
    assert "id=2 お茶 は 1 分前に鳴った（もう止まっている）" in text
    assert "聞いていない" not in text  # 聞かないあいだでなければ、その行は無い
    assert tr.render_frame([], [], now=NOW) == ""


def test_the_reason_is_only_the_reason():
    """理由の文は理由だけにし、問いは道具が 1 つだけ付ける（知-o・10/13 23:39「鳴らしてよいか。…鳴らしていい？」と二重だった）。"""
    quiet = QuietHoursRule(start_hour=23, end_hour=7)
    night = tr.needs_confirmation(
        NOW.replace(hour=23, minute=42), quiet=quiet, silence_active=False
    )
    assert night == "23:42 は静穏時間（23〜7 時）"
    silent = tr.needs_confirmation(NOW.replace(hour=21), quiet=quiet, silence_active=True)
    assert silent == "いま黙っているよう頼まれている"


# ── 変異テストが教えた穴（出-ep 第 3 段・2026-12-11）。DB の要るテストでしか通っていなかった道を、DB なしで確かめる ──


def test_the_confirm_words_follow_the_settings():
    """掛ける前の確認の言葉は、黙る・聞かないの設定の 4 通りで変わる。整数の分は小数を付けない。"""
    assert (
        tr.confirm_text(3, silence=True, mic_close=True)
        == "3 分のタイマーね。その間は黙って聞かないよ、いい？"
    )
    assert (
        tr.confirm_text(3.0, silence=True, mic_close=False)
        == "3 分のタイマーね。その間は黙っているよ、いい？"
    )
    assert (
        tr.confirm_text(3, silence=False, mic_close=True)
        == "3 分のタイマーね。その間は聞かないよ、いい？"
    )
    assert tr.confirm_text(1.5, silence=False, mic_close=False) == "1.5 分のタイマーね、いい？"


def test_control_words_pass_but_redevelopment_does_not():
    for text in ("止めて", "ストップ", "中止", "やめて", "一時停止", "再開して"):
        assert tr.is_control_word(text), text
    # **反証の側**：「再開発」は会話。空の言葉も通さない
    assert not tr.is_control_word("駅前の再開発の話")
    assert not tr.is_control_word("")


def test_a_paused_timer_keeps_the_remaining_time_of_when_it_stopped():
    """止めている間は、止めた瞬間の残りのまま動かない（`paused_at` 基準）。"""
    row = {
        "id": 4,
        "label": "パスタ",
        "due": NOW + timedelta(minutes=5),
        "paused_at": NOW - timedelta(minutes=2),
    }
    assert tr.remaining(row, NOW) == timedelta(minutes=7)
    assert tr.remaining(row, NOW + timedelta(minutes=10)) == timedelta(minutes=7)
    text = tr.render_frame([row], [], now=NOW)
    assert "id=4 パスタ 一時停止中（残り 7:00）" in text


def test_the_frame_shows_stopped_timers_and_the_not_listening_line():
    stopped = [
        {
            "id": 5,
            "label": "お茶",
            "due": NOW + timedelta(minutes=30),
            "cancelled_at": NOW - timedelta(minutes=3),
        }
    ]
    text = tr.render_frame([], [], now=NOW, recently_stopped=stopped, not_listening="お茶")
    assert text.splitlines() == [
        "[タイマー]",
        "- 聞いていない（お茶 が鳴るまで。名前を呼んだときの、止めて・一時停止・再開の言葉と、タイマーへの問いだけ届く）",
        "- id=5 お茶 は 3 分前に止めた（残り 33:00）",
    ]


def test_minutes_and_seconds_count_whole_hours_and_never_go_below_zero():
    row = {"id": 6, "label": "煮物", "due": NOW + timedelta(hours=1)}
    assert "残り 60:00" in tr.render_frame([row], [], now=NOW)
    late = {"id": 7, "label": "煮物", "due": NOW - timedelta(seconds=5)}
    assert "残り 0:00" in tr.render_frame([late], [], now=NOW)
    # 鳴った時刻が今より先に見えても（時計のずれ）、負の分にせず 0 分前
    fired = {"id": 8, "label": "煮物", "fired_at": NOW + timedelta(seconds=30)}
    assert "は 0 分前に鳴った" in tr.render_frame([], [fired], now=NOW)
    just = {"id": 9, "label": "煮物", "due": NOW + timedelta(minutes=1), "cancelled_at": NOW}
    assert "は 0 分前に止めた" in tr.render_frame([], [], now=NOW, recently_stopped=[just])
