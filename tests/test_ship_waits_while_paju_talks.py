"""会話の途中ではパジュを止めない（2026-12-07・環-bf・07:24 に ship.sh が会話の途中でパジュを止め、反応しないと見えた）。

ship.sh は、止める前に `scripts/paju_busy.sh` でログの最後の状態図の移りの行を見る。窓が閉じていない、声が出ている、
答えを言っている、のどれかなら会話の途中として待つ。試験は一時ファイルのログで見るだけで、パジュは起動しない。
"""

from __future__ import annotations

import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "paju_busy.sh"
IDLE = "頭=何もしていない 耳=聞いている/窓=閉じている/答え=なし/入口=開いている 口=話してよい/声=なし/知らせの音=止まっている"


def _line(state: str) -> str:
    return f"2026-12-07 15:06:20,357 [v0.dc0a1] [INFO] familiar_agent.loop.paju_state: 状態図 window_lapsed で移った（{state}）"


def _busy(tmp_path: Path, *lines: str) -> bool:
    log = tmp_path / "app.log"
    log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return subprocess.run(["bash", str(SCRIPT), str(log)], check=False).returncode == 0


def test_an_idle_paju_is_not_busy(tmp_path):
    assert not _busy(tmp_path, _line(IDLE), "2026-12-07 15:06:24 [INFO] 窓の外の入力なので捨てる")


def test_an_open_window_an_answer_or_a_voice_is_busy(tmp_path):
    assert _busy(tmp_path, _line(IDLE.replace("窓=閉じている", "窓=開いている")))
    assert _busy(tmp_path, _line(IDLE.replace("頭=何もしていない", "頭=答えを言っている")))
    assert _busy(tmp_path, _line(IDLE.replace("声=なし", "声=話している")))


def test_thinking_alone_or_sleeping_is_not_a_conversation(tmp_path):
    """**見直しの指摘**：窓が閉じていて声も無い考えごと（見回り・内省）や眠りは、会話ではない。待つと 900 秒止まる。"""
    assert not _busy(tmp_path, _line(IDLE.replace("頭=何もしていない", "頭=考えている/決めている")))
    assert not _busy(tmp_path, _line(IDLE.replace("頭=何もしていない", "頭=寝ている")))


def test_lines_without_a_state_are_skipped(tmp_path):
    """**見直しの指摘**：「状態図 黙る期限が来たので解いた」のような、移りでない行は見ない。"""
    note = "2026-12-07 16:00:00,000 [v0.dc0a1] [INFO] familiar_agent.loop.paju_state: 状態図 黙る期限が来たので解いた"
    assert not _busy(tmp_path, _line(IDLE), note)


def test_only_the_last_state_counts(tmp_path):
    """**反証の側**：前の行が会話中でも、最後の行が空いていれば止めてよい。"""
    open_window = _line(IDLE.replace("窓=閉じている", "窓=開いている"))
    assert not _busy(tmp_path, open_window, _line(IDLE))
    assert _busy(tmp_path, _line(IDLE), open_window)


def test_no_log_is_not_busy(tmp_path):
    assert (
        subprocess.run(["bash", str(SCRIPT), str(tmp_path / "none.log")], check=False).returncode
        == 1
    )


def test_ship_asks_before_stopping():
    ship = (SCRIPT.parent / "ship.sh").read_text(encoding="utf-8")
    # **見直しの指摘**：関数の定義ではなく、呼ぶ所が止める前にあること
    assert ship.index("wait_until_idle || exit 1") < ship.index("stop_paju || exit 1")
