"""出-eh（呼んでも起きない）：起きなかった声の録音に、本人が「呼んだ／呼んでいない」を付ける（2026-12-19 本人「作る。起きなかった
声だけ並べる」「置いてよい」・`設計方針_話していいかの決まり` §2.3b）。

試験の録音と書き起こしは作り物で、ログの行も作り物。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path

import pytest

from familiar_agent.db import get_db
from familiar_agent.store.wake_labels import TABLE, WakeLabelStore


@pytest.fixture
def db():
    return get_db()


def _count(db) -> int:
    with db.lock, db.conn().cursor() as cur:
        cur.execute(f"SELECT count(*) AS n FROM {TABLE}")
        row = cur.fetchone()
    return row["n"] if isinstance(row, dict) else row[0]


def test_a_label_is_kept_once_and_can_be_changed(db):
    s = WakeLabelStore(db.conn())
    at = datetime(2026, 12, 18, 19, 20, 32).astimezone()
    s.put("seg_a", at=at, called="呼んだ", fate="窓の外の入力なので")
    s.put("seg_a", at=at, called="呼んでいない", fate="窓の外の入力なので")
    assert _count(db) == 1
    assert s.labels() == {"seg_a": "呼んでいない"}
    with pytest.raises(ValueError):
        s.put("seg_a", at=at, called="たぶん", fate="")


def _page_module(monkeypatch):
    monkeypatch.setenv("HOLD_MIGRATIONS", "")
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location(
        "label_wake", Path(__file__).parent.parent / "scripts" / "label_wake.py"
    )
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(
        sys.modules, "label_wake", mod
    )  # dataclass が自分のモジュールを引けるように
    spec.loader.exec_module(mod)
    return mod


LOG = [
    "2026-12-18 19:20:33,368 [v0] [INFO] familiar_agent.tools.local_stt: STT: 書き起こした（13 字・0.71 秒・音声 2.7 秒）\n",
    "2026-12-18 19:20:33,460 [v0] [INFO] familiar_agent.gui: GUI turn start (user_input=13 chars)\n",
    "2026-12-18 19:20:33,472 [v0] [INFO] familiar_agent.loop.event_loop: event-loop 窓の外の入力なので捨てる：13 字\n",
    "2026-12-18 19:20:33,480 [v0] [INFO] familiar_agent.gui: GUI turn end (duration=0.02s)\n",
    "2026-12-18 19:25:10,100 [v0] [INFO] familiar_agent.tools.local_stt: STT: 書き起こした（8 字・0.50 秒・音声 1.5 秒）\n",
    "2026-12-18 19:25:10,200 [v0] [INFO] familiar_agent.gui: GUI turn start (user_input=8 chars)\n",
    "2026-12-18 19:25:10,300 [v0] [INFO] familiar_agent.loop.event_loop: event-loop 窓を開いた\n",
    "2026-12-18 19:25:10,400 [v0] [INFO] familiar_agent.gui: GUI turn end (duration=1.0s)\n",
]


def _rec(folder: Path, name: str, at: str, seconds: float, text: str) -> None:
    (folder / f"{name}.wav").write_bytes(b"RIFF0000WAVE")
    (folder / f"{name}.json").write_text(
        json.dumps({"at": at, "text": text, "seconds": seconds}, ensure_ascii=False),
        encoding="utf-8",
    )


def test_only_voices_paju_did_not_take_are_listed_newest_first(monkeypatch, tmp_path):
    """ログの書き起こしと時刻で結び、受けた声は並べない。結べない声は「扱い不明」として並べる。"""
    mod = _page_module(monkeypatch)
    _rec(tmp_path, "seg_1", "20261218_192033_500000", 2.72, "架空の声そのいちです一二三")
    _rec(tmp_path, "seg_2", "20261218_192510_300000", 1.5, "架空の声その二つ")
    _rec(tmp_path, "seg_3", "20261218_210000_000000", 1.0, "架空の声その三")
    _rec(tmp_path, "seg_4", "20261218_192034_000000", 0.8, "")  # 書き起こしが空（行は出ない）
    got = mod.untaken(tmp_path, LOG)
    assert [(r.name, r.fate) for r in got] == [
        ("seg_3", "扱い不明"),
        ("seg_4", "扱い不明"),
        ("seg_1", "窓の外の入力なので"),
    ]


def test_the_fate_belongs_to_the_same_voice(monkeypatch, tmp_path):
    """扱いは、その声の番の中で、同じ字数の声を捨てた行から取る。次の書き起こしの行で止める（別の声の扱いを取らない）。
    **反証の側**：受けた声の番が長く、次の声が窓の外で捨てられても、受けた声は並べない。"""
    mod = _page_module(monkeypatch)
    log = [
        "2026-12-18 20:00:00,000 [v0] [INFO] x: STT: 書き起こした（5 字・0.5 秒・音声 1.0 秒）\n",
        "2026-12-18 20:00:00,100 [v0] [INFO] x: event-loop 窓を開いた\n",
        "2026-12-18 20:00:05,000 [v0] [INFO] x: STT: 書き起こした（7 字・0.5 秒・音声 1.0 秒）\n",
        "2026-12-18 20:00:05,100 [v0] [INFO] x: event-loop 窓の外の入力なので捨てる：7 字\n",
    ]
    _rec(tmp_path, "seg_a", "20261218_200000_500000", 1.0, "あいうえお")
    _rec(tmp_path, "seg_b", "20261218_200005_500000", 1.0, "あいうえおかき")
    assert [r.name for r in mod.untaken(tmp_path, log)] == ["seg_b"]


def test_log_lines_with_the_same_time_keep_their_order(monkeypatch, tmp_path):
    """同じ時刻の行は、渡された順のまま（文字の順で並べ替えると、番の終わりが捨てた行より前に来て、捨てた声が消えた）。"""
    mod = _page_module(monkeypatch)
    log = [
        "2026-12-18 20:00:00,000 [v0] [INFO] x: STT: 書き起こした（5 字・0.5 秒・音声 1.0 秒）\n",
        "2026-12-18 20:00:00,100 [v0] [INFO] familiar_agent.loop.event_loop: event-loop 窓の外の入力なので捨てる：5 字\n",
        "2026-12-18 20:00:00,100 [v0] [INFO] familiar_agent.gui: GUI turn end (duration=0.01s)\n",
    ]
    _rec(tmp_path, "seg_a", "20261218_200000_500000", 1.0, "あいうえお")
    assert [r.fate for r in mod.untaken(tmp_path, log)] == ["窓の外の入力なので"]


def test_only_listed_recordings_are_served(monkeypatch, tmp_path):
    """返す録音は一覧にある名前だけ（`../` などで別のファイルを読ませない）。"""
    mod = _page_module(monkeypatch)
    _rec(tmp_path, "seg_1", "20261218_192033_500000", 2.72, "架空の声そのいちです一二三")
    recs = mod.untaken(tmp_path, LOG)
    app = mod.App(tmp_path, recs, "tok")
    assert app.audio("seg_1") == b"RIFF0000WAVE"
    assert app.audio("../app") is None and app.audio("seg_9") is None
    (tmp_path / "seg_1.wav").unlink()  # 付けているあいだに消えても、落ちずに無いと返す
    assert app.audio("seg_1") is None


def test_the_page_escapes_family_words(monkeypatch):
    mod = _page_module(monkeypatch)
    assert "&lt;b&gt;" in mod.render_text("<b>パパ</b>") and "<b>" not in mod.render_text(
        "<b>パパ</b>"
    )


def test_only_voice_gates_count_and_the_line_before_wins(monkeypatch, tmp_path):
    """**拾わない側**：声を受けたあと、同じ字数の完了を捨てた行が出ても、その声は捨てた声にしない。
    **結ぶ側**：録音の 0.2 秒前の行と 0.8 秒後の行が同じ字数なら、前の行と結ぶ。**尽きた側**：番の終わりが無いままログが尽きたら
    扱い不明。"""
    mod = _page_module(monkeypatch)
    log = [
        "2026-12-18 20:00:00,000 [v0] [INFO] x: STT: 書き起こした（5 字・0.5 秒・音声 1.0 秒）\n",
        "2026-12-18 20:00:00,500 [v0] [INFO] x: event-loop 意図の無い完了を捨てる：5 字\n",
        "2026-12-18 20:00:01,000 [v0] [INFO] x: GUI turn end (duration=1.0s)\n",
        "2026-12-18 20:00:10,000 [v0] [INFO] x: STT: 書き起こした（5 字・0.5 秒・音声 1.0 秒）\n",
        "2026-12-18 20:00:10,100 [v0] [INFO] x: GUI turn end (duration=0.1s)\n",
        "2026-12-18 20:00:11,000 [v0] [INFO] x: STT: 書き起こした（5 字・0.5 秒・音声 1.0 秒）\n",
        "2026-12-18 20:00:11,100 [v0] [INFO] x: event-loop 窓の外の入力なので捨てる：5 字\n",
        "2026-12-18 20:00:11,200 [v0] [INFO] x: GUI turn end (duration=0.1s)\n",
        "2026-12-18 20:00:30,000 [v0] [INFO] x: STT: 書き起こした（5 字・0.5 秒・音声 1.0 秒）\n",
    ]
    _rec(tmp_path, "seg_a", "20261218_200000_200000", 1.0, "あいうえお")
    _rec(tmp_path, "seg_b", "20261218_200010_200000", 1.0, "あいうえお")
    _rec(tmp_path, "seg_c", "20261218_200030_200000", 1.0, "あいうえお")
    assert [(r.name, r.fate) for r in mod.untaken(tmp_path, log)] == [("seg_c", "扱い不明")]
