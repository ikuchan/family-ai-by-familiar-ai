"""出-eh（呼んでも起きない）：起きなかった声の録音に、本人が「呼んだ／呼んでいない」を付ける（2026-12-19 本人「作る。起きなかった
声だけ並べる」「置いてよい」・`設計方針_話していいかの決まり` §2.3b）。

試験の録音と書き起こしは作り物で、ログの行も作り物。
"""

from __future__ import annotations

import importlib.util
import http.client
import json
import threading
import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import urlencode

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


def _stt(hms: str, n: int) -> str:
    return f"2026-12-18 {hms},000 [v0] [INFO] x: STT: 書き起こした（{n} 字・0.5 秒・音声 1.0 秒）\n"


def _line(hms: str, msg: str) -> str:
    return f"2026-12-18 {hms},500 [v0] [INFO] x: {msg}\n"


def test_only_voices_paju_did_not_take_are_listed_newest_first(monkeypatch, tmp_path):
    """ログの書き起こしと時刻で結び、受けた声は並べない。書き起こしが空の声と結べない声は「扱い不明」として並べる。"""
    mod = _page_module(monkeypatch)
    _rec(tmp_path, "seg_1", "20261218_192033_500000", 2.72, "架空の声そのいちです一二三")
    _rec(tmp_path, "seg_2", "20261218_192510_300000", 1.5, "架空の声その二つ")
    _rec(tmp_path, "seg_3", "20261218_210000_000000", 1.0, "架空の声その三")
    _rec(tmp_path, "seg_4", "20261218_192034_000000", 0.8, "")  # 書き起こしが空（行は出ない）
    got = mod.untaken(tmp_path, LOG)
    assert [(r.name, r.fate) for r in got] == [
        ("seg_3", "扱い不明"),
        ("seg_4", "扱い不明"),
        ("seg_1", "窓の外の入力なので捨てる"),
    ]


def test_a_voice_is_hidden_only_with_proof_it_was_taken(monkeypatch, tmp_path):
    """受けた声として隠すのは、その声の番が始まり、番の終わりまでに受けなかった行が無かった声だけ。
    **反証の側**：番が始まらないまま次の声が来た声（書き起こしのあとで消えた声）は、受けた声にせず並べる。12/18 に 1 字の声で
    起きた。仮の呼びかけの続きでパジュ宛てでないとした声も、門の名前を並べなくても拾う。"""
    mod = _page_module(monkeypatch)
    log = [
        _stt("20:00:00", 5),
        _line("20:00:00", "GUI turn start (user_input=5 chars)"),
        _line("20:00:00", "GUI turn end (duration=1.0s)"),
        _stt("20:00:10", 1),
        _stt("20:00:20", 7),
        _line("20:00:20", "GUI turn start (user_input=7 chars)"),
        _line(
            "20:00:20",
            "event-loop 仮の呼びかけの続きだがパジュ宛てでないので捨てる（7 字・0.20 秒）",
        ),
        _line("20:00:20", "GUI turn end (duration=1.0s)"),
        _stt("20:00:50", 3),
    ]
    _rec(tmp_path, "seg_a", "20261218_200000_600000", 1.0, "あいうえお")
    _rec(tmp_path, "seg_b", "20261218_200010_600000", 1.0, "あ")
    _rec(tmp_path, "seg_c", "20261218_200020_600000", 1.0, "あいうえおかき")
    _rec(tmp_path, "seg_d", "20261218_200050_600000", 1.0, "あいう")
    assert [(r.name, r.fate) for r in mod.untaken(tmp_path, log)] == [
        ("seg_d", "扱い不明"),  # 番の印も次の声も無いままログが尽きた
        ("seg_c", "仮の呼びかけの続きだがパジュ宛てでない"),
        ("seg_b", "番が始まらなかった"),
    ]


def test_a_call_that_only_waited_or_lost_its_beginning_is_listed(monkeypatch, tmp_path):
    """名前だけを 1 字違いで聞いて仮の呼びかけとして預けた声（窓は開かず、返事もしない）と、名前より前を落としてから
    捨てた声（捨てた行の字数が、落としたあとの字数になる）も並べる（見直しの指摘・2026-12-27）。
    **反証の側**：黙って窓を開けた声は受けた声なので並べない。"""
    mod = _page_module(monkeypatch)
    log = [
        _stt("20:00:00", 3),
        _line("20:00:00", "GUI turn start (user_input=3 chars)"),
        _line(
            "20:00:00",
            "event-loop 名前だけ（1 字違い）なので黙って窓を開けず仮の呼びかけとして預けた（3 字・0.1）",
        ),
        _line("20:00:00", "GUI turn end (duration=1.0s)"),
        _stt("20:00:20", 9),
        _line("20:00:20", "GUI turn start (user_input=9 chars)"),
        _line("20:00:20", "event-loop 名前より前を落とした（4 字）"),
        _line("20:00:20", "event-loop 窓の外の入力なので捨てる：5 字"),
        _line("20:00:20", "GUI turn end (duration=1.0s)"),
        _stt("20:00:40", 4),
        _line("20:00:40", "GUI turn start (user_input=4 chars)"),
        _line("20:00:40", "event-loop 名前だけなので黙って窓を開けた（4 字・0.1）"),
        _line("20:00:40", "GUI turn end (duration=1.0s)"),
    ]
    _rec(tmp_path, "seg_a", "20261218_200000_600000", 1.0, "あいう")
    _rec(tmp_path, "seg_b", "20261218_200020_600000", 1.0, "あいうえおかきくけ")
    _rec(tmp_path, "seg_c", "20261218_200040_600000", 1.0, "あいうえ")
    got = [(r.name, r.fate) for r in mod.untaken(tmp_path, log)]
    assert [n for n, _ in got] == ["seg_b", "seg_a"]
    assert got[0][1] == "窓の外の入力なので捨てる" and "仮の呼びかけとして預けた" in got[1][1]


def test_queued_voices_get_their_own_turns_in_order(monkeypatch, tmp_path):
    """前の番のあいだに待たされた声も、来た順に自分の番と結ぶ。同じ字数の声が 2 つ待っていても、先の声に先の番。
    **取り違えの側**：後の声（窓の外で捨てた）を、先の声の番の終わりで受けた声にしない。先の声を「番が始まらなかった」にしない。"""
    mod = _page_module(monkeypatch)
    log = [
        _line(
            "20:00:00", "GUI turn start (user_input=3 chars)"
        ),  # キーボードの入力の番（どの声でもない）
        _stt("20:00:01", 5),
        _stt("20:00:02", 5),
        _line("20:00:03", "GUI turn end (duration=3.0s)"),
        _line("20:00:03", "GUI turn start (user_input=5 chars)"),
        _line("20:00:03", "GUI turn end (duration=0.1s)"),
        _line("20:00:04", "GUI turn start (user_input=5 chars)"),
        _line("20:00:04", "event-loop 窓の外の入力なので捨てる：5 字"),
        _line("20:00:04", "GUI turn end (duration=0.1s)"),
        _line("20:01:00", "GUI turn start (user_input=3 chars)"),
    ]
    _rec(tmp_path, "seg_a", "20261218_200001_600000", 1.0, "あいうえお")
    _rec(tmp_path, "seg_b", "20261218_200002_600000", 1.0, "かきくけこ")
    assert [(r.name, r.fate) for r in mod.untaken(tmp_path, log)] == [
        ("seg_b", "窓の外の入力なので捨てる")
    ]


def test_a_voice_spoken_over_the_reply_does_not_end_the_turn(monkeypatch, tmp_path):
    """返事に重ねて次の声が書き起こされても、先の声の番は、その番の終わりまで見る（先の声を扱い不明にしない）。"""
    mod = _page_module(monkeypatch)
    log = [
        _stt("20:00:00", 5),
        _line("20:00:00", "GUI turn start (user_input=5 chars)"),
        _stt("20:00:02", 7),
        _line("20:00:03", "GUI turn end (duration=3.0s)"),
        _line("20:00:03", "GUI turn start (user_input=7 chars)"),
        _line("20:00:03", "GUI turn end (duration=0.1s)"),
    ]
    _rec(tmp_path, "seg_a", "20261218_200000_600000", 1.0, "あいうえお")
    assert mod.untaken(tmp_path, log) == []


def test_lines_that_are_not_about_the_voice_are_not_counted(monkeypatch, tmp_path):
    """**拾わない側**：声を受けたあと、同じ字数の完了を捨てた行が出ても、その声は捨てた声にしない。別の声の行（字数が違う）も
    拾わない。"""
    mod = _page_module(monkeypatch)
    log = [
        _stt("20:00:00", 5),
        _line("20:00:00", "GUI turn start (user_input=5 chars)"),
        _line("20:00:01", "event-loop 意図の無い完了を捨てる：5 字"),
        _line("20:00:02", "event-loop 窓の外の入力なので捨てる：9 字"),
        _line("20:00:02", "event-loop 受けた／捨てたを知らせられなかった"),
        _line("20:00:03", "GUI turn end (duration=3.0s)"),
    ]
    _rec(tmp_path, "seg_a", "20261218_200000_600000", 1.0, "あいうえお")
    assert mod.untaken(tmp_path, log) == []


def test_the_line_before_the_recording_wins(monkeypatch, tmp_path):
    """録音は書き起こしのあとに残るので、録音の 0.4 秒前の行と 0.6 秒後の行が同じ字数なら、前の行と結ぶ。"""
    mod = _page_module(monkeypatch)
    log = [
        _stt("20:00:10", 5),
        _line("20:00:10", "GUI turn start (user_input=5 chars)"),
        _line("20:00:10", "GUI turn end (duration=0.1s)"),
        _stt("20:00:11", 5),
        _line("20:00:11", "GUI turn start (user_input=5 chars)"),
        _line("20:00:11", "event-loop 窓の外の入力なので捨てる：5 字"),
        _line("20:00:11", "GUI turn end (duration=0.1s)"),
    ]
    _rec(tmp_path, "seg_b", "20261218_200010_400000", 1.0, "あいうえお")
    assert mod.untaken(tmp_path, log) == []


def test_log_lines_with_the_same_time_keep_their_order(monkeypatch, tmp_path):
    """同じ時刻の行は、渡された順のまま（文字の順で並べ替えると、番の終わりが捨てた行より前に来て、捨てた声が消えた）。"""
    mod = _page_module(monkeypatch)
    log = [
        _stt("20:00:00", 5),
        "2026-12-18 20:00:00,100 [v0] [INFO] familiar_agent.gui: GUI turn start (user_input=5 chars)\n",
        "2026-12-18 20:00:00,100 [v0] [INFO] familiar_agent.loop.event_loop: event-loop 窓の外の入力なので捨てる：5 字\n",
        "2026-12-18 20:00:00,100 [v0] [INFO] familiar_agent.gui: GUI turn end (duration=0.01s)\n",
    ]
    _rec(tmp_path, "seg_a", "20261218_200000_500000", 1.0, "あいうえお")
    assert [r.fate for r in mod.untaken(tmp_path, log)] == ["窓の外の入力なので捨てる"]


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


def test_the_page_plays_a_part_and_writes_a_label(monkeypatch, tmp_path, db):
    """ハンドラ越しに、録音の部分の求めに 206 で応え（iPhone の Safari が要る）、判定を書いて 303 で一覧へ戻す。合言葉が違えば
    404。"""
    mod = _page_module(monkeypatch)
    _rec(tmp_path, "seg_1", "20261218_192033_500000", 2.72, "架空の声そのいちです一二三")
    app = mod.App(tmp_path, mod.untaken(tmp_path, LOG), "tok")
    server = mod.Server(("127.0.0.1", 0), mod._handler(app))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        port = server.server_port

        def ask(method, path, body=None, headers=None):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            c.request(method, path, body=body, headers=headers or {})
            r = c.getresponse()
            data = r.read()
            c.close()
            return r, data

        r, data = ask("GET", "/a/seg_1?t=tok", headers={"Range": "bytes=0-3"})
        assert (r.status, data, r.getheader("Content-Range")) == (206, b"RIFF", "bytes 0-3/12")
        r, _ = ask("GET", "/a/seg_1?t=wrong")
        assert r.status == 404
        form = urlencode({"r": "seg_1", "c": "呼んだ"})
        r, _ = ask(
            "POST",
            "/label?t=tok",
            body=form,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        assert r.status == 303
        assert WakeLabelStore(db.conn()).labels() == {"seg_1": "呼んだ"}
    finally:
        server.shutdown()
        server.server_close()


def test_the_page_escapes_family_words(monkeypatch):
    mod = _page_module(monkeypatch)
    assert "&lt;b&gt;" in mod.render_text("<b>パパ</b>") and "<b>" not in mod.render_text(
        "<b>パパ</b>"
    )


def test_only_recordings_kept_for_the_name_are_listed(monkeypatch, tmp_path):
    """名前に似た声として残した録音（`why` が「名前」）だけを並べる（2026-12-27 本人「A」）。

    名前があって起きなかった声は、出-eh で分けたい声そのものである。**反証の側**：前の決まりで静かなあとに残した録音は並べない。"""
    mod = _page_module(monkeypatch)
    (tmp_path / "seg_20261220_100000_000000.json").write_text(
        json.dumps({"text": "x", "why": "名前"}), encoding="utf-8"
    )
    (tmp_path / "seg_20261220_100004_000000.json").write_text(
        json.dumps({"text": "x", "why": "静かなあと"}), encoding="utf-8"
    )
    (tmp_path / "seg_20261220_100008_000000.json").write_text(
        json.dumps({"text": "x"}), encoding="utf-8"
    )
    assert mod.named(tmp_path) == {"seg_20261220_100000_000000"}
