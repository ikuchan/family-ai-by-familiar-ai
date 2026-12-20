"""書き起こした区切りの音を残す（知-z-は・2026-10-07・調べるための道具）。

名前「パジュ」が書き起こしから落ちる（頭が欠けて「ジュ」になる・まるごと落ちる・実機 20:31〜20:34）が、書き起こした
音を残していないので聞き直せない。`STT_SAVE_AUDIO=1` のときだけ、区切りの音（16kHz・モノの WAV）と記録（時刻・文・
無音らしさ・確かさ・秒）を `STT_SAVE_AUDIO_DIR`（既定 `~/.cache/familiar-ai/stt_audio`）に残す。最新 20 件まで。書き起こしは
止めない。文が空（幻聴として捨てた・名前が落ちた）でも残す。
"""

from __future__ import annotations

import asyncio
import json

import numpy as np
import soundfile as sf

from familiar_agent.config import STTConfig
from tests.test_local_stt import _engine

_AUDIO = (np.arange(16000, dtype=np.int16) % 200).tobytes()  # 1 秒


def _cfg(tmp_path, on=True, keep=20):
    cfg = STTConfig()
    cfg.save_audio = on
    cfg.save_audio_dir = str(tmp_path)
    cfg.save_audio_max = keep
    return cfg


def _write(engine, audio=_AUDIO):
    engine._last_measures = (0.12, -0.5)

    def transcribe(a):
        engine._last_measures = (0.12, -0.5)
        return "ジュ音楽をかけて"

    engine._transcribe = transcribe
    asyncio.run(engine._write(audio))


def test_nothing_is_saved_by_default(monkeypatch, tmp_path):
    monkeypatch.delenv("STT_SAVE_AUDIO", raising=False)
    assert STTConfig().save_audio is False
    engine = _engine(vad_says=[], cfg=_cfg(tmp_path, on=False))
    _write(engine)
    assert list(tmp_path.iterdir()) == []


def test_the_segment_and_its_record_are_saved(tmp_path):
    engine = _engine(vad_says=[], cfg=_cfg(tmp_path))
    _write(engine)
    wavs = sorted(tmp_path.glob("*.wav"))
    assert len(wavs) == 1
    data, rate = sf.read(str(wavs[0]), dtype="int16")
    assert rate == 16000 and data.tobytes() == _AUDIO
    rec = json.loads(wavs[0].with_suffix(".json").read_text(encoding="utf-8"))
    assert rec["text"] == "ジュ音楽をかけて"
    assert (rec["no_speech"], rec["logprob"]) == (0.12, -0.5)
    assert rec["seconds"] == 1.0


def test_an_empty_transcript_is_saved_too(tmp_path):
    engine = _engine(vad_says=[], cfg=_cfg(tmp_path))
    engine._transcribe = lambda a: ""
    asyncio.run(engine._write(_AUDIO))
    (j,) = tmp_path.glob("*.json")
    assert json.loads(j.read_text(encoding="utf-8"))["text"] == ""


def test_only_the_latest_are_kept(tmp_path):
    engine = _engine(vad_says=[], cfg=_cfg(tmp_path, keep=3))
    for _ in range(5):
        _write(engine)
    assert len(list(tmp_path.glob("*.wav"))) == 3
    assert len(list(tmp_path.glob("*.json"))) == 3


def test_a_save_failure_does_not_stop_the_transcript(tmp_path, caplog):
    blocker = tmp_path / "file"
    blocker.write_text("x")  # 保存先がファイル（ディレクトリを作れない）
    engine = _engine(vad_says=[], cfg=_cfg(blocker))
    _write(engine)
    assert engine.on_committed.get_nowait() == "ジュ音楽をかけて"
    assert "残せなかった" in caplog.text


def test_segments_are_saved_until_the_date(monkeypatch, tmp_path):
    """期限の日まで、録音を残す（環-bi A3・2026-12-17 本人「3 日、最大 500 件残す」）。"""
    cfg = _cfg(tmp_path, on=False, keep=500)
    cfg.save_audio_until = "2999-12-31"
    cfg.save_audio_quiet_sec = 0.0  # 間を問わない（5 分の決まりは下の試験で見る）
    engine = _engine(vad_says=[], cfg=cfg)
    _write(engine)
    assert len(list((tmp_path / "a3").glob("*.wav"))) == 1
    assert not list(tmp_path.glob("*.wav"))  # 調べるための録音とは分ける


def test_segments_are_not_saved_after_the_date(tmp_path):
    """**反証の側**：期限を過ぎたら、何もしなくても止まる。"""
    cfg = _cfg(tmp_path, on=False)
    cfg.save_audio_until = "2000-01-01"
    engine = _engine(vad_says=[], cfg=cfg)
    _write(engine)
    assert not list(tmp_path.rglob("*.wav"))


def test_the_collection_keeps_500(monkeypatch):
    monkeypatch.delenv("STT_SAVE_AUDIO_UNTIL", raising=False)
    cfg = STTConfig()
    assert (cfg.save_audio_until, cfg.save_audio_collect_max, cfg.save_audio_max) == (
        "2026-12-27",
        500,
        20,
    )


def test_a_malformed_date_does_not_keep_recording(tmp_path):
    """**反証の側**：日付として読めない期限は、文字の並びで先の日に見えても残さない（見直しの指摘）。"""
    cfg = _cfg(tmp_path, on=False)
    cfg.save_audio_until = "いつか"
    engine = _engine(vad_says=[], cfg=cfg)
    _write(engine)
    assert not list(tmp_path.rglob("*.wav"))


def test_collecting_keeps_more_than_the_usual_twenty(tmp_path):
    cfg = _cfg(tmp_path, on=False, keep=1)
    cfg.save_audio_until = "2999-12-31"
    cfg.save_audio_collect_max = 3
    cfg.save_audio_quiet_sec = 0.0  # 間を問わない（5 分の決まりは下の試験で見る）
    engine = _engine(vad_says=[], cfg=cfg)
    for _ in range(4):
        _write(engine)
    assert len(list((tmp_path / "a3").glob("*.wav"))) == 3


def test_the_text_is_delivered_before_the_recording_is_saved(tmp_path):
    """書き起こしは、録音を書くより先に渡す（見直しの指摘）。"""
    cfg = _cfg(tmp_path)
    engine = _engine(vad_says=[], cfg=cfg)
    seen = []
    q = asyncio.Queue()
    engine.on_committed = q
    engine._save_segment = lambda *a, **k: seen.append(q.qsize())
    _write(engine)
    assert seen == [1]


def test_only_a_voice_after_five_quiet_minutes_is_collected(monkeypatch, tmp_path):
    """集める録音は、直前の区切りの音から 5 分以上あいた声だけ（2026-12-19 本人「テレビの音を拾っているだけでほぼ意味がない。
    直近五分以内に録音してたら、記録取らない」）。テレビが続くあいだの音は残らず、静かなあとに呼んだ声は残る。
    **反証の側**：残さなかった音も直前の区切りに数える（残した音からだけ数えると、テレビが続いても 5 分おきに残る）。"""
    import familiar_agent.tools.local_stt as stt

    now = [1000.0]
    monkeypatch.setattr(stt.time, "monotonic", lambda: now[0])
    cfg = _cfg(tmp_path, on=False, keep=500)
    cfg.save_audio_until = "2999-12-31"
    engine = _engine(vad_says=[], cfg=cfg)
    _write(
        engine
    )  # 起動して初めて聞こえた音：前の時刻が無いので残さず、時計を始めるだけ（つなぎ直したあとも同じ）
    for _ in range(80):  # 4 秒おきに 320 秒、テレビが続く
        now[0] += 4.0
        _write(engine)
    assert not list((tmp_path / "a3").glob("*.wav"))
    now[0] += 299.0  # 4 分 59 秒の静けさ：まだ残さない
    _write(engine)
    assert not list((tmp_path / "a3").glob("*.wav"))
    now[0] += 300.0  # 5 分の静けさのあとの声：残す
    _write(engine)
    assert len(list((tmp_path / "a3").glob("*.wav"))) == 1


def test_the_quiet_minutes_default_to_five(monkeypatch):
    assert STTConfig().save_audio_quiet_sec == 300.0


def _write_text(engine, text):
    def transcribe(a):
        engine._last_measures = (0.12, -0.5)
        return text

    engine._transcribe = transcribe
    asyncio.run(engine._write(_AUDIO))


def test_a_voice_that_sounds_like_the_name_is_collected_even_while_the_tv_goes_on(
    monkeypatch, tmp_path
):
    """名前に似た声は、5 分あいていなくても残す（環-bi A3・2026-12-20 本人「A3 の録音を名前に絞って集め直す」）。

    12/18〜20 に集めた 500 件は、5 分の静けさのあとの声だけで、名前を呼んだ声が 0 件だった。名前に似た声は、テレビが続く
    あいだでも残し、なぜ残したかを記録に書く。**反証の側**：名前の無い声は、いままでどおり 5 分の決まりで残さない。"""
    import familiar_agent.tools.local_stt as stt

    now = [1000.0]
    monkeypatch.setattr(stt.time, "monotonic", lambda: now[0])
    cfg = _cfg(tmp_path, on=False, keep=500)
    cfg.save_audio_until = "2999-12-31"
    cfg.names = ("パジュ", "はじゅ")
    engine = _engine(vad_says=[], cfg=cfg)
    _write_text(engine, "テレビの音")
    now[0] += 4.0
    _write_text(engine, "テレビの音")  # 名前が無い：残さない
    assert not list((tmp_path / "a3").glob("*.wav"))
    now[0] += 4.0
    _write_text(engine, "アジュー、音楽かけて")  # 頭の崩れた名前：残す
    now[0] += 4.0
    _write_text(engine, "はじゅ、いま何時")  # 聞き違いの形：残す
    records = sorted((tmp_path / "a3").glob("*.json"))
    assert len(records) == 2
    assert {json.loads(r.read_text(encoding="utf-8"))["why"] for r in records} == {"名前"}


def test_a_voice_after_quiet_minutes_says_why_it_was_kept(monkeypatch, tmp_path):
    import familiar_agent.tools.local_stt as stt

    now = [1000.0]
    monkeypatch.setattr(stt.time, "monotonic", lambda: now[0])
    cfg = _cfg(tmp_path, on=False, keep=500)
    cfg.save_audio_until = "2999-12-31"
    engine = _engine(vad_says=[], cfg=cfg)
    _write_text(engine, "おはよう")
    now[0] += 301.0
    _write_text(engine, "おはよう")
    (record,) = (tmp_path / "a3").glob("*.json")
    assert json.loads(record.read_text(encoding="utf-8"))["why"] == "静かなあと"


def test_without_names_nothing_counts_as_the_name(monkeypatch, tmp_path):
    """呼び名が無いとき（ME.md に「名前：」が無い）、語の組の先頭の組を名前とみなさない（見直しの指摘）。"""
    import familiar_agent.tools.local_stt as stt

    now = [1000.0]
    monkeypatch.setattr(stt.time, "monotonic", lambda: now[0])
    cfg = _cfg(tmp_path, on=False, keep=500)
    cfg.save_audio_until = "2999-12-31"
    cfg.word_groups = (("-", ("えーと",)),)
    engine = _engine(vad_says=[], cfg=cfg)
    _write_text(engine, "テレビの音")
    now[0] += 4.0
    _write_text(engine, "えーと、それで")
    assert not list((tmp_path / "a3").glob("*.wav"))
