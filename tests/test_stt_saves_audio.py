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
    cfg.names = ("パジュ",)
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
        "2027-01-03",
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
    cfg.names = ("パジュ",)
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


def _write_text(engine, text):
    def transcribe(a):
        engine._last_measures = (0.12, -0.5)
        return text

    engine._transcribe = transcribe
    asyncio.run(engine._write(_AUDIO))


def _kept(tmp_path, *texts, names=("パジュ", "はじゅ"), **over):
    cfg = _cfg(tmp_path, on=False, keep=500)
    cfg.save_audio_until = "2999-12-31"
    cfg.names = names
    for k, v in over.items():
        setattr(cfg, k, v)
    engine = _engine(vad_says=[], cfg=cfg)
    for text in texts:
        _write_text(engine, text)
    records = sorted((tmp_path / "a3").glob("*.json"))
    return [json.loads(r.read_text(encoding="utf-8")) for r in records]


def test_a_voice_that_sounds_like_the_name_is_collected(tmp_path):
    """集めるのは名前に似た声だけ（出-eh・2026-12-27 本人「A」）。静かなあとの声は、357 件聞いて呼んだ声が 0 件だった。

    **反証の側**：名前の無い声は残さない。"""
    got = _kept(tmp_path, "テレビの音", "アジュー、音楽かけて", "はじゅ、いま何時", "おはよう")
    assert [d["text"] for d in got] == ["アジュー、音楽かけて", "はじゅ、いま何時"]
    assert {d["why"] for d in got} == {"名前"}


def test_a_name_one_letter_off_is_collected_even_when_its_ending_differs(tmp_path):
    """文の頭が 1 字違いの名前なら、終わりの 2 音が違っても残す（出-eh・2026-12-27）。

    起こす判定は 1 字違いの名前と読んだのに、終わりの音だけを見ていた録音には残らず、12/19〜26 の 29 回のうち 26 回が
    抜けた。**反証の側**：文の途中にある 1 字違いの言葉は残さない（起こす判定も読まない）。"""
    # 区切りの直後の名前と、濁点だけが違う名前も、起こす判定は読む。
    said = ["パジョ、音楽かけて", "これでいいの？パジョ、いま何時", "パシュ、おはよう"]
    got = _kept(tmp_path, *said, "きのうパジョがね", names=("パジュ",))
    assert [d["text"] for d in got] == said


def test_without_names_nothing_counts_as_the_name(tmp_path):
    """呼び名が無いとき（ME.md に「名前：」が無い）、語の組の先頭の組を名前とみなさない（見直しの指摘）。"""
    groups = (("-", ("えーと",)),)
    assert _kept(tmp_path, "テレビの音", "えーと、それで", names=(), word_groups=groups) == []
