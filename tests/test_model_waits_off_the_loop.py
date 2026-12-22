"""モデルを読み終えるのを、イベントループの上で待たない（環-be・2026-12-07）。

起動から 30〜70 秒のあいだに、ループ（GUI の主のスレッド）が 5〜37 秒止まっていた（11/28〜12/06 の起動 30 回で 23 回）。
20 秒を超えた 8 回のうち 7 回は、見えのエンコーダを読み終えた 0.01〜0.13 秒後に解けた。`VisualEncoder.embed` が
読み込みの待ち（`ensure()`）をループの上で呼んでいたので、起動直後に在席の見張りが写真を埋め込もうとすると、
先読みのスレッドが（ほかのモデルの読み込みの錠の後ろで）読み終えるまでループごと待った。止まっているあいだは声も
受けられず、検索の道具のつなぎ（MCP）が時間切れで外れた回もある（12/06 23:19）。
"""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace

from familiar_agent.recognition.visual_encoder import VisualEncoder
from familiar_agent.tools import stt


def _ticks_before(load_done: dict, coro_factory) -> "tuple[float, float]":
    """読み込みの待ちを含む呼び出しを走らせ、同じループのほかの仕事が回った時刻と、読み終えた時刻を返す。"""
    release = load_done.setdefault("release", threading.Event())
    ticked: dict = {}

    async def main():
        task = asyncio.create_task(coro_factory())
        # 呼び出しを先に走らせる（待ちがループの上なら、ここでループごと止まる）。
        await asyncio.sleep(0)
        ticked["at"] = time.monotonic()
        release.set()
        await task

    asyncio.run(main())
    return ticked["at"], load_done["at"]


def test_the_visual_encoder_waits_for_its_load_off_the_loop():
    enc = VisualEncoder()
    done: dict = {}
    entered = threading.Event()

    def slow_load():
        entered.set()
        done["release"].wait(1.0)  # ほかのモデルの錠の後ろで読んでいる先読み
        done["at"] = time.monotonic()
        return object()

    enc._load = slow_load  # type: ignore[method-assign]
    enc._embed_sync = lambda _path: [0.0]  # type: ignore[method-assign]
    done["release"] = threading.Event()
    enc.pre_warm()
    assert entered.wait(1.0)

    ticked_at, loaded_at = _ticks_before(done, lambda: enc.embed("x.jpg"))
    assert ticked_at < loaded_at  # 読み終える前に、ループはほかの仕事を回せた


def test_the_old_recording_path_waits_for_whisper_off_the_loop(monkeypatch):
    """**同じ形の 2 か所目**：古い録音の道（`STTTool`）も、書き起こしのモデルの読み込みをループの上で待たない。"""
    done: dict = {}

    def slow_load(_cfg):
        done["release"].wait(1.0)
        done["at"] = time.monotonic()
        return SimpleNamespace(transcribe=lambda *_a, **_k: ([], SimpleNamespace(duration=0.0)))

    monkeypatch.setattr(stt, "load_whisper_model", slow_load)
    tool = stt.STTTool(api_key="", engine="whisper", stt_config=SimpleNamespace())

    ticked_at, loaded_at = _ticks_before(done, lambda: tool._transcribe_whisper(b"\0\0"))
    assert ticked_at < loaded_at


def test_two_threads_asking_for_whisper_build_one_model(monkeypatch):
    """**見直しの指摘**：起動の先読みと書き起こしが同時に来ても、書き起こしのモデルの器は 1 つ（重みを二度読まない）。"""
    made: list = []

    class _Slow:
        def __init__(self, _cfg):
            time.sleep(0.1)  # 器を作るあいだに、もう 1 つのスレッドが来る
            made.append(self)

        def ensure(self):
            return self

    monkeypatch.setattr(stt, "_whisper", None)
    monkeypatch.setattr(stt, "_WhisperModel", _Slow)
    threads = [threading.Thread(target=stt.load_whisper_model, args=(None,)) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(2.0)
    assert len(made) == 1


def test_the_transcription_model_is_read_one_at_a_time_with_the_others(monkeypatch):
    """書き起こしのモデルも、ほかのモデルと同じ錠の中で読む（環-be・2026-12-22）。

    書き起こしと埋め込みの語彙を同時に読むと、どちらも遅くなり Python 全体が 7.8 秒止まった（別々なら 0.35 秒まで）。
    **反証の側**：ほかのモデルが錠を持っているあいだは読み始めず、離せば読む。
    """
    from familiar_agent.core import model_resource

    held: list[bool] = []
    monkeypatch.setattr(
        stt,
        "_build_whisper_model",
        lambda _cfg, _place: held.append(model_resource._HF_LOAD_LOCK.locked()) or object(),
    )
    monkeypatch.setattr(stt, "_whisper_place", lambda name: name)
    cfg = SimpleNamespace(whisper_model="m", whisper_device="cpu", whisper_compute_type="int8")
    with model_resource._HF_LOAD_LOCK:
        th = threading.Thread(target=stt._WhisperModel(cfg).ensure)
        th.start()
        th.join(0.2)
        assert held == []
    th.join(2.0)
    assert held == [True]
    assert not model_resource._HF_LOAD_LOCK.locked()


def test_the_transcription_model_is_found_before_waiting_in_line(monkeypatch):
    """控えの場所を決める（無ければ外から取る）のは錠の外。ネットの待ちで、ほかのモデルを止めない（環-be の見直し）。"""
    from familiar_agent.core import model_resource

    seen: list = []
    monkeypatch.setattr(
        stt,
        "_whisper_place",
        lambda name: seen.append(model_resource._HF_LOAD_LOCK.locked()) or f"/place/{name}",
    )
    monkeypatch.setattr(stt, "_build_whisper_model", lambda _cfg, place: seen.append(place))
    cfg = SimpleNamespace(whisper_model="m", whisper_device="cpu", whisper_compute_type="int8")
    stt._WhisperModel(cfg)._load()
    assert seen == [False, "/place/m"]


def test_the_transcription_model_does_not_wait_in_line_forever(monkeypatch, caplog):
    """ほかのモデルが読み終えなくても、上限を過ぎたら読む（耳が止まったままにならない・環-be の見直し）。"""
    from familiar_agent.core import model_resource

    model = object()
    monkeypatch.setattr(stt, "_whisper_place", lambda name: name)
    monkeypatch.setattr(stt, "_build_whisper_model", lambda _cfg, _place: model)
    monkeypatch.setattr(stt, "_LOAD_TURN_SEC", 0.05)
    cfg = SimpleNamespace(whisper_model="m", whisper_device="cpu", whisper_compute_type="int8")
    with model_resource._HF_LOAD_LOCK:
        assert stt._WhisperModel(cfg)._load() is model
        assert model_resource._HF_LOAD_LOCK.locked()  # 取れていない錠は離さない
    assert any("待たずに" in r.getMessage() for r in caplog.records)


def test_a_half_downloaded_transcription_model_is_fetched_again(monkeypatch, tmp_path):
    """取る途中で止まった控え（重みの無いフォルダ）は、そのまま使わず取り足す。そろっていれば外へ聞かない。"""
    import faster_whisper.utils

    asked: list[bool] = []

    def download(_name, local_files_only=False):
        asked.append(local_files_only)
        if not local_files_only:
            (tmp_path / "model.bin").write_bytes(b"x")
        return str(tmp_path)

    monkeypatch.setattr(faster_whisper.utils, "download_model", download)
    assert stt._whisper_place("large-v3") == str(tmp_path)
    assert asked == [True, False]
    asked.clear()
    assert stt._whisper_place("large-v3") == str(tmp_path)
    assert asked == [True]
