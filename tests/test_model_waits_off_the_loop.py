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
