"""端-c c5（案 A）：端末へ送る返事の声は、家と同じ字の整え方と同じ合成で作り、鳴らさずに生の音を返す（課題9 §8.12）。

本人の決定（2026-12-12）：声が家のパジュと同じことがいちばん大事。機体の声の部品（`TTSTool`）の同じ道を通す。

- 字の整え方は家と同じ（丸括弧のト書きを落とす・`_clean_for_speech`）。合成は家と同じ Gemini の逐次の受け取り（`_gemini_items`）。
- 家では鳴らさない（`pw-play` を起こさない）。生の音を、届いたそばから返す。WAV で届いたら、中の音だけを返す。
- 控えの声を置いていなければ、Gemini が答えないとき何も返さない（控えの声は `test_the_spare_voice_wakes_on_quota`）。
- 声にした字は、家の声の見張りに覚えさせない（家が話しているあいだ、見張りはいちばん新しい声とだけ比べるので、端末の声で
  上書きすると、家自身の声のかけらを人の言葉と取り違える）。
- 家の声が Gemini でなければ、端末へは声を作らない（家と同じ声にできないので）。
"""

from __future__ import annotations

import asyncio
import io
import queue
import wave

from familiar_agent.tools import tts
from tests.test_tts_gemini import _tool

PCM = b"\x10\x00" * 2400


def _items(*xs) -> "queue.Queue[object]":
    q: "queue.Queue[object]" = queue.Queue()
    for x in xs:
        q.put(x)
    return q


def _collect(tool, text) -> list[bytes]:
    async def go():
        return [c async for c in tool.voice_for_device(text)]

    return asyncio.run(go())


def test_the_device_voice_is_the_home_synthesis_without_playing(monkeypatch):
    tool = _tool()
    asked: list[str] = []

    def items(text, stop=None):
        asked.append(text)
        return _items((PCM, "audio/L16;rate=24000"), (PCM[:10], "audio/L16;rate=24000"), None)

    monkeypatch.setattr(tool, "_gemini_items", items)
    monkeypatch.setattr(
        tts, "_pw_play_binary", lambda: (_ for _ in ()).throw(AssertionError("家で鳴らした"))
    )
    remembered: list[str] = []
    monkeypatch.setattr(
        tts,
        "get_shared_voice_guard",
        lambda: type("G", (), {"remember": lambda self, t: remembered.append(t)})(),
    )

    got = _collect(tool, "晴れです（にっこり）")
    assert got == [PCM, PCM[:10]]
    assert asked == [tool._clean_for_speech("晴れです（にっこり）")]  # 家と同じ整え方
    assert "（" not in asked[0]
    assert remembered == []  # 家の声の見張りのいちばん新しい声を、端末の声で上書きしない


def test_a_wav_answer_gives_only_its_sound(monkeypatch):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(PCM)
    tool = _tool()
    monkeypatch.setattr(
        tool, "_gemini_items", lambda text, stop=None: _items((buf.getvalue(), "audio/wav"), None)
    )
    assert b"".join(_collect(tool, "晴れです")) == PCM


def test_nothing_when_gemini_does_not_answer(monkeypatch):
    """**反証の側**：Gemini が失敗したら何も返さない（控えの無い道具）。例外は呼び手（端末の口）が受ける。"""
    tool = _tool()
    monkeypatch.setattr(
        tool, "_gemini_items", lambda text, stop=None: _items(RuntimeError("落ちた"))
    )
    try:
        _collect(tool, "晴れです")
    except RuntimeError:
        pass
    else:
        raise AssertionError("失敗を黙って成功にした")


def test_nothing_when_gemini_goes_quiet(monkeypatch):
    tool = _tool()
    monkeypatch.setattr(tts, "_STREAM_IDLE_SEC", 0.05)
    monkeypatch.setattr(tool, "_gemini_items", lambda text, stop=None: _items((PCM, "audio/L16")))
    assert _collect(tool, "晴れです") == [PCM]  # 届いたぶんだけで終わる（待ち続けない）


def test_no_device_voice_when_home_does_not_speak_with_gemini(monkeypatch):
    tool = _tool(engine="elevenlabs")
    monkeypatch.setattr(
        tool,
        "_gemini_items",
        lambda text, stop=None: (_ for _ in ()).throw(AssertionError("Gemini を呼んだ")),
    )
    assert _collect(tool, "晴れです") == []


def test_nothing_to_say_after_cleaning(monkeypatch):
    tool = _tool()
    monkeypatch.setattr(
        tool,
        "_gemini_items",
        lambda text, stop=None: (_ for _ in ()).throw(AssertionError("空で呼んだ")),
    )
    assert _collect(tool, "（にっこり）") == []


def test_stopping_the_device_voice_stops_the_gemini_reader(monkeypatch):
    """声をやめたら（新しい言葉・打ち切り）、Gemini から受け取る側にも止める合図を渡す（聞かれない音を作り続けない）。"""
    tool = _tool()
    seen: dict = {}

    def items(text, stop=None):
        seen["stop"] = stop
        return _items((PCM, "audio/L16"), (PCM, "audio/L16"), None)

    monkeypatch.setattr(tool, "_gemini_items", items)

    async def go():
        gen = tool.voice_for_device("晴れです")
        first = await gen.__anext__()
        assert not seen["stop"].is_set()
        await gen.aclose()  # 呼び手がやめた
        return first

    assert asyncio.run(go()) == PCM
    assert seen["stop"].is_set()


def test_the_gemini_reader_stops_between_chunks_when_told(monkeypatch):
    """受け取る側（別のスレッド）は、止める合図を見たら、次の塊を受けずにやめる。"""
    import threading

    tool = _tool()
    stop = threading.Event()
    pulled: list[int] = []

    class _Stream:
        def __iter__(self):
            for i in range(50):
                pulled.append(i)
                if i == 2:
                    stop.set()
                part = type(
                    "P",
                    (),
                    {"inline_data": type("B", (), {"data": PCM, "mime_type": "audio/L16"})()},
                )()
                content = type("C", (), {"parts": [part]})()
                yield type("K", (), {"candidates": [type("Cand", (), {"content": content})()]})()

    client = type(
        "Cl",
        (),
        {"models": type("M", (), {"generate_content_stream": lambda self, **kw: _Stream()})()},
    )()
    monkeypatch.setattr(tts, "_gemini_client", lambda key: client)
    q = tool._gemini_items("晴れです", stop=stop)
    got = []
    while (item := q.get(timeout=2)) is not None:
        got.append(item)
    assert len(pulled) <= 4  # 50 塊ぶんを読み切らない


def test_a_wav_in_pieces_is_read_once_whole(monkeypatch):
    """WAV が何回かに分かれて届いたら、家と同じく全部そろえてから 1 つの WAV として読む。"""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(PCM * 3)
    whole = buf.getvalue()
    tool = _tool()
    monkeypatch.setattr(
        tool,
        "_gemini_items",
        lambda text, stop=None: _items(
            (whole[:100], "audio/wav"), (whole[100:], "audio/wav"), None
        ),
    )
    assert b"".join(_collect(tool, "晴れです")) == PCM * 3


def test_a_wav_at_another_rate_gives_no_voice(monkeypatch):
    """24 kHz でない WAV は、端末で違う高さに聞こえるので送らない（家と同じ声にならない）。"""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(PCM)
    tool = _tool()
    monkeypatch.setattr(
        tool, "_gemini_items", lambda text, stop=None: _items((buf.getvalue(), "audio/wav"), None)
    )
    assert _collect(tool, "晴れです") == []
