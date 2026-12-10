"""溜めてから鳴らす Gemini の道も、音が届かなくなったら待つのをやめる（出-es 第 3 段・2026-12-11）。

逐次に鳴らす道は、音が `_STREAM_IDLE_SEC` 届かなければ止める（出-by）。カメラのスピーカーへ出すときや `pw-play` が
無いときの、溜めてから鳴らす道（`_synth_gemini`）には、その見張りが無かった。Gemini が途中で黙ると、声の錠を握ったまま
返らず、パジュはそのあと話せなくなる。上限は逐次と同じ値を使い、新しい値は足さない。
"""

from __future__ import annotations

import asyncio
import threading
import time
from unittest.mock import MagicMock, patch

from familiar_agent.tools import tts
from tests.test_tts_gemini import _PCM, _chunk, _tool


def _say(tool, chunks):
    client = MagicMock()
    client.models.generate_content_stream.return_value = chunks
    played: list = []

    async def fake_play(path, gain=1.0):
        played.append(path)
        return True

    with (
        patch("familiar_agent.tools.tts._gemini_client", return_value=client),
        patch("familiar_agent.tools.tts._play_local", new=fake_play),
        patch("familiar_agent.tools.tts._pw_play_binary", return_value=None),
    ):
        started = time.monotonic()
        result = asyncio.run(asyncio.wait_for(tool.say("明日は晴れです"), timeout=60.0))
    return result, played, time.monotonic() - started


def test_a_silent_synthesis_gives_up_and_falls_back(monkeypatch, caplog):
    monkeypatch.setattr(tts, "_STREAM_IDLE_SEC", 0.2)
    stop = threading.Event()

    ended: list = []

    def stalled():
        yield _chunk(_PCM, "audio/pcm;rate=24000")
        if not stop.wait(30.0):  # 次の音が届かない
            ended.append(True)
        yield _chunk(_PCM, "audio/pcm;rate=24000")

    tool = _tool()
    tool.fallback_engine = "sbv2"
    spare: list = []

    async def _sbv2(text, output):
        spare.append(text)
        return "Said: 控え"

    tool._say_sbv2 = _sbv2  # type: ignore[method-assign]
    try:
        with caplog.at_level("WARNING"):
            result, played, took = _say(tool, stalled())
    finally:
        stop.set()
    # 細かい秒では測らない（全体テストの負荷で準備が遅れると揺れた）。止まりが終わる前に返ったかで見る
    assert not ended, "音が届くまで待ち続けた"
    # 本物の上限（10 秒）でなく、差し替えた上限で止めたこと。負荷で揺れないよう、線は 10 秒の手前に置く
    assert took < 9.0, f"差し替えた上限で止めていない（{took:.2f} 秒）"
    assert result == "Said: 控え" and spare == ["明日は晴れです"]
    assert not played  # 途中までの音は鳴らさない（控えが頭から言う）
    assert "音が届かない" in caplog.text


def test_a_slow_but_steady_synthesis_is_kept():
    """**反証の側**：届きが遅くても、上限より短い間で届き続ければ全部を鳴らす。"""

    def slow():
        for i in range(3):
            if i:
                time.sleep(0.1)
            yield _chunk(_PCM, "audio/pcm;rate=24000")

    result, played, _ = _say(_tool(), slow())
    assert result.startswith("Said:") and played


def test_a_wav_reply_still_plays():
    """**反証の側**：一括の WAV も、今までどおり鳴らす。"""
    wav = b"RIFF$\x00\x00\x00WAVEfmt " + b"\x00" * 32
    result, played, _ = _say(_tool(), iter([_chunk(wav, "audio/wav")]))
    assert result.startswith("Said:") and played
