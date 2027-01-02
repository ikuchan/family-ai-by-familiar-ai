"""箱の試しが、家のパジュと同じ回数の枠を使わないようにする（環-bx）。

家の声（Gemini の合成）は 1 日 100 回までで、試しが使い切ると家のパジュが黙る（2027-01-02 に起きた）。箱には家の鍵を渡さず、
声は字の数に合わせた長さの無音で返す。本物の声は、`sandbox.sh --real-voice 回数` のときだけ、試験用の鍵で、その回数まで使う。
"""

from __future__ import annotations

import itertools
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

#: 声の 1 字あたりの長さ（家の実測 7.36 秒・46 字から）と、生の音の形（24 kHz・16 bit・1 ch）。
SEC_PER_CHAR = 0.15
RATE = 24000


def _silence(text: str) -> Any:
    data = bytes(int(len(text) * SEC_PER_CHAR * RATE) * 2)
    part = SimpleNamespace(inline_data=SimpleNamespace(data=data, mime_type="audio/L16;rate=24000"))
    return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])


def _kept(chunks: Any, path: Path) -> Any:
    """本物の声を渡しながら、あとで聞けるように WAV で残す（箱には音の口が無い）。"""
    pcm = b""
    for chunk in chunks:
        for part in (chunk.candidates[0].content.parts or []) if chunk.candidates else []:
            blob = getattr(part, "inline_data", None)
            pcm += (blob.data or b"") if blob is not None else b""
        yield chunk
    if pcm.startswith(b"RIFF"):
        path.write_bytes(pcm)
        return
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm)


def install(real_voices: int = 0, out: "Path | None" = None) -> None:
    """Gemini の口を写しに替える。パジュを組む前に呼ぶ。本物の声は `out` に残す。"""
    from google import genai

    from familiar_agent.backends.gemini_decision import GeminiDecisionClient

    real = genai.Client
    used = itertools.count(1)

    class Voice:
        """`genai.Client` の代わり。合成だけができ、ほかの呼び出しは例外になる。"""

        def __init__(self, **kw: Any) -> None:
            self._real = real(**kw) if real_voices else None  # 捨てると接続が閉じるので持つ
            self.models = SimpleNamespace(generate_content_stream=self._stream)

        def _stream(self, *, model: str, contents: str, config: Any = None) -> Any:
            n = next(used)
            if self._real is not None and n <= real_voices:
                chunks = self._real.models.generate_content_stream(
                    model=model, contents=contents, config=config
                )
                return _kept(chunks, (out or Path()) / f"voice_{n}.wav")
            return iter([_silence(contents)])

    genai.Client = Voice  # type: ignore[misc, assignment]
    # 「返すか黙るか」は、鍵が無いときと同じく軽量LLM に聞く。
    GeminiDecisionClient.available = property(lambda _self: False)  # type: ignore[method-assign, assignment]
