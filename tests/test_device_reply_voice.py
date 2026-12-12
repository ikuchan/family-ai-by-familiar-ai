"""端-c c5（案 A）：端末が頼んだときだけ、返事の声を機体が家と同じ合成で作り、端末へ音として送る（課題9 §8.12）。

本人の決定（2026-12-12）：返事の声は機体が作って端末へ送る（スマホが Gemini に頼む形はやめた）。声が家のパジュと同じこと
がいちばん大事。端末はトグルで「声で返す」と「生のまま／縮めて送る」を選ぶ。

- 端末は言葉（`say`）に `reply_voice`（`raw` 生のまま・`small` 縮めて送る）を添える。無ければ字だけ（いままでの端末）。
- 機体は、その端末へ返事（`say`）を送ったら、続けて声を送る：`voice`（形式）→ 音（バイナリ）→ `voice_end`（秒）。
  声を送り終えるまで、その端末へのほかの知らせ（`closed` など）は後ろで待つ（順番を崩さない）。
- 生のままは、合成から届いたそばから流す。縮めるのは、全部そろってから 1 つにまとめて送る。
- 合成が何も返さなければ、声は送らない（字だけ届く）。縮められなければ、生のまま送る。

動いているパジュの口には何も送らない。試験はポート 0 で自分の口を立て、合成は偽で差し込む。
"""

from __future__ import annotations

import asyncio
import json

import aiohttp
import pytest

from familiar_agent.io.device_link import DeviceLink

VOICE = {"model": "m-1", "voice": "v-1"}
CHUNKS = [b"\x01\x00" * 24000, b"\x02\x00" * 12000]  # 1 秒と 0.5 秒（24 kHz・16 bit・1 ch）


class _Synth:
    def __init__(self, chunks=CHUNKS) -> None:
        self.texts: list[str] = []
        self.chunks = chunks

    async def __call__(self, text: str):
        self.texts.append(text)
        for c in self.chunks:
            await asyncio.sleep(0)
            yield c


LEAD = bytes(9600)  # 声の頭に足す 0.2 秒の無音（24 kHz・16 bit・1 ch）


async def _encode(pcm: bytes) -> bytes:
    return b"\x1aE\xdf\xa3" + bytes([len(pcm) % 251])  # WebM の頭


async def _fail_encode(pcm: bytes) -> bytes:
    raise RuntimeError("縮められない")


def _run(body, synth, encode=_encode):
    async def push(device, text, speaker):
        return None

    async def go():
        link = DeviceLink(push, VOICE, host="127.0.0.1", port=0, synth=synth, encode=encode)
        assert await link.start()
        try:
            async with aiohttp.ClientSession() as session:
                return await asyncio.wait_for(
                    body(link, session, f"http://127.0.0.1:{link.port}"), 5.0
                )
        finally:
            await link.close()

    return asyncio.run(go())


async def _frames(ws, until="closed") -> list:
    """`until` の種類が届くまで、届いたものを並べる（字は dict、音は bytes）。"""
    got: list = []
    while True:
        msg = await asyncio.wait_for(ws.receive(), 2.0)
        if msg.type == aiohttp.WSMsgType.BINARY:
            got.append(msg.data)
            continue
        data = json.loads(msg.data)
        got.append(data)
        if data.get("type") == until:
            return got


async def _connect(session, url, voice):
    ws = await session.ws_connect(f"{url}/device?name=tab")
    await ws.receive()  # hello
    say = {"type": "say", "text": "天気は？", "speaker": ""}
    if voice is not None:
        say["reply_voice"] = voice
    await ws.send_json(say)
    await asyncio.sleep(0.05)  # 機体が言葉を読み、頼まれた声の形を覚えるまで
    return ws


def _kinds(got) -> list:
    return ["bytes" if isinstance(m, bytes) else m["type"] for m in got]


def test_a_raw_voice_follows_the_reply_and_comes_before_closed():
    synth = _Synth()

    async def body(link, session, url):
        ws = await _connect(session, url, "raw")
        link.send("tab", "say", {"text": "[cheerful] 晴れです", "display": "晴れです"})
        link.send("tab", "closed", {})
        return await _frames(ws)

    got = _run(body, synth)
    assert _kinds(got) == ["say", "voice", "bytes", "bytes", "voice_end", "closed"]
    assert got[1] == {"type": "voice", "format": "pcm_s16le", "rate": 24000}
    # 届いたそばから、そのまま流す。頭に 0.2 秒の無音を足す（端末の音の出口が温まるあいだに、出だしが切れない）
    assert got[2] + got[3] == LEAD + b"".join(CHUNKS)
    assert got[2].startswith(LEAD)
    assert got[4] == {"type": "voice_end", "seconds": 1.7}
    assert synth.texts == ["[cheerful] 晴れです"]  # 声にする字（家と同じ字を合成へ渡す）


def test_a_small_voice_is_sent_as_one_piece():
    synth = _Synth()

    async def body(link, session, url):
        ws = await _connect(session, url, "small")
        link.send("tab", "say", {"text": "晴れです", "display": "晴れです"})
        link.send("tab", "closed", {})
        return await _frames(ws)

    got = _run(body, synth)
    assert _kinds(got) == ["say", "voice", "bytes", "voice_end", "closed"]
    assert got[1] == {"type": "voice", "format": "webm_opus"}
    assert got[2].startswith(b"\x1aE\xdf\xa3")
    assert got[3] == {"type": "voice_end", "seconds": 1.7}


def test_a_small_voice_also_begins_with_silence():
    """縮める前の音の頭にも、0.2 秒の無音を足す。"""
    given: list[bytes] = []

    async def encode(pcm: bytes) -> bytes:
        given.append(pcm)
        return await _encode(pcm)

    async def body(link, session, url):
        ws = await _connect(session, url, "small")
        link.send("tab", "say", {"text": "晴れです", "display": "晴れです"})
        link.send("tab", "closed", {})
        return await _frames(ws)

    _run(body, _Synth(), encode=encode)
    assert given == [LEAD + b"".join(CHUNKS)]


def test_when_it_cannot_be_made_small_it_goes_raw():
    """縮められなければ、生のまま送る（声が届かないより、通信量が多いほうがよい）。"""

    async def body(link, session, url):
        ws = await _connect(session, url, "small")
        link.send("tab", "say", {"text": "晴れです", "display": "晴れです"})
        link.send("tab", "closed", {})
        return await _frames(ws)

    got = _run(body, _Synth(), encode=_fail_encode)
    assert _kinds(got) == ["say", "voice", "bytes", "voice_end", "closed"]
    assert got[1]["format"] == "pcm_s16le"
    assert got[2] == LEAD + b"".join(CHUNKS)


@pytest.mark.parametrize("voice", [None, "", "loud", 3])
def test_no_voice_unless_the_device_asks(voice):
    """**反証の側**：頼まない端末（いままでのアプリ）と、知らない頼み方には、字だけを送る。"""
    synth = _Synth()

    async def body(link, session, url):
        ws = await _connect(session, url, voice)
        link.send("tab", "say", {"text": "晴れです", "display": "晴れです"})
        link.send("tab", "closed", {})
        return await _frames(ws)

    got = _run(body, synth)
    assert _kinds(got) == ["say", "closed"]
    assert synth.texts == []


def test_turning_the_voice_off_stops_it():
    """端末はトグルを切り替えられる。最後に届いた言葉の頼み方に従う。"""
    synth = _Synth()

    async def body(link, session, url):
        ws = await _connect(session, url, "raw")
        await ws.send_json({"type": "say", "text": "もういい", "speaker": ""})
        await asyncio.sleep(0.05)
        link.send("tab", "say", {"text": "晴れです", "display": "晴れです"})
        link.send("tab", "closed", {})
        return await _frames(ws)

    got = _run(body, synth)
    assert _kinds(got) == ["say", "closed"]


def test_no_voice_when_nothing_comes_back():
    """合成が何も返さなければ（Gemini が答えない）、声の知らせは送らない。家も黙る。"""

    async def body(link, session, url):
        ws = await _connect(session, url, "raw")
        link.send("tab", "say", {"text": "晴れです", "display": "晴れです"})
        link.send("tab", "closed", {})
        return await _frames(ws)

    got = _run(body, _Synth(chunks=[]))
    assert _kinds(got) == ["say", "closed"]


def test_an_empty_reply_gets_no_voice():
    synth = _Synth()

    async def body(link, session, url):
        ws = await _connect(session, url, "raw")
        link.send("tab", "say", {"text": "  ", "display": ""})
        link.send("tab", "closed", {})
        return await _frames(ws)

    got = _run(body, synth)
    assert _kinds(got) == ["say", "closed"]
    assert synth.texts == []


def test_a_failing_synth_does_not_stop_the_link():
    async def broken(text):
        raise RuntimeError("合成が落ちた")
        yield b""  # pragma: no cover

    async def body(link, session, url):
        ws = await _connect(session, url, "raw")
        link.send("tab", "say", {"text": "晴れです", "display": "晴れです"})
        link.send("tab", "closed", {})
        return await _frames(ws)

    got = _run(body, broken)
    assert _kinds(got) == ["say", "closed"]


def test_a_synth_that_stops_halfway_still_ends_the_voice():
    """途中で止まっても、送った音のぶんで `voice_end` を送る（端末が待ち続けない）。"""

    async def halfway(text):
        yield CHUNKS[0]
        raise RuntimeError("途中で切れた")

    async def body(link, session, url):
        ws = await _connect(session, url, "raw")
        link.send("tab", "say", {"text": "晴れです", "display": "晴れです"})
        link.send("tab", "closed", {})
        return await _frames(ws)

    got = _run(body, halfway)
    assert _kinds(got) == ["say", "voice", "bytes", "voice_end", "closed"]
    assert got[3] == {"type": "voice_end", "seconds": 1.2}


def test_the_agent_hands_the_home_voice_to_the_link():
    """パジュは、家の声の部品（`_tts`）の端末への声の口を、端末の口へ渡す。声の部品が無ければ声は作らない。"""
    from familiar_agent.config import DeviceLinkConfig
    from tests.test_device_link import _agent

    class _Tts:
        def __init__(self) -> None:
            self.texts: list[str] = []

        async def voice_for_device(self, text):
            self.texts.append(text)
            yield b"\x01\x00"

    async def go():
        a = _agent(DeviceLinkConfig(port=0))
        a._tts = _Tts()
        await a.start_autonomy()
        link = a._device_link
        try:
            assert link._synth is not None
            got = [c async for c in link._synth("晴れ")]
            a._tts = None  # 声の部品が無い（鍵が無い）
            none = [c async for c in link._synth("晴れ")]
        finally:
            await a._close_device_link()
        return got, none

    got, none = asyncio.run(go())
    assert got == [b"\x01\x00"] and none == []


@pytest.mark.skipif(not __import__("shutil").which("ffmpeg"), reason="ffmpeg が無い")
def test_ffmpeg_makes_a_small_webm_opus():
    """縮める道具（ffmpeg）は、生の音を WebM に入れた Opus にする。通信量は生のままの 10 分の 1 より小さい。"""
    from familiar_agent.io.device_link import ffmpeg_opus

    import math

    pcm = b"".join(
        int(8000 * math.sin(i / 10)).to_bytes(2, "little", signed=True) for i in range(24000 * 3)
    )
    out = asyncio.run(ffmpeg_opus(pcm))
    assert out.startswith(b"\x1aE\xdf\xa3")
    assert len(out) < len(pcm) / 10


def test_ffmpeg_that_fails_raises(monkeypatch):
    from familiar_agent.io import device_link

    async def broken(*args, **kw):
        class _P:
            returncode = 1

            async def communicate(self, data):
                return b"", b"x"

        return _P()

    monkeypatch.setattr(device_link.asyncio, "create_subprocess_exec", broken)
    with pytest.raises(RuntimeError):
        asyncio.run(device_link.ffmpeg_opus(b"\x00\x00"))


class _Slow:
    """ゆっくり届く長い声（Gemini が長い返事を作っているところ）。"""

    def __init__(self) -> None:
        self.stopped = False

    async def __call__(self, text):
        try:
            for _ in range(200):
                await asyncio.sleep(0.02)
                yield b"\x01\x00" * 2400  # 0.1 秒ずつ
        finally:
            self.stopped = True


def test_the_voice_setting_survives_a_reconnect():
    """頼み方は端末の名前ごとに覚える。返事の前に端末がつなぎ直しても、声で返す。"""

    async def body(link, session, url):
        ws = await _connect(session, url, "raw")
        await ws.close()
        ws = await session.ws_connect(f"{url}/device?name=tab")
        await ws.receive()  # hello
        link.send("tab", "say", {"text": "晴れです", "display": "晴れです"})
        link.send("tab", "closed", {})
        return await _frames(ws)

    got = _run(body, _Synth())
    assert _kinds(got) == ["say", "voice", "bytes", "bytes", "voice_end", "closed"]


def test_a_refused_word_does_not_change_the_voice_setting():
    """断った言葉（空・長すぎる）は、頼み方を書き換えない。"""

    async def body(link, session, url):
        ws = await _connect(session, url, "raw")
        await ws.send_json({"type": "say", "text": "   ", "speaker": ""})  # 空なので断る
        assert json.loads((await ws.receive()).data)["type"] == "refused"
        link.send("tab", "say", {"text": "晴れです", "display": "晴れです"})
        link.send("tab", "closed", {})
        return await _frames(ws)

    got = _run(body, _Synth())
    assert _kinds(got) == ["say", "voice", "bytes", "bytes", "voice_end", "closed"]


def test_a_new_word_from_the_device_stops_the_old_voice():
    """端末から新しい言葉が届いたら、古い声をやめる。送った音のぶんで voice_end を送り、あとの知らせを待たせない。"""
    slow = _Slow()

    async def body(link, session, url):
        ws = await _connect(session, url, "raw")
        link.send("tab", "say", {"text": "長い返事", "display": "長い返事"})
        link.send("tab", "closed", {})
        assert json.loads((await ws.receive()).data)["type"] == "say"
        assert json.loads((await ws.receive()).data)["type"] == "voice"
        await ws.send_json({"type": "say", "text": "次の話", "speaker": "", "reply_voice": "raw"})
        got = await _frames(ws)
        return got

    got = _run(body, slow)
    kinds = _kinds(got)
    assert kinds[-2:] == ["voice_end", "closed"]
    assert slow.stopped
    assert got[-2]["seconds"] < 2.0  # 20 秒ぶんを作り切らずにやめた


def test_stopping_the_request_stops_the_voice_without_telling_the_device():
    """家の停止で求めを打ち切ったら（`hush`）、古い声をやめる。`hush` そのものは端末へ送らない。"""
    slow = _Slow()

    async def body(link, session, url):
        ws = await _connect(session, url, "raw")
        link.send("tab", "say", {"text": "長い返事", "display": "長い返事"})
        assert json.loads((await ws.receive()).data)["type"] == "say"
        assert json.loads((await ws.receive()).data)["type"] == "voice"
        link.send("tab", "hush", {})
        link.send("tab", "closed", {})
        return await _frames(ws)

    got = _run(body, slow)
    assert "hush" not in _kinds(got)
    assert _kinds(got)[-2:] == ["voice_end", "closed"]
    assert slow.stopped


def test_closing_the_link_still_sends_closed_after_a_long_voice():
    """パジュを止めるとき、作っている途中の声はやめ、待っている `closed` は送り終えてから閉じる。"""
    slow = _Slow()

    async def push(device, text, speaker):
        return None

    async def go():
        link = DeviceLink(push, VOICE, host="127.0.0.1", port=0, synth=slow, encode=_encode)
        assert await link.start()
        async with aiohttp.ClientSession() as session:
            ws = await _connect(session, f"http://127.0.0.1:{link.port}", "raw")
            link.send("tab", "say", {"text": "長い返事", "display": "長い返事"})
            link.send("tab", "closed", {})
            assert json.loads((await ws.receive()).data)["type"] == "say"
            assert json.loads((await ws.receive()).data)["type"] == "voice"
            closing = asyncio.create_task(link.close())
            got = await asyncio.wait_for(_frames(ws), 3.0)
            await closing
            return got

    got = asyncio.run(go())
    assert _kinds(got)[-2:] == ["voice_end", "closed"]


class _SlowWs:
    """送るたびに待たされる口（音を送っている途中に、やめる知らせが来るところ）。"""

    def __init__(self) -> None:
        self.sent: list = []
        self.closed = False
        self.gate = asyncio.Event()

    async def send_json(self, data):
        if data.get("type") == "voice_end":
            await asyncio.sleep(0.02)  # 送り切るのに時間がかかる（そのあいだに 2 度目にやめられる）
        self.sent.append(data)

    async def send_bytes(self, data):
        await self.gate.wait()  # 送り終わらない
        self.sent.append(bytes(data))


def _voice_task(ws):
    from familiar_agent.io.device_link import _Link

    link = DeviceLink(
        lambda *a: None, VOICE, host="127.0.0.1", port=0, synth=_Synth(), encode=_encode
    )
    lk = _Link(ws)
    return link, lk


@pytest.mark.parametrize("cancels", [1, 2])
def test_a_voice_stopped_while_sending_its_first_sound_still_ends(cancels):
    """最初の音を送っている途中でやめても（2 度やめられても）、voice を送ったなら voice_end も送る。"""

    async def go():
        ws = _SlowWs()
        link, lk = _voice_task(ws)
        task = asyncio.create_task(link._send_voice(lk, "tab", "晴れ", False))
        for _ in range(20):
            await asyncio.sleep(0)
        assert ws.sent == [{"type": "voice", "format": "pcm_s16le", "rate": 24000}]
        for _ in range(cancels):
            task.cancel()
            await asyncio.sleep(0)
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.05)
        return ws.sent

    sent = asyncio.run(go())
    assert sent[-1]["type"] == "voice_end"
    assert sent[-1]["seconds"] == 1.2  # 送りかけた最初の 1 秒ぶん（と頭の無音）


def test_stopping_while_a_sound_is_being_sent_closes_the_synth():
    """音を送っている途中でやめても、合成（の受け取り）を閉じる。閉じなければ Gemini は聞かれない音を作り続ける。"""
    closed: list[bool] = []

    async def synth(text):
        try:
            for _ in range(100):
                yield b"\x01\x00" * 2400
        finally:
            closed.append(True)

    async def go():
        ws = _SlowWs()
        link = DeviceLink(
            lambda *a: None, VOICE, host="127.0.0.1", port=0, synth=synth, encode=_encode
        )
        from familiar_agent.io.device_link import _Link

        task = asyncio.create_task(link._send_voice(_Link(ws), "tab", "晴れ", False))
        for _ in range(20):
            await asyncio.sleep(0)
        task.cancel()  # send_bytes で待っているところ
        with pytest.raises(asyncio.CancelledError):
            await task
        return list(closed)  # 後片付け（ごみ集め）を待たずに、やめた時点で閉じている

    assert asyncio.run(go()) == [True]
