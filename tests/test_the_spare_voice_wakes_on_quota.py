"""回数切れで断られたときだけ、控えの声（SBV2）を起こす（環-by・2027-01-02・本人の決定）。

1 日 100 回の枠が尽きると、家のパジュが黙った（2027-01-02 9:24）。控えを起動時から置くとメモリを使い続けるので
（2026-11-10 に本人が外した）、断られたときに起こし、しばらく使わなければ止める。
"""

from __future__ import annotations

import asyncio
import io
import queue
import time
import wave
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from familiar_agent.tools import tts

QUOTA = RuntimeError(
    "429 RESOURCE_EXHAUSTED. Quota exceeded for metric: .../generate_requests_per_model_per_day, limit: 100"
)


@pytest.fixture
def home(monkeypatch):
    """偽の家：起こした数、作った文、応えるか、空きを持つ。"""
    h = SimpleNamespace(spawned=0, spoken=[], alive=False, error=QUOTA, gpu=6.0, ram=7.0, code=None)
    h.played = []

    def stream(**_kw):
        raise h.error

    def spawn(_cfg):
        h.spawned += 1
        h.proc = MagicMock()
        h.proc.poll.return_value = h.code
        h.proc.terminate.side_effect = lambda: setattr(h, "alive", False)
        h.asked = 0
        tts._sbv2_proc = h.proc

    def alive(_url):
        if h.spawned and not h.alive:
            h.asked += 1
            h.alive = h.asked >= 3  # 読み込みに少しかかる
        return h.alive

    async def post(_self, text):
        if not h.alive:
            raise OSError("つながらない")
        h.spoken.append(text)
        return b"RIFF"

    async def play(_self, path, output):
        h.played.append("録音" if path.endswith("spare_waking.wav") else "返事")
        h.output = output
        return ["local"]

    client = SimpleNamespace(models=SimpleNamespace(generate_content_stream=stream))
    monkeypatch.setattr(tts, "_gemini_client", lambda _key: client)
    monkeypatch.setattr(tts, "_spawn_sbv2", spawn)
    monkeypatch.setattr(tts, "_sbv2_is_alive", alive)
    monkeypatch.setattr(tts, "_SPARE_POLL_SEC", 0.01)
    monkeypatch.setattr(tts, "_free_gb", lambda: (h.gpu, h.ram))
    monkeypatch.setattr(tts.TTSTool, "_post_sbv2", post)
    monkeypatch.setattr(tts.TTSTool, "_play_paths", play)
    monkeypatch.setattr(tts, "_pw_play_binary", lambda: None)
    monkeypatch.setattr(tts, "_sbv2_proc", None)
    yield h
    tts.stop_sbv2_server()


def _tool(fallback: str = "sbv2") -> tts.TTSTool:
    return tts.TTSTool("", "", engine="gemini", gemini_api_key="g", fallback_engine=fallback)


def _say(tool: tts.TTSTool, text: str = "晴れです。") -> str:
    return asyncio.run(tool.say(text, output="local"))


def test_a_reply_refused_for_quota_is_spoken_by_the_spare(home):
    assert _say(_tool()).startswith("Said:")
    assert home.spawned == 1 and home.spoken == ["晴れです。"]


def test_it_is_woken_only_once(home):
    tool = _tool()
    _say(tool)
    _say(tool, "そうですね。")
    assert home.spawned == 1 and len(home.spoken) == 2


@pytest.mark.parametrize(
    "error",
    [
        "503 UNAVAILABLE",
        "429 RESOURCE_EXHAUSTED. Quota exceeded for metric: .../generate_requests_per_model, limit: 10",
        "402 RESOURCE_EXHAUSTED. prepayment credits are depleted",
    ],
)
def test_other_failures_do_not_wake_it(home, error):
    """1 分あたりの枠はすぐ戻り、残高切れは知らせが別にある。起こすのは 1 日の枠が尽きたときだけ。"""
    home.error = RuntimeError(error)
    assert "話せなかった" in _say(_tool())
    assert home.spawned == 0


def test_without_a_spare_nothing_is_woken(home):
    assert "話せなかった" in _say(_tool(fallback=""))
    assert home.spawned == 0


@pytest.mark.parametrize(("gpu", "ram"), [(1.5, 7.0), (6.0, 3.5)])
def test_it_is_not_woken_without_room(home, gpu, ram):
    """夜の学習が GPU を使っているあいだは起こさない。"""
    home.gpu, home.ram = gpu, ram
    assert "話せなかった" in _say(_tool())
    assert home.spawned == 0


def test_it_is_woken_with_the_room_the_home_usually_has(home):
    """パジュが動いている家の空きは 4.5〜7 GB（2027-01-02 実測）。"""
    home.ram = 4.5
    assert _say(_tool()).startswith("Said:")


def test_it_rests_after_a_while_without_use(home, monkeypatch):
    monkeypatch.setattr(tts, "_SPARE_REST_SEC", 0.05)

    async def scene():
        await _tool().say("晴れです。", output="local")
        assert not home.proc.terminate.called
        await asyncio.sleep(0.5)

    asyncio.run(scene())
    assert home.proc.terminate.called


def test_it_rests_even_if_it_never_spoke(home, monkeypatch):
    """起こしたあと話せずに終わっても、止まる（動いたまま残ると、メモリを使い続ける）。"""
    monkeypatch.setattr(tts, "_SPARE_REST_SEC", 0.05)

    async def broken(_self, _text):
        raise OSError("作れなかった")

    monkeypatch.setattr(tts.TTSTool, "_post_sbv2", broken)

    async def scene():
        await _tool().say("晴れです。", output="local")
        await asyncio.sleep(0.5)

    asyncio.run(scene())
    assert home.proc.terminate.called


def test_it_does_not_rest_while_speaking(home, monkeypatch):
    monkeypatch.setattr(tts, "_SPARE_REST_SEC", 0.1)

    async def slow(_self, _text):
        await asyncio.sleep(0.4)
        assert home.alive
        return b"RIFF"

    monkeypatch.setattr(tts.TTSTool, "_post_sbv2", slow)
    assert _say(_tool()).startswith("Said:")


def test_a_server_that_hangs_is_given_up_once(home, monkeypatch):
    """読み込めない控えを、返事のたびに待たない。"""
    monkeypatch.setattr(tts, "_sbv2_is_alive", lambda _url: False)
    monkeypatch.setattr(tts, "_SPARE_WAKE_SEC", 0.05)
    tool = _tool()
    _say(tool)
    home.proc.terminate.assert_called_once()
    home.proc.poll.return_value = 1
    _say(tool)
    assert home.spawned == 1


def test_the_echo_is_still_known_after_a_long_wait(home, monkeypatch):
    """起きるのを待つあいだに、自分の声の覚えが切れる（15 秒）。鳴らす直前に覚え直す。"""
    order: list[str] = []
    tool = _tool()
    monkeypatch.setattr(
        tool, "_voice_guard", SimpleNamespace(remember=lambda _t: order.append("覚えた"))
    )

    async def play(_self, _path, _output):
        order.append("鳴らした")
        return ["local"]

    monkeypatch.setattr(tts.TTSTool, "_play_paths", play)
    home.alive = True  # 合成だけを見る
    asyncio.run(tool._say_sbv2("晴れです。", "local"))
    assert order[:3] == ["覚えた", "覚えた", "鳴らした"]


def test_the_log_does_not_carry_the_reply(home, caplog):
    with caplog.at_level("INFO"):
        _say(_tool(), "ないしょの話です。")
    assert "ないしょ" not in caplog.text


def _wav(seconds: float = 0.5, rate: int = 44100) -> bytes:
    """控えが返す形の音（44.1 kHz）。"""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x10\x00" * int(rate * seconds))
    return buf.getvalue()


def _phone(home, monkeypatch, text: str = "晴れです。", tool=None, bad=None) -> list[bytes]:
    """端末への声を、終わりまで受け取る。`bad` は、2 つめのかたまりを作るときの失敗（例外か、返る音）。"""

    async def post(_self, part):
        if not home.alive:
            raise OSError("つながらない")
        home.spoken.append(part)
        if bad is not None and len(home.spoken) == 2:
            if isinstance(bad, Exception):
                raise bad
            return bad
        return _wav()

    monkeypatch.setattr(tts.TTSTool, "_post_sbv2", post)

    async def scene():
        return [c async for c in (tool or _tool()).voice_for_device(text)]

    return asyncio.run(scene())


def test_the_phone_hears_the_spare_too(home, monkeypatch):
    """端末への声も、回数切れなら家と同じ控えで作る（出-fj・本人の選択）。待ってほしいという録音も、家でなく端末へ送る。"""
    got = _phone(home, monkeypatch)
    assert home.spawned == 1 and home.spoken == ["晴れです。"]
    assert home.played == []  # 家では鳴らさない
    assert got[0] == b""  # ここからは溜めずに流す合図
    with wave.open(str(tts._SPARE_WAKING_WAV)) as w:
        seconds = w.getnframes() / w.getframerate()
    assert len(got[1]) / 48000 == pytest.approx(seconds, abs=0.01)
    assert len(got[2]) / 48000 == pytest.approx(0.5, abs=0.01)  # 24 kHz に直っている
    assert len(got) == 3


def test_an_awake_spare_answers_the_phone_at_once(home, monkeypatch):
    home.alive = True
    assert len(_phone(home, monkeypatch)) == 1


def test_a_long_answer_reaches_the_phone_in_parts(home, monkeypatch):
    home.alive = True
    text = "今日は晴れです。" * 30
    got = _phone(home, monkeypatch, text)
    assert len(got) == len(home.spoken) > 1 and "".join(home.spoken) == text


@pytest.mark.parametrize("why", ["空きが無い", "控えを置かない", "1 分の枠"])
def test_the_phone_gets_only_letters_when_the_spare_cannot_speak(home, monkeypatch, why):
    """声がそろわなければ、いままでどおり失敗を端末の口へ伝える（字だけ届く）。"""
    if why == "空きが無い":
        home.ram = 1.0
    if why == "1 分の枠":
        home.error = RuntimeError("429 RESOURCE_EXHAUSTED generate_requests_per_model, limit: 10")
    with pytest.raises(RuntimeError, match="RESOURCE_EXHAUSTED"):
        _phone(home, monkeypatch, tool=_tool("" if why == "控えを置かない" else "sbv2"))
    assert home.spawned == 0


def test_a_voice_cut_halfway_is_not_said_again_by_the_spare(home, monkeypatch):
    home.alive = True
    items: "queue.Queue[object]" = queue.Queue()
    for x in ((b"\x01\x00", "audio/L16;rate=24000"), QUOTA):
        items.put(x)
    monkeypatch.setattr(tts.TTSTool, "_gemini_items", lambda *_a, **_k: items)
    with pytest.raises(RuntimeError):
        _phone(home, monkeypatch)
    assert home.spoken == []


def test_a_server_that_dies_while_loading_is_not_tried_every_time(home, monkeypatch):
    monkeypatch.setattr(tts, "_sbv2_is_alive", lambda _url: False)
    tool = _tool()
    home.code = 1
    assert "話せなかった" in _say(tool)
    _say(tool)
    assert home.spawned == 1


def test_a_dead_spare_is_tried_again_even_if_the_family_keeps_talking(home, monkeypatch):
    """落ちた控えの片付けは、返事が続いても先へ延びない。"""
    home.code = 1
    monkeypatch.setattr(tts, "_SPARE_REST_SEC", 0.3)
    tool = _tool()

    async def scene():
        for _ in range(8):
            await tool.say("晴れです。", output="local")
            await asyncio.sleep(0.1)

    asyncio.run(scene())
    assert 2 <= home.spawned <= 4


def test_a_refusal_just_before_the_rest_keeps_it_awake(home, monkeypatch):
    monkeypatch.setattr(tts, "_SPARE_REST_SEC", 0.3)
    tts._wake_spare()
    time.sleep(0.2)
    tts._wake_spare()
    time.sleep(0.2)
    assert not home.proc.terminate.called


@pytest.mark.parametrize(("engine", "spare"), [("gemini", "sbv2"), ("elevenlabs", "")])
def test_only_gemini_has_a_spare_by_default(monkeypatch, engine, spare):
    """断られたときに起こす道は Gemini にしか無い。ほかの主では、起動時から置き続けることになるので置かない。"""
    from familiar_agent.config import TTSConfig

    monkeypatch.delenv("TTS_FALLBACK", raising=False)
    monkeypatch.setenv("TTS_ENGINE", engine)
    assert TTSConfig().fallback_engine == spare


def test_the_default_keeps_a_spare(monkeypatch):
    from familiar_agent.config import TTSConfig

    monkeypatch.delenv("TTS_FALLBACK", raising=False)
    monkeypatch.delenv("TTS_ENGINE", raising=False)
    assert TTSConfig().fallback_engine == "sbv2"


def test_the_family_is_told_to_wait_while_it_wakes(home, monkeypatch):
    """起きるまで 20 秒ほど黙るので、録音の一言を先に鳴らす（2027-01-02・本人「この言葉で鳴らす」）。"""
    told = []
    tool = _tool()
    monkeypatch.setattr(tool, "_voice_guard", SimpleNamespace(remember=told.append), raising=False)
    _say(tool)
    assert home.played == ["録音", "返事"] and home.output == tool.output
    assert tts.SPARE_WAKING in told  # 自分の声を家族の声と聞かない
    _say(tool, "そうですね。")  # 起きているあいだは鳴らさない
    assert home.played == ["録音", "返事", "返事"]
    assert tts._SPARE_WAKING_WAV.exists()


def test_a_long_reply_tells_the_family_only_once(home):
    """分けて話す返事は、1 つ目と 2 つ目の声を同時に頼む。両方が断られても、録音は 1 回だけ鳴る。"""
    _say(_tool(), "きょうは朝からよく晴れて、洗濯物がよく乾きます。" * 12)
    assert home.played[0] == "録音" and home.played.count("録音") == 1
    assert home.played.count("返事") >= 2


def test_it_is_not_told_after_the_reply_has_begun(home, monkeypatch):
    """1 つ目を話したあとで回数が切れたら、鳴らさない（起きたあとに「少し待ってね」と言ってしまう）。"""

    async def first_by_gemini(self, engine, text, output, *, careful=False):
        return "Said: 1 つ目"

    monkeypatch.setattr(tts.TTSTool, "_say_with", first_by_gemini)
    _say(_tool(), "きょうは朝からよく晴れて、洗濯物がよく乾きます。" * 12)
    assert home.spawned == 1 and "録音" not in home.played and home.played


def test_nothing_is_promised_when_it_cannot_wake(home, caplog):
    home.ram = 1.0
    _say(_tool())
    assert home.played == [] and "控えの声を起こせない" in caplog.text


def test_a_wake_that_fails_is_written_down(home, monkeypatch, caplog):
    home.code = 1  # 読み込めずに落ちた
    assert "話せなかった" in _say(_tool())
    assert home.played == [] and "話せなかった" in caplog.text


def test_a_broken_recording_does_not_stop_the_reply(home, monkeypatch):
    play = tts.TTSTool._play_paths

    async def broken(self, path, output):
        if path.endswith("spare_waking.wav"):
            raise OSError("鳴らせない")
        return await play(self, path, output)

    monkeypatch.setattr(tts.TTSTool, "_play_paths", broken)
    assert _say(_tool()).startswith("Said:")


def test_the_phone_hears_the_spare_when_gemini_goes_silent(home, monkeypatch):
    """断られずに、音が届かないまま終わったときも、家と同じく控えで話す。"""
    home.alive = True
    items: "queue.Queue[object]" = queue.Queue()
    items.put(None)
    monkeypatch.setattr(tts.TTSTool, "_gemini_items", lambda *_a, **_k: items)
    assert len(_phone(home, monkeypatch)) == 1


@pytest.mark.parametrize("bad", [OSError("500"), _wav(0.0), b"broken"])
def test_one_broken_part_does_not_cut_the_rest(home, monkeypatch, bad):
    """1 つのかたまりが作れなくても、残りは話す（家と同じ）。空の音は「溜めずに流す合図」なので渡さない。"""
    home.alive = True
    got = _phone(home, monkeypatch, "今日は晴れです。" * 40, bad=bad)
    assert len(home.spoken) > 2 and len(got) == len(home.spoken) - 1 and all(got)


def test_an_unreadable_spare_voice_is_not_called_a_success(home, monkeypatch, caplog):
    home.alive = True
    monkeypatch.setattr(tts.TTSTool, "_synth_sbv2", lambda _s, _t: _broken("ないしょの話"))
    with caplog.at_level("INFO"), pytest.raises(RuntimeError, match="RESOURCE_EXHAUSTED"):
        asyncio.run(_drain(_tool().voice_for_device("ないしょの話です。")))
    assert "控え（sbv2）で作った" not in caplog.text and "ないしょ" not in caplog.text


async def _broken(message: str) -> bytes:
    raise OSError(message)


async def _drain(voices) -> None:
    async for _ in voices:
        pass
