"""端-c 段 c1：機体とアプリが、同じ口の形の見本（`tests/data/device_wire.json`）を読む（課題9 §6.6・§8）。

アプリの試験（`android/core` の `WireFixtureTest`）も同じ見本を読む。どちらかが口の形を変えれば、もう一方の試験が落ちる。

- 機体 → 端末：端末の口が送る字が、見本の字と 1 字も違わない。hello には、名前を呼ぶ合図に使う呼び名（`names`）と、
  話者のボタンに並べる家族の呼び名（`speakers`）を添える（端-c c2・アプリに家族の名前を書かない）。
- 端末 → 機体：アプリが作る字（見本）を、端末の口が言葉と話者として受ける。
- 名前の合図：アプリの聞き分け（見本の `heard`）が、機体の門の文頭の名前の決まりと同じ。
- 会話が続くあいだ：アプリが名前なしの声を送るあいだ（見本の `window_sec`）が、機体の窓の長さと同じ（端-c c3）。
- 端末の時計：タイマー（秒と名前）とアラーム（時と分と名前）の字が、アプリの読む字と同じ（端-c c6a）。
- 端末の Spotify：開く URI（空なら Spotify を開くだけ）の字が、アプリの読む字と同じ（端-c c6b 段 1）。
- 車の端末の行き先：名前（空なら消す）の字が、アプリの読む字と同じ（§8.15）。
- 考え中の合図：アプリが `cue` の種類で鳴らす音と間隔（見本の `beeps`・`beep_interval_sec`）が、機体の電子音と同じ（端-c c4）。
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import aiohttp

from familiar_agent.core.device_clock import clock_order
from familiar_agent.core.silence_rules import names_me
from familiar_agent.core.wake_strictness import is_name_only, is_name_repeat
from familiar_agent.core.device_place import Town, destination_order
from familiar_agent.io.device_link import DeviceLink

WIRE = json.loads((Path(__file__).parent / "data" / "device_wire.json").read_text("utf-8"))
TAB = "tablet-1"
_NOW = datetime(2026, 11, 26, 6, 0, tzinfo=timezone(timedelta(hours=9)))


def _run(body, push=None):
    async def noop(device, text, speaker, place=None):
        return None

    async def locate(lat, lon):
        # 見本の緯度経度（公の地点）を、見本どおりの市区町村にする（外へつながない）
        for s in WIRE["to_machine"]:
            if "located" in s and (round(s["place"]["lat"], 3), round(s["place"]["lon"], 3)) == (
                lat,
                lon,
            ):
                return Town(*s["located"])
        return None

    async def go():
        link = DeviceLink(
            push or noop,
            {"model": "m", "voice": "v"},
            host="127.0.0.1",
            port=0,
            names=lambda: WIRE["names"],
            speakers=lambda: ["ママ", "パパ"],
            locate=locate,
        )
        assert await link.start()
        try:
            async with aiohttp.ClientSession() as session:
                return await asyncio.wait_for(
                    body(link, session, f"http://127.0.0.1:{link.port}"), 5.0
                )
        finally:
            await link.close()

    return asyncio.run(go())


async def _raw(ws) -> str:
    return (await asyncio.wait_for(ws.receive(), 2.0)).data


def test_what_the_machine_sends_is_the_shared_sample_letter_for_letter():
    fm = WIRE["from_machine"]

    async def body(link, session, url):
        tab = await session.ws_connect(f"{url}/device?name={TAB}")
        assert await _raw(tab) == fm[0]  # hello・話せる
        link.window("")  # 家の窓
        assert await _raw(tab) == fm[6]
        phone = await session.ws_connect(f"{url}/device?name=phone-2")
        assert await _raw(phone) == fm[1]  # hello・話せない
        say = json.loads(fm[2])
        link.send(TAB, "say", {"text": say["text"], "display": say["display"]})
        assert await _raw(tab) == fm[2]
        link.send(TAB, "cue", {"kind": "recalling"})
        assert await _raw(tab) == fm[3]
        link.send(TAB, "closed", {})
        assert await _raw(tab) == fm[4]
        link.send(TAB, "refused", {})
        assert await _raw(tab) == fm[5]
        link.window(None)
        assert await _raw(tab) == fm[7]
        # 端末の時計アプリへの頼み（端-c c6a）。中身は `core/device_clock.clock_order` が作る
        kind, payload = clock_order("set_timer", {"after_minutes": 3, "label": "パスタ"}, now=_NOW)
        link.send(TAB, kind, payload)
        assert await _raw(tab) == fm[8]
        kind, payload = clock_order("set_alarm", {"at": "7時半", "label": "起こす"}, now=_NOW)
        link.send(TAB, kind, payload)
        assert await _raw(tab) == fm[9]
        # 端末の Spotify を開く（端-c c6b 段 1）。名前が無ければ URI は空
        link.send(TAB, "music", {"uri": "spotify:playlist:0000000000000000000000"})
        assert await _raw(tab) == fm[10]
        link.send(TAB, "music", {"uri": ""})
        assert await _raw(tab) == fm[11]
        # 車の端末の画面に出す行き先（§8.15）。空の名前は、行き先を消す
        link.send(TAB, "destination", destination_order({"name": "羽田空港"}))
        assert await _raw(tab) == fm[12]
        link.send(TAB, "destination", destination_order({"clear": True}))
        assert await _raw(tab) == fm[13]

    _run(body)


def test_what_the_app_sends_is_taken_as_words_and_speaker():
    got: list = []
    done = asyncio.Event()

    async def push(device, text, speaker, place):
        got.append((device, text, speaker, place))
        if len(got) == len(WIRE["to_machine"]):
            done.set()

    async def body(link, session, url):
        tab = await session.ws_connect(f"{url}/device?name={TAB}")
        await _raw(tab)
        # 1 つずつ受けを待つ（1 台が入口を待たせておける言葉は 3 つまで・見本はそれより多い）
        for n, sample in enumerate(WIRE["to_machine"], 1):
            await tab.send_str(sample["wire"])
            while len(got) < n:
                await asyncio.sleep(0.01)
        await asyncio.wait_for(done.wait(), 2.0)

    _run(body, push)
    # 居場所（緯度経度と車の中・2026-12-13）は、機体で市区町村を引き、一言にしてから入口へ渡す。添えていなければ None
    assert [(d, t, sp, p.note if p else "") for d, t, sp, p in got] == [
        (TAB, s["text"], s["speaker"], s.get("note", "")) for s in WIRE["to_machine"]
    ]
    assert [p.town.city if p.town else "" for _d, _t, _sp, p in got if p] == ["13101", ""]
    # アプリが打たれた字（typed）から落とす空白は、機体の端末の口が落とす空白と同じ
    assert all(s["typed"].strip() == s["text"] for s in WIRE["to_machine"])


def _machine_heard(text: str, names: list) -> str:
    if is_name_repeat(text, names) or not names_me(text, names, fuzzy=False):
        return "none"
    return "name_only" if is_name_only(text, names) else "named"


def test_the_app_hears_its_name_by_the_same_rule_as_the_machine_gate():
    names = WIRE["names"]
    for case in WIRE["wake"]:
        assert _machine_heard(case["text"], names) == case["heard"], case["text"]


def test_the_app_keeps_the_conversation_as_long_as_the_machine_window():
    """端-c c3：機体は端末に自分の窓が開いているかを送らない。アプリは同じ長さ（見本の `window_sec`）を自分で数える。"""
    from familiar_agent.core.wake_window import WAKE_WINDOW_SEC

    assert WIRE["window_sec"] == WAKE_WINDOW_SEC


def test_the_app_beeps_the_machine_sounds_at_the_machine_pace(monkeypatch):
    """端-c c4：端末は `cue` の種類で、機体と同じ電子音（`BEEP_WAVS`）を同じ間隔（`wait_beep_interval_seconds`）で鳴らす。"""
    import dataclasses

    from familiar_agent.config import AgentConfig
    from familiar_agent.core.reaction_cue import BEEP_WAVS

    assert WIRE["beeps"] == {kind: path.name for kind, path in BEEP_WAVS.items()}
    assert all(path.exists() for path in BEEP_WAVS.values())
    monkeypatch.delenv("WAIT_BEEP_INTERVAL_SECONDS", raising=False)
    field = next(
        f for f in dataclasses.fields(AgentConfig) if f.name == "wait_beep_interval_seconds"
    )
    assert WIRE["beep_interval_sec"] == field.default_factory()  # type: ignore[misc]


def test_the_reply_voice_is_the_shared_sample_letter_for_letter():
    """端-c c5：端末が言葉に添える声の頼み方（`reply_voice`）と、機体が送る声の知らせの字が、見本と同じ。"""
    rv = WIRE["reply_voice"]
    pcm = b"\x01\x00" * int(rv["pcm"]["rate"] * 1.5)  # 1.5 秒（見本の voice_end）
    assert rv["pcm"] == {"rate": 24000, "bits": 16, "channels": 1}

    async def synth(text):
        yield pcm

    async def encode(raw):
        return b"\x1aE\xdf\xa3"

    async def push(device, text, speaker, place=None):
        return None

    async def go():
        link = DeviceLink(
            push, {"model": "m", "voice": "v"}, host="127.0.0.1", port=0, synth=synth, encode=encode
        )
        assert await link.start()
        seen: list = []
        try:
            async with aiohttp.ClientSession() as session:
                tab = await session.ws_connect(f"http://127.0.0.1:{link.port}/device?name={TAB}")
                await _raw(tab)
                for sample, kind in zip(rv["to_machine"], rv["kinds"]):
                    assert (
                        json.loads(sample["wire"])["reply_voice"] == kind == sample["reply_voice"]
                    )
                    await tab.send_str(sample["wire"])
                    await asyncio.sleep(0.05)
                    link.send(TAB, "say", {"text": "晴れ", "display": "晴れ"})
                    await _raw(tab)  # say
                    seen.append(await _raw(tab))  # voice
                    await asyncio.wait_for(tab.receive(), 2.0)  # 音
                    seen.append(await _raw(tab))  # voice_end
        finally:
            await link.close()
        return seen

    seen = asyncio.run(go())
    fm = rv["from_machine"]
    assert seen == [fm["raw"], fm["end"], fm["small"], fm["end"]]
