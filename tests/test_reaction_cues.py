"""話しかけたら、聞こえた合図と反応の合図をすぐ流す（出-bg・2026-10-10・本人の決定）。

声で話しかけた言葉が門を通り、Jev が判断を始めたら機械音 A を鳴らし続ける。Jev が決めたら A を止め、決めた動作に合わせて
流す：黙る → なし・軽く返す／聞き返す／状態を伝える → 効果音 B・道具を使う → 作り置きの声（はいっ）・考えて返す →
作り置きの声（えっと）（出-de で 1 つずつにした）。キーボードの入力では鳴らさない。合図は軽量LLM が文を書く前に出す（遅くならない）。
作り置きの声のあとも最初のつなぎは省かない（出-bd ②で改めた・合図が鳴り終わってから 3 秒で出す）。返事の声は合図が終わってから流す。
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from familiar_agent.backends.jev import JevAnswer
from familiar_agent.core import reaction_cue as rc
from tests._arbiter_fakes import decide, ws_of

# ── どの合図を流すか ─────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("final", "cue"),
    [
        ("silent", rc.NONE),
        ("ask_back", rc.ACK),
        ("reply_light", rc.ACK),
        ("state_light", rc.ACK),
        ("play_music", rc.ACK),
        ("set_timer", rc.ACK),
        ("search_deferred", rc.ACK),
        ("music_suggestion_reply", rc.ACK),
        ("reply_full", rc.ACK),
    ],
)
def test_each_decision_has_its_cue(final, cue):
    """声（はいっ・えっと）は出さない（出-fh・2027-01-01 本人「言わないようにして」）。"""
    assert rc.cue_for(final) == cue


def test_the_sounds_are_in_the_package():
    files = rc.sound_files()
    # A・B・黙る音（出-dc）・話し中の音（端-b 段 1-は）・考えているの子の電子音 4（環-aw 第 1 段 項目 6。決めているは A）・
    # 道具の声 1・考える声 1
    assert len(files) == 10 and len(set(files)) == 10
    for path in files:
        assert path.exists(), path


def test_the_tool_voice_has_no_ryo():
    """「りょ」は外した。0.36 秒の SBV2 の声で「キョ」と聞こえ、合図として伝わらなかった（2026-10-12・本人）。"""
    assert "りょ" not in rc.TOOL_WORDS  # 2026-10-31 に 1 つだけにした（出-de）
    assert [p.name for p in rc.TOOL_WAVS] == ["react_tool_0.wav"]


def test_no_unused_tool_voice_is_left():
    """**反証の側**：使わない声のファイルが置き場に残っていない。"""
    left = sorted(p.name for p in rc.TOOL_WAVS[0].parent.glob("react_tool_*.wav"))
    assert left == [p.name for p in rc.TOOL_WAVS]


def test_the_tool_cue_is_always_hai():
    picked = {rc.sound_for(rc.TOOL).name for _ in range(50)}
    assert picked == {"react_tool_0.wav"}  # 1 つだけにした（出-de）


# ── 調停は、軽量LLM より前に決まったことを知らせる ─────────────────────────────


def _jev(answers: dict, ok: bool = True) -> MagicMock:
    jev = MagicMock()
    jev.available = True
    jev.ask = AsyncMock(return_value=JevAnswer(ok=ok, answers=answers))
    return jev


def _run(jev, *, writer_text=None):
    events: list[str] = []
    writer = MagicMock()

    async def complete(*a, **k):
        events.append("writer")
        return writer_text or '{"text": "はい", "tool_input": {"name": "ケイマン"}}'

    writer.complete = AsyncMock(side_effect=complete)
    d = asyncio.run(
        decide(
            jev=jev,
            writer=writer,
            utterance="パジュ、ケイマンかけて",
            origin="発話",
            extra_actions=("play_music",),
            on_decided=lambda final: events.append(f"decided:{final}"),
        )
    )
    return d, events


def _c(choice, conf=0.9):
    return {"choice": choice, "confidence": conf}


def test_the_decision_is_told_before_the_writer():
    _, events = _run(_jev({"meaning": _c("music"), "action_music": _c("play_music")}))
    assert events[0] == "decided:play_music"
    assert events.count("decided:play_music") == 1
    assert "writer" in events[1:]


def test_silence_is_told_and_nothing_is_written():
    _, events = _run(_jev({"meaning": _c("unformed", 0.2)}))
    assert events == ["decided:silent"]


def test_when_jev_does_not_answer_it_is_thinking():
    _, events = _run(_jev({}, ok=False))
    assert events == ["decided:reply_full"]


# ── 反復：声の発話でだけ A を鳴らし、決まったら止めて合図を流す ──────────────────────


class _FakeDIF:
    def __init__(self):
        self.events: list[str] = []

    def start_thinking(self):
        self.events.append("A 開始")
        return self

    def stop(self):
        self.events.append("A 停止")

    def play_cue(self, cue):
        self.events.append(f"合図 {cue}")


def _ip(*, source: str, kind: str = "発話"):
    from familiar_agent.loop.event_loop import InformationProcessing
    from tests.test_event_loop import _agent

    ip = InformationProcessing(_agent(stream_returns=[]))
    fake = _FakeDIF()
    # 本物の声の出口に、鳴らす口だけを差し込む（ほかの口はそのまま使う）。
    ip._dif.start_thinking = fake.start_thinking  # type: ignore[method-assign]
    ip._dif.play_cue = fake.play_cue  # type: ignore[method-assign]
    ip.cue_events = fake.events  # type: ignore[attr-defined]
    ip._req.trigger_kind = kind
    ip._req.source = source
    return ip


def _decide_with(ip, arbiter_decide, **kw):
    from familiar_agent.loop import arbiter as arb

    async def fake(self, inp, on_decided=None):
        return await arbiter_decide(on_decided)

    orig = arb.Arbiter.decide
    arb.Arbiter.decide = fake  # type: ignore[method-assign]
    try:

        async def go():
            try:
                return await ip._decide(
                    utterance="パジュ、ケイマンかけて",
                    ws=ws_of(**kw),
                    present_ctx="",
                    capped=False,
                    round_=1,
                )
            finally:
                await ip.close()

        return asyncio.run(go())
    finally:
        arb.Arbiter.decide = orig  # type: ignore[method-assign]


def _deciding(final):
    from familiar_agent.loop.arbiter import Decision

    async def run(on_decided):
        if on_decided is not None:
            on_decided(final)
        return Decision(branch="action", action=final, query="ケイマン")

    return run


def test_a_spoken_request_rings_then_cues():
    ip = _ip(source="voice")
    _decide_with(ip, _deciding("play_music"))
    assert ip.cue_events == ["A 開始", "A 停止", f"合図 {rc.ACK}", "A 停止"]


def test_a_light_reply_cues_the_sound_not_a_voice():
    ip = _ip(source="voice")
    _decide_with(ip, _deciding("reply_light"))
    assert f"合図 {rc.ACK}" in ip.cue_events


def test_silence_stops_the_sound_and_plays_nothing():
    ip = _ip(source="voice")
    _decide_with(ip, _deciding("silent"))
    assert ip.cue_events == ["A 開始", "A 停止", "A 停止"]


@pytest.mark.parametrize(("source", "kind"), [("keyboard", "発話"), ("", "情動"), ("", "機器")])
def test_no_sound_unless_spoken(source, kind):
    ip = _ip(source=source, kind=kind)
    _decide_with(ip, _deciding("play_music"))
    assert ip.cue_events == []


def test_no_sound_when_a_result_came_back():
    ip = _ip(source="voice")
    _decide_with(ip, _deciding("silent"), returned_lookups=(("play_music", False, "かけた"),))
    assert ip.cue_events == []


def test_the_sound_stops_even_when_the_arbiter_fails():
    ip = _ip(source="voice")

    async def boom(on_decided):
        raise RuntimeError("調停が落ちた")

    with pytest.raises(RuntimeError):
        _decide_with(ip, boom)
    assert ip.cue_events == ["A 開始", "A 停止"]


def test_the_sound_rings_only_once_per_request():
    ip = _ip(source="voice")
    _decide_with(ip, _deciding("reply_full"))
    ip.cue_events.clear()
    _decide_with(ip, _deciding("reply_full"))
    assert ip.cue_events == []


# ── つなぎ：作り置きの声のあとも最初のつなぎは省かない（出-bd ②で改めた）──────────────────────
#
# 出-bg では作り置きの声が最初のつなぎの役を済ませるとして省いていた。出-bd ②で、合図の声も音に数え、鳴り終わってから
# 3 秒黙ったらつなぎを出すことにしたので、省かない（`test_filler_gap_after_sound.py` が見る）。


# ── 声の出口：返事の声は合図が終わってから ───────────────────────────────────────


def test_a_reply_waits_for_the_cue(monkeypatch):
    from familiar_agent.io import dif as dif_mod

    order: list[str] = []

    async def slow_play(path, gain):
        order.append("合図 始め")
        await asyncio.sleep(0.05)
        order.append("合図 終わり")
        return True

    monkeypatch.setattr(dif_mod, "_play_wav", slow_play)
    tts = MagicMock()

    async def call(name, payload):
        order.append("返事")
        return "Said: x", None

    tts.call = AsyncMock(side_effect=call)
    d = dif_mod.DIF(tts=tts)

    async def go():
        d.play_cue(rc.ACK)
        await d.speak("はい、パパですね")

    asyncio.run(go())
    assert order == ["合図 始め", "合図 終わり", "返事"]


# ── 考える声から「んー」を外す（出-ce・2026-10-13・本人の決定ア）──────────────────


def test_the_think_word_is_eto():
    from pathlib import Path

    from familiar_agent.core import reaction_cue as rc

    assert rc.THINK_WORDS == ("えっと",)  # 「うーん」は外した（出-de・2026-10-31・本人）
    sounds = Path(rc.THINK_WAVS[0]).parent
    voices = ("Laomedeia", "Puck", "ja-jp-commercial-3", "ja-jp-csagent-8")
    for folder in (sounds, *(sounds / "voices" / v for v in voices)):
        got = sorted(p.name for p in folder.glob("react_think_*.wav"))
        assert got == ["react_think_0.wav"], folder


# ── 最初の反応は 道具の声 1 つと えっと だけ（出-de・2026-10-31・本人の決定）。前は道具の声が 4 つ・考える声が 2 つだった（出-ce）────────
# 道具の声は「はーい！」から「はいっ」に変えた（環-aw 第 1 段 項目 6・2026-11-09・本人が聞いて決めた）。


def test_the_tool_word_is_hai():
    from pathlib import Path

    assert rc.TOOL_WORDS == ("はいっ",)
    assert "はーい！" not in rc.TOOL_WORDS  # 反証の側：前の言葉は残っていない
    sounds = Path(rc.TOOL_WAVS[0]).parent
    voices = ("Laomedeia", "Puck", "ja-jp-commercial-3", "ja-jp-csagent-8")
    for folder in (sounds, *(sounds / "voices" / v for v in voices)):
        got = sorted(p.name for p in folder.glob("react_tool_*.wav"))
        assert got == ["react_tool_0.wav"], folder


# ── 名前を呼ばれたら、決める前にすぐ「はいっ」（出-fo・2027-01-02 本人「言ってほしい」「もっと早く」「名前を呼んだときだけ」）──


@pytest.mark.parametrize(
    ("named", "source", "device", "said"),
    [
        (True, "voice", "", True),
        (False, "voice", "", False),
        (True, "keyboard", "", False),
        (True, "voice", "phone", False),
    ],
)
def test_hai_is_said_as_soon_as_it_is_called(named, source, device, said):
    from familiar_agent.loop.event_loop import Trigger

    ip = _ip(source=source)
    ip._iterate = AsyncMock(return_value="")  # type: ignore[method-assign]

    async def go():
        fut = asyncio.get_running_loop().create_future()
        await ip._begin_utterance(
            Trigger(
                kind="会話入力",
                query="パジュ、明日の天気は？",
                source=source,
                named=named,
                device=device,
                future=fut,
            )
        )
        await ip.close()

    asyncio.run(go())
    assert ip.cue_events == ([f"合図 {rc.TOOL}"] if said else [])
    assert ip._req.hai is said and ip._req.cue_played is said


def test_hai_is_not_said_while_a_confirm_is_waiting(monkeypatch):
    """確認待ちでは耳が開いていて、自分の「はいっ」を確認への「はい」と聞きうるので言わない。"""
    ip = _ip(source="voice")
    ip._req.named = True
    monkeypatch.setattr(ip, "_confirm_answered_here", lambda: True)
    ip._say_hai()
    assert ip.cue_events == [] and ip._req.hai is False
    monkeypatch.setattr(ip, "_confirm_answered_here", lambda: False)
    ip._say_hai()
    assert ip.cue_events == [f"合図 {rc.TOOL}"]


def test_after_hai_the_sound_effect_is_not_played():
    ip = _ip(source="voice")
    ip._req.hai = True
    _decide_with(ip, _deciding("reply_full"))
    assert ip.cue_events == ["A 開始", "A 停止", "A 停止"]


def test_sounds_wait_for_hai_and_do_not_cut_it(monkeypatch):
    """「はいっ」のあいだは機械音も次の合図も待つ。待っている機械音を止めても「はいっ」は途切れない。"""
    from familiar_agent.io import dif as dif_mod

    log: list[str] = []

    async def play(path, *_a, **_k):
        log.append(f"始 {path.name}")
        await asyncio.sleep(0.05)
        log.append(f"終 {path.name}")
        return True

    monkeypatch.setattr(dif_mod, "_play_wav", play)

    async def go():
        dif = dif_mod.DIF()
        dif.play_cue(rc.TOOL)
        await asyncio.sleep(0.01)
        thinking = dif.start_thinking()
        await asyncio.sleep(0.01)
        thinking.stop()
        await dif.play_cue(rc.SILENT)

    asyncio.run(go())
    assert log == [
        "始 react_tool_0.wav",
        "終 react_tool_0.wav",
        "始 react_silent.wav",
        "終 react_silent.wav",
    ]
