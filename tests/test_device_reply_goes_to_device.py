"""端-b 段 1-ろ-2：端末の求めの返事は、家で声にせず、話しかけた端末へ返す（課題9 §4 の 3・b1・b2）。

- 返事の字は端末の受け手（`set_device_listener`）へ送り、家のスピーカーでも画面でも出さない。
- 考え中の合図は家で鳴らさず、「いま何の合図か」だけを端末へ送る（b1）。
- 家で音が出る道具（タイマーとアラームの止め方・ストップウォッチ・音楽・印刷）と確認の答えは、端末の求めでは使わない（仮）。
  タイマーとアラームを掛けるのは、端末の時計アプリへ頼む（端-c c6a・`tests/test_device_clock.py`）。
- 求めが閉じたら端末へ知らせる（返事の無いまま閉じても、端末が待ち続けない）。
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from familiar_agent.loop.actions import _HOME_ONLY_ACTIONS
from familiar_agent.loop.event_loop import InformationProcessing

pytestmark = pytest.mark.real_window

TAB = "tablet-1"


def _ip(device: str = TAB):
    a = MagicMock()
    a.config.agent_names = ["パジュ"]
    a.config.tts_gain = 1.0
    a._pmm.presence_status = MagicMock(return_value=[])
    ip = InformationProcessing(a)
    ip._dif = MagicMock()
    ip._dif.speak = AsyncMock(return_value="ok")
    ip._dif.say_recorded = AsyncMock(return_value=True)
    ip._dif.beep = AsyncMock(return_value=True)
    ip._req.trigger_kind = "発話"
    ip._req.device = device
    got: list = []
    ip.set_device_listener(lambda dev, kind, payload: got.append((dev, kind, payload)))
    shown: list = []
    ip.set_output(lambda text: shown.append(text), None)
    return ip, got, shown


def test_a_device_reply_is_not_voiced_at_home():
    ip, _, _ = _ip()
    assert asyncio.run(ip._say_aloud("晴れだよ")) is True
    assert asyncio.run(ip._say_aloud("時間切れ", recording="timeout")) is True
    ip._dif.speak.assert_not_called()
    ip._dif.say_recorded.assert_not_called()


def test_a_device_reply_goes_to_the_device_and_not_to_the_home_screen():
    ip, got, shown = _ip()
    ip._emit("晴れだよ")
    assert got == [(TAB, "say", {"text": "晴れだよ", "display": "晴れだよ"})]
    assert shown == []


def test_a_home_reply_is_still_voiced_and_shown_at_home():
    """**反証の側**：家の求めは、いままでどおり家で声にして画面に出し、端末へは送らない。"""
    ip, got, shown = _ip(device="")
    asyncio.run(ip._say_aloud("晴れだよ"))
    ip._emit("晴れだよ")
    ip._dif.speak.assert_awaited_once()
    assert shown == ["晴れだよ"] and got == []


def test_home_sound_tools_are_not_offered_to_a_device_request():
    ip, _, _ = _ip()
    ip._gated = lambda defs: defs or [{"name": "x"}]
    offered = set(ip._extra_actions())
    assert not offered & set(_HOME_ONLY_ACTIONS)
    assert "house_rules" in offered  # 音の出ない家の道具は使える
    ip._req.device = ""
    assert "set_timer" in set(ip._extra_actions())


def test_home_sound_tool_defs_are_not_given_to_the_main_llm_for_a_device():
    ip, _, _ = _ip()
    ip._ACTIONS = {
        "cancel_timer": lambda _ip: [{"name": "cancel_timer"}],
        "say": lambda _ip: [{"name": "say"}],
    }
    ip._gated = lambda defs: defs
    names = {d["name"] for d in ip._tools(actions=("say", "cancel_timer"), cache_tools=False)}
    assert names == {"say"}


def test_a_home_sound_tool_called_for_a_device_is_refused():
    ip, _, _ = _ip()
    ip._agent._timer_tool.call = AsyncMock(return_value=("掛けた", True))
    asyncio.run(ip._run_lookup_body("cancel_timer", {"id": "all"}, "止めて", None))
    ip._agent._timer_tool.call.assert_not_called()
    done = ip._triggers.get_nowait()
    assert done.kind == "完了" and done.failed


def test_the_waiting_cue_goes_to_the_device_once_per_kind():
    ip, got, _ = _ip()
    ip._agent.config.wait_beep_interval_seconds = 0.0
    kinds = iter(["a", "a", "b"])

    def child():
        try:
            return next(kinds)
        except StopIteration:
            ip._request_generation += 1  # 求めが閉じた
            return "b"

    ip._paju().thinking_child = child
    ip._never_speaks = lambda: False
    asyncio.run(asyncio.wait_for(ip._beep_while_waiting(ip._request_generation), timeout=2.0))
    ip._dif.beep.assert_not_called()
    assert [p for _, k, p in got if k == "cue"] == [{"kind": "a"}, {"kind": "b"}]


def test_the_waiting_cue_is_sent_again_after_a_reply_to_the_device():
    """端-c c4 の見直し：端末は返事が届くと合図を止めるので、返事のあとも同じ子で考え続けるなら、もう一度送る。"""
    ip, got, _ = _ip()
    ip._agent.config.wait_beep_interval_seconds = 0.0
    calls = {"n": 0}

    def child():
        calls["n"] += 1
        if calls["n"] == 2:
            ip._to_device("say", {"text": "ちょっと調べるね", "display": "ちょっと調べるね"})
        if calls["n"] > 3:
            ip._request_generation += 1  # 求めが閉じた
        return "a"

    ip._paju().thinking_child = child
    ip._never_speaks = lambda: False
    asyncio.run(asyncio.wait_for(ip._beep_while_waiting(ip._request_generation), timeout=2.0))
    assert [k for _, k, _ in got] == ["cue", "say", "cue"]


def test_the_device_is_told_when_its_request_closes():
    ip, got, _ = _ip()
    ip._tell_device_closed(ip._closing_device())
    assert (TAB, "closed", {}) in got
    got.clear()
    ip._req.device = ""
    ip._req.closed_told = False
    ip._tell_device_closed(ip._closing_device())
    assert got == []


def test_a_device_word_is_not_shown_as_heard_on_the_home_screen():
    ip, _, _ = _ip()
    heard: list = []
    ip.set_heard_listener(lambda text, ok: heard.append(text))
    ip._notify_heard("明日の天気は？", True, device=TAB)
    ip._notify_heard("おはよう", True)
    assert heard == ["おはよう"]


def test_a_device_asking_for_silence_is_told_home_is_not_silenced():
    """端末の「黙って」は家を黙らせないので、「静かにするね」と約束しない（b4・1-ろ-1 の続き）。"""
    from dataclasses import dataclass

    @dataclass
    class D:
        branch: str = "light"
        text: str = "わかった、静かにするね"
        silence_minutes: int = 15

    ip, _, _ = _ip()
    out = ip._with_silence_reply(D(), None)
    assert "静かにする" not in out.text
    ip._req.device = ""
    assert ip._with_silence_reply(D(), None).text == "わかった、静かにするね"


def test_the_device_gets_the_reply_without_stage_directions():
    ip, got, _ = _ip()
    ip._emit("（にっこり）晴れだよ")
    _, _, payload = got[0]
    assert "にっこり" not in payload["text"] and "にっこり" not in payload["display"]
    assert "晴れだよ" in payload["display"]


def test_the_device_is_not_offered_a_deep_search_after_its_request_closed():
    ip, _, _ = _ip()
    ip._req.spent_actions.add("search_deferred")
    ip._req.request_text = "明日の天気"
    ip._deep_available = lambda: True
    ip._paju().offer_waiting = lambda: False
    assert ip._deep_offer_material() is None
    ip._req.device = ""
    assert ip._deep_offer_material() is not None


def test_the_device_cue_is_sent_while_home_is_sounding():
    ip, got, _ = _ip()
    ip._agent.config.wait_beep_interval_seconds = 0.0
    ip._sounding = lambda: True
    calls = {"n": 0}

    def child():
        calls["n"] += 1
        if calls["n"] > 1:
            ip._request_generation += 1
        return "a"

    ip._paju().thinking_child = child
    ip._never_speaks = lambda: False
    asyncio.run(asyncio.wait_for(ip._beep_while_waiting(ip._request_generation), timeout=2.0))
    assert [p for _, k, p in got if k == "cue"] == [{"kind": "a"}]


def test_closed_is_not_sent_again_by_an_abort_after_the_request_closed():
    ip, got, _ = _ip()
    ip._req.request_id, ip._req.closed_told = None, True  # 閉じる所が閉じたを知らせた
    ip._background_tasks.add(MagicMock())
    ip._abort_lookups = AsyncMock()
    asyncio.run(ip.abort_current())
    assert not [k for _, k, _ in got if k == "closed"]
    ip._req.request_id, ip._req.closed_told = "obs-1", False  # 次の端末の求め
    asyncio.run(ip.abort_current())
    assert [k for _, k, _ in got if k == "closed"] == ["closed"]


def test_a_request_that_ends_without_closing_still_tells_the_device():
    """状態図が求めを開けなかった（頭が何もしていないまま）ときも、端末へ閉じたを知らせる。"""
    ip, got, _ = _ip()
    ip._to_state = AsyncMock()
    ip._req.request_id = "obs-1"
    asyncio.run(ip._hear_again())
    assert [k for _, k, _ in got] == ["closed"]


def test_an_abort_tells_the_device_it_had_before_waiting():
    """打ち切りを待つあいだに次の求め（家）が始まっても、閉じたと知らせるのは打ち切った求めの端末。"""
    ip, got, _ = _ip()
    ip._req.request_id = "obs-1"

    async def next_request_begins():
        ip._req.device = ""

    ip._abort_lookups = next_request_begins
    asyncio.run(ip.abort_current())
    # 作っている返事の声をやめる知らせ（端末へは送らない・端-c c5）のあとに、閉じたと知らせる
    assert got == [(TAB, "hush", {}), (TAB, "closed", {})]


def test_an_abort_of_a_home_request_tells_no_device():
    """**反証の側**：家の求めの打ち切りでは、端末の口へ何も渡さない。"""
    ip, got, _ = _ip()
    ip._req.request_id = "obs-1"
    ip._req.device = ""

    async def nothing():
        return None

    ip._abort_lookups = nothing
    asyncio.run(ip.abort_current())
    assert got == []


def test_a_device_saying_you_may_talk_is_told_home_stays_quiet():
    from dataclasses import dataclass

    @dataclass
    class D:
        branch: str = "light"
        text: str = "わかった、話すね"
        silence_minutes: int = 0
        lift_silence: bool = True

    ip, _, _ = _ip()
    ip._paju().silence_request = lambda: object()
    assert "話すね" not in ip._with_silence_reply(D(), None).text
    # 調停が解くと読まなくても、「話していいよ」の言葉そのもので（家の道と同じ・is_release）
    assert (
        "話すね"
        not in ip._with_silence_reply(D(lift_silence=False), None, utterance="話していいよ").text
    )
    # 家が黙っていなければ、「解けない」とは言わない
    ip._paju().silence_request = lambda: None
    assert ip._with_silence_reply(D(), None).text == "わかった、話すね"


def test_no_home_reaction_cue_for_a_device_request():
    ip, _, _ = _ip()
    ip._req.source = "voice"  # 端末の書き起こしを声として渡しても、家では鳴らさない
    assert ip._start_reaction_cue(()) is None
    ip._dif.start_thinking.assert_not_called()


def test_a_closed_request_is_not_closed_again_by_a_later_failure():
    ip, got, _ = _ip()
    ip._to_state = AsyncMock()
    ip._req.request_id, ip._req.closed_told = None, True  # もう閉じた（閉じたあとの例外）
    asyncio.run(ip._hear_again())
    assert got == []


def _failed_once():
    """端末の求めが、閉じる所に届かずに 1 度落ちた（`_hear_again`）。"""
    ip, got, shown = _ip()
    ip._to_state = AsyncMock()
    ip._abort_lookups = AsyncMock()
    ip._req.request_id = "obs-1"
    asyncio.run(ip._hear_again())
    return ip, got


def _closed(got):
    return [d for d, k, _ in got if k == "closed"]


def test_a_second_failure_of_the_same_request_does_not_close_it_again():
    """閉じる所に届かずに終わった求めが、次の求めの前にもう一度落ちても、端末へ閉じたを送り直さない（出-es 第 5 段・
    2026-12-11）。

    `_hear_again` は求めの番号を消さないので、番号だけを見ると 2 度目も閉じたを送った。端末は閉じたが届くと返事を待つのを
    やめ、預かった頼み（音楽）を渡す（`Talk.on`）。余分な閉じたは、次の求めの返事の前に待つのをやめさせ、頼みを早く
    渡しうる。
    """
    ip, got = _failed_once()
    asyncio.run(ip._hear_again())
    assert _closed(got) == [TAB]


def test_an_abort_after_a_failure_does_not_close_it_again():
    ip, got = _failed_once()
    ip._background_tasks.add(MagicMock())
    asyncio.run(ip.abort_current())
    assert _closed(got) == [TAB]


def test_the_next_request_is_told_once_after_a_failure():
    """**反証の側**：次の求め（別の端末）は、始めに印が戻るので、落ちれば閉じたが届く。前の求めの番号が残っていても、
    番号を付ける前に落ちても届く。"""
    ip, got = _failed_once()
    ip._req.device, ip._req.closed_told = "phone-2", False  # `_begin_request` が始めに置く 2 つ
    asyncio.run(ip._hear_again())
    asyncio.run(ip._hear_again())
    assert _closed(got) == [TAB, "phone-2"]


def test_the_next_request_begun_during_an_abort_keeps_its_own_closed():
    """打ち切りを待つあいだに次の端末の求めが始まっても、印は打ち切った求めに付け、次の求めは自分の閉じたを受ける。"""
    ip, got, _ = _ip()
    ip._req.request_id = "obs-1"

    async def next_request_begins():
        ip._req.device, ip._req.closed_told = "phone-2", False

    ip._abort_lookups = next_request_begins
    asyncio.run(ip.abort_current())
    assert _closed(got) == [TAB]
    ip._to_state = AsyncMock()
    asyncio.run(ip._hear_again())
    assert _closed(got) == [TAB, "phone-2"]


def _closing_request():
    """端末の求めを本物の始めで開き、閉じる所（`_finish`）まで流せる器。"""
    from tests.test_paju_state_follows_the_loop import _ip as _loop_ip

    ip = _loop_ip()
    got: list = []
    ip.set_device_listener(lambda dev, kind, payload: got.append((dev, kind)))
    ip._pending_device = TAB
    asyncio.run(ip._begin_request(kind="発話", text="x", utterance="x"))
    return ip, got


def test_the_close_tells_the_device_it_had_before_waiting():
    """閉じる所は、待つ前に送り先を取る。閉じるのを待つあいだに次の端末の求めが器を使い始めても、閉じたは閉じた求めの
    端末へ送り、次の求めには印を立てない。"""
    ip, got = _closing_request()
    close_final = ip._close_final

    async def next_request_begins(*a, **k):
        result = await close_final(*a, **k)
        ip._req.device, ip._req.closed_told = "phone-2", False
        return result

    ip._close_final = next_request_begins
    asyncio.run(ip._finish("晴れだよ", [], "独白", gen=ip._request_generation))
    assert [d for d, k in got if k == "closed"] == [TAB]
    assert ip._req.closed_told is False


def test_a_close_that_fails_halfway_still_tells_the_device_once():
    """閉じる途中で落ちても、閉じたは送る。落ちたあとの `_hear_again` は送り直さない。"""
    ip, got = _closing_request()
    ip._close_final = AsyncMock(side_effect=RuntimeError("最終版を書けなかった"))
    with pytest.raises(RuntimeError):
        asyncio.run(ip._finish("晴れだよ", [], "独白", gen=ip._request_generation))
    asyncio.run(ip._hear_again())
    assert [d for d, k in got if k == "closed"] == [TAB]


def test_an_abort_that_fails_still_tells_the_device_once():
    ip, got, _ = _ip()
    ip._req.request_id = "obs-1"
    ip._abort_lookups = AsyncMock(side_effect=RuntimeError("打ち切りが落ちた"))
    with pytest.raises(RuntimeError):
        asyncio.run(ip.abort_current())
    ip._to_state = AsyncMock()
    asyncio.run(ip._hear_again())
    assert _closed(got) == [TAB]


def test_a_failure_whose_state_send_fails_still_tells_the_device():
    ip, got, _ = _ip()
    ip._req.request_id = "obs-1"
    ip._to_state = AsyncMock(side_effect=RuntimeError("状態図が落ちた"))
    with pytest.raises(RuntimeError):
        asyncio.run(ip._hear_again())
    assert _closed(got) == [TAB]


def test_an_abort_hushes_the_device_voice_before_waiting():
    """作っている声をやめる知らせ（hush）は、打ち切りを待つ前に渡す。待つあいだに同じ端末の次の求めが始まっても、その声をやめない。"""
    ip, got, _ = _ip()
    ip._req.request_id = "obs-1"
    seen: list = []

    async def lookups():
        seen.extend(got)

    ip._abort_lookups = lookups
    asyncio.run(ip.abort_current())
    assert seen == [(TAB, "hush", {})]


def test_an_abort_while_the_request_is_closing_still_hushes_the_voice():
    """閉じる途中（閉じたと知らせる印はもう立った）で止めても、その端末の声はやめる（閉じたの知らせは 2 度送らない）。"""
    ip, got, _ = _ip()
    ip._req.request_id = "obs-1"
    ip._req.closed_told = True

    async def nothing():
        return None

    ip._abort_lookups = nothing
    asyncio.run(ip.abort_current())
    assert got == [(TAB, "hush", {})]
