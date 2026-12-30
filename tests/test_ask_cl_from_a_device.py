"""端末からも cl に頼め、遅れた答えはその端末へ返す（環-bj・2026-12-28 本人「B」「家のスピーカーは駄目」）。

「cl に」と言わない頼みは、調停が主LLM に渡し、頼みの文は主LLM が書く。
"""

from __future__ import annotations

import asyncio
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from familiar_agent.core import cl_requests as cr
from familiar_agent.core import utterance_meaning as um
from familiar_agent.loop.actions import _HOME_ONLY_ACTIONS
from familiar_agent.loop.event_loop import InformationProcessing, Trigger
from familiar_agent.tools.ask_cl import AskClTool
from tests.test_ask_cl import NOW, _not_mail, cl, state  # noqa: F401
from tests.test_device_link import _recv, _run
from tests.test_event_loop import _agent


def _asked(cl, monkeypatch, device):  # noqa: F811
    """`device` から頼み、道具の待ちが終わったあとに答えが来た形にする。道具の返りを返す。"""
    monkeypatch.setattr("familiar_agent.store.clock.now_utc", lambda: NOW)
    tool = AskClTool(
        speaker=lambda: "パパ",
        judge=object(),
        device=lambda: (device, "papa-id" if device else ""),
        wait_sec=0.0,
        poll_sec=0.05,
    )
    out, _ = asyncio.run(tool.call({"request": "メールのまとめ"}))
    cl[1]("三通あります", True)
    later = NOW + cr.FRESH + timedelta(seconds=1)
    monkeypatch.setattr("familiar_agent.store.clock.now_utc", lambda: later)
    return out


def _poll(monkeypatch, *, ready: bool):
    from familiar_agent.loop import prefetch
    from familiar_agent.loop.tonic import Tonic

    home: list = []
    monkeypatch.setattr(prefetch, "put", lambda item, now: home.append(item) or True)
    t = Tonic.__new__(Tonic)
    t._ip = SimpleNamespace(device_ready=lambda name, person: ready, tell_device_later=AsyncMock())
    asyncio.run(t._maybe_poll_cl(1000.0))
    return home, t._ip.tell_device_later


def test_a_device_request_may_ask_cl():
    assert "ask_cl" not in _HOME_ONLY_ACTIONS


def test_a_late_answer_goes_to_the_device_and_not_home(cl, state, monkeypatch):  # noqa: F811
    out = _asked(cl, monkeypatch, "phone")
    assert "そばに居る家族" not in out and "端末" in out
    home, told = _poll(monkeypatch, ready=True)
    assert home == []
    [call] = told.await_args_list
    assert call.args == ("phone", "さっき頼まれたことの答えです。三通あります", "papa-id")
    assert state[cr.STATE_KEY] == []


def test_a_late_answer_waits_while_the_device_is_away(cl, state, monkeypatch):  # noqa: F811
    """つながっていなければ、頼み中のまま残す。家では言わない。"""
    _asked(cl, monkeypatch, "phone")
    home, _ = _poll(monkeypatch, ready=False)
    assert home == [] and len(state[cr.STATE_KEY]) == 1


def test_a_lost_request_is_told_to_the_device_too(cl, state, monkeypatch):  # noqa: F811
    """届かなかった知らせも、家では言わない。"""
    _asked(cl, monkeypatch, "phone")
    state[cr.STATE_KEY][0]["id"] = "口の知らない番号"
    home, told = _poll(monkeypatch, ready=True)
    assert home == [] and "届かなかった" in told.await_args.args[1]


def test_a_home_request_is_still_told_at_home(cl, state, monkeypatch):  # noqa: F811
    """**反証の側**：家で声で頼んだときは、いまどおり家で知らせる（2026-12-18 本人）。"""
    out = _asked(cl, monkeypatch, "")
    assert "そばに居る家族" in out
    home, told = _poll(monkeypatch, ready=True)
    assert len(home) == 1 and told.await_count == 0


def _ip(connected: bool):
    a = _agent(stream_returns=[])
    a._device_link = SimpleNamespace(
        ready=lambda name: connected and name == "phone",
        since=lambda name: NOW if connected else None,
    )
    ip = InformationProcessing(a)
    sent: list = []
    ip.set_device_listener(lambda *args: sent.append(args))
    ip._write_said = AsyncMock(return_value="id")
    return ip, sent


def test_the_words_are_remembered_with_the_asker_only():
    """「詳しく教えて」と続けられるよう記憶に書く。居合わせた家の人（子どもなど）の面には載せない。"""
    ip, sent = _ip(True)

    async def go():
        await ip.tell_device_later("phone", "三通あります", "papa-id")
        await ip.close()

    asyncio.run(go())
    [said] = [x for x in sent if x[1] == "say"]
    assert [x[1] for x in sent][-2:] == [
        "say",
        "closed",
    ]  # アプリの耳を戻す（ふつうの返事と同じ終わり方）
    assert said[0] == "phone" and said[2]["display"] == "三通あります" and said[2]["late"]
    args = ip._write_said.await_args.args
    assert "三通あります" in args[0] and args[2]["participants"] == ["papa-id"]


def test_a_device_is_not_ready_while_away_or_waiting_for_a_reply():
    ip, _ = _ip(True)
    assert ip.device_ready("phone", "papa-id")
    ip._req.device, ip._req.speaker = "phone", (None, "パパ")  # その端末の求めが開いている
    assert not ip.device_ready("phone", "papa-id")
    assert not _ip(False)[0].device_ready("phone", "papa-id")


def test_an_answer_is_not_sent_twice_when_it_cannot_be_forgotten(cl, state, monkeypatch):  # noqa: F811
    """頼み中から外せなくても、見に行くたびに同じ答えを読み上げない。"""
    from familiar_agent.loop.tonic import Tonic

    _asked(cl, monkeypatch, "phone")
    monkeypatch.setattr(cr, "forget", lambda ids, now: False)
    t = Tonic.__new__(Tonic)
    t._ip = SimpleNamespace(device_ready=lambda name, person: True, tell_device_later=AsyncMock())
    asyncio.run(t._maybe_poll_cl(1000.0))
    asyncio.run(t._maybe_poll_cl(2000.0))
    assert t._ip.tell_device_later.await_count == 1


def test_an_answer_once_seen_survives_a_restart_of_cl(cl, state, monkeypatch):  # noqa: F811
    """端末が閉じているあいだに cl が起動し直しても、見た答えを「届かなかった」にしない。"""
    _asked(cl, monkeypatch, "phone")
    _poll(monkeypatch, ready=False)
    monkeypatch.setattr(cr, "replies", AsyncMock(return_value=None))  # 口が番号を忘れた
    _, told = _poll(monkeypatch, ready=True)
    assert told.await_args.args[1].endswith("三通あります")


def test_the_device_is_the_one_that_asked_not_the_one_now(cl, state, monkeypatch):  # noqa: F811
    """送る途中で家の求めに替わっても、頼んだ端末を覚える。"""
    now = {"device": ("phone", "papa-id")}

    async def slow(request_id, text, who, to=""):
        now["device"] = ("", "")
        return 200

    monkeypatch.setattr(cr, "send", slow)
    monkeypatch.setattr(cr, "replies", AsyncMock(return_value=[]))
    tool = AskClTool(
        speaker=lambda: "パパ", judge=object(), device=lambda: now["device"], wait_sec=0.0
    )
    asyncio.run(tool.call({"request": "メールのまとめ"}))
    assert state[cr.STATE_KEY][0]["device"] == "phone"


def test_the_link_is_ready_only_when_no_words_are_waiting():
    async def body(link, session, url):
        assert not link.ready("tab")
        ws = await session.ws_connect(f"{url}/device?name=tab")
        await _recv(ws)
        assert link.ready("tab") and not link.ready("ほか")
        link._pending["tab"] = 1  # 届いた言葉が入口を待っている
        assert not link.ready("tab")
        link._pending.clear()
        link.window("home")  # 家で話している最中に、横から読み上げない
        assert not link.ready("tab")

    _run(body)


def test_a_late_answer_is_voiced_only_if_the_app_stayed_open():
    """開き直した直後に、前の「声で返す」のまま読み上げない。開いたままなら声でも返す。"""

    async def body(link, session, url):
        voiced: list = []

        async def voice(*args, **kw):
            voiced.append(args)

        link._synth, link._send_voice = object(), voice
        ws = await session.ws_connect(f"{url}/device?name=tab")
        await _recv(ws)
        link._reply_voices["tab"] = "raw"  # 前のつながりで頼んだ声
        link.send("tab", "say", {"text": "三通", "display": "三通", "late": True})
        got = await _recv(ws)
        assert got == {"type": "say", "text": "三通", "display": "三通"} and voiced == []
        await ws.send_json({"type": "say", "text": "ねえ", "reply_voice": "raw"})
        while not link._links["tab"].heard:
            await asyncio.sleep(0.01)
        link.send("tab", "say", {"text": "三通", "display": "三通", "late": True})
        await _recv(ws)
        await asyncio.sleep(0.05)
        assert len(voiced) == 1

    _run(body)


def test_the_arbiter_offers_cl_only_when_it_can_be_asked():
    def actions(tools):
        qs = um.fanout_questions(music=False, camera=True, family=["パパ"], tools=tools)
        return {m for m in um.MEANINGS if "ask_cl" in str(qs.get(f"action_{m}"))}

    assert actions({"ask_cl"}) == {"research", "家族の情報源", "other", "look"}
    assert actions(set()) == set()


def test_choosing_cl_hands_the_request_to_the_main_llm():
    """調停は頼みの文を書けないので、考えて返す（主LLM）に読み替える。元の答え（記録）は変えない。"""
    answer = {
        "choice": "ask_cl",
        "confidence": 0.6,
        "probabilities": {"ask_cl": 0.6, "recall": 0.4},
    }
    got = um.cl_as_full(answer)
    assert (
        um.decide({"choice": "research", "probabilities": {"research": 1.0}}, got).final
        == "reply_full"
    )
    assert answer["choice"] == "ask_cl"
    other = {"choice": "recall", "probabilities": {"recall": 1.0}}
    assert um.cl_as_full(other) == other


def test_cl_is_a_candidate_when_the_tool_is_there():
    a = _agent(stream_returns=[])
    a._cl_tool = MagicMock()
    a._cl_tool.get_tool_definitions.return_value = [{"name": "ask_cl"}]
    ip = InformationProcessing(a)
    assert "ask_cl" in ip._extra_actions()
    a._cl_tool.get_tool_definitions.return_value = []
    assert "ask_cl" not in ip._extra_actions()


def test_the_record_keeps_what_jev_answered():
    """主LLM に渡しても、記録には Jev の答え（cl に頼む）のまま残す（あとで数えて直せるように）。"""
    from familiar_agent.loop.arbiter import Arbiter
    from tests.test_arbiter_utterance_by_meaning import _a, _jev
    from tests.test_arbiter_utterance_by_meaning import _run as _decide

    kept: list = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(Arbiter, "_keep", lambda self, *args, **kw: kept.append(args))
        d, _ = _decide(
            _jev({"meaning": _a("research", 0.9), "action_research": _a("ask_cl", 0.9)}),
            extra=("ask_cl",),
        )
    assert d.branch == "full"
    [args] = kept
    assert args[4]["action_research"]["choice"] == "ask_cl" and args[5] == "reply_full"


def test_words_added_under_another_name_keep_cl_from_being_asked():
    """共用の端末で、子どもが言い足した頼みを、パパの頼みとして cl に送らない（家の求めと同じ）。"""
    ip, _ = _ip(True)
    ip._req.device, ip._req.speaker = "phone", ("papa-id", "パパ")
    assert ip._one_speaker()
    ip._req.added_askers.add("パパ")
    assert ip._one_speaker()
    ip._req.added_askers.add("子")
    assert not ip._one_speaker()


def test_added_words_carry_the_name_pressed_for_them():
    ip, _ = _ip(True)
    ip._req.device, ip._req.speaker = "phone", ("papa-id", "パパ")
    ip._write_origin = AsyncMock(return_value="")
    ip._resolve_device_speaker = lambda name: ("child-id", "子")
    asyncio.run(ip._attach_to_request(Trigger(kind="発話", query="下書きも", speaker="子")))
    assert ip._req.added_askers == {"子"}
    assert ip._device_last == {"phone": "child-id"}


def test_an_answer_is_not_shown_to_the_next_person_on_a_shared_device():
    """最後にその端末で名前を押したのが別の人なら、頼んだ人が使うまで待つ。"""
    ip, _ = _ip(True)
    ip._device_last = {"phone": "child-id"}
    assert not ip.device_ready("phone", "papa-id")
    ip._device_last = {"phone": "papa-id"}
    assert ip.device_ready("phone", "papa-id")


def test_a_saved_answer_is_told_even_while_cl_is_down(cl, state, monkeypatch):  # noqa: F811
    """先に並んだ頼みで cl につながらなくても、もう持っている答えは届ける。"""
    _asked(cl, monkeypatch, "phone")
    _poll(monkeypatch, ready=False)  # 答えを持つ
    state[cr.STATE_KEY].insert(0, {**state[cr.STATE_KEY][0], "id": "先の頼み", "answer": ""})
    monkeypatch.setattr(cr, "replies", AsyncMock(side_effect=cr.Unreachable("x")))
    _, told = _poll(monkeypatch, ready=True)
    assert told.await_count == 1 and [x["id"] for x in state[cr.STATE_KEY]] == ["先の頼み"]


def test_a_late_answer_is_not_laid_over_a_question(cl, state, monkeypatch):  # noqa: F811
    """「答えますか？」の答えを待つあいだは送らない（「はい」がどちらへの答えか分からなくなる・環-br）。"""
    from familiar_agent.core import device_owed

    _asked(cl, monkeypatch, "phone")
    later = NOW + cr.FRESH + timedelta(seconds=1)
    device_owed.owe("phone", "papa-id", device_owed.QUESTION, "明日の天気は？", later)
    [x] = device_owed.due(later)
    device_owed.mark_asked(x, later)
    _, told = _poll(monkeypatch, ready=True)
    assert told.await_count == 0
    device_owed.clear(x["id"])
    _, told = _poll(monkeypatch, ready=True)
    assert told.await_count == 1
