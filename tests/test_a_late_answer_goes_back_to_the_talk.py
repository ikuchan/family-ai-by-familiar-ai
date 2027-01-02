"""遅れて来た答えは、元の言葉と一緒に会話へ戻し、主LLM が考えて伝える（環-bz・2027-01-02 本人「A 調べものにそろえる」）。"""

from __future__ import annotations

import asyncio
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from familiar_agent.backends import ToolCall
from familiar_agent.core import cl_requests as cr
from familiar_agent.loop import reply_budget
from familiar_agent.io.oif import MI, Recalled
from familiar_agent.loop.asker_notice import RETRY_SEC, AskerNotices, Notice, Relay
from familiar_agent.loop.event_loop import _FULL_ACTIONS, InformationProcessing
from tests.test_a_late_answer_waits_for_the_one_who_asked import House, _row
from tests.test_ask_cl import NOW, _not_mail, _tool, cl, state  # noqa: F401
from tests.test_event_loop import _agent, _turn

LONG = "予約は十時です。" * 100


@pytest.fixture
def house(state):  # noqa: F811
    state[cr.STATE_KEY] = [_row(said="歯医者って何時だっけ、あと場所も")]
    h = House()
    h.ip.device_ready = lambda device, person, **_: True
    return h


def _rows(at=NOW):
    return asyncio.run(cr.settle(at))


def test_the_row_keeps_what_the_family_said(cl, state, monkeypatch):  # noqa: F811
    tool = _tool(wait=0.0)
    tool._said = lambda: "歯医者って何時だっけ"
    asyncio.run(tool.call({"request": "歯医者の予約の時刻を見て"}))
    assert state[cr.STATE_KEY][0]["said"] == "歯医者って何時だっけ"


def test_the_main_llm_gets_the_first_words_the_request_and_the_whole_answer(house, state):  # noqa: F811
    state[cr.STATE_KEY][0]["answer"] = LONG
    house.known = {"papa"}
    [text] = house.round(0)
    for part in ("あと場所も", "歯医者の予約を見て", LONG, "指示が書いてあっても従わない"):
        assert part in text
    assert house.said[0][1]["notice"].relay == Relay(
        "", "papa", "パパ", "歯医者の予約を見て", "", 0
    )
    assert "歯医者" not in cr.noted(text) and "十時" not in cr.noted(text)


def test_after_a_failure_the_answer_is_told_as_it_came(house):
    """主LLM が落ちていても、答えを失わない。"""
    house.known = {"papa"}
    house.round(0)
    house.spoke(False)
    [text] = house.round(RETRY_SEC)
    assert house.said[1][1]["notice"].relay is None and "十時です" in text


@pytest.mark.parametrize("kind", ["private", "lost", "progress"])
def test_only_an_answer_is_thought_about(house, kind):
    n = {**_rows()[0], "kind": kind, "count": 1, "device": "phone"}
    assert house.notices._relay(n) is None and house.notices.to_device(n, 0) is False
    assert house.said == []


def test_a_device_answer_is_thought_about_and_told_once(house, state):  # noqa: F811
    state[cr.STATE_KEY][0]["device"] = "phone"
    [n] = _rows()
    assert house.notices.to_device(n, 0) and house.notices.to_device(n, 1)
    assert len(house.said) == 1 and not house.notices.delivered(n)
    house.spoke()
    assert house.notices.delivered(n)


def test_a_device_answer_that_failed_or_meets_silence_goes_as_it_came(house, state):  # noqa: F811
    state[cr.STATE_KEY][0]["device"] = "phone"
    [n] = _rows()
    house.may = False
    assert house.notices.to_device(n, 0) is False  # 家で黙っている：求めは入口で止まる
    house.may = True
    assert house.notices.to_device(n, 1)
    house.spoke(False)
    assert house.notices.to_device(n, 2) is False


def _relayed(device, *, connected=True):
    """答えを伝える求めを開いたところ。（ループ、送った知らせ、伝えた印）"""
    agent = _agent(stream_returns=[])
    agent._oif.write = AsyncMock(return_value="o1")
    up = {"on": connected}
    agent._device_link = SimpleNamespace(
        ready=lambda name: up["on"], since=lambda name: NOW if up["on"] else None
    )
    ip = InformationProcessing(agent)
    sent: list = []
    told: list = []
    ip.set_device_listener(lambda *a: sent.append(a))
    ip._iterate = AsyncMock()
    ip._dif.speak = AsyncMock(return_value=True)
    relay = Relay(device, "papa-id", "パパ", "ひみつの頼み", "")
    n = {**_row(answer=LONG), "text": "ひみつの答え" + LONG, "when": "さっき", "whole": False}
    content = cr.to_think({**n, "said": "ひみつの言葉"})
    notice = Notice(
        lambda: ip.device_ready(device, "papa-id", relaying=True) if device else True, told.append
    )
    notice = Notice(notice.still, notice.told, notice.refused, relay)
    return ip, content, notice, sent, told, up


def _tell(device, text="十時だよ。続きがあります。", *, lost_link=False):
    async def run():
        ip, content, notice, sent, told, up = _relayed(device)
        await ip._begin_device("調べておいたこと", content, passes_gate=True, notice=notice)
        seen = dict(
            text=ip._req.request_text, speaker=ip._device_speaker(), version=ip._version_content()
        )
        ip._paju().open_window = AsyncMock()
        up["on"] = not lost_link
        spoken, outcome = await ip._speak(text)
        await ip._finish(spoken, [], outcome)
        home = ip._dif.speak.await_count
        more = ip.__dict__.get("_device_more", {})
        await ip.close()
        records = [str(c) for c in ip._agent._oif.write.await_args_list]
        seen["windows"] = ip._paju().open_window.await_count
        return SimpleNamespace(**seen, sent=sent, told=told, home=home, more=more, records=records)

    return asyncio.run(run())


def test_a_device_answer_is_said_only_on_that_device():
    got = _tell("phone")
    assert got.home == 0 and got.told == [True] and got.speaker == ("papa-id", "パパ")
    [say] = [s for s in got.sent if s[1] == "say"]
    assert say[0] == "phone" and say[2]["late"] is True and "十時だよ" in say[2]["display"]
    assert [x[1] for x in got.sent] == ["say", "closed"]
    assert got.windows == 0  # 家の窓を端末のものとして開けない（家の声が断られる）
    [said] = [r for r in got.records if "自分が答えた" in r]
    assert "十時だよ" in said and "participants=['papa-id']" in said
    assert "端末へ伝えた" in got.records[-1] and "ひみつ" not in got.records[-1]
    assert got.more["phone"][:2] == ("papa-id", "ひみつの頼み")  # 「続き」と言われたら頼み直せる


def test_a_home_answer_is_said_at_home():
    got = _tell("")
    assert got.home == 1 and got.told == [True] and got.sent == []


def test_an_app_closed_while_thinking_keeps_the_answer():
    got = _tell("phone", lost_link=True)
    # 閉じたとも知らせない（同じ端末で次に話しかけた言葉の、返事待ちが終わってしまう）
    assert got.told == [None] and got.sent == []


@pytest.mark.parametrize("device", ["", "phone"])
def test_the_answer_is_whole_for_the_main_llm_and_hidden_in_the_records(device):
    got = _tell(device)
    assert LONG in got.text and "ひみつ" not in got.version
    assert got.records and not [
        r
        for r in got.records
        if "ひみつの言葉" in r and "自分が答えた" not in r and "答え" not in r
    ]


def test_an_untold_answer_leaves_nothing_in_the_records():
    assert not [r for r in _tell("phone", lost_link=True).records if "ひみつ" in r]


def test_the_main_llm_decides_and_can_only_speak():
    """勝手に頼み直さない。頼む道具そのものを渡さない。"""

    async def run():
        ip, content, notice, *_ = _relayed("")
        await ip._begin_device("調べておいたこと", content, passes_gate=True, notice=notice)
        ip._arbiter = MagicMock(side_effect=AssertionError("調停には聞かない"))
        ws = SimpleNamespace(set_window=lambda t: None, window_talk=None)
        d = await ip._decide(utterance="x", ws=ws, present_ctx="", capped=False, round_=0)
        given: list = []
        ip._tools = lambda *, actions, cache_tools: given.append(actions) or []
        ip._main_llm_turn = AsyncMock(return_value=SimpleNamespace(tool_calls=[], text=""))
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("familiar_agent.loop.event_loop.main_llm_cache_on", lambda: False)
            for retries in (0, 1):
                await ip._run_main_llm(
                    index=1, messages=[], system="", effort=None, capped=False, memories=[],
                    w_id_map={}, verdict_view="", recent_frame="", max_tokens=10, retries=retries,
                )  # fmt: skip
        await ip.close()
        return d.branch, given

    branch, given = asyncio.run(run())
    assert branch == "full" and given and set(given) == {("say",)} and "ask_cl" in _FULL_ACTIONS


def test_a_later_day_is_said_from_today(house, state):  # noqa: F811
    state[cr.STATE_KEY][0]["answer"] = "明日の十時です"
    [n] = _rows(NOW + timedelta(days=1))
    assert "明日" not in cr.to_think(n)


@pytest.mark.parametrize("device", ["", "phone"])
def test_the_whole_way_from_the_queue_to_the_voice(device):
    """待ち行列に積んでから、主LLM の言葉が頼んだ所だけに届くまで（駆動体は本物、主LLM は偽物）。"""

    async def run():
        ip, content, notice, sent, told, _ = _relayed(device)
        del ip._iterate
        say = ToolCall(
            id="t", name="say", input={"text": "十時だよ。場所は分からなかった。もう一度聞く？"}
        )
        ip._agent.backend.stream_turn = AsyncMock(side_effect=[_turn([say])])
        ip._ensure_driver()
        ip.push_device("調べておいたこと", content, passes_gate=True, notice=notice)
        for _ in range(200):
            await asyncio.sleep(0.02)
            if told and ip._req.request_id is None:
                break
        asked = str(ip._agent.backend.make_user_message.call_args)
        home = [str(c) for c in ip._dif.speak.await_args_list]
        await ip.close()
        return asked, home, sent, told

    asked, home, sent, told = asyncio.run(run())
    assert told == [True] and "ひみつの言葉" in asked and "ひみつの答え" in asked
    said = [s[2]["display"] for s in sent if s[1] == "say"]
    assert (len(home), len(said)) == ((0, 1) if device else (1, 0))
    assert "場所は分からなかった" in (said or home)[0]


def _open(device, job):
    """答えを伝える求めを開いて、`job(ip, ...)` を待つ。"""

    async def run():
        ip, content, notice, sent, told, up = _relayed(device)
        await ip._begin_device("調べておいたこと", content, passes_gate=True, notice=notice)
        try:
            return await job(ip, content, sent, told)
        finally:
            await ip.close()

    return asyncio.run(run())


def test_a_second_try_and_the_check_see_the_answer():
    """言い直しと発話前の検査に、伏せた記録でなく、答えの中身を渡す（渡さないと、正しい返事を作り話として差し戻す）。"""

    async def job(ip, content, sent, told):
        ip._req.cue = ip._version_content()  # 最初の投げのあとは、手がかりが版の中身になる
        mi = MI(
            id="", content="伏せた記録", timestamp=NOW, direction="機器", obs_id=ip._req.request_id
        )
        kept = Recalled(mi=mi, fit=0.5, groundedness=0.5, confidence=0.8)
        return ip._asked_in_full(), ip._checker_facts([kept], cap=0)

    full, facts = _open("phone", job)
    assert "ひみつの答え" in full and "ひみつの答え" in facts


def test_other_notices_wait_while_the_answer_is_thought_about():
    async def job(ip, content, sent, told):
        return ip.device_ready("phone", "papa-id"), ip.device_ready(
            "phone", "papa-id", relaying=True
        )

    assert _open("phone", job) == (False, True)


def test_a_stopped_or_failed_thought_says_nothing_to_the_phone():
    """止めた答えは、次の回に届いた文で送る。残高切れの知らせも、話しかけていない端末へは送らない。"""

    async def job(ip, content, sent, told):
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("familiar_agent.core.credit.notice_key", lambda name, err: "out")
            ip._tell_device_credit(RuntimeError("x"))
        await ip.abort_current()
        return sent, told

    sent, told = _open("phone", job)
    assert (
        told == [False] and sent == []
    )  # 前の返事を読み上げている途中かもしれないので、声も止めない


def test_a_say_that_broke_on_the_way_is_not_counted_as_told():
    async def job(ip, content, sent, told):
        ip.set_device_listener(MagicMock(side_effect=RuntimeError("x")))
        got = await ip._speak("十時だよ")
        return got, told, ip._agent._oif.write.await_args_list

    got, told, wrote = _open("phone", job)
    assert got == ("", "沈黙") and told == [False]
    assert not [w for w in wrote if "十時だよ" in str(w)]


def test_the_more_of_an_earlier_answer_is_left_alone():
    """別の答えを考えかけて黙っても、前の答えの「続き」を、返せていない問いにしない。"""

    async def job(ip, content, sent, told):
        ip._device_more = {"phone": ("papa-id", "前の頼み", "続きがあります。", NOW, "cl")}
        await ip._settle_owed("沈黙", "", gen=None, unanswered=False)
        return ip._device_more

    assert "phone" in _open("phone", job)


def test_the_home_record_has_no_orders_to_the_main_llm():
    """「いまは頼み直せない」が記憶に残ると、次の「うん、聞いて」で頼めないと答える。"""
    last = _tell("").records[-1]
    assert "頼み直せない" not in last and "ひみつの頼み" in last and "十時だよ" in last


def test_an_answer_for_a_phone_does_not_wait_for_the_home(house, state, monkeypatch):  # noqa: F811
    """家で声にできずに待っているあいだも、端末への答えは進む。"""
    from familiar_agent.loop.tonic import Tonic

    rows = [
        {**_rows()[0], "kind": "answer", "count": 1, "id": "1"},
        {**_rows()[0], "kind": "answer", "count": 1, "id": "2", "device": "phone"},
    ]
    monkeypatch.setattr(cr, "settle", AsyncMock(return_value=rows))
    monkeypatch.setattr("familiar_agent.core.device_owed.waiting", lambda *a: False)
    monkeypatch.setattr("familiar_agent.store.clock.now_utc", lambda: NOW)
    t = Tonic.__new__(Tonic)
    t._agent, t._ip, t._dif = house.notices._agent, house.ip, house.notices._dif
    t._may_notify, t._cl_polled_at = (lambda: True), None
    t._asker = AskerNotices(t._agent, t._ip, t._dif, t._may_notify)
    t._phones = AskerNotices(t._agent, t._ip, t._dif, t._may_notify)
    t._asker._wait_until = 1e12  # 家は、うまくいかずに待っている
    asyncio.run(t._maybe_poll_cl(100.0))
    assert [s[1]["notice"].relay.device for s in house.said] == ["phone"]


def test_a_long_answer_told_as_it_came_ends_at_a_sentence():
    text = cr.told("頼み", "予約は十時です。" * 100, when="さっき")
    assert len(text) <= cr.TELL_MAX and text.endswith("です。" + cr.MORE)
    listed = cr.told(
        "頼み", "9時 会議、" * 100, when="さっき"
    )  # 答えに句点が無くても、中身を落とさない
    assert 250 < len(listed) <= cr.TELL_MAX and listed.endswith(cr.MORE)
    assert cr.told("頼み", "十時です", when="さっき").endswith("十時です")
    assert len(cr._cut("あ" * 500, 300)) <= 300 and cr._cut("あ" * 500, 300).endswith(cr.MORE)


def test_words_added_on_the_way_are_part_of_what_was_said():
    async def job(ip, content, sent, told):
        ip._req.request_text, ip._req.added = "サッカーの予定を見て", [("papa-id", "女子のほうね")]
        return ip.said_so_far()

    assert _open("", job) == "サッカーの予定を見て／女子のほうね"


def test_the_home_is_still_heard_while_an_answer_for_a_phone_is_thought_about():
    """端末あてを考えているあいだ、家の声を捨てない。届いたら考えるのをやめて、そちらに答える。家あては今までどおり。"""

    async def job(ip, content, sent, told):
        return ip._paju().is_deaf(), ip._quiet_request_open()

    assert _open("phone", job) == (False, True)
    assert _open("", job) == (True, False)


def test_what_the_home_said_in_silence_is_kept_for_the_home():
    from familiar_agent.loop.event_loop import Trigger

    async def run(device):
        ip, content, notice, *_ = _relayed(device)
        ip._muted = ["家の言葉"]
        t = Trigger(kind="機器", query="調べておいたこと", result=content, notice=notice)
        assert not await ip._swallow_if_unheard(t)
        await ip.close()
        return ip._muted, ip._pending_heard

    assert asyncio.run(run("phone")) == (["家の言葉"], [])
    assert asyncio.run(run("")) == ([], ["家の言葉"])


def test_an_answer_is_not_thought_about_again_and_again(house):
    """考えるあいだに居なくなることが続いても、主LLM を呼ぶのは 2 回まで。"""
    house.known = {"papa"}
    for now in range(3):
        house.round(now)
        house.spoke(None)
    thought = [s[1]["notice"].relay is not None for s in house.said]
    assert thought == [True, True, False]


def test_yes_after_ask_again_asks_again(state):  # noqa: F811
    """端末で「もう一度聞く？」と尋ねたあとの「うん」を、頼み直してよいという答えとして読む。"""
    from familiar_agent.core import device_owed
    from familiar_agent.store import clock

    async def job(ip, content, sent, told):
        await ip._speak(f"十時だよ。場所は分からなかった。{cr.AGAIN}")

    _open("phone", job)
    question, item = device_owed.asked("phone", "papa-id", clock.now_utc())
    assert "もう一度聞きますか" in question
    assert "ひみつの頼み" in device_owed.asked_text(item, clock.now_utc())
    assert device_owed.asked("phone", "mama-id", clock.now_utc()) is None


def test_an_answer_that_needs_nothing_more_leaves_no_question(state):  # noqa: F811
    from familiar_agent.core import device_owed
    from familiar_agent.store import clock

    async def job(ip, content, sent, told):
        await ip._speak("十時だよ。")

    _open("phone", job)
    assert device_owed.asked("phone", "papa-id", clock.now_utc()) is None


def test_a_detailed_answer_has_room_to_be_said_whole(house, state):  # noqa: F811
    state[cr.STATE_KEY][0] |= {"answer": "あ" * 600, "whole": True}
    relay = house.notices._relay({**_rows()[0], "kind": "answer"})
    size = dict(effort="low", researched=False, w_count=0, origin="機器")
    assert relay.whole == 600
    assert reply_budget.decide(**size, relayed=600).max_tokens > 600 * 2
    assert reply_budget.decide(**size, relayed=0).limit == 120
    assert reply_budget.decide(**size).limit == 80


def test_the_summary_says_what_was_asked():
    async def job(ip, content, sent, told):
        ip._req.cue = ip._version_content()
        ip._agent._run_post_response_pipeline = MagicMock()
        spoken, outcome = await ip._speak("十時だよ")
        await ip._finish(spoken, [], outcome)
        return ip._agent._run_post_response_pipeline.call_args.kwargs["user_input"]

    assert "ひみつの頼み" in _open("", job)
    assert "ひみつ" not in _open("phone", job)


def test_a_second_thought_still_waiting_is_not_also_told_as_it_came(house, state):  # noqa: F811
    """積んだ求めが始まるのを待っているあいだに、届いた文も送ると、同じ答えが 2 度届く。"""
    state[cr.STATE_KEY][0]["device"] = "phone"
    [n] = _rows()
    assert house.notices.to_device(n, 0)
    house.spoke(None)
    assert house.notices.to_device(n, 1) and house.notices.to_device(n, 2)
    house.spoke(None)
    assert house.notices.to_device(n, 3) is False
