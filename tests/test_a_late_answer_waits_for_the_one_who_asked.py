"""遅れて来た答えは、頼んだ人だと分かったときだけ伝える（環-bw・2027-01-01 本人）。"""

import asyncio
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from familiar_agent.core import cl_requests as cr
from familiar_agent.loop.asker_notice import AWAY_SEC, LOOK_SEC, RETRY_SEC, AskerNotices
from familiar_agent.tools.ask_cl import AskClTool
from tests.test_ask_cl import NOW, _not_mail, cl, state  # noqa: F401


class House:
    """家：だれが分かっているか、だれか居るか、いま話しているか。積まれた機器の求めを控える。"""

    def __init__(self):
        self.known, self.someone, self.may = set(), False, True
        self.said, self.called = [], []
        agent = SimpleNamespace(
            is_here=lambda p: p in self.known,
            someone_known=lambda: bool(self.known),
            _someone_here=lambda: self.someone or bool(self.known),
        )
        self.talking, self.told_to = False, []
        self.ip = SimpleNamespace(
            _req=SimpleNamespace(request_id=None),
            note_called=self.called.append,
            note_told=self.told_to.append,
            _paju=lambda: SimpleNamespace(window_open_at=lambda at: self.talking),
        )
        dif = SimpleNamespace(device=lambda kind, text, **k: self.said.append((text, k)))
        self.notices = AskerNotices(agent, self.ip, dif, lambda: self.may)

    def round(self, now, at=NOW):
        rows = asyncio.run(cr.settle(at))
        before = len(self.said)
        asyncio.run(self.notices.round(rows, now, at))
        return [t for t, _ in self.said[before:]]

    def spoke(self, done=True):
        self.said[-1][1]["notice"].told(done)


def _row(**k):
    return {
        "id": "a",
        "request": "歯医者の予約を見て",
        "at": (NOW - timedelta(minutes=5)).isoformat(),
        "device": "",
        "person": "papa",
        "who": "パパ",
        "name": "",
        "came": NOW.isoformat(),
        "answer": "十時です",
        **k,
    }


@pytest.fixture
def house(state):  # noqa: F811
    state[cr.STATE_KEY] = [_row()]
    return House()


def test_the_one_who_asked_hears_it_and_then_it_is_gone(house, state):  # noqa: F811
    house.known = {"papa", "mama"}  # ほかの家族と一緒でも言う
    [text] = house.round(0)
    assert "パパ" in text and "歯医者の予約を見て" in text and "十時です" in text
    assert house.said[0][1]["passes_gate"] is True
    assert state[cr.STATE_KEY]  # 声になるまでは消さない
    assert house.round(1) == []  # 伝えている最中に重ねない
    house.spoke()
    assert house.round(2) == [] and state[cr.STATE_KEY] == []


def test_another_family_member_hears_nothing(house, state):  # noqa: F811
    house.known = {"mama"}
    assert [house.round(t) for t in range(0, 60, 5)] == [[]] * 12
    assert len(state[cr.STATE_KEY]) == 1


def test_an_answer_that_did_not_become_a_voice_is_told_again(house):
    house.known = {"papa"}
    house.round(0)
    house.spoke(False)
    assert house.round(1) == [] and len(house.round(RETRY_SEC)) == 1


def test_an_answer_whose_listener_left_before_it_began_is_kept(house):
    house.known = {"papa"}
    house.round(0)
    house.known = {"mama"}
    assert house.said[0][1]["notice"].still() is False
    house.spoke(None)
    assert house.round(1) == []
    house.known = {"papa"}
    assert len(house.round(2)) == 1


def test_someone_unknown_hears_only_the_name_once_a_visit(house):
    house.someone = True
    assert house.round(0) == []  # 来てすぐは、声を待つ
    [text] = house.round(LOOK_SEC)
    assert cr.call_say(text) == "パパあての知らせがあるよ" and "十時" not in text
    assert house.said[0][1]["passes_gate"] is False
    house.spoke()
    assert house.called == [{"papa": "パパ"}]
    assert house.round(LOOK_SEC + 1) == []
    house.known = {"papa"}  # 返事の声で分かった
    assert "十時です" in house.round(LOOK_SEC + 2)[0]


def test_the_name_is_called_three_times_a_day_at_most(house):
    house.someone = True
    heard = 0
    for visit in range(5):
        start = visit * (AWAY_SEC * 3)
        house.round(start)
        if house.round(start + LOOK_SEC):
            heard += 1
            house.spoke()
            house.round(start + LOOK_SEC + 1)
    assert heard == cr.CALLS_A_DAY
    house.round(10_000, NOW + timedelta(days=1))
    assert house.round(10_000 + LOOK_SEC, NOW + timedelta(days=1))  # 次の日はまた呼ぶ


def test_losing_sight_for_a_moment_is_not_a_new_visit(house):
    house.someone = True
    house.round(0)
    house.round(LOOK_SEC)
    house.spoke()
    house.someone = False
    house.round(20)
    house.someone = True
    assert house.round(40) == [] and house.round(60) == []


def test_no_name_is_called_while_talking_or_while_silent(house):
    house.someone = True
    house.round(0)
    house.ip._req.request_id = "r"
    assert house.round(10) == []
    house.ip._req.request_id, house.may = None, False
    assert house.round(11) == []
    house.known = {"papa"}
    assert house.round(12) == []  # 黙っているあいだは、本人にも言わない
    house.may = True
    assert len(house.round(13)) == 1


def test_an_answer_not_read_aloud_is_told_once_for_all(house, state):  # noqa: F811
    state[cr.STATE_KEY] = [_row(answer=cr.PRIVATE), _row(id="b", answer=cr.PRIVATE)]
    house.known = {"papa"}
    [text] = house.round(0)
    assert cr.PRIVATE_TOLD in text.split("\n- ")[1] and "歯医者" not in text
    house.spoke()
    house.round(1)
    assert state[cr.STATE_KEY] == []


def test_progress_is_told_once_and_the_request_stays(cl, state):  # noqa: F811
    asks, answer = cl
    tool = AskClTool(
        speaker=lambda: "パパ",
        judge=object(),
        device=lambda: ("", "papa"),
        wait_sec=0.0,
        poll_sec=0.01,
    )
    asyncio.run(tool.call({"request": "長い調べもの"}))
    [row] = state[cr.STATE_KEY]
    assert (row["person"], row["who"]) == ("papa", "パパ")
    row["at"] = (NOW - timedelta(minutes=5)).isoformat()
    answer("まだ途中です", False)
    house = House()
    house.known = {"papa"}
    assert "まだ途中です" in house.round(0)[0]
    house.spoke()
    assert house.round(1) == [] and house.round(2) == []
    answer("終わりました", True)
    assert "終わりました" in house.round(3)[0]


def test_progress_ends_the_wait_of_the_tool(cl, state):  # noqa: F811
    """途中の知らせが来たら 20 秒待たない。見張りは同じ知らせを 2 度言わない。"""
    asks, answer = cl

    async def run():
        tool = AskClTool(speaker=lambda: "パパ", judge=object(), wait_sec=20, poll_sec=0.01)
        task = asyncio.create_task(tool.call({"request": "Todo に入れて"}))
        while not asks:
            await asyncio.sleep(0.01)
        answer("担当の人に渡しました", False)
        return await asyncio.wait_for(task, 2)

    said, ok = asyncio.run(run())
    assert ok and "担当の人に渡しました" in said and "頼んだ人に知らせる" in said
    [row] = state[cr.STATE_KEY]
    assert row["progress"] == 1


def _untold(monkeypatch, status=200):
    went: list = []

    async def request(method, path, *, json_body=None):
        assert path == "/untold"
        if status is None:
            raise cr.Unreachable("x")
        went.append(json_body["request_id"])
        return status, {}

    monkeypatch.setattr(cr, "_request", request)
    return went


@pytest.mark.parametrize(
    "row",
    [
        {"came": (NOW - cr.KEEP).isoformat()},
        {"until": (NOW - timedelta(minutes=1)).isoformat()},
        {"give_back": True},
        {"answer": cr.PRIVATE, "came": (NOW - cr.KEEP).isoformat()},
    ],
)
def test_an_answer_nobody_heard_is_given_back(state, monkeypatch, row):  # noqa: F811
    state[cr.STATE_KEY] = [_row(**row)]
    went = _untold(monkeypatch)
    assert asyncio.run(cr.settle(NOW)) == []
    assert went == ["a"] and state[cr.STATE_KEY] == []


@pytest.mark.parametrize("status", [None, 500])
def test_it_is_kept_until_the_desk_takes_it(state, monkeypatch, status):  # noqa: F811
    state[cr.STATE_KEY] = [_row(came=(NOW - cr.KEEP).isoformat())]
    _untold(monkeypatch, status)
    assert asyncio.run(cr.settle(NOW)) == []  # もう声にはしない
    assert len(state[cr.STATE_KEY]) == 1


def test_an_answer_is_kept_three_days_after_it_came(state, monkeypatch):  # noqa: F811
    """頼んでから 3 日たっていても、答えが来てから数える。"""
    went = _untold(monkeypatch)
    asked = NOW - timedelta(days=4)
    came = NOW - timedelta(days=2)
    state[cr.STATE_KEY] = [_row(at=asked.isoformat(), came=came.isoformat())]
    assert len(asyncio.run(cr.settle(NOW))) == 1 and went == []


def test_the_overflow_is_given_back_answered_ones_first(state):  # noqa: F811
    waiting = {k: v for k, v in _row(id="w").items() if k not in ("answer", "came")}
    state[cr.STATE_KEY] = [waiting, *(_row(id=f"r{i}") for i in range(cr.MAX_ITEMS - 1))]
    assert cr.remember("new", "頼み", NOW, person="papa", who="パパ")
    rows = {x["id"]: x for x in state[cr.STATE_KEY]}
    assert len(rows) == cr.MAX_ITEMS + 1  # 返し終えるまで消さない
    assert [i for i, x in rows.items() if x.get("give_back")] == ["r0"]


def test_an_answer_told_on_another_day_says_the_day(state):  # noqa: F811
    came = NOW - timedelta(days=2)
    state[cr.STATE_KEY] = [
        _row(at=came.isoformat(), came=came.isoformat(), answer="明日の十時です")
    ]
    [n] = asyncio.run(cr.settle(NOW))
    text = cr.for_asker(n)
    assert "おとといの" in text and "答え：昨日の十時です" in text


def test_a_named_call_is_not_written_by_the_model():
    assert cr.call_say("[調べておいたこと] " + cr.call_out(["パパ", "ママ"])) == (
        "パパとママあての知らせがあるよ"
    )
    assert cr.call_say("[タイマー] 鳴った") == ""


def test_the_reply_to_a_call_is_told_not_to_make_up_the_news():
    from familiar_agent.loop.event_loop import InformationProcessing

    ip = InformationProcessing.__new__(InformationProcessing)
    ip._agent = SimpleNamespace(is_here=lambda p: p == "papa", home_speaker_known=lambda: False)
    assert ip._after_call() == ""
    ip.note_called({"papa": "パパ"})
    assert "いま言うね" in ip._after_call()
    ip._agent.is_here = lambda p: False
    assert "声で分かっていない" in ip._after_call()
    ip.note_called({"papa": "パパ", "mama": "ママ"})
    ip.note_told("papa")
    assert "ママあて" in ip._after_call() and "パパ" not in ip._after_call()
    ip.note_told("mama")
    assert ip._after_call() == ""


@pytest.mark.parametrize("still, begins", [(True, 1), (False, 0)])
def test_the_loop_asks_again_right_before_it_begins(still, begins):
    """会話が長引いて頼んだ人が居なくなったら、始めずに返す。"""
    from familiar_agent.loop.asker_notice import Notice
    from tests.test_event_loop import _agent

    async def run():
        from familiar_agent.loop.event_loop import InformationProcessing

        ip = InformationProcessing(_agent(stream_returns=[]))
        ip._begin_device = AsyncMock()
        told: list = []
        ip._ensure_driver()
        ip.push_device("調べておいたこと", "x", notice=Notice(lambda: still, told.append))
        await asyncio.sleep(0.1)
        await ip.close()
        return ip._begin_device.await_count, told

    count, told = asyncio.run(run())
    assert count == begins and told == ([] if still else [None])


@pytest.mark.parametrize(
    "called, meaning, action, final",
    [
        (
            "さっき呼んだ",
            "claim",
            dict.fromkeys(("パパ", "さぶろう", "ママ", "other"), 0.25),
            "reply_light",
        ),
        ("", "claim", dict.fromkeys(("パパ", "さぶろう", "ママ", "other"), 0.25), "ask_back"),
        (
            "さっき呼んだ",
            "music",
            {"play_music": 0.3, "ask_back": 0.7},
            "ask_back",
        ),  # 頼みの見立てがあれば確かめる
    ],
)
def test_an_answer_to_the_call_is_not_asked_back(called, meaning, action, final):
    """「パパだよ」は呼ばれたことへの返事。聞き返さず、呼んだことを書き手に渡す。"""
    from tests._arbiter_fakes import decide, prompt_of, writer_says
    from tests.test_arbiter_utterance_by_meaning import _FAMILY, _a, _jev

    writer = writer_says({"text": "いま言うね"})
    asyncio.run(
        decide(
            jev=_jev(
                {
                    "meaning": _a(meaning, 0.9),
                    f"action_{meaning}": {
                        "choice": max(action, key=action.get),
                        "confidence": 0.1,
                        "probabilities": action,
                    },
                }
            ),
            writer=writer,
            utterance="パパだよ",
            origin="発話",
            family_md=_FAMILY,
            extra_actions=("play_music",),
            after_call=called,
        )
    )
    prompt = prompt_of(writer)
    assert ("さっき呼んだ" in prompt) is (final == "reply_light")
    assert ("聞き返す" in prompt) is (final == "ask_back")


def test_a_desk_without_the_way_back_does_not_lose_the_answer(state, monkeypatch):  # noqa: F811
    state[cr.STATE_KEY] = [_row(give_back=True)]
    said = {"error": "not found"}
    monkeypatch.setattr(cr, "_request", AsyncMock(side_effect=lambda *a, **k: (404, said)))
    asyncio.run(cr.settle(NOW))
    assert len(state[cr.STATE_KEY]) == 1
    said["error"] = "unknown request_id"
    asyncio.run(cr.settle(NOW))
    assert state[cr.STATE_KEY] == []


def test_an_answer_already_out_of_date_when_fetched_is_not_told(state, monkeypatch):  # noqa: F811
    state[cr.STATE_KEY] = [{k: v for k, v in _row().items() if k not in ("answer", "came")}]
    went = _untold(monkeypatch)
    late = {"text": "18 時まで", "done": True, "until": (NOW - timedelta(hours=1)).isoformat()}
    monkeypatch.setattr(cr, "replies", AsyncMock(return_value=[late]))
    assert asyncio.run(cr.settle(NOW)) == []
    assert asyncio.run(cr.settle(NOW)) == [] and went == ["a"]


def test_a_chosen_helpers_lost_request_is_not_quoted():
    n = {"kind": "lost", "when": "さっき", "who": "パパ", "request": "ひみつの頼み", "text": ""}
    assert "ひみつ" not in cr.for_asker({**n, "name": "担当"})
    assert "ひみつ" in cr.for_asker({**n, "name": ""})


def test_losing_the_face_of_someone_known_does_not_call_the_name(house):
    """顔の持ち時間は 10 秒で切れる。分かっていたママに「パパあて」と言わない。"""
    house.known = {"mama"}
    house.round(0)
    house.known, house.someone = set(), True
    assert [house.round(t) for t in range(1, 290, 10)] == [[]] * 29
    assert len(house.round(AWAY_SEC + 1)) == 1


def test_silence_begun_while_waiting_stops_it_before_it_starts(house):
    house.known = {"papa"}
    house.round(0)
    house.may = False
    assert house.said[0][1]["notice"].still() is False


def _loop_with(notice, **agent):
    from familiar_agent.loop.event_loop import InformationProcessing
    from tests.test_event_loop import _agent

    ip = InformationProcessing(_agent(stream_returns=[]))
    ip._req.request_id, ip._req.trigger_kind, ip._req.notice = "r", "機器", notice
    ip._req.passes_gate = True
    ip._say_aloud = AsyncMock(return_value=True)
    return ip


def test_an_answer_stopped_while_playing_is_counted_as_told():
    from familiar_agent.loop.asker_notice import Notice

    async def run():
        told: list = []
        ip = _loop_with(Notice(lambda: True, told.append))

        async def stopped(*a, **k):
            ip._request_generation += 1
            return True

        ip._say_aloud = stopped
        await ip._speak("十時です")
        await ip.close()
        return told

    assert asyncio.run(run()) == [True]


def test_a_notice_that_could_not_be_written_is_not_apologized_for():
    from familiar_agent.loop.asker_notice import Notice

    async def run(fail):
        told: list = []
        ip = _loop_with(Notice(lambda: True, told.append))
        await fail(ip)
        said = ip._say_aloud.await_count
        await ip.close()
        return told, said

    decision = SimpleNamespace(memories=[], send_back="x")
    for fail in (
        lambda ip: ip._answer_timed_out(),
        lambda ip: ip._explain_failed_check(decision, gen=ip._request_generation),
    ):
        assert asyncio.run(run(fail)) == ([False], 0)


def test_a_second_copy_left_in_the_queue_is_not_told_twice(house):
    """待ち行列で 10 分待たされても、同じ答えは 1 度だけ。"""
    from familiar_agent.loop.asker_notice import GIVE_UP_SEC

    house.known = {"papa"}
    house.round(0)
    assert len(house.round(GIVE_UP_SEC + 1)) == 1
    first, second = (k["notice"] for _, k in house.said)
    assert (first.still(), second.still()) == (False, True)


def test_the_pause_after_a_failure_is_counted_from_the_failure(house):
    house.known = {"papa"}
    house.round(0)
    house.round(180)  # 考えているあいだも、見回りは続く
    house.spoke(False)
    assert house.round(181) == [] and len(house.round(180 + RETRY_SEC)) == 1


def test_an_answer_that_never_becomes_a_voice_is_given_back(house, state, monkeypatch):  # noqa: F811
    went = _untold(monkeypatch)
    house.known = {"papa"}
    for i in range(10):
        if house.round(i * 700):
            house.said[-1][1]["notice"].refused()
            house.spoke(False)
    assert len(house.said) == 3 and went == ["a"] and state[cr.STATE_KEY] == []


def test_an_overflowed_request_waits_for_its_answer_before_going_back(state, monkeypatch):  # noqa: F811
    """口は、答えの無い頼みを返しても画面に出さない。"""
    row = {k: v for k, v in _row(give_back=True).items() if k not in ("answer", "came")}
    state[cr.STATE_KEY] = [row]
    went = _untold(monkeypatch)
    got = [{"text": "途中です", "done": False}]
    monkeypatch.setattr(cr, "replies", AsyncMock(side_effect=lambda *a: got))
    assert asyncio.run(cr.settle(NOW)) == [] and went == [] and len(state[cr.STATE_KEY]) == 1
    got.append({"text": "十時です", "done": True})
    assert asyncio.run(cr.settle(NOW)) == [] and asyncio.run(cr.settle(NOW)) == []
    assert went == ["a"] and state[cr.STATE_KEY] == []


@pytest.mark.parametrize("sounded, still, told", [(False, True, [False]), (True, False, [None])])
def test_only_a_voice_that_came_out_to_the_right_person_counts(sounded, still, told):
    from familiar_agent.loop.asker_notice import Notice

    async def run():
        got: list = []
        ip = _loop_with(Notice(lambda: still, got.append))
        del ip._say_aloud
        ip._dif = SimpleNamespace(speak=AsyncMock(return_value=sounded))
        spoken, outcome = await ip._speak("十時です")
        await ip._finish(spoken, [], outcome)
        count = ip._dif.speak.await_count
        await ip.close()
        return got, outcome, count

    assert asyncio.run(run()) == (told, "沈黙", 1 if still else 0)


def test_the_call_knows_who_is_talking():
    from familiar_agent.loop.event_loop import InformationProcessing

    ip = InformationProcessing.__new__(InformationProcessing)
    ip._agent = SimpleNamespace(
        is_here=lambda p: p == "papa",
        home_speaker_known=lambda: True,
        _pmm=SimpleNamespace(current_speaker_id="mama"),
    )
    ip.note_called({"papa": "パパ"})
    assert "パパではない" in ip._after_call()  # パパも映っているが、話しているのはママ
    ip._agent._pmm.current_speaker_id = "papa"
    assert "いま言うね" in ip._after_call()


def test_a_dead_speaker_does_not_lose_the_answer(house, state, monkeypatch):  # noqa: F811
    """声の合成が止まっているあいだは、間を延ばして持ち続ける。"""
    went = _untold(monkeypatch)
    house.known = {"papa"}
    for t in range(0, 3600, 10):
        if house.round(t):
            house.spoke(False)
    assert 3 < len(house.said) < 12 and went == [] and len(state[cr.STATE_KEY]) == 1


def test_no_name_is_called_between_turns_of_a_talk(house):
    house.someone = house.talking = True
    house.round(0)
    assert house.round(LOOK_SEC) == []
    house.talking = False
    assert len(house.round(LOOK_SEC + 1)) == 1
    still = house.said[0][1]["notice"].still
    assert still() is True
    house.someone = False  # 呼ぶ前に通り過ぎた
    assert still() is False


def test_a_guess_from_a_photo_is_not_the_one_who_asked():
    from familiar_agent.person_memory_manager import PersonMemoryManager as P
    from familiar_agent.person_memory_manager import PersonPresence

    pmm = P.__new__(P)
    import threading

    pmm._lock = threading.RLock()
    pmm._present = {
        "papa": PersonPresence(person_id="papa", confidence=0.5, source=P.GUESS_SOURCE),
        "mama": PersonPresence(person_id="mama", confidence=0.9, source=""),
    }
    assert pmm.recognized_ids() == ["mama"] and len(pmm.get_present_ids()) == 2


@pytest.mark.parametrize("still", [True, False])  # 声が出なかった／声の前に居なくなった
def test_an_answer_not_told_leaves_no_content_in_the_records(still):
    from familiar_agent.loop.asker_notice import Notice

    n = {"kind": "answer", "when": "さっき", "who": "パパ", "name": "", "request": "ひみつの頼み"}
    content = cr.for_asker({**n, "text": "ひみつの答え"})

    async def run():
        from familiar_agent.loop.event_loop import InformationProcessing
        from tests.test_event_loop import _agent

        agent = _agent(stream_returns=[])
        agent._oif.write = AsyncMock(return_value="o1")
        ip = InformationProcessing(agent)
        ip._iterate = AsyncMock()
        ip._dif = SimpleNamespace(speak=AsyncMock(return_value=False))
        await ip._begin_device(
            "調べておいたこと", content, passes_gate=True, notice=Notice(lambda: still, [].append)
        )
        spoken, outcome = await ip._speak("ひみつの答えだよ")
        await ip._finish(spoken, [], outcome)
        await ip.close()
        seen = [str(c) for c in agent._oif.write.await_args_list]
        seen += [str(c) for c in agent._run_post_response_pipeline.call_args_list]
        return outcome, seen

    outcome, seen = asyncio.run(run())
    assert outcome == "沈黙" and seen and not [s for s in seen if "ひみつ" in s]


def test_saying_right_now_is_not_sent_back_as_a_promise(monkeypatch):
    from familiar_agent.loop import arbiter
    from tests._arbiter_fakes import decide, writer_says
    from tests.test_arbiter_utterance_by_meaning import _a, _jev

    monkeypatch.setattr(arbiter, "_promises", AsyncMock(return_value=True))

    def said(text, called):
        jev = _jev({"meaning": _a("answerable", 0.9), "action_answerable": _a("reply_light", 0.8)})
        writer = writer_says({"text": text})
        return asyncio.run(
            decide(jev=jev, writer=writer, utterance="なに？", origin="発話", after_call=called)
        ).branch

    assert said("いま言うね", "さっき呼んだ") == "light"
    assert said("いま言うね", "") == "full"
    assert said("やっておくね", "さっき呼んだ") == "full"
