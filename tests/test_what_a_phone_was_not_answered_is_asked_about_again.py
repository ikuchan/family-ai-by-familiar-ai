"""スマホに返せていないことを覚えて、次につながったときに 1 回だけ確かめる（環-br・2026-12-28 本人「イ」「B」）。"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from familiar_agent.core import device_owed as owed
from familiar_agent.core.football_watch import WATCH_MARK
from familiar_agent.loop.event_loop import CLOSED_BY_SHUTDOWN, InformationProcessing
from familiar_agent.loop.tonic import Tonic
from tests.test_ask_cl import state  # noqa: F401
from tests.test_event_loop import _agent

NOW = datetime(2026, 12, 28, 9, 30, tzinfo=timezone.utc)
MORE = "メールは三通です。続きがあります。"


@pytest.fixture
def clock_now(monkeypatch):
    box = {"now": NOW}
    monkeypatch.setattr("familiar_agent.store.clock.now_utc", lambda: box["now"])
    return box


class _Link:
    def __init__(self) -> None:
        self.at: "datetime | None" = NOW - timedelta(minutes=5)

    def since(self, name):
        return self.at if name == "phone" else None

    def ready(self, name):
        return self.at is not None and name == "phone"


def _ip():
    a = _agent(stream_returns=[])
    a._device_link = _Link()
    a.config.agent_names = ["パジュ"]
    ip = InformationProcessing(a)
    sent: list = []
    ip.set_device_listener(lambda *args: sent.append(args))
    ip._write_said = AsyncMock(return_value="id")
    return ip, a._device_link, sent


def _ask_again(ip) -> None:
    t = Tonic.__new__(Tonic)
    t._ip = ip
    asyncio.run(t._maybe_ask_owed(1000.0))


def _says(sent) -> list[str]:
    return [x[2]["display"] for x in sent if x[1] == "say"]


async def _heard(ip, text, who=("papa-id", "パパ"), cl=False):
    ip._req.device, ip._req.speaker, ip._req.request_text = "phone", who, text
    ip._req.owed_id, ip._req.device_got = "", False
    ip._req.lookups[:] = [SimpleNamespace(action="ask_cl", result="")] if cl else []
    await ip._owe_device_answer()


async def _closed(ip, outcome, text="", unanswered=False):
    """返事を送り（声になったとき）、求めを閉じる最初の後始末だけを回す。"""
    if outcome == "発話":
        ip._to_device("say", {"text": text, "display": text})
    await ip._settle_owed(outcome, text, gen=None, unanswered=unanswered)
    ip._req.device, ip._req.speaker = "", None


def _texts(box) -> list[str]:
    return [x["text"] for x in box[owed.STATE_KEY]]


def test_a_question_cut_off_by_a_restart_is_asked_about_once(state, clock_now):  # noqa: F811
    ip, _, _ = _ip()
    asyncio.run(_heard(ip, "パジュ、明日の天気は？"))
    # ここでパジュが止まり、起動し直した（求めの状態は消え、DB の行だけが残る）
    ip, link, sent = _ip()
    clock_now["now"] = NOW + timedelta(minutes=10)
    link.at = NOW + timedelta(minutes=9)
    _ask_again(ip)
    assert _says(sent) == ["さっき聞かれた「明日の天気は？」に、まだ答えていません。答えますか？"]
    _ask_again(ip)
    assert len(_says(sent)) == 1


def test_the_flow_of_that_evening_leaves_the_rest_of_the_answer(state, clock_now):  # noqa: F811
    """12/28 18:27〜18:31：cl の答えに「続きがあります」→「手続きをどうぞ」に黙る → 切れる → つながり直す。"""
    ip, link, sent = _ip()

    async def evening():
        await _heard(ip, "メールの確認をして")
        await _closed(ip, "発話", "cl に頼みました。")
        await ip.tell_device_later("phone", MORE, "papa-id", request="メールの確認")
        await _heard(ip, "手続きをどうぞ")
        await _closed(ip, "沈黙")

    asyncio.run(evening())
    assert [x["kind"] for x in state[owed.STATE_KEY]] == [owed.MORE]
    sent.clear()
    _ask_again(ip)
    assert _says(sent) == []  # つながったままなら聞かない（その場では黙る・本人「イ」）
    link.at = NOW + timedelta(minutes=5)
    clock_now["now"] = NOW + timedelta(minutes=6)
    _ask_again(ip)
    assert _says(sent) == ["さっきお伝えしたことに、まだ続きがあります。聞きますか？"]


def test_an_answered_question_and_an_unneeded_rest_leave_nothing(state, clock_now):  # noqa: F811
    ip, _, _ = _ip()

    async def go():
        await _heard(ip, "明日の天気は？")
        await _closed(ip, "発話", "晴れです。")
        await ip.tell_device_later("phone", MORE, "papa-id", request="メールの確認")
        await _heard(ip, "ありがとう、明日は？")
        await _closed(ip, "発話", "明日は晴れです。")
        await _heard(ip, "了解")
        await _closed(ip, "沈黙")

    asyncio.run(go())
    assert state[owed.STATE_KEY] == []


def test_an_answer_said_while_the_phone_was_away_is_still_owed(state, clock_now):  # noqa: F811
    ip, link, _ = _ip()

    async def go():
        await _heard(ip, "明日の天気は？")
        link.at = None
        await _closed(ip, "発話", "晴れです。")

    asyncio.run(go())
    assert [x["text"] for x in state[owed.STATE_KEY]] == ["明日の天気は？"]


def _asked(ip, link, clock_now):
    asyncio.run(_heard(ip, "明日の天気は？"))
    ip._req.device, ip._req.speaker = "", None
    link.at = NOW + timedelta(minutes=1)
    clock_now["now"] = NOW + timedelta(minutes=2)
    _ask_again(ip)


@pytest.mark.parametrize("later", [5, 25, 300])
def test_the_next_words_are_read_as_the_answer(state, clock_now, later):  # noqa: F811
    """窓の番号によらない：機体の窓が閉じたあとの「はい」も、問いへの答えとして 1 回だけ読む。"""
    ip, link, _ = _ip()
    _asked(ip, link, clock_now)
    clock_now["now"] += timedelta(seconds=later)
    ws = SimpleNamespace(returned_actions=False, returned_lookups=False)
    ip._req.trigger_kind = "発話"

    async def go():
        await _heard(ip, "はい")
        return await ip._take_offer(ws), await ip._take_offer(ws)

    (question, deep), again = asyncio.run(go())
    assert question.endswith("答えますか？") and deep["owed"]["text"] == "明日の天気は？"
    assert again[0] == question  # 読み終えるまで消さない（読むあいだに落ちても残る）
    assert _texts(state) == ["明日の天気は？"]  # 「はい」は覚えない


def test_someone_else_or_a_much_later_word_is_not_the_answer(state, clock_now):  # noqa: F811
    ip, link, _ = _ip()
    _asked(ip, link, clock_now)
    assert owed.asked("phone", "child-id", clock_now["now"]) is None
    late = clock_now["now"] + owed.ANSWER_WITHIN + timedelta(seconds=1)
    assert owed.asked("phone", "papa-id", late) is None


def test_a_day_old_question_is_forgotten_and_an_old_one_says_when(state, clock_now):  # noqa: F811
    owed.owe("phone", "papa-id", owed.QUESTION, "明日の天気は？", NOW)
    [x] = owed.due(NOW + timedelta(hours=3))
    assert "に聞かれた「明日の天気は？」" in owed.question(x, NOW + timedelta(hours=3))
    assert owed.due(NOW + timedelta(hours=24)) == []


def test_it_waits_for_the_one_who_asked(state, clock_now):  # noqa: F811
    ip, link, sent = _ip()
    asyncio.run(_heard(ip, "明日の天気は？"))
    ip._req.device, ip._req.speaker = "", None
    link.at = NOW + timedelta(minutes=1)
    owed.note_person("phone", "child-id")  # 起動し直しても覚えている（DB）
    _ask_again(ip)
    assert _says(sent) == []


def test_a_home_request_is_not_remembered(state, clock_now):  # noqa: F811
    ip, _, _ = _ip()
    ip._req.device = ""
    asyncio.run(ip._owe_device_answer())
    assert not state.get(owed.STATE_KEY)


def test_yes_makes_the_original_question_the_request(state, clock_now):  # noqa: F811
    """「はい」のあと、答えるのは元の問い。答える前にまた切れても、「はい」でなく元の問いを覚えている。"""
    from familiar_agent.loop.arbiter import Decision

    ip, link, _ = _ip()
    _asked(ip, link, clock_now)
    ip._arbiter = lambda: SimpleNamespace(
        decide=AsyncMock(return_value=Decision(branch="full", offer_accepted=True))
    )
    ip._req.trigger_kind = "発話"
    ws = SimpleNamespace(
        returned_actions=frozenset(),
        returned_lookups=(),
        window_talk="",
        for_arbiter="",
        sent_to_writer=lambda: None,
        set_window=lambda talk: None,
    )

    async def go():
        await _heard(ip, "はい")
        await ip._decide(ws=ws, utterance="はい", present_ctx="", capped=False, round_=1)

    asyncio.run(go())
    assert ip._req.request_text == "明日の天気は？"
    assert [x["text"] for x in state[owed.STATE_KEY]] == ["明日の天気は？"]
    assert "答えるのは「明日の天気は？」" in str(
        ip._build_system(present_ctx="", workspace_ctx="", iter_ctx="")
    )


def test_two_people_on_one_phone_keep_their_own(state, clock_now):  # noqa: F811
    owed.owe("phone", "papa-id", owed.QUESTION, "明日の天気は？", NOW)
    owed.clear(owed.owe("phone", "child-id", owed.QUESTION, "しりとりしよう", NOW))
    assert [x["person"] for x in state[owed.STATE_KEY]] == ["papa-id"]


@pytest.mark.parametrize("why, left", [("停止ボタン", 0), (CLOSED_BY_SHUTDOWN, 1)])
def test_only_the_stop_button_drops_the_question(state, clock_now, why, left):  # noqa: F811
    """パジュを止めて起動し直すときの打ち切りでは、聞かれたことを忘れない。"""
    ip, _, _ = _ip()

    async def go():
        await _heard(ip, "明日の天気は？")
        ip._req.request_id = "r1"
        await ip.abort_current(reason=why)

    asyncio.run(go())
    assert len(state[owed.STATE_KEY]) == left


@pytest.mark.parametrize("unanswered, left", [(True, 1), (False, 0)])
def test_silence_from_a_failure_is_not_an_answer(state, clock_now, unanswered, left):  # noqa: F811
    """時間切れや主LLM の失敗で黙ったら覚えたまま。返しようがないと黙ったなら忘れる。"""
    ip, _, _ = _ip()

    async def go():
        await _heard(ip, "明日の天気は？")
        await _closed(ip, "沈黙", unanswered=unanswered)

    asyncio.run(go())
    assert len(_texts(state)) == left


def test_words_said_before_being_asked_do_not_lose_the_question(state, clock_now):  # noqa: F811
    """つなぎ直してすぐ別のことを言い、それに答えても、前の問いは残って確かめられる。"""
    ip, link, sent = _ip()

    async def go():
        await _heard(ip, "明日の天気は？")
        await _heard(ip, "ただいま")
        await _closed(ip, "発話", "おかえり。")

    asyncio.run(go())
    assert _texts(state) == ["明日の天気は？"]


def test_only_the_newest_of_several_is_asked(state, clock_now):  # noqa: F811
    for n, text in enumerate(("古い問い", "新しい問い")):
        owed.owe("phone", "papa-id", owed.QUESTION, text, NOW + timedelta(seconds=n))
    x = owed.due(NOW + timedelta(minutes=1))[0]
    assert x["text"] == "新しい問い" and owed.mark_asked(x, NOW + timedelta(minutes=1))
    assert _texts(state) == ["新しい問い"]


def test_a_late_answer_to_another_phone_is_not_this_answer(state, clock_now):  # noqa: F811
    ip, link, _ = _ip()

    async def go():
        await _heard(ip, "明日の天気は？")
        link.at = None
        ip._to_device("say", {"text": "晴れです。", "display": "晴れです。"})
        link.at = NOW
        ip._to_device("say", {"text": "別の答え", "display": "別の答え"}, device="phone")
        await ip._settle_owed("発話", "晴れです。", gen=None, unanswered=False)

    asyncio.run(go())
    assert _texts(state) == ["明日の天気は？"]


@pytest.mark.parametrize(
    "said, cl, left",
    [
        (MORE, True, 1),
        ("続きがありません。", True, 0),
        ("区役所の手続きがあります。", True, 0),
        ("あの映画には続きがあるよ。", False, 0),
    ],
)
def test_the_rest_is_only_of_a_cl_answer(state, clock_now, said, cl, left):  # noqa: F811
    ip, _, _ = _ip()

    async def go():
        await _heard(ip, "教えて", cl=cl)
        await _closed(ip, "発話", said)
        await _heard(ip, "ふうん")
        await _closed(ip, "沈黙")

    asyncio.run(go())
    assert [x["kind"] for x in state[owed.STATE_KEY]] == [owed.MORE] * left


def test_yes_to_the_rest_keeps_it_as_the_rest(state, clock_now):  # noqa: F811
    """「続き」に「はい」と言ったあとまた切れても、パジュが書いた頼みの文を、聞かれた言葉として読み上げない。"""
    item_id = owed.owe("phone", "papa-id", owed.MORE, "cl に頼んだ…", NOW)
    [x] = owed.due(NOW)
    owed.mark_asked(x, NOW)
    owed.reopen(item_id, NOW)
    [x] = owed.due(NOW)
    assert owed.question(x, NOW).endswith("まだ続きがあります。聞きますか？")


def test_another_word_forgets_the_asked(state, clock_now):  # noqa: F811
    from familiar_agent.loop.arbiter import Decision

    ip, link, _ = _ip()
    _asked(ip, link, clock_now)
    ip._arbiter = lambda: SimpleNamespace(decide=AsyncMock(return_value=Decision(branch="full")))
    ip._req.trigger_kind = "発話"
    ws = SimpleNamespace(
        returned_actions=frozenset(),
        returned_lookups=(),
        window_talk="",
        for_arbiter="",
        sent_to_writer=lambda: None,
        set_window=lambda talk: None,
    )

    async def go():
        await _heard(ip, "今日の予定は？")
        await ip._decide(ws=ws, utterance="今日の予定は？", present_ctx="", capped=False, round_=1)

    asyncio.run(go())
    assert _texts(state) == []  # 「いいえ」を、聞かれたこととして確かめない


def test_only_a_fresh_rest_is_cleared_by_asking_cl(state, clock_now):  # noqa: F811
    owed.owe("phone", "papa-id", owed.MORE, "cl に頼んだ…", NOW)
    owed.clear_more("phone", "papa-id", NOW + timedelta(hours=1))
    assert _texts(state)
    owed.clear_more("phone", "papa-id", NOW + timedelta(minutes=1))
    assert not _texts(state)


@pytest.mark.parametrize("text, unanswered", [("", True), ("（黙る）", False)])
def test_a_main_llm_that_returned_nothing_did_not_choose_silence(text, unanswered):
    """主LLM が落ちると空の返りになる。黙ると決めた印とは分ける。"""
    from familiar_agent.loop.event_loop import Decision
    from tests.test_event_loop import _turn

    ip, _, _ = _ip()
    ip._finish = AsyncMock()
    decision = Decision(
        result=_turn([], text)[0],
        memories=[],
        w_id_map={},
        verdict_view=None,
        recent_frame="",
        system="",
        effort="low",
        capped=False,
    )
    asyncio.run(ip._act_on_decision(decision, utterance="", gen=ip._request_generation))
    assert ip._finish.await_args.kwargs.get("unanswered", False) is unanswered


def test_a_day_old_tomorrow_says_when_it_was_asked(clock_now):
    x = {"text": "明日の天気は？", "at": NOW.isoformat(), "kind": owed.QUESTION}
    assert owed.asked_text(x, NOW + timedelta(minutes=5)) == "明日の天気は？"
    later = owed.asked_text(x, NOW + timedelta(hours=16))
    assert later.startswith("（きのうの午後") and later.endswith("に聞かれた）明日の天気は？")


def test_a_reopened_question_keeps_the_time_it_was_asked(state, clock_now):  # noqa: F811
    ip, link, sent = _ip()
    _asked(ip, link, clock_now)
    [row] = state[owed.STATE_KEY]
    owed.reopen(row["id"], clock_now["now"])
    assert state[owed.STATE_KEY][0]["at"] == NOW.isoformat()
    sent.clear()
    _ask_again(ip)
    assert _says(sent) == []  # つながったままなら、もう一度は聞かない


def test_an_app_closed_while_writing_is_asked_next_time(state, clock_now):  # noqa: F811
    ip, link, sent = _ip()
    asyncio.run(_heard(ip, "明日の天気は？"))
    ip._req.device, ip._req.speaker = "", None
    link.at = NOW + timedelta(minutes=1)
    ready = iter([True, False])
    ip.device_ready = lambda device, person: next(ready)
    _ask_again(ip)
    assert _says(sent) == [] and "asked" not in state[owed.STATE_KEY][0]


def test_no_question_is_laid_over_a_continuation(state, clock_now):  # noqa: F811
    ip, link, sent = _ip()
    asyncio.run(_heard(ip, "明日の天気は？"))
    ip._req.device, ip._req.speaker = "", None
    link.at = NOW + timedelta(minutes=1)
    asyncio.run(ip.tell_device_later("phone", MORE, "papa-id", request="メールの確認"))
    sent.clear()
    _ask_again(ip)
    assert _says(sent) == []


def test_a_silence_long_after_the_answer_is_not_about_the_rest(state, clock_now):  # noqa: F811
    ip, _, _ = _ip()

    async def go():
        await ip.tell_device_later("phone", MORE, "papa-id", request="メールの確認")
        clock_now["now"] = NOW + timedelta(hours=12)
        await _heard(ip, "ふうん")
        await _closed(ip, "沈黙")

    asyncio.run(go())
    assert _texts(state) == []


def test_the_one_who_added_words_is_the_last_on_the_phone(state, clock_now):  # noqa: F811
    ip, _, _ = _ip()

    async def go():
        await _heard(ip, "明日の天気は？")
        ip._req.added.append(("id", "まだ？"))
        await ip._owe_device_answer(last="child-id")

    asyncio.run(go())
    assert state[owed.LAST_KEY] == {"phone": "child-id"} and owed.due(NOW) == []


def test_words_added_to_a_gone_row_do_not_make_a_new_one(state, clock_now):  # noqa: F811
    item_id = owed.owe("phone", "papa-id", owed.MORE, "cl に頼んだ…", NOW)
    owed.clear_more("phone", "papa-id", NOW)
    assert (
        owed.owe("phone", "papa-id", owed.QUESTION, "cl に頼んだ…／まだ？", NOW, item_id) == item_id
    )
    assert _texts(state) == []


def test_what_was_handed_to_cl_is_not_owed(state, clock_now):  # noqa: F811
    """cl に頼んですぐアプリを閉じた：答えは cl の遅れた答えとして届くので、「まだ答えていません」と聞かない。"""
    ip, link, _ = _ip()

    async def go():
        await _heard(ip, "メールの確認をして", cl=True)
        ip._req.lookups[0].result = f"頼んだ。{WATCH_MARK}"
        link.at = None
        await _closed(ip, "発話", "cl に頼みました。")

    asyncio.run(go())
    assert _texts(state) == []


def test_asking_the_same_again_leaves_only_one(state, clock_now):  # noqa: F811
    for _ in range(2):
        item_id = owed.owe("phone", "papa-id", owed.QUESTION, "明日の天気は？", NOW)
    assert _texts(state) == ["明日の天気は？"]
    owed.clear(item_id)
    assert _texts(state) == []


@pytest.mark.parametrize(
    "said, kept",
    [("パジュ、明日の天気は？", "明日の天気は？"), ("パジュは何歳？", "パジュは何歳？")],
)
def test_only_the_call_is_taken_off(state, clock_now, said, kept):  # noqa: F811
    ip, _, _ = _ip()
    asyncio.run(_heard(ip, said))
    assert _texts(state) == [kept]


def test_tomorrow_asked_just_before_midnight_says_when():
    from familiar_agent.store import clock

    night = datetime(2026, 12, 28, 23, 50, tzinfo=clock.local_tz())
    x = {"text": "明日の天気は？", "at": night.isoformat(), "kind": owed.QUESTION}
    got = owed.asked_text(x, night + timedelta(minutes=30))
    assert got == "（きのうの午後11時50分に聞かれた）明日の天気は？"


def test_the_rest_is_asked_of_the_person_who_answered(state, clock_now):  # noqa: F811
    """続きは、答えた人に頼む（環-bs）。ほかの人は続きを持っていない。"""
    ip, _, _ = _ip()

    async def evening():
        await ip.tell_device_later("phone", MORE, "papa-id", request="練習", name="みどり")
        await _heard(ip, "手続きをどうぞ")
        await _closed(ip, "沈黙")

    asyncio.run(evening())
    [x] = state[owed.STATE_KEY]
    assert "みどりに頼んで詳しく教えて" in str(x) and "cl に" not in str(x)


def test_the_helper_is_read_even_when_the_same_request_was_made_twice(state, clock_now):  # noqa: F811
    from familiar_agent.loop.request import Lookup

    ip, _, _ = _ip()
    twice = (
        "「みどりに頼む「練習」」はこの求めですでに調べた。前の結果：\nみどりの答え：三曲目です。"
    )

    async def evening():
        await _heard(ip, "練習はどう？")
        ip._req.lookups.append(Lookup(1, "ask_cl", "みどりに頼む「練習」", 0, result=twice))
        await ip._settle_owed("発話", MORE, gen=None, unanswered=False)

    asyncio.run(evening())
    assert ip._device_more["phone"][4] == "みどり"
