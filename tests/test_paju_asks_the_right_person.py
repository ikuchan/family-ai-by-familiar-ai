"""合う人を選んで頼む（環-bs・2026-12-30 本人「オッケー」）。名簿は口から読み、コードには書かない。"""

from __future__ import annotations

import asyncio
from datetime import timedelta

import pytest

from familiar_agent.core import cl_requests as cr
from familiar_agent.core import utterance_meaning as um
from familiar_agent.core.football_watch import WATCH_MARK
from tests.test_ask_cl import NOW, _not_mail, _tool, state  # noqa: F401

PEOPLE = [
    {"to": "daily", "name": "あさひ", "does": "ふだんの頼み"},
    {"to": "piano", "name": "みどり", "does": "ピアノの練習"},
    {"to": "own", "name": "くろべ", "does": "パパの用事"},
]


@pytest.fixture
def door(monkeypatch):
    """口の代わり：届いた頼みを `asks` に入れ、`status` と `replies` を返す。"""
    box: dict = {"asks": [], "status": 200, "replies": [], "people": (200, {"people": PEOPLE})}

    async def request(method, path, *, json_body=None):
        if path == "/people":
            if box["people"] is None:
                raise cr.Unreachable("居ない")
            return box["people"]
        if method == "POST":
            box["asks"].append(json_body)
            return box["status"], {}
        return 200, {"replies": box["replies"]}

    monkeypatch.setattr(cr, "_request", request)
    monkeypatch.setattr(cr, "socket_path", lambda: "/x.sock")
    monkeypatch.setattr("familiar_agent.store.clock.now_utc", lambda: NOW)
    monkeypatch.setattr("familiar_agent.tools.ask_cl.WAIT_NAMED_SEC", 0.0)
    return box


def _asked(door, wait=0.0, **tool_input):
    tool = _tool(wait=wait)
    asyncio.run(tool.refresh_people(0.0))
    return asyncio.run(tool.call({"request": "進み具合を教えて", **tool_input}))


def test_the_roster_is_in_the_tool_only_when_the_door_has_one(door):
    tool = _tool()
    asyncio.run(tool.refresh_people(0.0))
    [d] = tool.get_tool_definitions()
    assert "みどり（ピアノの練習）" in d["description"] and "to" in d["input_schema"]["properties"]
    door["people"] = (404, {})  # 名簿の無い古い口
    old = _tool()
    asyncio.run(old.refresh_people(0.0))
    [d] = old.get_tool_definitions()
    assert "to" not in d["input_schema"]["properties"]


def test_the_roster_stays_while_the_door_is_away_and_is_read_again_soon(door):
    tool = _tool()
    asyncio.run(tool.refresh_people(0.0))
    door["people"] = None
    asyncio.run(tool.refresh_people(cr.PEOPLE_SEC + 1))
    assert len(tool.people) == 3
    door["people"] = (200, {"people": PEOPLE[:1]})
    asyncio.run(tool.refresh_people(cr.PEOPLE_SEC + 2 + cr.PEOPLE_RETRY_SEC))
    assert len(tool.people) == 1


@pytest.mark.parametrize("to", ["piano", "みどり"])
def test_a_chosen_person_gets_the_request_and_paju_does_not_wait(door, state, to):  # noqa: F811
    out, ok = _asked(door, wait=20.0, to=to)
    assert ok and door["asks"][0]["to"] == "piano"
    assert out.startswith(WATCH_MARK) and "「みどりに聞いてみるね」" in out


def test_the_daily_person_is_asked_as_before(door, state):  # noqa: F811
    door["replies"] = [{"text": "三通です", "done": True}]
    out, _ = _asked(door, to="daily")
    assert "to" not in door["asks"][0] and out == "cl の答え：三通です"


@pytest.mark.parametrize(
    "status, word", [(403, "頼めない"), (404, "名簿に居ない"), (503, "いま居ない")]
)
def test_a_refused_request_is_not_given_to_someone_else(door, state, status, word):  # noqa: F811
    door["status"] = status
    out, ok = _asked(door, to="piano")
    assert not ok and word in out and len(door["asks"]) == 1
    assert not state.get(cr.STATE_KEY)


def test_a_private_answer_never_reaches_paju(door, state):  # noqa: F811
    """本文が来ても読まない。主LLM にも、覚えにも、知らせの文にも入れない。"""
    door["replies"] = [{"text": "ひみつの中身", "private": True, "done": True}]
    out, _ = _asked(door, to="own")
    assert "ひみつ" not in out and cr.PRIVATE in out


@pytest.mark.parametrize("device", ["", "phone"])
def test_a_late_private_answer_says_only_where_to_look(door, state, device):  # noqa: F811
    cr.remember("a", "用事の進み具合", NOW, device=device, name="くろべ")
    door["replies"] = [{"text": "ひみつの中身", "private": True, "done": True}]
    [n] = asyncio.run(cr.settle(NOW + cr.FRESH_NAMED + timedelta(seconds=1)))
    assert "ひみつ" not in n["what"] + str(state) and "用事" not in n["what"]
    assert cr.PRIVATE in n["what"]


def test_a_late_answer_says_who_answered(door, state):  # noqa: F811
    cr.remember("a", "進み具合", NOW, device="phone", name="みどり")
    door["replies"] = [{"text": "三曲目です", "done": True}]
    [n] = asyncio.run(cr.settle(NOW + cr.FRESH_NAMED + timedelta(seconds=1)))
    assert n["what"] == "さっき頼まれてみどりに聞いた答えです。三曲目です"


def test_the_judge_hears_who_can_be_asked():
    qs = um.fanout_questions(
        music=False,
        camera=False,
        family=[],
        tools={"ask_cl"},
        helpers=(("みどり", "ピアノの練習"),),
    )
    assert "みどり＝ピアノの練習" in str(qs["action_other"])
    assert "みどり" not in str(
        um.fanout_questions(
            music=False, camera=False, family=[], tools=set(), helpers=(("みどり", "ピアノの練習"),)
        )
    )


def _decide(**kw):
    from familiar_agent.loop.arbiter import Arbiter, ArbiterInput

    async def writer(*a, **k):
        raise AssertionError("AI に書かせない")

    arb = Arbiter(jev=None, writer=writer, timeout=1.0)
    return asyncio.run(arb._by_rule(ArbiterInput(workspace_ctx="", **kw), 0.0))


def test_paju_says_the_fixed_words_for_a_private_answer():
    """言い方を AI に任せると「中身はまだ確かめていない」などと崩れた（試しの 3 回目）。"""
    from familiar_agent.loop import prefetch

    result = f"くろべに{cr.PRIVATE_TOLD}"
    d = _decide(utterance="", origin="発話", returned=(("ask_cl", False, result),))
    assert (d.branch, d.text) == ("light", cr.PRIVATE_SAY)
    late = f"[{prefetch.KIND}] {prefetch.content([result])}"
    d = _decide(utterance=late, origin="機器")
    assert (d.branch, d.text) == ("light", cr.PRIVATE_SAY)


def test_the_label_does_not_say_cl_when_a_person_was_chosen():
    from familiar_agent.loop.actions import _query_label

    tool = _tool()
    tool.people = tuple(PEOPLE)
    labels = {
        _query_label("ask_cl", tool.named({"request": "進み具合", "to": t}))
        for t in ("piano", "own")
    }
    assert labels == {
        "みどりに頼む「進み具合」",
        "くろべに頼む「進み具合」",
    }  # 2 人に同じことを頼める
    assert _query_label("ask_cl", {"request": "進み具合"}).startswith("cl に頼む")


def test_a_private_answer_does_not_hide_other_answers():
    from familiar_agent.loop.event_loop import _to_be_told
    from familiar_agent.loop.request import Lookup

    told = cr.PRIVATE_TOLD
    d = _decide(
        utterance="", origin="発話", returned=(("ask_cl", False, told),), other_lookups=True
    )
    assert d.branch == "full"

    def row(action, result, failed=False):
        return Lookup(1, action, "", 0, result=result, failed=failed)

    # 自分の考えごとと、思い出したことは、伝えることに数えない（数えると、決まった一文を言わなくなる）
    assert [_to_be_told(row(a, "x")) for a in ("主LLM", "recall", "ask_cl")] == [False, False, True]
    assert _to_be_told(row("get_weather", "晴れ")) and _to_be_told(row("ask_cl", "頼めない", True))


def test_a_request_is_not_sent_to_someone_else_when_the_roster_is_gone(door):
    out, ok = asyncio.run(_tool().call({"request": "用事", "to": "own"}))
    assert not ok and not door["asks"] and "替えて頼まない" in out


@pytest.mark.parametrize("bad", [(500, {}), (200, {"people": None}), (200, None)])
def test_one_bad_reply_does_not_wipe_the_roster(door, bad):
    tool = _tool()
    asyncio.run(tool.refresh_people(0.0))
    door["people"] = bad
    asyncio.run(tool.refresh_people(cr.PEOPLE_SEC + 1))
    assert len(tool.people) == 3


def test_two_private_answers_are_both_told_at_home(door, state):  # noqa: F811
    from familiar_agent.loop import prefetch

    door["replies"] = [{"text": "", "private": True, "done": True}]
    whats = []
    for i in range(2):
        asked = NOW + timedelta(hours=i)
        cr.remember(str(i), "用事", asked, name="くろべ")
        [n] = asyncio.run(cr.settle(asked + timedelta(seconds=20)))
        cr.forget([str(i)], asked)
        whats.append(n["what"])
    assert whats[0] != whats[1]
    d = _decide(utterance=f"[{prefetch.KIND}] {prefetch.content(whats)}", origin="機器")
    assert d.text == cr.PRIVATE_SAY  # 2 つまとめて知らせるときも、決まった一文


def test_a_lost_request_to_a_person_does_not_say_what_was_asked(door, state, monkeypatch):  # noqa: F811
    async def unknown(_):
        return None

    monkeypatch.setattr(cr, "replies", unknown)
    cr.remember("a", "ないしょの用事", NOW, name="くろべ")
    [n] = asyncio.run(cr.settle(NOW + timedelta(seconds=20)))
    assert n["what"].endswith("くろべに頼んだことが届かなかった") and "ないしょ" not in n["what"]
