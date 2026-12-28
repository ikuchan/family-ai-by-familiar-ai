"""家族が興味を示さなかった話題を覚え、自分からは調べず知らせない（記-ap）。"""

import asyncio
import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from familiar_agent.core import not_interested as ni
from familiar_agent.core.window_talk import Turn
from familiar_agent.loop import prefetch
from familiar_agent.loop.event_loop import InformationProcessing

NOW = datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def box(monkeypatch):
    kept: dict = {}
    monkeypatch.setattr(ni.state_json, "read_checked", lambda k: (True, kept.get(k)))
    monkeypatch.setattr(ni.state_json, "write", lambda k, v: kept.__setitem__(k, v) or True)
    return kept


def _got(topic, reaction, who=""):
    return {"topic": topic, "reaction": reaction, "who": who}


def _after(*reactions, rows=()):
    rows = list(rows)
    for r in reactions:
        rows = ni.change(rows, [_got("将棋", r, "パパ")], NOW)
    return rows


def test_one_refusal_is_enough_and_keeps_who_and_when():
    (row,) = _after(ni.REFUSED)
    assert ni.topics([row]) == ["将棋"]
    assert row["who"] == "パパ" and row["at"] == NOW.isoformat()


def test_three_silences_in_a_row_leave_the_topic_out():
    assert ni.topics(_after(ni.NO_REPLY, ni.NO_REPLY)) == []
    assert ni.topics(_after(ni.NO_REPLY, ni.NO_REPLY, ni.NO_REPLY)) == ["将棋"]


def test_a_reply_in_between_starts_the_count_again():
    rows = _after(ni.NO_REPLY, ni.NO_REPLY, ni.OTHER, ni.NO_REPLY)
    assert ni.topics(rows) == []


def test_only_being_asked_brings_a_refused_topic_back():
    assert ni.topics(_after(ni.REFUSED, ni.OTHER, ni.NO_REPLY)) == ["将棋"]
    assert _after(ni.REFUSED, ni.ASKED) == []


def test_the_list_is_capped_newest_first():
    rows: list = []
    for i in range(ni.KEEP + 5):
        rows = ni.change(rows, [_got(f"話題{i}番", ni.REFUSED)], NOW)
    assert len(rows) == ni.KEEP and rows[0]["topic"] == f"話題{ni.KEEP + 4}番"


def test_an_unreadable_list_is_not_overwritten(monkeypatch):
    write = MagicMock()
    monkeypatch.setattr(ni.state_json, "read_checked", lambda k: (False, None))
    monkeypatch.setattr(ni.state_json, "write", write)
    ni.note([_got("将棋", ni.REFUSED)], NOW)
    write.assert_not_called()


class _Backend:
    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    async def complete(self, prompt, max_tokens=0, system=None):
        self.prompts.append(prompt)
        return self.reply.pop(0) if isinstance(self.reply, list) else self.reply


def _ip(reply="", *, kind="情動", axis="seeking"):
    ip = InformationProcessing.__new__(InformationProcessing)
    ip._agent = SimpleNamespace(
        _utility_backend=_Backend(reply),
        backend=object(),
        config=SimpleNamespace(agent_names=["パジュ"]),
    )
    ip._req = SimpleNamespace(trigger_kind=kind, fired_axis=axis)
    return ip


TOLD = Turn(True, "s1", "将棋の大会が終わったよ", asks=True)


def test_a_finished_talk_is_read_and_remembered(box):
    ip = _ip(json.dumps({"topics": [_got("将棋", ni.REFUSED, "パパ")]}))
    asyncio.run(ip._note_not_interested([TOLD, Turn(False, "f1", "別に興味ないよ", who="パパ")]))
    (prompt,) = ip._agent._utility_backend.prompts
    assert (
        "パジュ（自分から）：将棋の大会が終わったよ" in prompt and "パパ：別に興味ないよ" in prompt
    )
    assert ni.topics(box[ni.STATE_KEY]) == ["将棋"]


def test_being_asked_brings_back_every_topic_of_that_kind(box):
    names = ["将棋の名人戦", "将棋の竜王戦", "雪"]
    box[ni.STATE_KEY] = ni.change([], [_got(t, ni.REFUSED) for t in names], NOW)
    ip = _ip(json.dumps({"topics": [_got("将棋", ni.ASKED)]}))
    asyncio.run(ip._note_not_interested([Turn(False, "f1", "将棋はどうなった？")]))
    assert ni.topics(box[ni.STATE_KEY]) == ["雪"]


def test_a_broad_refusal_is_kept_as_broad():
    rows = ni.change([], [_got("将棋の名人戦", ni.NO_REPLY)], NOW)
    assert ni.topics(ni.change(rows, [_got("将棋", ni.REFUSED)], NOW)) == ["将棋"]


def test_a_refusal_wins_over_a_silence_in_the_same_talk():
    for order in ([ni.NO_REPLY, ni.REFUSED], [ni.REFUSED, ni.NO_REPLY]):
        assert ni.topics(ni.change([], [_got("将棋", r) for r in order], NOW)) == ["将棋"]


def test_one_talk_counts_once_per_topic():
    rows = ni.change([], [_got("将棋", ni.NO_REPLY)] * 3, NOW)
    assert rows[0]["misses"] == 1


def test_a_full_list_still_counts_a_new_topic():
    rows = ni.change([], [_got(f"話題{i}番", ni.REFUSED) for i in range(ni.KEEP)], NOW)
    rows = _after(ni.NO_REPLY, ni.NO_REPLY, ni.NO_REPLY, rows=rows)
    assert "将棋" in ni.topics(rows)


def test_nothing_is_kept_while_the_topics_cannot_be_read(box, monkeypatch):
    monkeypatch.setattr(prefetch.not_interested, "load", lambda: None)
    agent = SimpleNamespace(
        _utility_backend=_Backend('{"tell": true, "what": "x"}'), backend=object()
    )
    assert asyncio.run(prefetch.keep(agent, "- 明日は大雪", now=NOW)) is False


def test_a_waiting_notice_is_not_told_once_refused_but_an_asked_one_is(box):
    until = "2026-12-29T12:00:00+00:00"
    box[prefetch.STATE_KEY] = [
        {"what": "将棋の大会が終わった", "until": until, "found": True},
        {"what": "頼まれた将棋の対局が終わった", "until": until},
    ]
    ip = _ip([json.dumps({"topics": [_got("将棋", ni.REFUSED)]}), "はい"])
    asyncio.run(ip._note_not_interested([TOLD, Turn(False, "f1", "興味ないよ")]))
    assert prefetch.take_due(now=NOW) == ["頼まれた将棋の対局が終わった"]
    assert len(box[prefetch.STATE_KEY]) == 2  # 知らせ済みとして残し、同じことをまた置かない


def test_the_third_silence_also_stops_the_waiting_notices(box):
    box[ni.STATE_KEY] = _after(ni.NO_REPLY, ni.NO_REPLY)
    until = "2026-12-29T12:00:00+00:00"
    box[prefetch.STATE_KEY] = [{"what": "将棋の続報", "until": until, "found": True}]
    ip = _ip([json.dumps({"topics": [_got("将棋", ni.NO_REPLY)]}), "読めない答え"])
    asyncio.run(ip._note_not_interested([TOLD]))
    assert prefetch.take_due(now=NOW) == []


def test_a_topic_the_family_brought_up_counts_as_asked():
    raw = "読みました。" + json.dumps({"topics": [_got("将棋", ni.OTHER)]}) + "\n以上です。"
    asked = [Turn(False, "f1", "将棋ってどういう大会？"), Turn(True, "s1", "昔からある大会だよ")]
    assert ni.parse(raw, asked)[0]["reaction"] == ni.ASKED
    assert ni.parse(raw, [TOLD, *asked])[0]["reaction"] == ni.OTHER


def test_a_check_that_hangs_is_given_up(monkeypatch):
    async def _hang(*a, **k):
        await asyncio.sleep(60)

    monkeypatch.setattr(ni, "TIMEOUT_SEC", 0.01)
    assert asyncio.run(ni.about(SimpleNamespace(complete=_hang), "将棋の結果", ["将棋"])) is None


def test_a_refusal_during_the_judgement_is_seen(box):
    class _Late(_Backend):
        async def complete(self, prompt, max_tokens=0, system=None):
            box[ni.STATE_KEY] = _after(ni.REFUSED)
            return await super().complete(prompt)

    backend = _Late(['{"tell": true, "what": "将棋の結果"}', "はい"])
    agent = SimpleNamespace(_utility_backend=backend, backend=object())
    assert asyncio.run(prefetch.keep(agent, "- 将棋の結果", now=NOW)) is False


def test_an_unreadable_answer_changes_nothing(box):
    asyncio.run(_ip("分からない")._note_not_interested([TOLD]))
    assert box == {}


def test_settling_a_talk_reads_it(box, monkeypatch):
    ip = _ip()
    seen = []

    async def _reactions(turns):
        pass

    async def _read(turns):
        seen.append(turns)

    ip._settle_reactions, ip._note_not_interested = _reactions, _read

    async def _run():
        ip._settle_now(SimpleNamespace(turns=[TOLD]))
        await asyncio.gather(*ip._final_writes)

    asyncio.run(_run())
    assert seen == [[TOLD]]


@pytest.mark.parametrize(
    "axis, words", [("seeking", "調べない"), ("safety", "調べない"), ("bond", "話さない")]
)
def test_acting_by_itself_sees_the_topics(box, axis, words):
    box[ni.STATE_KEY] = _after(ni.REFUSED)
    assert f"- 将棋\nこの話題は{words}。" in _ip(axis=axis)._not_interested_frame()


def test_a_question_from_the_family_does_not_see_the_topics(box):
    box[ni.STATE_KEY] = _after(ni.REFUSED)
    assert _ip(kind="発話", axis="")._not_interested_frame() == ""


@pytest.mark.parametrize("answer, kept", [("はい", False), ("いいえ", True), ("さあ", False)])
def test_a_notice_about_a_left_out_topic_is_not_kept(box, answer, kept):
    box[ni.STATE_KEY] = _after(ni.REFUSED)
    agent = SimpleNamespace(
        _utility_backend=_Backend(['{"tell": true, "what": "大会が終わった"}', answer]),
        backend=object(),
    )
    assert asyncio.run(prefetch.keep(agent, "- 大会の結果", now=NOW)) is kept
    assert "- 将棋" in agent._utility_backend.prompts[1]
