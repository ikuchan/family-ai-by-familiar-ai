"""自分から話しかけるとき、前と同じ話をしない（出-fg・2027-01-01・本人の決定 A「別の話が無ければ、話しかけない」）。

実機 2027-01-01：16:19・17:14・17:38 の 3 回とも、一字一句同じ文で話しかけた。文を書く材料に、前に言った文が無かった。
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest

from familiar_agent.backends.jev import JevAnswer
from familiar_agent.core import jev_judges
from familiar_agent.core import self_talk as st
from familiar_agent.core import state_json

NOW = datetime(2027, 1, 1, 17, 38, tzinfo=timezone.utc)
ASKED = "少しお話ししてもいいですか？ 明日のお出かけの持ち物のことなんですが。"
SAME = "あの、少しお話ししてもいいですか？ 明日のお出かけの持ち物のことです。"
OTHER = "お茶の時間にしませんか？ 新しい本の話も聞いてみたいです。"


@pytest.fixture
def box(monkeypatch):
    kept: dict = {}
    monkeypatch.setattr(state_json, "read", kept.get)
    monkeypatch.setattr(state_json, "write", lambda k, v: kept.update({k: v}) or True)
    return kept


def test_what_was_said_is_kept_for_a_day(box):
    st.store_talked_at(NOW - timedelta(hours=25), "きのうの話")
    st.store_talked_at(NOW - timedelta(hours=2), ASKED)
    st.store_talked_at(NOW - timedelta(minutes=5), OTHER)
    assert st.last_talked_at() == NOW - timedelta(minutes=5)
    assert [text for _, text in st.said_lately(NOW)] == [OTHER, ASKED]  # 新しい順


def test_only_the_last_five_are_kept(box):
    for i in range(8):
        st.store_talked_at(NOW - timedelta(minutes=10 - i), f"話{i}")
    assert [t for _, t in st.said_lately(NOW)] == ["話7", "話6", "話5", "話4", "話3"]


def test_the_old_form_without_words_still_reads(box):
    box[st.STATE_KEY] = {"at": NOW.isoformat()}
    assert st.last_talked_at() == NOW
    assert st.said_lately(NOW) == []
    st.store_talked_at(NOW, ASKED)
    assert [t for _, t in st.said_lately(NOW)] == [ASKED]


class _Judge:
    """`same` を同じ用件の確率として返す判定機。None なら聞けない。"""

    available = True

    def __init__(self, same):
        self.same, self.states = same, []

    async def ask(self, state, questions):
        self.states.append(state)
        if self.same is None:
            return JevAnswer(ok=False, error="時間切れ")
        return JevAnswer(ok=True, answers={"same": {"noul": self.same}})


@pytest.mark.parametrize(("same", "stays"), [(0.39, True), (0.02, False), (None, True)])
def test_the_judge_is_asked_if_it_is_the_same_talk(same, stays):
    judge = _Judge(same)
    got = asyncio.run(jev_judges.judge_same_talk(judge, text=SAME, said=[OTHER, ASKED]))
    assert got is stays  # 聞けないときは黙る側へ倒す
    assert SAME in judge.states[0] and ASKED in judge.states[0]


def test_nothing_is_asked_when_it_has_not_talked():
    judge = _Judge(0.9)
    assert asyncio.run(jev_judges.judge_same_talk(judge, text=ASKED, said=[])) is False
    assert judge.states == []


def test_the_frame_shows_the_words_and_says_to_stay_silent(box):
    frame = st.frame([(NOW, ASKED)])
    assert ASKED in frame and "別の用件が無ければ、空にして黙る" in frame
    assert st.frame([]) == ""


def _speaking_ip(monkeypatch, *, kind="情動", axis="bond", same=0.9):
    from tests.test_the_window_governs_the_reply import _ip as window_ip

    _a, ip = window_ip(kind, window_open=True, monkeypatch=monkeypatch)
    ip._req.fired_axis = axis
    ip._req.began_at = datetime.now(timezone.utc)
    ip._agent._jev = _Judge(same)
    ip._dif.speak = AsyncMock(return_value=True)
    return ip


def test_the_same_talk_is_not_spoken_twice(box, monkeypatch, caplog):
    st.store_talked_at(datetime.now(timezone.utc) - timedelta(hours=1), ASKED)
    ip = _speaking_ip(monkeypatch)
    with caplog.at_level("INFO"):
        assert asyncio.run(ip._speak(SAME)) == ("", "沈黙")
    assert ip._dif.speak.await_count == 0
    assert "前に話しかけたのと同じ話" in caplog.text and "持ち物" not in caplog.text


def test_another_talk_is_spoken_and_remembered(box, monkeypatch):
    st.store_talked_at(datetime.now(timezone.utc) - timedelta(hours=1), ASKED)
    ip = _speaking_ip(monkeypatch, same=0.02)
    assert asyncio.run(ip._speak(OTHER))[1] == "発話"
    assert [t for _, t in st.said_lately(datetime.now(timezone.utc))] == [OTHER, ASKED]


def test_the_rest_of_the_same_request_is_not_held_back(box, monkeypatch):
    """「調べてみますね」と声にしたあとの答えは、同じ話でも最後まで言う（見直しの指摘）。"""
    st.store_talked_at(datetime.now(timezone.utc) - timedelta(hours=1), OTHER)
    ip = _speaking_ip(monkeypatch, same=0.02)
    assert asyncio.run(ip._speak(ASKED))[1] == "発話"
    ip._agent._jev.same = 0.99
    assert asyncio.run(ip._speak(SAME))[1] == "発話"
    assert ASKED not in ip._suggestion_frame()


def test_a_talk_stopped_while_the_judge_is_asked_is_not_spoken(box, monkeypatch):
    """判定を待つあいだに止められたら、声にしない（見直しの指摘）。"""
    st.store_talked_at(datetime.now(timezone.utc) - timedelta(hours=1), ASKED)
    ip = _speaking_ip(monkeypatch, same=0.02)
    ask = ip._agent._jev.ask

    async def stopped_meanwhile(state, questions):
        ip._request_generation = getattr(ip, "_request_generation", 0) + 1
        return await ask(state, questions)

    ip._agent._jev.ask = stopped_meanwhile
    assert asyncio.run(ip._speak(OTHER)) == ("", "沈黙")
    assert ip._dif.speak.await_count == 0


def test_an_answer_may_repeat_itself(box, monkeypatch):
    """**反証の側**：聞かれて答えるときは、同じことを何度言ってもよい。"""
    st.store_talked_at(datetime.now(timezone.utc), ASKED)
    ip = _speaking_ip(monkeypatch, kind="発話", axis="")
    assert asyncio.run(ip._speak(ASKED))[1] == "発話"


def test_the_writer_sees_what_was_said_only_when_it_talks_first(box, monkeypatch):
    st.store_talked_at(datetime.now(timezone.utc), ASKED)
    assert ASKED in _speaking_ip(monkeypatch)._suggestion_frame()
    assert ASKED not in _speaking_ip(monkeypatch, kind="発話", axis="")._suggestion_frame()
