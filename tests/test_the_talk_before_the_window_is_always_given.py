"""窓が開く前のやりとりを、どの AI にも同じ文で渡す（記-ar・2027-01-02 本人の決定 A）。"""

from __future__ import annotations

import asyncio
import time
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from familiar_agent.io.oif import Said
from familiar_agent.loop import workspace
from familiar_agent.loop.event_loop import InformationProcessing
from familiar_agent.store import clock
from tests.test_event_loop import _agent
from tests.test_window_talk_goes_to_jev import _past, _ws_across_the_window

OPENED = datetime(2027, 1, 2, 19, 0, tzinfo=clock.local_tz())


class _Oif:
    """新しい順の起点と、そのやりとり。`exchanges` は前のやりとり（depth 1）も返す。"""

    def __init__(self, talks: "list[tuple[int, str, str, str]]") -> None:
        self.talks = talks  # （何分前, 向き, 起点の言葉, 答え）
        self.asked: list = []

    def latest_origins(self, n, *, before=None):
        self.asked.append(before)
        return [f"o{i}" for i in range(len(self.talks))][:n]

    def exchanges(self, origin):
        i = int(origin[1:])
        ago, direction, said, answer = self.talks[i]
        at = OPENED - timedelta(minutes=ago)
        rows = [Said(f"far{i}", "ずっと前の話", "起点", at, 1, "発話")]
        rows.append(Said(origin, said, "起点", at, 0, direction))
        if answer:
            rows.append(Said(f"a{i}", answer, "答え", at + timedelta(seconds=3), 0, direction))
        return rows

    def voices(self, ids):
        return {}

    def me(self):
        return "パジュ"


def _before(talks, n=3, skip=()):
    return workspace.before_window(_Oif(talks), OPENED, n, 1800, set(skip))


def test_three_exchanges_are_given_past_the_quiet_rounds():
    """見回りのような言葉の無い起点は、往復に数えない。4 つ前の往復は載せない。"""
    quiet = (1, "情動", "見回りたい", "")
    text, ids = _before(
        [quiet, (2, "発話", "三", "はい三"), quiet, (3, "発話", "二", "はい二")]
        + [quiet, (4, "発話", "一", "はい一"), (5, "発話", "零", "はい零")]
    )
    assert [w in text for w in ("はい三", "はい二", "はい一", "はい零", "見回り")] == [True] * 3 + [
        False
    ] * 2
    assert text.index("はい一") < text.index("はい三") and "ずっと前の話" not in text
    assert ids == {"o1", "a1", "o3", "a3", "o5", "a5"}


def test_a_word_left_without_an_answer_is_shown_but_not_counted():
    text, _ = _before([(1, "発話", "ひとりごと", ""), (2, "発話", "風鈴を直すね", "うん")], n=1)
    assert "ひとりごと" in text and "風鈴を直すね" in text


def test_what_is_older_than_half_an_hour_is_not_given():
    assert "二十九" in _before([(29, "発話", "二十九", "はい")])[0]
    assert _before([(31, "発話", "三十一", "はい")]) == ("", frozenset())


def test_the_words_of_this_window_are_not_the_talk_before():
    assert _before([(0, "発話", "いまの言葉", "")], skip=["o0"]) == ("", frozenset())


def _ip(talks):
    ip = InformationProcessing(_agent(stream_returns=[]))
    memory = SimpleNamespace(before_window_turns=3, before_window_max_sec=1800)
    ip._agent.config = SimpleNamespace(memory=memory)
    ip._agent._oif = _Oif(talks)
    ip._wake_window().open(time.monotonic())
    ip._req.window_session = ip._wake_window().session
    ip._talk_line("パパ", "さっきのあれ、明日にして")
    talk = ip._window_talk()
    talk.opened_at = OPENED
    return ip, talk


@pytest.mark.parametrize("view", ["jev", "writer", "main", "checker"])
def test_every_reader_gets_the_same_talk_before_the_window(view):
    ip, talk = _ip([(5, "発話", "風鈴を土曜に直すね", "わかった")])
    asyncio.run(ip._look_before_window(talk))
    ws = _ws_across_the_window()
    ws.set_window(talk)
    seen = {
        "jev": ws.for_jev_arbiter(100_000),
        "writer": ws.window_talk,
        "main": "\n".join(ws.window_blocks),
        "checker": ws.recent_for_checker(),
    }[view]
    assert talk.before in seen
    assert seen.index("風鈴を土曜に") < seen.index("[窓の会話") < seen.index("さっきのあれ")


def test_the_talk_before_is_read_once_and_kept_as_it_was():
    """文が変わると、主LLM のキャッシュがそこから外れる。"""
    ip, talk = _ip([(5, "発話", "風鈴", "わかった")])
    asyncio.run(ip._look_before_window(talk))
    first = talk.before
    ip._agent._oif.talks = []
    asyncio.run(ip._look_before_window(talk))
    assert talk.before == first and ip._agent._oif.asked == [OPENED]


@pytest.mark.parametrize("broken", ["latest_origins", "exchanges"])
def test_a_failed_read_goes_on_and_is_tried_again(broken, caplog):
    ip, talk = _ip([(5, "発話", "風鈴", "うん")])
    setattr(ip._agent._oif, broken, lambda *a, **k: 1 / 0)
    asyncio.run(ip._look_before_window(talk))
    assert talk.before is None and "引けなかった" in caplog.text
    delattr(ip._agent._oif, broken)
    asyncio.run(ip._look_before_window(talk))
    assert "風鈴" in talk.before
    asyncio.run(ip._look_before_window(None))  # 窓の外


def test_a_line_before_the_window_is_not_listed_again_as_a_memory():
    from familiar_agent.core.window_talk import WindowTalk

    talk = WindowTalk(session=1, opened_at=OPENED)
    ws = _ws_across_the_window()
    ws.set_window(talk)
    assert "窓の前のはなし" in _past(ws.for_main)
    talk.before, talk.before_ids = "[窓の前]\n- 窓の前のはなし", frozenset({"q1"})
    ws = _ws_across_the_window()
    ws.set_window(talk)
    assert "窓の前のはなし" not in _past(ws.for_main)
    assert "q1" not in ws.verdict_map


def test_an_answer_finished_after_the_window_opened_is_given_with_its_question():
    """家で答えている途中に端末の窓が開いても、「聞かれたのに答えていない」と読ませない。"""
    oif = _Oif([(0, "発話", "明日の天気は？", "晴れだよ")])  # 答えは窓が開いた 3 秒後
    text, ids = workspace.before_window(oif, OPENED, 3, 1800, set())
    assert "明日の天気は？" in text and "晴れだよ" in text and ids == {"o0", "a0"}


def test_the_lines_say_when_and_not_how_long_ago():
    """窓のあいだ使い回すので、「5 分前」と書くと、窓が長いほどずれる。"""
    text, _ = _before([(5, "発話", "風鈴", "うん")])
    assert "18:55 id:" in text and "分前" not in text


def test_the_log_names_the_records_before_the_window(caplog):
    from familiar_agent.core.window_talk import WindowTalk

    ws = _ws_across_the_window()
    ws.set_window(WindowTalk(1, OPENED, before="[窓の前]", before_ids=frozenset({"q1"})))
    with caplog.at_level("INFO"):
        ws.sent_to_main()
    line = next(r.getMessage() for r in caplog.records if "W の記録（主LLM）" in r.getMessage())
    assert "q1" in line.split("｜")[1]
