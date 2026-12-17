"""反応ごとに期待との差を測って残す（`設計方針_自尊と期待` の決定 105、106、109、111・第 1 段）。

第 1 段はパジュのふるまいを変えず、測って残すだけ。その場では Jev の判定（声を快く受け止めた反応だった確率）を残し、
休む（REST）では、その行の日の前の日までの 14 日の判定の割合を 1 行にして、Jev に反応を読み直させる（文ニ、ホ、ヘ）。
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

from familiar_agent.backends.jev import JevAnswer
from familiar_agent.core import jev_judges
from familiar_agent.loop import rest_gaps
from familiar_agent.store import clock
from familiar_agent.store.expectation_gaps import ExpectationGapStore


def _store():
    from familiar_agent.db import get_db

    return ExpectationGapStore(get_db().conn())


def _day(days_ago: int, hour: int = 12) -> datetime:
    """家の時間で、days_ago 日前の hour 時。"""
    today = datetime.now(clock.local_tz()).replace(hour=hour, minute=0, second=0, microsecond=0)
    return today - timedelta(days=days_ago)


def _add(s, *, judged, at, kind="返事"):
    sid = str(uuid.uuid4())
    s.add(sid, kind=kind, state=f"[会話の終わり]\n{sid}", judged=judged, at=at)
    return sid


# --- その場で残す ---


def test_a_reaction_is_kept_once():
    s = _store()
    sid = str(uuid.uuid4())
    s.add(sid, kind="返事なし", state="見せた文", judged=0.07)
    s.add(sid, kind="返事", state="別の文", judged=0.9)  # 同じ声は 2 度書かない
    rows = [r for r in s.unmeasured() if r.said_id == sid]
    assert len(rows) == 1
    assert (rows[0].kind, rows[0].state, rows[0].judged) == ("返事なし", "見せた文", 0.07)


# --- 夜の 1 行 ---


def test_the_usual_line_counts_only_the_14_days_before_the_rows_day():
    s = _store()
    row_day = _day(1)
    _add(s, judged=0.8, at=_day(2))  # 前の日：数える
    _add(s, judged=0.4, at=_day(14))  # 13 日前：数える
    _add(s, judged=1.0, at=_day(16))  # 15 日前：数えない
    _add(s, judged=1.0, at=_day(1, hour=1))  # 同じ日：数えない
    _add(s, judged=None, at=_day(3))  # 判定が無い：数えない
    num, den = s.usual(row_day, days=14)
    assert den == 2
    assert abs(num - 1.2) < 1e-6


def test_measuring_a_day_later_gives_the_same_line():
    """**反証の側**：測るのが翌日にずれても、1 行にその行の日の行は入らない。"""
    s = _store()
    row = _day(1, hour=9)
    _add(s, judged=0.9, at=_day(2))
    _add(s, judged=0.0, at=_day(1, hour=20))  # 行の日のあと：数えない
    _add(s, judged=0.0, at=_day(0))  # 測る日（今日）：数えない
    assert s.usual(row, days=14) == s.usual(_day(1, hour=23), days=14)
    num, den = s.usual(row, days=14)
    assert den == 1 and abs(num - 0.9) < 1e-6


def test_a_measured_row_is_not_returned_again():
    s = _store()
    sid = _add(s, judged=0.5, at=_day(1))
    s.set_night(sid, num=15.0, den=20, night={"ni": 0.5, "ho": 0.5, "he": 0.5})
    assert sid not in {r.said_id for r in s.unmeasured()}


# --- 夜に Jev へ聞く文 ---


def test_the_night_line_is_shown_as_20_times():
    """試したのは分母 20 の形だけ。本物の分母は見せず、20 回あたりに直す（仮）。"""
    assert jev_judges.usual_line(num=45.0, den=60, me="パジュ") == (
        "[ふだん]\n（夜の振り返り）この 2 週間、パジュの声を家族が快く受け止めてくれたのは、20 回中 15 回。"
    )


def test_the_night_asks_the_three_texts_once():
    c = MagicMock()
    c.available = True
    c.ask = AsyncMock(
        return_value=JevAnswer(
            ok=True,
            answers={
                "ni": {"type": "score", "score": 4.0},
                "ho": {"type": "score", "score": 2.0},
                "he": {"type": "score", "score": 0.0},
            },
        )
    )
    got = asyncio.run(
        jev_judges.judge_night_gap(c, line="[ふだん]\n…", state="[会話の終わり]\n…", me="パジュ")
    )
    assert got == {"ni": 1.0, "ho": 0.5, "he": 0.0}
    assert c.ask.await_count == 1
    state, questions = c.ask.await_args.args
    assert state == "[ふだん]\n…\n\n[会話の終わり]\n…"
    assert set(questions) == {"ni", "ho", "he"}
    assert questions["ni"]["criteria"][2] == "思っていたとおり"
    assert questions["he"]["criteria"][0] == "ふだんよりずっと冷たい、または返事が無い"


def test_a_partial_night_answer_is_empty_and_no_answer_is_none():
    """答えたがそろわない（空の dict）と、答えが無い（None・使えない、時間切れ、残高切れ）を分ける。"""
    c = MagicMock()
    c.available = True
    c.ask = AsyncMock(return_value=JevAnswer(ok=True, answers={"ni": {"score": 4.0}}))
    assert asyncio.run(jev_judges.judge_night_gap(c, line="l", state="s", me="パジュ")) == {}
    c.ask = AsyncMock(return_value=JevAnswer(ok=False))
    assert asyncio.run(jev_judges.judge_night_gap(c, line="l", state="s", me="パジュ")) is None


# --- 休むで測る ---


def _agent(answer):
    agent = MagicMock()
    agent._me_name = MagicMock(return_value="パジュ")
    agent._jev = MagicMock()
    agent._jev.available = True
    agent._jev.ask = AsyncMock(return_value=answer)
    return agent


_FULL = JevAnswer(
    ok=True,
    answers={
        "ni": {"score": 2.0},
        "ho": {"score": 2.0},
        "he": {"score": 2.0},
    },
)


def _enough_line(s, days_ago_of_row: int):
    for i in range(20):
        _add(s, judged=0.9, at=_day(days_ago_of_row + 1 + i % 13))


def test_the_rest_measures_a_row_once():
    s = _store()
    _enough_line(s, 1)
    sid = _add(s, judged=0.1, at=_day(1), kind="返事なし")
    agent = _agent(_FULL)
    r = asyncio.run(rest_gaps.measure_gaps(agent, store=s, only=[sid]))
    assert r.measured == 1
    row = s.night_of(sid)
    assert row is not None
    night, num, den = row
    assert night == {"ni": 0.5, "ho": 0.5, "he": 0.5}
    assert den == 20 and abs(num - 18.0) < 1e-3
    asyncio.run(rest_gaps.measure_gaps(agent, store=s, only=[sid]))
    assert s.night_of(sid) == row
    assert agent._jev.ask.await_count == 1  # 測り済みは聞き直さない


def test_a_row_without_enough_line_is_not_asked():
    """**反証の側**：その行の日の 1 行が 20 件に満たなければ、休むのたびに Jev へ聞かない。"""
    s = _store()
    old = _day(400)  # 前の 14 日に行が無い日
    sid = _add(s, judged=0.5, at=old)
    agent = _agent(_FULL)
    r = asyncio.run(rest_gaps.measure_gaps(agent, store=s, only=[sid]))
    assert r.waiting == 1
    asyncio.run(rest_gaps.measure_gaps(agent, store=s, only=[sid]))
    agent._jev.ask.assert_not_awaited()
    assert s.night_of(sid) is None
    # 1 行の窓（その行の日の前の日まで）はもう変わらないので、測らなかった印を付けて読み直さない
    assert sid not in {x.said_id for x in s.unmeasured()}


def test_short_rows_do_not_block_newer_ones():
    """**反証の側**：測れない古い行が多くても、新しい行に届く（古い順の上限で止まらない）。"""
    s = _store()
    for i in range(5):
        _add(s, judged=0.5, at=_day(400 + i))
    _enough_line(s, 1)
    sid = _add(s, judged=0.1, at=_day(1))
    agent = _agent(_FULL)
    asyncio.run(rest_gaps.measure_gaps(agent, store=s, limit=3))
    asyncio.run(rest_gaps.measure_gaps(agent, store=s, limit=3))
    asyncio.run(rest_gaps.measure_gaps(agent, store=s, limit=3))
    asyncio.run(rest_gaps.measure_gaps(agent, store=s, limit=30))
    assert s.night_of(sid) is not None


def test_the_night_speaks_with_the_agents_name():
    s = _store()
    _enough_line(s, 1)
    sid = _add(s, judged=0.1, at=_day(1))
    agent = _agent(_FULL)
    asyncio.run(rest_gaps.measure_gaps(agent, store=s, only=[sid]))
    state, questions = agent._jev.ask.await_args.args
    assert "パジュの声を家族が快く受け止めてくれたのは" in state
    assert "パジュが思っていたより" in questions["ni"]["instructions"]


def test_no_answer_from_jev_is_asked_again_next_time():
    s = _store()
    _enough_line(s, 1)
    sid = _add(s, judged=0.1, at=_day(1))
    agent = _agent(JevAnswer(ok=False))
    asyncio.run(rest_gaps.measure_gaps(agent, store=s, only=[sid]))
    assert s.night_of(sid) is None
    agent._jev.ask = AsyncMock(return_value=_FULL)
    asyncio.run(rest_gaps.measure_gaps(agent, store=s, only=[sid]))
    assert s.night_of(sid) is not None


def test_the_rest_pass_runs_the_step_and_goes_on_when_it_fails():
    from unittest.mock import patch

    from familiar_agent.loop.rest import run_rest_pass

    agent = MagicMock()
    agent._oif.write = AsyncMock(return_value="obs1")
    agent._observation_perspective = MagicMock(return_value={})
    called: list[str] = []

    async def boom(_agent, **_kw):
        called.append("差")
        raise RuntimeError("x")

    with patch("familiar_agent.loop.rest.measure_gaps", new=boom):
        content = asyncio.run(run_rest_pass(agent))
    assert called == ["差"]
    assert "期待との差を測れなかった" in content


def test_an_answer_that_does_not_line_up_closes_the_row():
    """Jev が答えたが 3 つそろわない行は閉じる（古い順の上限を埋めて新しい行を止めない）。"""
    s = _store()
    _enough_line(s, 1)
    sid = _add(s, judged=0.1, at=_day(1))
    agent = _agent(JevAnswer(ok=True, answers={"ni": {"score": 1.0}}))
    asyncio.run(rest_gaps.measure_gaps(agent, store=s, only=[sid]))
    assert sid not in {x.said_id for x in s.unmeasured()}
    assert s.night_of(sid) is None


def test_no_answer_stops_the_pass_and_closes_nothing():
    """**反証の側**：答えが無い（使えない、時間切れ、残高切れ）ときは、その回の残りを聞かず、どの行も閉じない。古い行も。"""
    s = _store()
    _enough_line(s, 30)
    _enough_line(s, 1)
    old = _add(s, judged=0.1, at=_day(30))
    new = _add(s, judged=0.1, at=_day(1))
    agent = _agent(JevAnswer(ok=False))
    r = asyncio.run(rest_gaps.measure_gaps(agent, store=s, only=[old, new]))
    assert agent._jev.ask.await_count == 1 and r.failed == 1
    left = {x.said_id for x in s.unmeasured()}
    assert old in left and new in left


def test_an_unavailable_jev_is_not_asked():
    s = _store()
    _enough_line(s, 1)
    sid = _add(s, judged=0.1, at=_day(1))
    agent = _agent(_FULL)
    agent._jev.available = False
    asyncio.run(rest_gaps.measure_gaps(agent, store=s, only=[sid]))
    agent._jev.ask.assert_not_awaited()
    assert sid in {x.said_id for x in s.unmeasured()}


def test_the_night_waits_longer_than_the_check_before_speaking():
    """夜は急がないので、話す前の検査の待ち時間（2 秒）より長く待つ。元の呼び手の待ち時間は変えない。"""
    from familiar_agent.backends.jev import JevClient

    jev = JevClient.from_env(timeout=2.0)
    longer = rest_gaps.night_client(jev)
    assert longer.timeout > 2.0 and jev.timeout == 2.0


def test_satisfaction_is_closed_at_night_without_asking_jev(monkeypatch):
    """満足は返事の中身が無いので、夜に Jev へ聞かずに閉じる（有無の差は比べる・決定 150）。"""
    import asyncio
    from datetime import datetime, timezone
    from unittest.mock import AsyncMock, MagicMock

    from familiar_agent.core import jev_judges
    from familiar_agent.loop import rest_gaps
    from familiar_agent.store.expectation_gaps import GapRow

    night = AsyncMock(return_value={"ni": 0.5, "ho": 0.5, "he": 0.5})
    monkeypatch.setattr(jev_judges, "judge_night_gap", night)
    monkeypatch.setattr(rest_gaps, "night_client", lambda jev: jev)
    monkeypatch.setattr(rest_gaps, "_keep_todays_baseline", AsyncMock())
    store = MagicMock()
    store.unmeasured.return_value = [
        GapRow("s1", "満足", "[会話の終わり]", None, datetime.now(timezone.utc))
    ]
    store.facts.return_value = []
    store.usual.return_value = (10.0, 20)
    agent = MagicMock()
    agent._jev.available = True
    agent._me_name.return_value = "パジュ"
    asyncio.run(rest_gaps.measure_gaps(agent, store=store))
    night.assert_not_awaited()
    store.set_short.assert_called_once()
    store.set_night.assert_not_called()
