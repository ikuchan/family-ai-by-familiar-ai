"""過去の反応を期待との差の表へ埋める（`設計方針_自尊と期待` の決定 142・2026-12-16 本人「近似も入れて 2 週間分埋める」）。

12/14 からは反応の結び目（関係「反応」）があるので、その種類をそのまま使う。それより前は窓の会話が残っていないので、
声と家族の言葉を時刻順に並べ、60 秒より空いたら別の会話とみなして（仮）、アプリと同じ `core/reaction.outcomes` で反応を読む。
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from familiar_agent.core import reaction
from familiar_agent.store import expectation_backfill as eb

T0 = datetime(2026, 12, 5, 20, 0, tzinfo=timezone.utc)


def _r(sec: int, *, paju: bool, asks: bool = False, rid: str = "") -> eb.Rec:
    return eb.Rec(
        id=rid or f"r{sec}", at=T0 + timedelta(seconds=sec), text=f"t{sec}", paju=paju, asks=asks
    )


def test_records_more_than_60_seconds_apart_are_separate_talks():
    recs = [_r(0, paju=False), _r(5, paju=True), _r(20, paju=False), _r(200, paju=True, asks=True)]
    talks = eb.talks(recs, gap_sec=60)
    assert [[t.obs_id for t in w] for w in talks] == [["r0", "r5", "r20"], ["r200"]]


def test_outcomes_follow_the_apps_rule():
    """返事・返事なし・満足は、アプリと同じ `reaction.outcomes` で読む。"""
    recs = [
        _r(0, paju=False),
        _r(5, paju=True),
        _r(20, paju=False),
        _r(25, paju=True),  # 返事のあと、言い切りの答えに黙った（満足・決定 150）
        _r(300, paju=True, asks=True),  # 自分から話しかけて返事なし
        _r(600, paju=False),
        _r(605, paju=True),  # 頼みへの答えに黙った（満足）
    ]
    got = {o.said_id: o.kind for o, _turns in eb.outcomes(recs, gap_sec=60)}
    assert got == {
        "r5": reaction.REPLY,
        "r25": reaction.SATISFIED,
        "r300": reaction.NO_REPLY,
        "r605": reaction.SATISFIED,
    }


def test_a_recorded_reaction_wins_over_the_guess():
    """**反証の側**：結び目のある声は、近似でなく記録の種類を使う。"""
    recs = [_r(0, paju=False), _r(5, paju=True), _r(20, paju=False)]
    got = eb.outcomes(recs, gap_sec=60, recorded={"r5": (reaction.FADED, "")})
    assert [(o.said_id, o.kind) for o, _ in got] == [("r5", reaction.FADED)]


def test_a_recorded_reaction_the_guess_missed_is_kept():
    """近似が拾わなかった声も、結び目があれば数える。"""
    recs = [_r(0, paju=True)]  # 頼みへの答えで、近似では数えない
    got = eb.outcomes(recs, gap_sec=60, recorded={"r0": (reaction.NO_REPLY, "")})
    assert [(o.said_id, o.kind) for o, _ in got] == [("r0", reaction.NO_REPLY)]


@pytest.mark.parametrize("axis", ["BOND", "ESTEEM"])  # ESTEEM は 2026-12-22 より前の記録に残る
def test_records_are_read_from_the_store(axis):
    """パジュの声は「自分が答えた：」の発話で、親が家族の言葉か情動のもの。家族の言葉は親の無い発話。機器の知らせは読まない。"""
    import uuid

    from familiar_agent.db import get_db

    conn = get_db().conn()
    base = datetime(2001, 1, 1, 9, 0, tzinfo=timezone.utc) + timedelta(days=uuid.uuid4().int % 3000)
    ids = {
        k: str(uuid.uuid4())
        for k in (
            "ask",
            "said",
            "dev",
            "dev_said",
            "emo",
            "emo_said",
            "cur",
            "cur_said",
            "pre",
            "pre_said",
        )
    }
    rows = [
        (ids["ask"], "明日の天気は？", base, "発話", None),
        (ids["said"], "自分が答えた：晴れです", base + timedelta(seconds=5), "発話", ids["ask"]),
        (ids["dev"], "[タイマー] 鳴った", base + timedelta(seconds=30), "機器", None),
        (
            ids["dev_said"],
            "自分が答えた：時間です",
            base + timedelta(seconds=31),
            "発話",
            ids["dev"],
        ),
        (ids["emo"], f"[内的な促し:{axis}] 話したい", base + timedelta(seconds=40), "情動", None),
        (
            ids["emo_said"],
            "自分が答えた：ねえ、いい？",
            base + timedelta(seconds=41),
            "発話",
            ids["emo"],
        ),
        # 話しかける軸でない情動の声は、アプリも会話に並べない（見直しの指摘）
        (ids["cur"], "[内的な促し:SEEKING] 気になる", base + timedelta(seconds=50), "情動", None),
        (
            ids["cur_said"],
            "自分が答えた：なんだろう",
            base + timedelta(seconds=51),
            "発話",
            ids["cur"],
        ),
        # 先回りの知らせは、返事を求める声として並べる（見直しの指摘）
        (ids["pre"], "[調べておいたこと] 明日は雨", base + timedelta(seconds=60), "機器", None),
        (
            ids["pre_said"],
            "自分が答えた：明日は雨だよ",
            base + timedelta(seconds=61),
            "発話",
            ids["pre"],
        ),
    ]
    with conn.cursor() as cur:
        for r in rows:
            cur.execute(
                "INSERT INTO observations (id, content, timestamp, direction, parent_id) VALUES (%s, %s, %s, %s, %s)",
                r,
            )
    conn.commit()
    got = eb.read_records(conn, since=base, until=base + timedelta(minutes=5))
    assert [(r.id, r.paju, r.asks, r.text) for r in got] == [
        (ids["ask"], False, False, "明日の天気は？"),
        (ids["said"], True, False, "晴れです"),
        (ids["emo_said"], True, True, "ねえ、いい？"),
        (ids["pre_said"], True, True, "明日は雨だよ"),
    ]


def test_after_the_records_begin_only_recorded_reactions_count():
    """**反証の側**：反応の結び目がある日からは近似で作らない（アプリが数えなかった声を、近似で数えない・見直しの指摘）。"""
    recs = [_r(0, paju=False), _r(5, paju=True), _r(20, paju=False), _r(30, paju=True)]
    got = eb.outcomes(
        recs,
        gap_sec=60,
        recorded={"r30": (reaction.FADED, "")},
        guess_until=T0 + timedelta(seconds=10),
    )
    assert [(o.said_id, o.kind) for o, _ in got] == [
        ("r5", reaction.REPLY),
        ("r30", reaction.FADED),
    ]


def test_satisfaction_is_written_without_asking_jev(monkeypatch):
    """満足はアプリと同じく Jev に聞かず、判定は空で書く（決定 150）。"""
    import asyncio
    import importlib.util
    import sys
    from pathlib import Path
    from unittest.mock import AsyncMock, MagicMock

    from familiar_agent.core import jev_judges

    spec = importlib.util.spec_from_file_location(
        "bf", Path(__file__).parent.parent / "scripts" / "backfill_expectation_gaps.py"
    )
    bf = importlib.util.module_from_spec(spec)
    monkeypatch.setattr(sys, "argv", ["bf"])
    spec.loader.exec_module(bf)
    import argparse

    bf.ARGS = argparse.Namespace(
        gap=60.0, until_guess=None, questions=False, satisfied=False, limit=100_000
    )
    monkeypatch.setattr(bf.eb, "known", lambda conn: set())
    judge = AsyncMock(return_value=(None, None, None, None))
    monkeypatch.setattr(jev_judges, "judge_outcome", judge)
    monkeypatch.setattr(bf, "_remember", lambda conn, sid: None)
    store = MagicMock()
    recs = [_r(0, paju=False), _r(5, paju=True)]
    done, whole = asyncio.run(bf._fill(recs, {}, store, object(), "パジュ", MagicMock()))
    judge.assert_not_awaited()
    assert (done, whole) == (1, True)
    assert (
        store.add.call_args.kwargs["kind"] == "満足"
        and store.add.call_args.kwargs["judged"] is None
    )


def test_the_satisfied_option_fills_only_satisfaction_even_after_the_records_began(monkeypatch):
    """`--satisfied`：結び目が書かれ始めた後でも、満足だけを近似で埋める（満足は結び目を持たないため）。"""
    import argparse
    import asyncio
    import importlib.util
    import sys
    from pathlib import Path
    from unittest.mock import AsyncMock, MagicMock

    from familiar_agent.core import jev_judges

    spec = importlib.util.spec_from_file_location(
        "bf", Path(__file__).parent.parent / "scripts" / "backfill_expectation_gaps.py"
    )
    bf = importlib.util.module_from_spec(spec)
    monkeypatch.setattr(sys, "argv", ["bf"])
    spec.loader.exec_module(bf)
    bf.ARGS = argparse.Namespace(
        gap=60.0, until_guess=None, questions=False, satisfied=True, limit=100_000
    )
    monkeypatch.setattr(bf.eb, "known", lambda conn: set())
    monkeypatch.setattr(bf, "_remember", lambda conn, sid: None)
    monkeypatch.setattr(
        jev_judges, "judge_outcome", AsyncMock(return_value=(None, None, None, None))
    )
    store = MagicMock()
    recs = [_r(0, paju=False), _r(5, paju=True), _r(20, paju=False), _r(25, paju=True)]
    done, _ = asyncio.run(bf._fill(recs, {}, store, object(), "パジュ", MagicMock()))
    assert done == 1 and store.add.call_args.args[0] == "r25"


def test_the_unsatisfied_option_writes_only_y_and_never_reopens_a_row(monkeypatch):
    """`--unsatisfied`：答えへの返事で Y の無い行に Y だけを書く。夜の値と測った時刻には触らない（決定 151、153）。
    Jev が答えなければそこでやめる（次に回したときに聞く）。"""
    import asyncio
    import importlib.util
    import sys
    from pathlib import Path
    from unittest.mock import AsyncMock, MagicMock

    from familiar_agent.core import jev_judges

    spec = importlib.util.spec_from_file_location(
        "bf", Path(__file__).parent.parent / "scripts" / "backfill_expectation_gaps.py"
    )
    bf = importlib.util.module_from_spec(spec)
    monkeypatch.setattr(sys, "argv", ["bf"])
    spec.loader.exec_module(bf)
    conn = MagicMock()
    cur = conn.cursor.return_value.__enter__.return_value
    cur.fetchall.return_value = [("s1", "文1"), ("s2", "文2"), ("s3", "文3")]
    judge = AsyncMock(side_effect=[(True, 0.8), (True, None), (False, None)])
    monkeypatch.setattr(jev_judges, "judge_unsatisfied", judge)
    store = MagicMock()
    done, whole = asyncio.run(bf._fill_unsatisfied(conn, store, object(), "パジュ", 10))
    assert (done, whole) == (1, False)
    assert [c.args for c in store.set_unsatisfied.call_args_list] == [("s1", 0.8), ("s2", -1.0)]
    store.set_short.assert_not_called() and store.set_night.assert_not_called()
    sql = cur.execute.call_args.args[0]
    assert "unsatisfied IS NULL" in sql and "'発話'" in sql


def test_the_backfill_asks_y_for_replies_to_answers(monkeypatch):
    """埋める道具も、アプリと同じく答えへの返事にだけ Y を聞き、表に書く（決定 151）。"""
    import argparse
    import asyncio
    import importlib.util
    import sys
    from pathlib import Path
    from unittest.mock import AsyncMock, MagicMock

    from familiar_agent.core import jev_judges

    spec = importlib.util.spec_from_file_location(
        "bf", Path(__file__).parent.parent / "scripts" / "backfill_expectation_gaps.py"
    )
    bf = importlib.util.module_from_spec(spec)
    monkeypatch.setattr(sys, "argv", ["bf"])
    spec.loader.exec_module(bf)
    bf.ARGS = argparse.Namespace(
        gap=60.0, until_guess=None, questions=False, satisfied=False, limit=100_000
    )
    monkeypatch.setattr(bf.eb, "known", lambda conn: set())
    monkeypatch.setattr(bf, "_remember", lambda conn, sid: None)
    judge = AsyncMock(return_value=(None, None, 0.5, 0.8))
    monkeypatch.setattr(jev_judges, "judge_outcome", judge)
    store = MagicMock()
    recs = [_r(0, paju=False), _r(5, paju=True), _r(10, paju=False)]
    asyncio.run(bf._fill(recs, {}, store, object(), "パジュ", MagicMock()))
    assert judge.await_args.kwargs["ask_unsat"] is True
    assert store.add.call_args.kwargs["unsatisfied"] == 0.8
