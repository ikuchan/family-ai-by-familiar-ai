"""問いかけへの返事の割合を、人ごとに時間帯で区切る（`設計方針_自尊と期待` の決定 145〜148）。

区切りは、その人への問いかけの声の直近 30 回を、回数が均等な 6 つに分けて作る（1 日は朝 5 時から数える）。
声の前に、いまの時間帯の区切りを 1 行にして声を書く LLM に渡す。
"""

from __future__ import annotations

from datetime import datetime, timezone, timedelta

from familiar_agent.core import expectation as ex

JST = timezone(timedelta(hours=9))


def _at(h: int, m: int = 0) -> datetime:
    return datetime(2026, 12, 10, h, m, tzinfo=JST)


def test_a_voice_ending_in_a_question_mark_is_a_question():
    assert ex.is_question("明日の朝ごはん、パンにする？")
    assert ex.is_question('say("おかえり。何かあった?")')
    assert not ex.is_question("おかえり。ゆっくりしてね。")
    assert not ex.is_question("何がいい？ パンもいいね。")  # 最後の文で見る


def test_thirty_questions_make_six_bands_of_five():
    pts = [(_at(5 + i // 2, (i % 2) * 30), i % 3 != 0) for i in range(30)]
    bands = ex.ask_bands(pts)
    assert [b.n for b in bands] == [5] * 6
    assert bands[0].start == 5 * 60 and bands[-1].end == 5 * 60 + 24 * 60  # 1 日を覆う


def test_only_the_last_thirty_count():
    old = [(_at(6) - timedelta(days=30 + i), False) for i in range(10)]
    new = [(_at(6) - timedelta(days=i), True) for i in range(30)]
    bands = ex.ask_bands(old + new)
    assert sum(b.n for b in bands) == 30 and sum(b.m for b in bands) == 30


def test_fewer_than_thirty_are_still_cut_into_six():
    """30 回に満たない人は、あるぶんを 6 つに分ける（決定 148）。"""
    pts = [(_at(8 + i), True) for i in range(12)]
    assert [b.n for b in ex.ask_bands(pts)] == [2] * 6


def test_fewer_than_six_make_as_many_bands_as_there_are():
    assert [b.n for b in ex.ask_bands([(_at(9), True), (_at(20), False)])] == [1, 1]
    assert ex.ask_bands([]) == []


def test_voices_at_the_same_time_share_one_band():
    """**反証の側**：同じ時刻の問いかけが続いても、幅 0 の区切りを作らない。"""
    bands = ex.ask_bands([(_at(21) - timedelta(days=i), i < 2) for i in range(5)])
    assert len(bands) == 1 and (bands[0].n, bands[0].m) == (5, 2)


def test_a_cut_between_equal_times_counts_each_voice_in_its_own_band():
    """**反証の側**：切れ目が同じ時刻のあいだに落ちても、区切りの数はその区切りの時間の中の声だけ。"""
    pts = [
        (_at(h), h % 2 == 0) for h in (5, 6, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
    ]  # 2 つずつ切ると 6 時の 2 つが分かれる
    for b in ex.ask_bands(pts):
        inside = [
            r
            for at, r in pts
            if b.start <= at.hour * 60 + at.minute + (0 if at.hour >= 5 else 1440) < b.end
        ]
        assert (b.n, b.m) == (len(inside), sum(inside))


def test_the_band_for_a_time_wraps_past_midnight():
    pts = [(_at(h), True) for h in (6, 9, 12, 15, 18, 21)]
    bands = ex.ask_bands(pts)
    assert ex.band_at(bands, _at(2)) is bands[-1]  # 夜中は最後の区切り（朝 5 時から数える）
    assert ex.band_at(bands, _at(6, 30)) is bands[0]


def test_the_line_names_the_band_the_person_and_the_counts():
    b = ex.AskBand(start=21 * 60, end=29 * 60, n=5, m=2)
    assert (
        ex.ask_line(b, "パパ")
        == "[期待] 21時〜5時にパパへ問いかけると、最近 5 回中 2 回返事があった。"
    )
    narrow = ex.AskBand(start=18 * 60 + 5, end=18 * 60 + 40, n=3, m=3)
    # **反証の側**：狭い区切りを「18時〜18時」にしない
    assert ex.ask_line(narrow, "ママ").startswith("[期待] 18時5分〜18時40分にママへ")


def test_bands_round_trip_through_json():
    bands = ex.ask_bands([(_at(h), h % 2 == 0) for h in range(6, 18)])
    assert ex.bands_from_json(ex.bands_to_json(bands)) == bands


# --- 表から、人ごとの問いかけを読む ---


def _vec_sql() -> str:
    return "[" + ",".join("1.0" if i == 0 else "0.0" for i in range(1024)) + "]"


def _voice(conn, s, *, to: "str | None", said: str, kind: str, at: datetime) -> str:
    """家族の言葉（話し手 `to`）と、それへのパジュの声を書き、反応を表に足す。"""
    import uuid

    word, voice = str(uuid.uuid4()), str(uuid.uuid4())
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO observations (id, content, timestamp, direction) VALUES (%s,%s,%s,'発話')",
            (word, "ねえ", at),
        )
        if to:
            cur.execute(
                "INSERT INTO situated_memories (id, obs_id, person_id, vector, relation_key) "
                "VALUES (%s,%s,%s,%s::vector,'actor')",
                (str(uuid.uuid4()), word, to, _vec_sql()),
            )
        cur.execute(
            "INSERT INTO observations (id, content, timestamp, direction, parent_id) "
            "VALUES (%s,%s,%s,'発話',%s)",
            (voice, "自分が答えた：" + said, at, word),
        )
    conn.commit()
    s.add(voice, kind=kind, state="見せた文", judged=0.5, at=at)
    return voice


def test_questions_to_each_person_are_read_with_their_reply():
    """声ごとに、元の言葉の話し手と、問いかけかと、声の種類を読む。人ごとの問いかけは、相手の分かる問いかけだけ。"""
    import uuid

    from familiar_agent.db import get_db
    from familiar_agent.store.expectation_gaps import ExpectationGapStore

    conn = get_db().conn()
    s = ExpectationGapStore(conn)
    who = str(uuid.uuid4())
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO persons (id, name, display_name, created_at, updated_at) VALUES (%s,%s,%s,now(),now())",
            (who, "試しの人", "試しの人"),
        )
    conn.commit()
    at = datetime(2001, 3, 4, 21, 0, tzinfo=JST) + timedelta(days=uuid.uuid4().int % 3000)
    _voice(conn, s, to=who, said="明日はどうする？", kind="返事", at=at)
    _voice(conn, s, to=who, said="寒いね？", kind="返事なし", at=at + timedelta(minutes=5))
    _voice(conn, s, to=who, said="おやすみ。", kind="返事なし", at=at + timedelta(minutes=9))
    _voice(conn, s, to=None, said="誰？", kind="返事", at=at + timedelta(minutes=12))
    facts = [f for f in s.facts() if f.person == who]
    assert [(f.at, f.kind, f.question, f.origin) for f in facts] == [
        (at, "返事", True, "答え"),
        (at + timedelta(minutes=5), "返事なし", True, "答え"),
        (at + timedelta(minutes=9), "返事なし", False, "答え"),
    ]
    assert ex.ask_points(facts) == {who: [(at, True), (at + timedelta(minutes=5), False)]}


# --- 声ごとの期待（有無の側） ---


def _f(at, *, kind="返事", origin="答え", q=False, who=None):
    import uuid

    return ex.Fact(
        said_id=str(uuid.uuid4()), at=at, kind=kind, origin=origin, question=q, person=who
    )


def test_the_origin_of_a_voice_comes_from_what_started_it():
    assert ex.origin_of("発話", "ねえ") == "答え"
    assert ex.origin_of("情動", "[内的な促し:BOND] 話したい") == "話しかけ"
    assert ex.origin_of("機器", "[調べておいたこと] 明日は雨") == "先回り"
    assert ex.origin_of("機器", "[タイマー] 鳴った") is None
    assert ex.origin_of(None, None) is None


def test_a_question_is_expected_from_its_persons_band():
    """答え以外の問いかけは、その人のその時間帯の区切りの割合を期待にする（その日より前の問いかけだけで区切る）。
    答えは問いで終わっても、区切りでなく声の種類の率（Jev の Y で満足を数えた率）を期待にする（決定 154）。"""
    day = datetime(2026, 12, 10, 21, 0, tzinfo=JST)
    hist = [
        _f(day - timedelta(days=1 + i), q=True, who="P", kind="返事" if i < 2 else "返事なし")
        for i in range(5)
    ]
    hist += [_f(day - timedelta(days=1, minutes=i), kind="返事") for i in range(10)]
    today = _f(day, origin="話しかけ", q=True, who="P", kind="返事なし")
    assert abs(ex.expected_presence(today, hist + [today]) - 0.4) < 1e-9
    answer = _f(day, q=True, who="P", kind="返事なし")
    assert abs(ex.expected_presence(answer, hist + [answer]) - 12 / 15) < 1e-9


def test_a_statement_is_expected_from_its_origins_rate():
    day = datetime(2026, 12, 10, 12, 0, tzinfo=JST)
    hist = [
        _f(day - timedelta(days=1 + i % 13), origin="先回り", kind="返事" if i < 1 else "返事なし")
        for i in range(10)
    ]
    hist += [_f(day - timedelta(days=1), origin="答え") for _ in range(30)]
    row = _f(day, origin="先回り", kind="返事なし")
    assert (
        abs(ex.expected_presence(row, hist + [row]) - 0.1) < 1e-9
    )  # 先回りの 10 回中 1 回（答えの率は使わない）


def test_without_enough_history_there_is_no_expectation():
    """**反証の側**：声の種類の反応が 10 回に満たず、問いかけの区切りも無ければ、期待は出さない（全体の率に任せる）。"""
    day = datetime(2026, 12, 10, 12, 0, tzinfo=JST)
    hist = [_f(day - timedelta(days=1), origin="話しかけ") for _ in range(9)]
    row = _f(day, origin="話しかけ", q=True, who=None)
    assert ex.expected_presence(row, hist + [row]) is None


def test_compare_uses_the_voices_own_expectation_when_given():
    base = ex.Expectation(reactions=20, replies=13)
    assert (
        abs(ex.compare(kind="返事なし", ni=None, base=base, expected=0.9).presence - (-0.9)) < 1e-9
    )
    assert abs(ex.compare(kind="返事なし", ni=None, base=base).presence - (-0.65)) < 1e-9


# --- 休むが毎晩、人ごとの区切りを残す ---


def test_the_rest_keeps_each_persons_bands(monkeypatch):
    import asyncio
    import uuid
    from unittest.mock import MagicMock

    from familiar_agent.db import get_db
    from familiar_agent.loop import rest_gaps
    from familiar_agent.store.expectation_gaps import ExpectationGapStore

    kept: dict = {}
    monkeypatch.setattr(rest_gaps, "_save_baseline", lambda base: None)
    monkeypatch.setattr(rest_gaps, "_save_bands", lambda bands: kept.update(bands))
    conn = get_db().conn()
    s = ExpectationGapStore(conn)
    who = str(uuid.uuid4())
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO persons (id, name, display_name, created_at, updated_at) VALUES (%s,%s,%s,now(),now())",
            (who, "試しの人", "試しの人"),
        )
    conn.commit()
    now = datetime.now(JST)
    for i in range(3):
        _voice(
            conn,
            s,
            to=who,
            said="どう？",
            kind="返事",
            at=now.replace(hour=8 + 3 * i) - timedelta(days=2 + i),
        )
    agent = MagicMock()
    agent._jev = None
    asyncio.run(rest_gaps.measure_gaps(agent, store=s))
    assert [(b.n, b.m) for b in ex.bands_from_json(kept[who])] == [(1, 1)] * 3


# --- 声の前に、期待の 1 行と文Q を渡す ---


def test_the_prompt_carries_the_line_and_the_rule_only_when_given():
    from familiar_agent.loop.prompt import ASK_RULE, build_event_system_prompt

    kw = dict(self_understanding="", family_md="", present_ctx="", pi_ctx="", workspace_ctx="")
    line = "[期待] 21時〜5時にパパへ問いかけると、最近 5 回中 1 回返事があった。"
    with_line = build_event_system_prompt(**kw, ask_ctx=line)[-1]
    assert with_line.endswith(f"{line}\n{ASK_RULE}")
    assert (
        ASK_RULE not in build_event_system_prompt(**kw)[-1]
    )  # **反証の側**：1 行が無ければ文Q も無い


def test_the_line_is_read_for_the_person_and_the_time(monkeypatch):
    from familiar_agent.loop import actions

    bands = ex.ask_bands([(_at(h), h < 12) for h in (6, 9, 12, 15, 18, 21)])
    monkeypatch.setattr(actions, "_load_bands", lambda: {"P": ex.bands_to_json(bands)})
    assert (
        actions._ask_ctx("P", "パパ", _at(22))
        == "[期待] 21時〜5時にパパへ問いかけると、最近 1 回中 0 回返事があった。"
    )
    assert actions._ask_ctx("Q", "ママ", _at(22)) == ""  # 区切りの無い人
    assert actions._ask_ctx(None, "", _at(22)) == ""  # 話し手が分からない


def test_a_reply_turn_passes_the_line_for_the_speaker(monkeypatch):
    """返事の回だけ、いまの話し手と時刻の 1 行を系のプロンプトに入れる（情動の回には入れない）。"""
    from familiar_agent.loop import event_loop
    from familiar_agent.loop.event_loop import InformationProcessing
    from tests.test_event_loop import _agent

    seen = []
    monkeypatch.setattr(
        event_loop, "_ask_ctx", lambda pid, name, now: seen.append((pid, name)) or "[期待] 1 行"
    )
    ip = InformationProcessing(_agent(stream_returns=[]))
    monkeypatch.setattr(ip, "_speaker_id_and_name", lambda: ("P", "パパ"))
    ip._req.trigger_kind = "発話"
    assert "[期待] 1 行" in ip._build_system(present_ctx="", workspace_ctx="", iter_ctx="")[-1]
    assert seen == [("P", "パパ")]
    ip._req.trigger_kind = "情動"
    assert "[期待] 1 行" not in ip._build_system(present_ctx="", workspace_ctx="", iter_ctx="")[-1]


def test_a_failed_read_keeps_the_saved_bands(monkeypatch):
    """**反証の側**：材料を読めなかった晩は、残してある区切りを空で上書きしない。"""
    import asyncio
    from unittest.mock import MagicMock

    from familiar_agent.loop import rest_gaps

    saved = []
    monkeypatch.setattr(rest_gaps, "_save_baseline", lambda base: None)
    monkeypatch.setattr(rest_gaps, "_save_bands", lambda bands: saved.append(bands))
    store = MagicMock()
    store.facts.side_effect = RuntimeError("切れた")
    store.expectation.return_value = ex.Expectation()
    agent = MagicMock()
    agent._jev = None
    asyncio.run(rest_gaps.measure_gaps(agent, store=store))
    assert saved == []


def test_the_origin_rate_counts_satisfaction_as_going_well():
    day = _at(20)
    facts = [_f(day - timedelta(days=1, minutes=i)) for i in range(6)]
    facts += [_f(day - timedelta(days=2, minutes=i), kind="満足") for i in range(4)]
    facts += [_f(day - timedelta(days=3, minutes=i), kind="途切れ") for i in range(5)]
    assert ex.expected_presence(_f(day), facts) == 10 / 15


def test_the_time_of_a_question_is_when_paju_said_it():
    """記録は会話が閉じたときにまとめて書くので、区切りには声を出した時刻を使う（決定 147、148・出-eo 第 33 段）。"""
    import uuid

    from familiar_agent.db import get_db
    from familiar_agent.store.expectation_gaps import ExpectationGapStore

    conn = get_db().conn()
    s = ExpectationGapStore(conn)
    said = datetime(2001, 3, 4, 23, 58, tzinfo=JST) + timedelta(days=uuid.uuid4().int % 3000)
    voice = str(uuid.uuid4())
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO observations (id, content, timestamp, direction) VALUES (%s,%s,%s,'発話')",
            (voice, "自分が答えた：明日はどうする？", said),
        )
    conn.commit()
    s.add(voice, kind="返事", state="文", judged=0.5, at=said + timedelta(minutes=5))
    assert next(f.at for f in s.facts() if f.said_id == voice) == said
