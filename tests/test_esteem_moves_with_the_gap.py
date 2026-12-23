"""自尊は、反応ごとに期待との差の大きさだけ動く（`設計方針_自尊と期待` の決定 150〜153・2026-12-17 本人の決定）。

- 答えが声になったら、Jev が W と会話の終わりを見て「この答えで満足してもらえる見込み」（P）を出す（決定 151）。
- 答えへの返事は、Jev が「答えに満足していないことを表すか」（Y）を読む（決定 151）。満足でない返事は、うまくいかなかったに数える。
- 期待＝機械の基準（声の種類の率・問いかけの区切り）＋（P − P のふだんの平均）、0〜1 に収める（決定 152）。
- 自尊は 差 × 重さ だけ動き、上限 0.85・下限 0。休むが行を閉じて比べるときに 1 回だけ動かす（決定 153）。
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock

from familiar_agent.backends.jev import JevAnswer
from familiar_agent.core import expectation as ex
from familiar_agent.core import jev_judges, reaction
from familiar_agent.core.window_talk import Turn
from tests.test_expectation_gaps import _day, _store


def _fact(kind, *, origin=ex.ANSWER, unsat=None, predicted=None, at=None, question=False):
    return ex.Fact(
        said_id=str(uuid.uuid4()),
        at=at or _day(1),
        kind=kind,
        origin=origin,
        question=question,
        person=None,
        predicted=predicted,
        unsatisfied=unsat,
    )


# --- うまくいったか（DB なし） ---


def test_an_unsatisfied_reply_to_an_answer_did_not_go_well():
    assert ex.achieved(_fact("返事", unsat=0.9)) == 0.0
    assert ex.achieved(_fact("返事", unsat=0.1)) == 1.0
    assert ex.achieved(_fact("満足")) == 1.0
    assert ex.achieved(_fact("途切れ")) == 0.0


def test_a_reply_without_y_and_a_reply_to_a_talk_count_by_presence():
    """**反証の側**：Y が無い返事と、答え以外の声への返事は、返事の有無で数える。"""
    assert ex.achieved(_fact("返事", unsat=None)) == 1.0
    assert ex.achieved(_fact("返事", origin=ex.TALK, unsat=0.9)) == 1.0


def test_the_answer_rate_counts_unsatisfied_replies_as_misses():
    """基準と実際は同じ数え方にする（決定 153 の読み）。"""
    facts = [_fact("返事", unsat=0.9, at=_day(2)) for _ in range(5)]
    facts += [_fact("返事", unsat=0.1, at=_day(2)) for _ in range(15)]
    now = _fact("返事", at=_day(0))
    assert abs(ex.expected_presence(now, facts + [now]) - 0.75) < 1e-9


def test_question_bands_stay_on_reply_presence():
    """**反証の側**：声の前に見せる 1 行は「返事があった」なので、区切りは返事の有無のまま。"""
    f = _fact("返事", unsat=0.9, question=True)
    f = ex.Fact(**{**f.__dict__, "person": "人A"})
    assert ex.ask_points([f])["人A"][0][1] is True


# --- 見込みを足した期待（DB なし） ---


def _with_p(n, p, day=2):
    return [_fact("満足", predicted=p, at=_day(day)) for _ in range(n)]


def test_the_expectation_adds_the_prediction_above_its_usual():
    facts = _with_p(20, 0.4)
    now = _fact("満足", predicted=0.6, at=_day(0))
    assert abs(ex.esteem_expectation(now, facts + [now], base=0.7) - 0.9) < 1e-9
    low = _fact("満足", predicted=0.3, at=_day(0))
    assert abs(ex.esteem_expectation(low, facts + [low], base=0.7) - 0.6) < 1e-9


def test_the_expectation_stays_between_0_and_1():
    facts = _with_p(20, 0.1)
    now = _fact("満足", predicted=0.9, at=_day(0))
    assert ex.esteem_expectation(now, facts + [now], base=0.7) == 1.0


def test_without_enough_predictions_the_base_is_the_expectation():
    """**反証の側**：P のふだんの平均が 20 件に満たない、またはその声に P が無ければ、基準のまま。"""
    facts = _with_p(19, 0.4)
    now = _fact("満足", predicted=0.9, at=_day(0))
    assert ex.esteem_expectation(now, facts + [now], base=0.7) == 0.7
    no_p = _fact("満足", at=_day(0))
    assert ex.esteem_expectation(no_p, _with_p(20, 0.4) + [no_p], base=0.7) == 0.7


def test_the_usual_prediction_counts_only_the_days_before():
    """P のふだんの平均は、その声の日より前の 14 日で作る（同じ日と 15 日前は入れない）。"""
    facts = _with_p(20, 0.4) + _with_p(20, 0.9, day=0) + _with_p(20, 0.0, day=16)
    now = _fact("満足", predicted=0.5, at=_day(0))
    assert abs(ex.esteem_expectation(now, facts + [now], base=0.5) - 0.6) < 1e-9


# --- 自尊の一歩（DB なし） ---


def test_esteem_moves_by_the_gap_and_stays_in_range():
    assert abs(ex.esteem_step(0.5, actual=1.0, expected=0.7) - (0.5 + 0.015 * 0.3)) < 1e-9
    assert abs(ex.esteem_step(0.5, actual=0.0, expected=0.7) - (0.5 - 0.015 * 0.7)) < 1e-9
    assert ex.esteem_step(0.85, actual=1.0, expected=0.0) == 0.85
    assert ex.esteem_step(0.005, actual=0.0, expected=1.0) == 0.0


# --- 見込みは会話の行に乗って反応へ渡る ---


def test_the_prediction_travels_from_the_turn_to_the_outcome():
    turns = [
        Turn(paju=False, obs_id="q", text="明日の天気は？"),
        Turn(paju=True, obs_id="a", text="晴れだよ。", predicted=0.42),
    ]
    got = reaction.outcomes(turns)
    assert got[0].kind == reaction.SATISFIED and got[0].predicted == 0.42


# --- Jev への問い ---


def _client(answers):
    c = AsyncMock()
    c.ask = AsyncMock(return_value=JevAnswer(ok=True, answers=answers, model="jev-test"))
    c.available = True
    return c


def test_the_outcome_judge_asks_y_only_when_told():
    c = _client({"unsat": {"noul": 0.8}, "good": {"noul": 0.3}})
    *_, unsat = asyncio.run(
        jev_judges.judge_outcome(
            c, talk="t", outcome="o", min_conf=0.6, me="パジュ", ask_unsat=True
        )
    )
    assert unsat == 0.8
    qs = c.ask.call_args.kwargs.get("questions") or c.ask.call_args.args[1]
    assert "満足していないこと" in str(qs["unsat"])
    c2 = _client({"good": {"noul": 0.3}})
    *_, unsat2 = asyncio.run(
        jev_judges.judge_outcome(c2, talk="t", outcome="o", min_conf=0.6, me="パジュ")
    )
    qs2 = c2.ask.call_args.kwargs.get("questions") or c2.ask.call_args.args[1]
    assert unsat2 is None and "unsat" not in qs2


def test_the_prediction_shows_w_and_the_talk_without_the_usual_rate():
    c = _client({"P": {"noul": 0.37}})
    p = asyncio.run(
        jev_judges.judge_answer_prediction(
            c, w="思い出したこと", talk="家族：明日は？\nパジュ：晴れ", me="パジュ"
        )
    )
    assert p == 0.37
    state = c.ask.call_args.kwargs.get("state") or c.ask.call_args.args[0]
    assert "思い出したこと" in str(state) and "晴れ" in str(state) and "割合" not in str(state)


# --- 保存（DB） ---


def test_the_store_keeps_p_and_y_and_facts_carry_them():
    s = _store()
    sid = str(uuid.uuid4())
    s.add(sid, kind="返事", state="文", judged=0.5, at=_day(1), predicted=0.4, unsatisfied=0.9)
    f = next(x for x in s.facts() if x.said_id == sid)
    assert abs(f.predicted - 0.4) < 1e-6 and abs(f.unsatisfied - 0.9) < 1e-6


def _own_key(monkeypatch):
    """試験ごとに別の鍵で残す（並べて走る試験と、休むを呼ぶほかの試験が `self_esteem` を取り合わないように）。"""
    from familiar_agent.loop import rest_gaps

    monkeypatch.setattr(rest_gaps, "ESTEEM_KEY", f"self_esteem_test_{uuid.uuid4().hex}")
    return rest_gaps


def _keeping(store):
    """保存層の代わりに、閉じる書き込みが渡された自尊を残すようにする（本物は 1 つの確定で書く）。"""
    from familiar_agent.loop import rest_gaps

    def close(*_, state=None, **__):
        if state is not None:
            rest_gaps._put_state(*state)

    store.set_short.side_effect = store.set_night.side_effect = close
    return store


def test_esteem_is_kept_and_starts_at_the_top(monkeypatch):
    rest_gaps = _own_key(monkeypatch)

    rest_gaps._save_esteem(None)  # 消す
    assert rest_gaps._load_esteem() == 0.85
    rest_gaps._save_esteem(0.6)
    assert abs(rest_gaps._load_esteem() - 0.6) < 1e-9


def test_the_window_talk_fills_the_prediction_by_the_voice_id():

    from familiar_agent.core.window_talk import WindowTalk

    talk = WindowTalk(session=1, opened_at=datetime.now())
    talk.turns.append(Turn(paju=False, obs_id="q", text="明日は？"))
    talk.turns.append(Turn(paju=True, obs_id="a", text="晴れ"))
    talk.predict("a", 0.5)
    talk.predict("zz", 0.9)  # 無い声は何もしない
    assert talk.turns[1].predicted == 0.5 and talk.turns[0].predicted is None


def test_a_reply_to_an_answer_asks_y_and_keeps_p_and_y(monkeypatch):
    """窓が閉じたとき、答えへの返事にだけ Y を聞き、見込み P と一緒に表へ書く。話しかけた声への返事には聞かない。"""
    from unittest.mock import MagicMock

    from familiar_agent.core import window_talk as wt
    from tests.test_reactions_change_the_memory import _closed_ip

    ip = _closed_ip(monkeypatch, named=False)
    gaps = MagicMock()
    monkeypatch.setattr("familiar_agent.store.expectation_gaps.open_store", lambda: gaps)
    ip._agent._jev = object()
    ip._agent._oif = MagicMock(set_emotion=MagicMock(return_value=None))
    judge = AsyncMock(return_value=(None, None, 0.5, 0.8))
    monkeypatch.setattr(jev_judges, "judge_outcome", judge)
    turns = [
        wt.Turn(paju=False, obs_id="q", text="明日の天気は？"),
        wt.Turn(paju=True, obs_id="a", text="晴れだよ。", predicted=0.4),
        wt.Turn(paju=False, obs_id="r", text="明日のこと聞いたんだけど"),
        wt.Turn(paju=True, obs_id="t", text="ところで散歩いく？", asks=True),
        wt.Turn(paju=False, obs_id="r2", text="いく"),
    ]
    asyncio.run(ip._reappraise(turns, reaction.outcomes(turns)))
    asked = {
        c.kwargs["outcome"].split("」")[0]: c.kwargs["ask_unsat"] for c in judge.await_args_list
    }
    assert asked == {"「晴れだよ。": True, "「ところで散歩いく？": False}
    rows = {c.args[0]: c.kwargs for c in gaps.add.call_args_list}
    assert rows["a"]["predicted"] == 0.4 and rows["a"]["unsatisfied"] == 0.8


def test_rest_moves_esteem_once_when_it_closes_a_row(monkeypatch):
    """休むが行を閉じて比べるときに 1 回だけ動かす。閉じない（もう測った）行では動かさない（決定 153）。"""
    from unittest.mock import MagicMock

    from familiar_agent.store.expectation_gaps import GapRow

    rest_gaps = _own_key(monkeypatch)
    monkeypatch.setattr(rest_gaps, "night_client", lambda jev: jev)
    monkeypatch.setattr(rest_gaps, "_keep_todays_baseline", AsyncMock())
    at = datetime.now(timezone.utc)
    store = _keeping(MagicMock())
    store.unmeasured.return_value = [GapRow("s1", "満足", "[会話の終わり]", None, at)]
    store.facts.return_value = [
        ex.Fact(said_id="s1", at=at, kind="満足", origin=ex.ANSWER, question=False, person=None)
    ]
    store.expectation.return_value = ex.Expectation(reactions=20, replies=14)
    agent = MagicMock()
    agent._jev.available = True
    agent._me_name.return_value = "パジュ"
    rest_gaps._save_esteem(0.5, since=datetime.min.replace(tzinfo=timezone.utc))
    asyncio.run(rest_gaps.measure_gaps(agent, store=store))
    assert abs(rest_gaps._load_esteem() - (0.5 + 0.015 * 0.3)) < 1e-4
    store.unmeasured.return_value = []  # 閉じた行はもう読まれない
    asyncio.run(rest_gaps.measure_gaps(agent, store=store))
    assert abs(rest_gaps._load_esteem() - (0.5 + 0.015 * 0.3)) < 1e-4
    rest_gaps._save_esteem(None)


def test_an_answer_gets_its_prediction_in_the_background(monkeypatch):
    """答えが声になったら、W と答えまでの会話を見せて P を聞き、窓の会話のその声の行に埋める（声は待たない）。"""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from familiar_agent.core.window_talk import WindowTalk
    from familiar_agent.loop import event_loop as el

    seen = {}

    async def judge(client, *, w, talk, me=None):
        seen.update(w=w, talk=talk)
        return 0.33

    monkeypatch.setattr(jev_judges, "judge_answer_prediction", judge)
    talk = WindowTalk(session=1, opened_at=datetime.now())
    talk.turns += [
        Turn(paju=False, obs_id="q", text="明日は？"),
        Turn(paju=True, obs_id="a", text="晴れ"),
        Turn(paju=False, obs_id="r", text="ありがと"),
    ]
    fake = SimpleNamespace(
        _agent=SimpleNamespace(_jev=MagicMock(available=True)), _me=lambda: "パジュ"
    )
    mem = SimpleNamespace(mi=SimpleNamespace(content="明日は晴れの予報"))

    async def go():
        el.InformationProcessing._spawn_prediction(fake, talk, "a", [mem])
        await asyncio.gather(*fake._final_writes)

    asyncio.run(go())
    assert talk.turns[1].predicted == 0.33
    assert "晴れの予報" in seen["w"] and "ありがと" not in seen["talk"] and "晴れ" in seen["talk"]


def test_y_can_be_written_later_without_touching_the_night():
    s = _store()
    sid = str(uuid.uuid4())
    s.add(sid, kind="返事", state="文", judged=0.5, at=_day(1))
    s.set_short(sid, num=0.0, den=0)
    s.set_unsatisfied(sid, 0.7)
    f = next(x for x in s.facts() if x.said_id == sid)
    assert abs(f.unsatisfied - 0.7) < 1e-6
    assert sid not in {r.said_id for r in s.unmeasured()}  # 閉じた行は開かない


def test_y_alone_uses_the_tried_question():
    c = _client({"unsat": {"noul": 0.6}})
    assert asyncio.run(jev_judges.judge_unsatisfied(c, state="文", me="パジュ")) == (True, 0.6)
    qs = c.ask.call_args.args[1]
    assert qs["unsat"]["instructions"] == (
        "家族の返事は、パジュの直前の答えに満足していないこと（聞き直し、訂正、不満、同じことをもう一度頼む）を表しているか"
    )


def test_a_row_closed_without_a_night_value_still_moves_esteem(monkeypatch):
    """1 行が足りず夜の値を測らずに閉じた行でも、自尊は 1 回動く（自尊は有無の側だけで動くため）。"""
    from unittest.mock import MagicMock

    from familiar_agent.store.expectation_gaps import GapRow

    rest_gaps = _own_key(monkeypatch)
    monkeypatch.setattr(rest_gaps, "night_client", lambda jev: jev)
    monkeypatch.setattr(rest_gaps, "_keep_todays_baseline", AsyncMock())
    at = datetime.now(timezone.utc)
    store = _keeping(MagicMock())
    store.unmeasured.return_value = [GapRow("s1", "返事なし", "文", None, at)]
    store.usual.return_value = (1.0, 3)  # 1 行が足りない
    store.facts.return_value = [
        ex.Fact(said_id="s1", at=at, kind="返事なし", origin=ex.TALK, question=False, person=None)
    ]
    store.expectation.return_value = ex.Expectation(reactions=20, replies=10)
    agent = MagicMock()
    agent._jev.available = True
    agent._me_name.return_value = "パジュ"
    rest_gaps._save_esteem(0.5, since=datetime.min.replace(tzinfo=timezone.utc))
    asyncio.run(rest_gaps.measure_gaps(agent, store=store))
    store.set_short.assert_called_once()
    assert abs(rest_gaps._load_esteem() - (0.5 - 0.015 * 0.5)) < 1e-4


def test_a_band_expectation_is_compared_with_reply_presence():
    """**反証の側**：答え以外の問いかけの区切り（返事の有無の割合）から期待を作るときは、実際も返事の有無で数える。"""
    hist = []
    for i in range(10):
        f = _fact("返事", origin=ex.TALK, unsat=0.9, question=True, at=_day(2 + i % 3))
        hist.append(ex.Fact(**{**f.__dict__, "person": "人A"}))
    now = ex.Fact(
        **{
            **_fact("返事", origin=ex.TALK, unsat=0.9, question=True, at=_day(0)).__dict__,
            "person": "人A",
        }
    )
    base, actual, source = ex.terms(now, hist + [now], fallback=None)
    assert base == 1.0 and actual == 1.0 and source == ex.BAND


def test_the_origin_rate_is_compared_with_the_same_count():
    facts = [_fact("返事", unsat=0.9, at=_day(2)) for _ in range(4)]
    facts += [_fact("返事", unsat=0.1, at=_day(2)) for _ in range(6)]
    now = _fact("返事", unsat=0.9, at=_day(0))
    base, actual, source = ex.terms(now, facts + [now], fallback=None)
    assert abs(base - 0.6) < 1e-9 and actual == 0.0 and source == ex.ORIGIN
    g = ex.compare(kind="返事", ni=None, base=ex.Expectation(), expected=base, actual=actual)
    assert abs(g.presence - (-0.6)) < 1e-9


def test_the_prediction_is_added_only_to_the_origin_rate():
    """**反証の側**：区切りの割合（返事の有無）には、満足の見込み P の差を足さない。"""
    from familiar_agent.loop import rest_gaps

    hist = [
        ex.Fact(
            **{
                **_fact(
                    "満足", origin=ex.TALK, predicted=0.2, question=True, at=_day(2 + i % 3)
                ).__dict__,
                "person": "人A",
            }
        )
        for i in range(20)
    ]
    hist = [ex.Fact(**{**f.__dict__, "kind": "返事"}) for f in hist]
    now = ex.Fact(
        **{
            **_fact("返事", origin=ex.TALK, predicted=0.9, question=True, at=_day(0)).__dict__,
            "person": "人A",
        }
    )
    base, actual, exp = rest_gaps._terms(now, hist + [now], fallback=None, days=14)
    assert base == 1.0 and exp == 1.0
    facts = [_fact("満足", predicted=0.2, at=_day(2)) for _ in range(20)]
    now2 = _fact("満足", predicted=0.4, at=_day(0))
    base2, _, exp2 = rest_gaps._terms(now2, facts + [now2], fallback=None, days=14)
    assert base2 == 1.0 and exp2 == 1.0  # 0〜1 に収める
    facts3 = [_fact("満足", predicted=0.6, at=_day(2)) for _ in range(10)] + [
        _fact("途切れ", predicted=0.6, at=_day(2)) for _ in range(10)
    ]
    now3 = _fact("満足", predicted=0.4, at=_day(0))
    base3, _, exp3 = rest_gaps._terms(now3, facts3 + [now3], fallback=None, days=14)
    assert abs(base3 - 0.5) < 1e-9 and abs(exp3 - 0.3) < 1e-9


def _night(monkeypatch, rows, facts, esteem_at):
    from unittest.mock import MagicMock

    rest_gaps = _own_key(monkeypatch)
    monkeypatch.setattr(rest_gaps, "night_client", lambda jev: jev)
    monkeypatch.setattr(rest_gaps, "_keep_todays_baseline", AsyncMock())
    store = _keeping(MagicMock())
    store.unmeasured.return_value = rows
    store.facts.return_value = facts
    store.expectation.return_value = ex.Expectation(reactions=20, replies=14)
    agent = MagicMock()
    agent._jev.available = True
    agent._me_name.return_value = "パジュ"
    rest_gaps._save_esteem(0.5, since=esteem_at)
    asyncio.run(rest_gaps.measure_gaps(agent, store=store))
    return rest_gaps, store


def test_rows_from_before_esteem_began_do_not_move_it(monkeypatch):
    """埋める道具が書いた過去の反応は、閉じても自尊を動かさない（過去を数え直さない）。"""

    from familiar_agent.store.expectation_gaps import GapRow

    old = _day(3)
    rows = [GapRow("s1", "満足", "文", None, old)]
    facts = [
        ex.Fact(said_id="s1", at=old, kind="満足", origin=ex.ANSWER, question=False, person=None)
    ]
    rest_gaps, store = _night(monkeypatch, rows, facts, datetime.now(timezone.utc))
    store.set_short.assert_called_once()
    assert rest_gaps._load_esteem() == 0.5


def test_a_failed_esteem_read_closes_no_row(monkeypatch):
    from unittest.mock import MagicMock

    from familiar_agent.store.expectation_gaps import GapRow

    rest_gaps = _own_key(monkeypatch)
    monkeypatch.setattr(rest_gaps, "night_client", lambda jev: jev)
    monkeypatch.setattr(rest_gaps, "_keep_todays_baseline", AsyncMock())

    def boom():
        raise RuntimeError("DB")

    monkeypatch.setattr(rest_gaps, "_load_esteem_since", boom)
    store = _keeping(MagicMock())
    store.unmeasured.return_value = [GapRow("s1", "満足", "文", None, datetime.now(timezone.utc))]
    store.facts.return_value = []
    agent = MagicMock()
    agent._jev.available = True
    asyncio.run(rest_gaps.measure_gaps(agent, store=store))
    store.set_short.assert_not_called()
    store.facts.side_effect = RuntimeError("DB")
    monkeypatch.setattr(rest_gaps, "_load_esteem_since", lambda: (0.5, datetime.now(timezone.utc)))
    asyncio.run(rest_gaps.measure_gaps(agent, store=store))
    store.set_short.assert_not_called()


def test_a_missing_start_time_becomes_now(monkeypatch):
    """**反証の側**：始めた時刻の無い自尊は、読んだ時を始めにする（過去の行をまとめて数えない）。"""

    rest_gaps = _own_key(monkeypatch)
    rest_gaps._put_state(rest_gaps.ESTEEM_KEY, {"value": 0.7})
    before = datetime.now(timezone.utc)
    value, since = rest_gaps._load_esteem_since()
    assert value == 0.7 and since >= before
    assert rest_gaps._load_esteem_since()[1] == since  # 残してある
    rest_gaps._save_esteem(None)
    rest_gaps._save_esteem(0.6)  # 引き継ぐ時刻が無い保存も今にする
    assert rest_gaps._load_esteem_since()[1] >= before


def test_a_failed_compare_leaves_the_row_open(monkeypatch):
    """**外の障害**：比べるのに失敗した行は閉じずに、その回をやめる（次の休むで数える）。"""
    from unittest.mock import MagicMock

    from familiar_agent.store.expectation_gaps import GapRow

    rest_gaps = _own_key(monkeypatch)
    monkeypatch.setattr(rest_gaps, "night_client", lambda jev: jev)
    monkeypatch.setattr(rest_gaps, "_keep_todays_baseline", AsyncMock())
    at = datetime.now(timezone.utc)
    store = _keeping(MagicMock())
    store.unmeasured.return_value = [
        GapRow("s1", "満足", "文", None, at),
        GapRow("s2", "満足", "文", None, at),
    ]
    store.facts.return_value = []
    store.expectation.side_effect = RuntimeError("DB")
    agent = MagicMock()
    agent._jev.available = True
    r = asyncio.run(rest_gaps.measure_gaps(agent, store=store))
    store.set_short.assert_not_called()
    assert r.failed == 1


def test_an_answer_ending_in_a_question_is_counted_by_jev():
    """問いで終わる答えも、区切りでなく Jev の Y で満足を数える（決定 154・本人「Jev の判定で数える」）。"""
    hist = [
        ex.Fact(**{**_fact("返事", unsat=0.1, question=True, at=_day(2)).__dict__, "person": "人A"})
        for _ in range(10)
    ]
    now = ex.Fact(
        **{**_fact("返事", unsat=0.9, question=True, at=_day(0)).__dict__, "person": "人A"}
    )
    base, actual, source = ex.terms(now, hist + [now], fallback=None)
    assert base == 1.0 and actual == 0.0 and source == ex.ORIGIN


def test_an_answer_with_few_answers_is_still_counted_by_jev():
    """**反証の側**：答えが 14 日で 10 件に足りず全体の返事の率に落ちても、答えの実際は Jev の Y で数える（決定 154・見直し）。"""
    now = _fact("返事", unsat=0.9, question=True, at=_day(0))
    base, actual, source = ex.terms(now, [now], fallback=0.7)
    assert (base, actual, source) == (0.7, 0.0, ex.OVERALL)
    talk = _fact("返事", origin=ex.TALK, unsat=0.9, at=_day(0))
    assert ex.terms(talk, [talk], fallback=0.7)[1] == 1.0


def test_closing_a_row_and_keeping_esteem_are_one_commit(monkeypatch):
    """行を閉じるのと自尊を残すのは 1 つの確定。どちらかが書けなければ、どちらも残らない（決定 153・出-eo 第 33 段）。"""
    import pytest

    rest_gaps = _own_key(monkeypatch)
    rest_gaps._save_esteem(0.5)
    s = _store()
    for close in (
        lambda sid, state: s.set_short(sid, num=0.0, den=0, state=state),
        lambda sid, state: s.set_night(sid, num=1.0, den=2, night={"ni": 0.5}, state=state),
    ):
        sid = str(uuid.uuid4())
        s.add(sid, kind="満足", state="文", judged=None, at=_day(0))
        with pytest.raises(TypeError):  # 残せない値：閉じるのも取り消す
            close(sid, (rest_gaps.ESTEEM_KEY, object()))
        assert [r.said_id for r in s.unmeasured(only=[sid])] == [sid]
        assert rest_gaps._load_esteem() == 0.5
        close(sid, (rest_gaps.ESTEEM_KEY, {"value": 0.51}))
        assert s.unmeasured(only=[sid]) == []
        assert rest_gaps._load_esteem() == 0.51
        rest_gaps._save_esteem(0.5)
