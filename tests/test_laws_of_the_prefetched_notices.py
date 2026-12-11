"""先回りの知らせ待ちが、設計文書の約束を守るか（出-eo 第 6 段・`設計方針_守るべき振る舞いの検証` §4）。

law は `設計方針_先回りして調べておく` の段 2・段 3 と値の表の文だけから起こす。知らせ待ちに載せる（`put`）・知らせる
（`take_due`）・時間が進む、の操作の列を生成して本物の知らせ待ちに流し、1 つごとに law を確かめる。読めない・書けない
場合も混ぜる。破れたら Hypothesis が最短の列に縮める。
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest import mock

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from familiar_agent.loop import prefetch

T0 = datetime(2026, 12, 11, 3, 0, tzinfo=timezone.utc)
WHATS = [f"知らせ{i}" for i in range(14)]
MAX_ITEMS = (
    10  # 文書の値の表：知らせ待ちに置く数（設定から読むと、既定を変えたときに期待も一緒に動く）
)
PER_TURN = 3  # 文書の値の表：1 つの求めで知らせる数
LAWFUL = settings(
    max_examples=300,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)

#: 読めたか・書けたか。たいていは通る（落ちてばかりだと、知らせ待ちが 10 件を超えるところまで届かない）。
OK = st.sampled_from([True, True, True, True, False])
#: 載せる：中身、古くなるまで（時間）、読めたか、書けたか。
PUT = st.tuples(st.just("put"), st.sampled_from(WHATS), st.integers(1, 24), OK, OK)
#: 知らせる：読めたか、書けたか。
TAKE = st.tuples(st.just("take"), OK, OK)
#: 時間が進む（分）。古くなるまでの 1〜24 時間より細かく進め、知らせ待ちが育つようにする。
TICK = st.tuples(st.just("tick"), st.integers(1, 60))
#: 下限を置かないと列は 20 操作ほどで終わり、知らせ待ちが 10 件を超えるところまで届かない（測ると最大 4 件だった）。
OPS = st.lists(st.one_of(PUT, PUT, PUT, PUT, PUT, TAKE, TICK), min_size=40, max_size=80)


def _fresh(items: list, now: datetime) -> list:
    return [x for x in items if datetime.fromisoformat(x["until"]) > now]


def _key(x: dict) -> tuple:
    return (x["what"], x["n"])


def _run(ops: list) -> None:
    box: dict = {}
    io = {"read": True, "write": True}

    def read_checked(key):
        # 本物は DB から読むたびに新しく作った値を返す（読んだ値をいじっても、書くまでは残らない）。
        if not io["read"]:
            return False, None
        got = box.get(key)
        return True, ([dict(x) for x in got] if got is not None else None)

    def write(key, value):
        if not io["write"]:
            return False
        box[key] = [dict(x) for x in value]
        return True

    def stored() -> list:
        return [dict(x) for x in box.get(prefetch.STATE_KEY, [])]

    now = T0
    serial = 0
    with (
        mock.patch.object(prefetch.state_json, "read_checked", read_checked),
        mock.patch.object(prefetch.state_json, "write", write),
    ):
        for op in ops:
            before = stored()
            if op[0] == "tick":
                now += timedelta(minutes=op[1])
                continue
            io["read"], io["write"] = op[-2], op[-1]
            if op[0] == "put":
                _, what, hours, _r, _w = op
                serial += 1
                item = {
                    "n": serial,  # 試験の見分け（同じ時刻に同じ中身を載せても別の項目として追う）
                    "what": what,
                    "at": now.isoformat(),
                    "until": (now + timedelta(hours=hours)).isoformat(),
                }
                ok = prefetch.put(item, now)
                after = stored()
                fresh_before = _fresh(before, now)
                if io["read"] and io["write"]:
                    if any(x["what"] == what for x in fresh_before):
                        # 古くなっていない同じ文がもう待っていれば足さない（同じことを 2 度知らせない）。
                        assert after == before, (op, before, after)
                        assert ok is True, op
                    else:
                        # 古くなったものを捨てて末尾に足し、10 件を超えたぶんだけ押し出す。押し出すのは知らせ済みの
                        # 古いほうからで、知らせ済みが無ければ頭（いちばん古いもの）。ほかの並びと印は変えない。
                        expected = [*fresh_before, item]
                        while len(expected) > MAX_ITEMS:
                            told = [i for i, x in enumerate(expected) if x.get("told")]
                            expected.pop(told[0] if told else 0)
                        assert after == expected, (op, before, after)
                        assert ok is True, op
                else:
                    # 読めない・書けないときは書かない（空として上書きしない）。置けなかったと返す。ただ、読めて同じ文が
                    # もう待っていれば、書かずに置けたと返す（書く必要が無い）。
                    assert after == before, op
                    dup = io["read"] and any(x["what"] == what for x in fresh_before)
                    assert ok is dup, op
            else:
                due = prefetch.take_due(now=now)
                after = stored()
                untold = [x for x in _fresh(before, now) if not x.get("told")]
                # 1 回に知らせるのは 3 件まで。
                assert len(due) <= PER_TURN, due
                # 知らせるのは、古くなっていず知らせていないものだけで、同じものを 2 度は出さない。
                assert len(set(due)) == len(due), due
                assert set(due) <= {x["what"] for x in untold}, (due, before)
                if io["read"] and io["write"]:
                    # 古いほうから知らせる（`take_due` は前から順に知らせ済みにする。文書は数だけを決めていて、
                    # 順はコードから起こした。§4.9 の押し出しの説明もこの順に頼る）。
                    assert due == [x["what"] for x in untold][:PER_TURN], (due, before)
                    # 古くなったものだけを捨て、ほかは残す。印が変わるのは、いま知らせたものだけ。
                    expected = [
                        {**x, "told": True} if (not x.get("told") and x["what"] in due) else x
                        for x in _fresh(before, now)
                    ]
                    assert after == expected, (due, before, after)
                else:
                    # 書けなければ何も返さない（書けないまま毎回知らせない）。読めなければ書かない。
                    assert due == [], due
                    assert after == before, op
            after = stored()
            # 知らせ待ちに置く数は 10 件まで。
            assert len(after) <= MAX_ITEMS, after
            # 古くなっていない同じ文は 2 つ置かない。
            whats = [x["what"] for x in _fresh(after, now)]
            assert len(whats) == len(set(whats)), after


@LAWFUL
@given(OPS)
def test_the_notice_queue_keeps_the_laws(ops) -> None:
    _run(ops)
