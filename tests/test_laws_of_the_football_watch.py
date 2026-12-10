"""サッカーの見守りが、設計文書の約束を守るか（出-eo・`設計方針_守るべき振る舞いの検証` §4）。

law は `設計方針_サッカーの試合` §3.5 の文だけから起こす。覚える・時間が進む・終わったかを引く・知らせ待ちに載せて外す、の
操作の列を生成して本物の見守りに流し、1 つごとに law を確かめる。破れたら Hypothesis が最短の列に縮める。
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest import mock

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from familiar_agent.core import football_watch as fw

T0 = datetime(2026, 12, 10, 3, 0, tzinfo=timezone.utc)
KEEP_MIN = fw.KEEP.total_seconds() / 60
LAG = 120  # 始まる時刻を過ぎても「始まる前」のままの試合を、まだ始まる前として扱う長さ（分・`football_sources.KICKOFF_LAG`）
IDS = [str(i) for i in range(9)]
LAWFUL = settings(
    max_examples=300,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)

#: 覚える：道具が読んだ試合（番号、いまから見たキックオフ〔分〕、状態）。書けたか（偽なら DB に書けなかった）。
ADD = st.tuples(
    st.just("add"),
    st.lists(
        st.tuples(
            st.sampled_from(IDS), st.integers(-300, 200), st.sampled_from(["pre", "in", "post"])
        ),
        max_size=4,
        unique_by=lambda x: x[0],
    ),
    st.booleans(),
)
#: 時間が進む（分）。
TICK = st.tuples(st.just("tick"), st.integers(1, 200))
#: 終わったかを引く：番号ごとの状態と、キックオフのずれ（分）。書けたか。知らせ待ちに載せられたか（偽なら外さない）。
SETTLE = st.tuples(
    st.just("settle"),
    st.dictionaries(
        st.sampled_from(IDS),
        st.tuples(st.sampled_from(["pre", "in", "post", "not"]), st.integers(0, 120)),
        max_size=4,
    ),
    st.booleans(),
    st.booleans(),
)
OPS = st.lists(st.one_of(ADD, TICK, SETTLE), max_size=20)


def _ev(eid: str, kickoff: datetime, state: str) -> dict:
    name = "STATUS_POSTPONED" if state == "not" else ""
    st_state = "post" if state == "not" else state
    return {
        "id": eid,
        "date": kickoff.astimezone(timezone.utc).strftime(
            "%Y-%m-%dT%H:%MZ"
        ),  # 取り先は世界時で書く
        "competitions": [
            {
                "status": {"type": {"state": st_state, "name": name}},
                "competitors": [
                    {"homeAway": "home", "team": {"displayName": "チームA"}, "score": "1"},
                    {"homeAway": "away", "team": {"displayName": "チームB"}, "score": "0"},
                ],
            }
        ],
    }


def _walk(ops) -> "str | None":
    box: dict = {"v": [], "ok": True}

    def write(v):
        if box["ok"]:
            box["v"] = [dict(x) for x in v]
        return box["ok"]

    # 読むたびに新しい写しを返す（本物の DB と同じく、書かずに変えたものは残らない・見直しの指摘）。
    with (
        mock.patch.object(fw, "_read", lambda: [dict(x) for x in box["v"]]),
        mock.patch.object(fw, "_write", write),
    ):
        now = T0
        promised: dict[str, datetime] = {}  # 覚えたと言った試合 → キックオフ（模型）
        for op in ops:
            if op[0] == "tick":
                now += timedelta(minutes=op[1])
            elif op[0] == "add":
                _, read, box["ok"] = op
                events = [_ev(i, now + timedelta(minutes=m), s) for i, m, s in read]
                items = fw.candidates(events, now)
                want = {
                    i
                    for i, m, s in read
                    if m > -KEEP_MIN  # 始まって 4 時間を過ぎた試合は見守れない（§3.5）
                    and (s == "in" or (s == "pre" and -LAG <= m <= fw.HORIZON.total_seconds() / 60))
                }
                if {x["id"] for x in items} != want:
                    return "覚える試合が、試合中と 3 時間のうちに始まる試合でない"  # §3.5
                before_alive = set(fw.watched(now))
                stored_before = [dict(x) for x in box["v"]]
                room = len(before_alive | want) <= fw.MAX_ITEMS
                n = fw.add(items, now)
                ids = set(fw.watched(now))
                if n not in (0, len(items)) or (n and not items):
                    return f"覚えた数がおかしい（{n}／{len(items)}）"  # 渡した試合がみな見守りにあるときだけ、その数
                if items and not n and room and box["ok"]:
                    return "空きがあるのに覚えなかった"  # 6 試合まで覚える
                if n and not all(x["id"] in ids for x in items):
                    return f"覚えたと言ったのに見守りに無い（{n} 試合）"  # §3.5：覚えたときだけ【覚えた】
                if not n and box["v"] != stored_before:
                    return "覚えなかったのに見守りが変わった"  # 一部だけ覚えない
                if n:
                    for x in items:
                        if (
                            x["id"] not in before_alive
                        ):  # 新しく覚えた試合は、新しいキックオフで約束する
                            promised[x["id"]] = datetime.fromisoformat(x["kickoff"])
            else:
                _, states, box["ok"], queued = op
                kick = {x["id"]: fw._kickoff(x) for x in fw._read()}
                # T の輪は見守っている試合を引くが、引いてから確かめるまでに古くなることがあるので、保存にある試合はみな渡す。
                got = {
                    i: _ev(i, kick[i] + timedelta(minutes=d), s)  # type: ignore[operator]
                    for i, (s, d) in states.items()
                    if kick.get(i) is not None
                }
                # 見守っているか：時刻がずれた試合は新しい時刻から数える（§3.5）。
                live = {i for i in got if kick[i] + timedelta(minutes=states[i][1]) + fw.KEEP > now}  # type: ignore[operator]
                notices = fw.settle(got, now)
                if box["ok"]:  # 時刻のずれは、書けたときだけ模型にも写す
                    for i, ev in got.items():
                        k = datetime.fromisoformat(ev["date"].replace("Z", "+00:00"))
                        if i in promised and k > promised[i]:
                            promised[i] = k
                told = [n["id"] for n in notices]
                ended = {i for i in live if states[i][0] in ("post", "not")}
                if set(told) - live:
                    return "見守っていない（古くなった）試合を知らせた"  # §3.5：4 時間を過ぎたら知らせずに捨てる
                if set(told) != ended:
                    return "終わった試合を知らせなかった"  # 見守っている試合が終わったら知らせる（§3.5）
                for n in notices:
                    s = states[n["id"]][0]
                    if s not in ("post", "not"):
                        return f"終わっていない試合を知らせた（{s}）"
                    want = fw.TOLD_AS if s == "post" else fw.CALLED_OFF_AS
                    if not n["what"].startswith(want):
                        return "終わったのと行われなかったのを言い分けていない"
                if len(set(told)) != len(told):
                    return "同じ試合を 2 度知らせた"
                if queued and fw.forget(told, now):
                    for i in told:
                        promised.pop(i, None)
            box["ok"] = True
            promised = {
                i: k for i, k in promised.items() if k + fw.KEEP > now
            }  # 古くなった約束は捨てる
            ids = [x["id"] for x in fw._read()]
            if len(ids) > fw.MAX_ITEMS:
                return f"{fw.MAX_ITEMS} 試合を超えて覚えた（{len(ids)}）"
            if len(set(ids)) != len(ids):
                return "同じ試合を 2 度覚えた"
            polled = set(
                fw.watched(now)
            )  # 引くのは生きている試合だけ（見直しの指摘：生の一覧でなく）
            for i in promised:
                # 約束した試合は、知らせて外すか、始まって KEEP が過ぎるまで、引かれる（押し出さない・§3.5）
                if i not in polled:
                    return "約束した試合が、知らせずに見守りから消えた"
    return None


@LAWFUL
@given(OPS)
def test_the_watch_keeps_its_promises(ops):
    assert _walk(ops) is None


def _shortest_break(wrong_add, examples: int = 600) -> "tuple[int, str]":
    """壊した `add` で列を探し、最短の破れの（長さ、破れた law）を返す。"""
    found: list = []

    @settings(LAWFUL, max_examples=examples)
    @given(OPS)
    def search(ops):
        if (r := _walk(ops)) is not None:
            found.append((len(ops), r))
            raise AssertionError(r)

    with mock.patch.object(fw, "add", wrong_add), pytest.raises(AssertionError):
        search()
    return min(found)


def test_the_law_catches_a_watch_that_pushes_out_a_promise():
    """**歯の確かめ**：上限で前の約束を押し出す見守り（見直し 1 回目の前の形）は、約束の law で捕まる。"""
    real_add = fw.add

    def pushy(items, now):
        n = real_add(items, now)
        if n == 0 and items:  # 収まらなければ、前のものを押し出して足す（壊した形）
            have = fw._alive(fw._read(), now)
            known = {x["id"] for x in have}
            if fw._write((have + [x for x in items if x["id"] not in known])[-fw.MAX_ITEMS :]):
                return len(items)  # 書けたときだけ覚えたと言う（ほかの law で捕まらないように）
        return n

    n, law = _shortest_break(pushy, examples=3000)  # 7 試合を覚えるまで列が長いので、広く探す
    assert law == "約束した試合が、知らせずに見守りから消えた" and n <= 4


def test_the_law_catches_a_watch_that_claims_without_storing():
    """**歯の確かめ**：書けなかったのに「覚えた」と言う見守りは、覚えた数の law で 1 つの操作で捕まる。"""
    real_add = fw.add
    n, law = _shortest_break(lambda items, now: real_add(items, now) or len(items))
    assert law.startswith("覚えたと言ったのに見守りに無い") and n == 1
