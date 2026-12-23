"""暦のまとめ（月・年）の law（出-eo 第 37 段・`設計方針_REST内省_出来事を畳む` §3d）。

何晩回しても、書くべき月と年を 1 本ずつ、材料のあるものだけ、古い順に書く。範囲の外：LLM の文、DB の読み書き。
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from familiar_agent.loop import rest_calendar as rc
from familiar_agent.store import clock
from familiar_agent.store.observations import ObservationStore

LAW = settings(max_examples=300, deadline=None, derandomize=True, database=None)
NOW = datetime(2026, 2, 10, 4, 0, tzinfo=clock.local_tz())
MONTHS = [f"{y}-{m:02d}" for y in (2024, 2025) for m in range(1, 13)] + ["2026-01", "2026-02"]
FAMILY = "## パパ\n\n- **名前**：一郎\n\n## ママ\n\n- **名前**：花子\n"
PEOPLE = {"一郎": "p1", "パパ": "p1", "花子": "p2", "ママ": "p2"}


class _Tree:
    """記憶の木の偽物。`faults` に入れた読み書きは、その晩に失敗する。"""

    def __init__(self, days: dict):
        self.days = days  # pid（家族全体は None）→ 日ごとの要約がある月
        self.wrote: list = []  # (向き, 節, pid)
        self.faults: set = set()

    def tree_months(self, direction, *, person_id=None):
        if ("months", direction) in self.faults:
            raise RuntimeError("DB")
        if direction == rc._SOURCE[person_id is not None]:
            return sorted(self.days.get(person_id, ()))
        return sorted({p for d, p, who in self.wrote if (d, who) == (direction, person_id)})

    def tree_children(self, node, *, person_id=None):
        if "children" in self.faults:
            return []
        return [{"content": "x", "timestamp": NOW}]

    async def write(self, mi, **kw):
        if "write" in self.faults:
            return ""
        who = (kw.get("participants") or [None])[0]
        self.wrote.append((mi.direction, f"{mi.timestamp:%Y-%m}", who))
        return f"w{len(self.wrote)}"


def _agent(tree):
    a = MagicMock()
    a._family_md = FAMILY
    a._pmm.find_person_id_by_name = MagicMock(side_effect=PEOPLE.get)
    a._oif = tree
    a._observation_perspective = MagicMock(return_value={})
    a.backend.complete = AsyncMock(return_value='{"summary": "あ"}')
    return a


def _night(agent):
    """1 晩回す。REST は失敗を受けて先へ進むので、ここでも受ける。"""
    try:
        return asyncio.run(rc.write_calendar(agent, now=NOW))
    except RuntimeError:
        return None


_days = st.fixed_dictionaries(
    {who: st.sets(st.sampled_from(MONTHS), max_size=6) for who in (None, "p1", "p2")}
)
_faults = st.lists(
    st.sets(
        st.sampled_from(
            ["children", "write", ("months", rc._MONTH[False]), ("months", rc._YEAR[True])]
        ),
        max_size=2,
    ),
    max_size=4,
)


@LAW
@given(_days, _faults)
def test_every_closed_period_is_written_once_however_the_nights_go(days, faults):
    tree = _Tree(days)
    agent = _agent(tree)
    for night in faults:
        tree.faults = night
        before = len(tree.wrote)
        _night(agent)
        assert len(tree.wrote) - before <= rc.CALENDAR_MAX_PER_NIGHT
        if night & {"children", "write"}:
            assert len(tree.wrote) == before  # 材料を読めない晩と、保存できない晩は、何も残さない
    tree.faults = set()
    for _ in range(12):
        _night(agent)
    want = set()
    for who, months in days.items():
        person = who is not None
        closed = {m for m in months if m < "2026-02"}
        want |= {(rc._MONTH[person], m, who) for m in closed}
        want |= {(rc._YEAR[person], f"{m[:4]}-12", who) for m in closed if m < "2026"}
    assert len(tree.wrote) == len(set(tree.wrote))  # 二重に書かない
    assert set(tree.wrote) == want  # いまの月といまの年は書かず、ほかは残さない


@LAW
@given(_days)
def test_the_list_is_in_time_order_with_the_family_first(days):
    tasks = rc.pending(_agent(_Tree(days)), now=NOW)
    assert {t.person_id for t in tasks} == {
        who for who, ms in days.items() if min(ms, default="9") < "2026-02"
    }
    order = {None: 0, "p1": 1, "p2": 2}
    keys = [(t.period, order[t.person_id]) for t in tasks]
    assert keys == sorted(keys) and all(t.level == "月" for t in tasks)


def test_a_list_that_could_not_be_read_is_not_an_empty_list():
    """空で返すと「まだ 1 本も書いていない」と読まれ、同じ月をもう一度書く。"""
    ctx = MagicMock()
    ctx.conn.side_effect = RuntimeError("DB")
    store = ObservationStore.__new__(ObservationStore)
    store._ctx = ctx
    with pytest.raises(RuntimeError):
        store.tree_months("月のまとめ")
