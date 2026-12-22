"""自己像の見直しの検査が、設計文書の約束を守るか（出-eo 第 27 段・`設計方針_守るべき振る舞いの検証` §4.30）。

law は `設計方針_REST内省_自己像` の §3（行数と字数、行ごとの出典と入った日）と §5（検査を通らなければ前の値を残す、
一晩に 3 行まで、差分を記録に残す）から起こす。本物の `rest_self_image.propose` に、いまの自己像を書き換えた返りを流す。

範囲の外：主LLM の書く中身、自尊の段ごとの文（`tests/test_esteem_steers_the_self_image.py`）、JSON の読み取り、DB の読み書き。
"""

from __future__ import annotations

import asyncio
import json
from datetime import date
from unittest.mock import AsyncMock, MagicMock

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from familiar_agent.core import self_image as si
from familiar_agent.loop import rest_self_image as rsi

LAWFUL = settings(max_examples=300, deadline=None, derandomize=True, database=None)
#: 文書の上限（行数, 1 行の字数）と、一晩に変えてよい行数。
DOC_FIELDS = {"望み": (8, 60), "気がかり": (8, 60), "価値": (10, 50)}
DOC_MAX_CHANGES = 3
OLD_DAY, TODAY = date(2026, 9, 1), date(2026, 9, 14)
MATERIALS = [
    rsi.Material(obs_id=f"ep-{i}", direction="記憶", text=f"作り物の出来事 {i}") for i in range(3)
]
GOOD, BAD = ["ep-0", "ep-2"], ["ep-0", "nope"]


def _agent(reply: str):
    a = MagicMock()
    a.backend.complete = AsyncMock(return_value=reply)
    a._oif.write = AsyncMock(return_value="obs-x")
    a._observation_perspective = MagicMock(return_value={})
    return a


def _propose(image: si.SelfImage, data) -> rsi.Proposal:
    reply = json.dumps(data, ensure_ascii=False)
    return asyncio.run(rsi.propose(_agent(reply), image, MATERIALS, today=TODAY))


def _data(image: si.SelfImage) -> dict:
    return {n: [{"text": x.text, "sources": []} for x in image.field(n)] for n in DOC_FIELDS}


@st.composite
def images(draw) -> si.SelfImage:
    """上限の中の自己像。行数は 1 から上限まで。"""
    image = si.SelfImage()
    for name, (rows, _) in DOC_FIELDS.items():
        n = draw(st.one_of(st.just(rows), st.integers(1, rows)))
        lines = [si.Line(f"{name}の行{i}", OLD_DAY, (f"old-{i}",)) for i in range(n)]
        image = image.replace_field(name, lines)
    return image


@st.composite
def replies(draw):
    """いまの自己像と、書き換えた返りと、通ってよいか。"""
    image = draw(images())
    data, changed, lawful = _data(image), {}, True
    clean = draw(st.booleans())  # 半分は、字数も出典も合う返り（3 行ちょうどの境を何度も通す）
    slots = [(n, i) for n in DOC_FIELDS for i in range(len(data[n]))]
    for name, i in draw(st.lists(st.sampled_from(slots), max_size=5, unique=True)):
        limit = DOC_FIELDS[name][1]
        size = draw(st.sampled_from([1, 20, limit] if clean else [20, limit, limit + 1]))
        sources = draw(st.sampled_from([GOOD] if clean else [GOOD, BAD, []]))
        data[name][i] = {"text": "新" * size, "sources": sources}
        changed[name, i] = ("新" * size, tuple(sources))
        lawful = lawful and size <= limit and sources == GOOD
    if draw(st.booleans()):  # 行を足す
        name = draw(st.sampled_from(sorted(DOC_FIELDS)))
        data[name].append({"text": "足した行", "sources": GOOD})
        changed[name, len(data[name]) - 1] = ("足した行", tuple(GOOD))
        lawful = lawful and len(data[name]) <= DOC_FIELDS[name][0]
    return image, data, changed, lawful and 1 <= len(changed) <= DOC_MAX_CHANGES


@LAWFUL
@given(case=replies())
def test_only_a_lawful_reply_changes_the_image_and_only_the_changed_lines(case):
    """行数、字数、出典、3 行までを満たすときだけ通る。通らなければ前の値のまま。変えない行は日付も出典もそのまま。"""
    image, data, changed, lawful = case
    out = _propose(image, data)
    assert out.applied is lawful, out.reason
    if not lawful:
        assert out.image == image and out.changed == 0 and out.diffs == ()
        return
    assert out.changed == len(changed) == len(out.diffs)
    for name in DOC_FIELDS:
        for i, line in enumerate(out.image.field(name)):
            if (name, i) in changed:
                assert line == si.Line(changed[name, i][0], TODAY, changed[name, i][1])
            else:
                assert line == image.field(name)[i]


@LAWFUL
@given(image=images(), data=st.data())
def test_a_reply_with_missing_lines_never_erases_them(image, data):
    """返りの行が減っていたら更新しない。何行消えても、ほかの行をいくつ変えていても、一晩で人格が入れ替わらない（§5 の 4）。"""
    reply = _data(image)
    name = data.draw(st.sampled_from(sorted(DOC_FIELDS)))
    keep = data.draw(st.integers(0, len(reply[name]) - 1))
    reply[name] = reply[name][:keep]
    other = data.draw(st.sampled_from([n for n in sorted(DOC_FIELDS) if n != name]))
    if data.draw(st.booleans()):
        reply[other][0] = {"text": "変えた行", "sources": GOOD}
    out = _propose(image, reply)
    assert out.applied is False and out.image == image


JUNK = st.sampled_from([None, 5, "", "  ", [], {}, {"text": None}, {"text": None, "sources": GOOD}])
JUNK_SOURCES = st.sampled_from([None, 5, "ep-0", {"ep-0": 1}, [None], [["ep-0"]], True])


@LAWFUL
@given(
    image=images(), junk=st.one_of(JUNK, JUNK_SOURCES.map(lambda s: {"text": "新", "sources": s}))
)
def test_a_broken_line_leaves_the_image_as_it_was(image, junk):
    """読めない行、空の行、形の崩れた出典の返りでは、落ちずに前の値を残す（§5 の 3）。"""
    reply = _data(image)
    reply["気がかり"][0] = junk
    out = _propose(image, reply)
    assert out.applied is False and out.image == image


@pytest.mark.parametrize("saved", [True, False])
def test_the_history_is_written_only_when_the_image_was_saved(monkeypatch, saved):
    """差分の記録は、保存できたときだけ残す（§5 の 5）。保存できなければ、変えたと言わない。"""
    image = si.seed(today=OLD_DAY)
    reply = _data(image)
    reply["望み"][0] = {"text": "変えた行", "sources": GOOD}
    agent = _agent(json.dumps(reply, ensure_ascii=False))
    monkeypatch.setattr(si, "load", lambda: image)
    monkeypatch.setattr(si, "store", lambda _image: saved)
    monkeypatch.setattr(rsi, "load_current_esteem", lambda: 0.5)
    monkeypatch.setattr(rsi.measure, "record", lambda *a, **k: None)
    out = asyncio.run(rsi.update_self_image(agent, MATERIALS))
    assert out.applied is saved and agent._oif.write.await_count == int(saved)


def test_the_request_says_that_lines_must_not_be_dropped():
    """行を減らすと更新しないので、頼みの文にもそう書く（書かないと、行をまとめた返りが毎晩捨てられる）。"""
    image = si.seed(today=OLD_DAY)
    agent = _agent("{}")
    asyncio.run(rsi.propose(agent, image, MATERIALS, today=TODAY))
    assert "行を消したり、まとめて減らしたりしない" in agent.backend.complete.await_args.args[0]
