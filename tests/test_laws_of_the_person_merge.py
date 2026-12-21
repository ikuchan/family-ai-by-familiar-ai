"""人物表の統合の計画が、設計文書の約束を守るか（出-eo 第 23 段・`設計方針_守るべき振る舞いの検証` §4.26）。

law は `設計方針_人物表と名前` §5（統合）から起こす。統合は本番の記憶の行き先を書き換えるので、記憶の付いた行を黙って消さないことを
いちばん重く見る。

本物の計画（`store/person_merge.make_plan`・純関数）に、生成した人物表の行（名前と呼び方を、カタカナ、敬称つきで揺らす）、参照の数、
`FAMILY.md` の家族を流す。

範囲の外：参照の数え方と当て方（DB・`tests/test_person_merge.py`）、`FAMILY.md` の読み取り。
"""

from __future__ import annotations

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from familiar_agent.person_memory_manager import AGENT_SELF_ID, DEFAULT_PERSON_ID
from familiar_agent.store import person_merge as pm

LAWFUL = settings(
    max_examples=400,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)

#: 作り物の家族（名前・呼び方）。たろうとはなこは「にいに」を分け合わない。
MEMBERS = [
    {"name": "太郎", "display_name": "パパ、たろう"},
    {"name": "花子", "display_name": "ママ、はなこ"},
    {"name": "勇", "display_name": "ゆう"},
]
#: 行の名前や呼び方に使う言葉。家族の言い方の揺らぎ（カタカナ、敬称）と、誰にも当たらない言葉と、2 人に当たる組み合わせを作る材料。
WORDS = [
    "太郎",
    "たろう",
    "タロウ",
    "たろうさん",
    "パパ",
    "花子",
    "はなこ",
    "ハナコ",
    "はなこちゃん",
    "ママ",
    "勇",
    "ゆう",
    "ユウくん",
    "じい",
    "ねこ",
]
JUNK = ["", "- **呼び方**：ゆう", "*", "（名前）", "(なまえ)"]


#: §5 の比べ方（カタカナをひらがなに、末尾の敬称を落とす）を当てたとき、言葉が当たる家族（手で書いた表・見直しの指摘で
#: コードの写しをやめた）。None は誰にも当たらない。
WHO = {
    "太郎": 0,
    "たろう": 0,
    "タロウ": 0,
    "たろうさん": 0,
    "パパ": 0,
    "花子": 1,
    "はなこ": 1,
    "ハナコ": 1,
    "はなこちゃん": 1,
    "ママ": 1,
    "勇": 2,
    "ゆう": 2,
    "ユウくん": 2,
    "じい": None,
    "ねこ": None,
}


def _who(row: dict) -> list:
    """行と家族の対応：行の名前か呼び方のどれかが当たる家族（重ねずに、番号の順）。"""
    words = [str(row.get("name") or "")] + str(row.get("display_name") or "").split("、")
    return sorted({WHO[w] for w in words if w in WHO and WHO[w] is not None})


def _junk(row: dict) -> bool:
    name = str(row.get("name") or "").strip()
    return not name or name[0] in "-*（("


@st.composite
def tables(draw):
    n = draw(st.integers(0, 7))
    rows = []
    for k in range(n):
        if draw(st.integers(0, 6)) == 0:
            name = draw(st.sampled_from(JUNK))
        else:
            name = draw(st.sampled_from(WORDS))
        disp = "、".join(draw(st.lists(st.sampled_from(WORDS), max_size=2)))
        rows.append({"id": f"r{k}", "name": name, "display_name": disp})
    special = draw(st.booleans())
    if special:
        rows.append({"id": AGENT_SELF_ID, "name": "パジュ", "display_name": "たろう"})
        rows.append({"id": DEFAULT_PERSON_ID, "name": "誰か", "display_name": "ママ"})
    refs = {r["id"]: draw(st.sampled_from([0, 0, 1, 5, 40])) for r in rows}
    if draw(st.booleans()):  # 本番の数え方（references）は、参照のある人だけを返す
        refs = {k: v for k, v in refs.items() if v}
    return rows, refs


@LAWFUL
@given(tables())
def test_a_row_with_memories_is_never_deleted(table):
    """§5 消す行：消すのは記憶 0 件の行だけ。記憶の付いた行は、残すか付け替えるか知らせるかで、消さない。"""
    rows, refs = table
    plan = pm.make_plan(rows, refs, MEMBERS)
    for d in plan.deletes:
        assert refs.get(d.id, 0) == 0
    for a in plan.reassigns:
        assert refs.get(a.from_id, 0) == a.refs > 0


@LAWFUL
@given(tables())
def test_the_agent_and_the_default_rows_are_never_touched(table):
    """§5 触らない行：パジュ自身の行と既定の人の行は、計画のどこにも出ない。"""
    rows, refs = table
    plan = pm.make_plan(rows, refs, MEMBERS)
    touched = {d.id for d in plan.deletes} | {r.id for r in plan.renames}
    touched |= {a.from_id for a in plan.reassigns} | {a.to_id for a in plan.reassigns}
    assert not touched & {AGENT_SELF_ID, DEFAULT_PERSON_ID}


@LAWFUL
@given(tables())
def test_the_plan_follows_the_rules_for_each_row(table):
    """§5 の決まりで、行ごとの行き先が決まる。

    - ゴミの行（名前が空、`-`・`*`・括弧で始まる）は、記憶 0 件なら消し、記憶があれば残して知らせる。
    - 2 人以上の家族に当たる行は、記憶があれば止まり（何も書かない）、記憶 0 件なら消す。
    - どの家族にも当たらない行は残して知らせる。記憶のあるゴミの行も知らせる。
    - 1 人の家族に当たる行のうち、残すのは、記憶の付いた `FAMILY.md` の名前の行、無ければ記憶のいちばん多い行（同じ数なら先の行）、
      それも無ければ名前の行。残す行は名前と呼び方を `FAMILY.md` に合わせ、ほかの記憶の付いた行は残す行へ付け替え、記憶 0 件の行は消す。
    """
    rows, refs = table
    plan = pm.make_plan(rows, refs, MEMBERS)
    plain = [r for r in rows if r["id"] not in (AGENT_SELF_ID, DEFAULT_PERSON_ID)]
    want_del, want_stop, want_ren, want_re, want_notes = set(), 0, set(), set(), 0
    groups: dict = {i: [] for i in range(len(MEMBERS))}
    for r in plain:
        n = refs.get(r["id"], 0)
        if _junk(r):
            if n:
                want_notes += 1
            else:
                want_del.add(r["id"])
            continue
        hit = _who(r)
        if len(hit) > 1:
            if n:
                want_stop += 1
            else:
                want_del.add(r["id"])
        elif hit:
            groups[hit[0]].append(r)
        else:
            want_notes += 1
    for i, m in enumerate(MEMBERS):
        g = groups[i]
        named_held = [r for r in g if r["name"] == m["name"] and refs.get(r["id"], 0)]
        held = [r for r in g if refs.get(r["id"], 0)]
        named = [r for r in g if r["name"] == m["name"]]
        if named_held:
            keep = named_held[0]
        elif held:
            top = max(refs.get(r["id"], 0) for r in held)
            keep = next(r for r in held if refs.get(r["id"], 0) == top)
        else:
            keep = named[0] if named else None
        for r in g:
            if r is keep:
                if (r["name"], r["display_name"]) != (m["name"], m["display_name"]):
                    want_ren.add((r["id"], m["name"], m["display_name"]))
            elif refs.get(r["id"], 0) and keep is not None:
                want_re.add((r["id"], keep["id"]))
            else:
                want_del.add(r["id"])
    assert {d.id for d in plan.deletes} == want_del
    assert len(plan.stops) == want_stop
    assert {(x.id, x.new_name, x.new_display) for x in plan.renames} == want_ren
    assert {(a.from_id, a.to_id) for a in plan.reassigns} == want_re
    assert (
        len(plan.notes) == want_notes
    )  # 記憶のあるゴミの行と、誰にも当たらない行は、残して知らせる


def test_kana_and_an_honorific_still_find_the_same_person():
    """§5 の比べ方の境目：「ユウくん」は勇（ゆう）に当たり、敬称だけの名前「さん」は敬称を落とさない。"""
    plan = pm.make_plan([{"id": "a", "name": "ユウくん", "display_name": ""}], {"a": 3}, MEMBERS)
    assert [(x.id, x.new_name) for x in plan.renames] == [("a", "勇")]
    plan = pm.make_plan([{"id": "b", "name": "さん", "display_name": ""}], {"b": 3}, MEMBERS)
    assert plan.renames == [] and len(plan.notes) == 1


def test_a_hand_made_family_keeps_the_row_with_the_most_memories():
    """§5 残す行の手で作った場面：名前の行に記憶が無く、ほかの 2 行に 5 件と 40 件あれば、40 件の行を残して名前と呼び方を
    書き直し、5 件の行を付け替え、記憶の無い名前の行を消す。名前の行に記憶があれば、件数が少なくてもその行を残す。"""
    rows = [
        {"id": "n", "name": "太郎", "display_name": "パパ、たろう"},
        {"id": "s", "name": "たろうさん", "display_name": ""},
        {"id": "b", "name": "タロウ", "display_name": "パパ"},
    ]
    plan = pm.make_plan(rows, {"s": 5, "b": 40}, MEMBERS)
    assert [(x.id, x.new_name, x.new_display) for x in plan.renames] == [
        ("b", "太郎", "パパ、たろう")
    ]
    assert [(a.from_id, a.to_id, a.refs) for a in plan.reassigns] == [("s", "b", 5)]
    assert [d.id for d in plan.deletes] == ["n"]
    plan = pm.make_plan(rows, {"n": 1, "s": 5, "b": 40}, MEMBERS)
    assert plan.renames == []
    assert sorted((a.from_id, a.to_id) for a in plan.reassigns) == [("b", "n"), ("s", "n")]
