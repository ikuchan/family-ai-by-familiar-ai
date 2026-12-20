"""気分のふだんの幅と沈んで黙る線が、設計文書の約束を守るか（出-eo 第 18 段・`設計方針_守るべき振る舞いの検証` §4.21）。

law は `設計方針_自尊と期待` の決定 (129)（上下 1 割を除いた幅）、(130)（1 週間）、(133)（測れないときは最後の幅）、(158)（沈んで黙る線は
4 週間の掌握の下側 5％点）から起こす。境目の扱い（20 行ちょうど、幅 0.01 ちょうど、分位の取り方、0.01 刻みの丸め）は、コードの動きを
読んで先に同じ文書に書いた。

本物の測り直し（`core/inner_state.measure_usual`）に、生成した計測ログの行（気分とほかの行、読めない欄を混ぜる）を流し、文書の文から
書いた模型と比べる。分位は「並べて、(件数 − 1) × 割合 を丸めた位置の値」で、模型も同じ形で書く（コードの関数は呼ばない）。

範囲の外：REST が晩に何日ぶんの行を読むか（`tests/test_mood_usual_range.py`）、幅の保存と読み直し、線を Jev に渡して黙るか
（`tests/test_a_sunken_mood_stays_quiet.py`）。
"""

from __future__ import annotations

from datetime import datetime, timedelta

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from familiar_agent.core.inner_state import UsualRange, measure_usual
from familiar_agent.core.measure import Row

LAWFUL = settings(
    max_examples=300,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)

#: 文書の値。
DOC_MIN_ROWS = 20  # これに満たない週は測れない（決定 133 の境目の扱い）
DOC_MIN_WIDTH = 0.01  # 幅がこれに満たない軸は測れない
AXES = (("p", "P"), ("pn", "Pn"), ("a", "A"), ("dom", "Dom"))
LAST = UsualRange(p=(0.07, 0.19), pn=(0.05, 0.12), a=(0.48, 0.58), dom=(0.44, 0.60), quiet_dom=0.43)

T0 = datetime(2026, 12, 10, 12, 0)
#: 値は 0.01 刻みにして、境目（幅ちょうど 0.01、同じ値の並び）が出やすくする。
VAL = st.integers(min_value=0, max_value=100).map(lambda i: i / 100)
FIELD = st.one_of(VAL.map(lambda v: f"{v:.2f}"), st.just("読めない"), st.none())


def _row(i: int, kind: str, fields: dict) -> Row:
    return Row(
        when=T0 + timedelta(minutes=i),
        kind=kind,
        fields={k: v for k, v in fields.items() if v is not None},
    )


ROW = st.tuples(
    st.sampled_from(["気分", "気分", "気分", "調停"]),
    st.fixed_dictionaries({col: FIELD for _a, col in AXES}),
)
ROWS = st.lists(ROW, max_size=60).map(lambda xs: [_row(i, k, f) for i, (k, f) in enumerate(xs)])
#: 一つの軸がほとんど動かない週も作る（高ぶりが 0.50 に積み上がるような週）。
FLAT_ROWS = st.tuples(st.integers(min_value=20, max_value=40), VAL, st.sampled_from(AXES)).map(
    lambda t: [
        _row(
            i,
            "気分",
            {c: (f"{t[1]:.2f}" if c == t[2][1] else f"{(i % 11) / 20:.2f}") for _a, c in AXES},
        )
        for i in range(t[0])
    ]
)


def _q(vals: "list[float]", q: float) -> float:
    """文書の分位：並べて、(件数 − 1) × 割合 を丸めた位置の値（ちょうど半分は偶数の位置へ）。"""
    v = sorted(vals)
    return v[int(round(q * (len(v) - 1)))]


def _numbers(rows, col: str) -> "list[float]":
    out = []
    for r in rows:
        if r.kind != "気分":
            continue
        try:
            out.append(float(r.fields[col]))
        except (KeyError, ValueError):
            continue
    return out


def _model(rows, line_rows) -> "UsualRange | None":
    """文書の文から書いた模型（決定 129・133・158）。"""
    if sum(1 for r in rows if r.kind == "気分") < DOC_MIN_ROWS:
        return None  # 測れない週は、呼び手が最後の幅を使い続ける
    got: dict = {}
    for axis, col in AXES:
        vals = _numbers(rows, col)
        if len(vals) >= DOC_MIN_ROWS:
            lo, hi = round(_q(vals, 0.1), 2), round(_q(vals, 0.9), 2)
            if hi - lo >= DOC_MIN_WIDTH - 1e-9:
                got[axis] = (lo, hi)
                continue
        got[axis] = getattr(LAST, axis)
    line = _numbers(line_rows, "Dom")
    if len(line) >= DOC_MIN_ROWS and max(line) - min(line) >= DOC_MIN_WIDTH - 1e-9:
        got["quiet_dom"] = round(_q(line, 0.05), 2)
    else:
        got["quiet_dom"] = LAST.quiet_dom
    return UsualRange(**got)


@LAWFUL
@given(st.one_of(ROWS, FLAT_ROWS), st.one_of(st.none(), ROWS, FLAT_ROWS))
def test_the_usual_range_and_the_quiet_line_follow_the_document(rows, line_rows):
    """決定 (129)・(133)・(158)：気分の行が 20 に満たなければ測らない。軸ごとに p10〜p90 を測り、読めた値が 20 に満たない軸、幅が
    0.01 に満たない軸は前の幅のまま。沈んで黙る線は、線の行（渡されなければ同じ行）の掌握の p05 で、測れなければ前の線のまま。"""
    got = measure_usual(rows, LAST, line_rows)
    want = _model(rows, line_rows if line_rows is not None else rows)
    assert got == want


@LAWFUL
@given(ROWS)
def test_the_range_is_inside_what_was_seen_and_low_comes_first(rows):
    """決定 (129)：測れた軸の幅は、見えた値の中にあり、低いほうが先。線を同じ週の行から測ったときだけ、線は掌握の幅の下より上に
    出ない（家では線を 4 週間から測るので、週の幅とは関係しない）。"""
    got = measure_usual(rows, LAST)
    if got is None:
        return
    for axis, col in AXES:
        lo, hi = getattr(got, axis)
        assert lo <= hi
        vals = _numbers(rows, col)
        if (lo, hi) != getattr(LAST, axis):
            assert min(vals) - 0.005 <= lo and hi <= max(vals) + 0.005
    if got.quiet_dom != LAST.quiet_dom and got.dom != LAST.dom:
        assert got.quiet_dom <= got.dom[0]


def test_twenty_rows_exactly_are_measured_and_nineteen_are_not():
    """決定 (133) の境目ちょうど：気分の行が 20 ちょうどなら測り、19 なら測らない（ほかの種類の行は数えない）。"""
    rows = [_row(i, "気分", {c: f"{(i % 11) / 20:.2f}" for _a, c in AXES}) for i in range(20)]
    others = [_row(100 + i, "調停", {"秒": "1.0"}) for i in range(10)]
    assert measure_usual(rows, LAST) is not None
    assert measure_usual(rows[:19] + others, LAST) is None


def test_a_width_of_exactly_one_hundredth_is_measured():
    """境目ちょうど：幅がちょうど 0.01 の軸は測る（それより狭ければ前の幅のまま）。"""
    rows = [
        _row(
            i,
            "気分",
            {
                "P": "0.10" if i < 10 else "0.11",
                "Pn": "0.10",
                "A": "0.50",
                "Dom": f"{(i % 11) / 20:.2f}",
            },
        )
        for i in range(30)
    ]
    got = measure_usual(rows, LAST)
    assert got.p == (0.10, 0.11)
    assert got.pn == LAST.pn and got.a == LAST.a


def test_the_line_comes_from_the_four_weeks_not_from_the_week():
    """決定 (158)：線は渡された 4 週間ぶんの行から測り、ふだんの幅は 1 週間ぶんの行から測る。"""
    week = [
        _row(i, "気分", {c: f"{0.40 + (i % 11) / 100:.2f}" for _a, c in AXES}) for i in range(30)
    ]
    month = [_row(i, "気分", {"Dom": f"{0.20 + (i % 21) / 100:.2f}"}) for i in range(100)]
    got = measure_usual(week, LAST, month)
    assert got.quiet_dom == round(_q(_numbers(month, "Dom"), 0.05), 2)
    assert got.dom == (
        round(_q(_numbers(week, "Dom"), 0.1), 2),
        round(_q(_numbers(week, "Dom"), 0.9), 2),
    )
    assert got.quiet_dom < min(_numbers(week, "Dom"))


def test_an_axis_with_too_few_readable_values_keeps_its_last_range():
    """決定 (133)：気分の行が 20 以上でも、その軸を読めた値が 20 に満たなければ、その軸だけ前の幅のまま。"""
    rows = [
        _row(
            i,
            "気分",
            {
                "P": f"{(i % 11) / 20:.2f}" if i < 10 else "読めない",
                "Pn": f"{(i % 11) / 20:.2f}",
                "A": f"{(i % 11) / 20:.2f}",
                "Dom": f"{(i % 11) / 20:.2f}",
            },
        )
        for i in range(25)
    ]
    got = measure_usual(rows, LAST)
    assert got.p == LAST.p and got.pn != LAST.pn


def test_the_line_reads_only_mood_rows():
    """決定 (158)：線は気分の行の掌握だけから測る（ほかの種類の行に掌握の欄があっても数えない）。"""
    mood = [_row(i, "気分", {"Dom": f"{0.40 + (i % 11) / 100:.2f}"}) for i in range(30)]
    others = [_row(100 + i, "調停", {"Dom": "0.00"}) for i in range(30)]
    week = [_row(i, "気分", {c: f"{(i % 11) / 20:.2f}" for _a, c in AXES}) for i in range(30)]
    assert (
        measure_usual(week, LAST, mood + others).quiet_dom
        == measure_usual(week, LAST, mood).quiet_dom
    )


def test_a_half_way_position_goes_to_the_even_one():
    """境目の扱い：分位の位置がちょうど半分になったら、偶数の位置へ丸める（26 行の p10 は位置 2.5 → 2、p90 は 22.5 → 22）。"""
    rows = [_row(i, "気分", {c: f"{i / 100:.2f}" for _a, c in AXES}) for i in range(26)]
    got = measure_usual(rows, LAST)
    assert got.p == (0.02, 0.22)
