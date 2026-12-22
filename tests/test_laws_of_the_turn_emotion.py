"""やり取りの感情の見立てが、設計文書の約束を守るか（出-eo 第 17 段・`設計方針_守るべき振る舞いの検証` §4.20）。

law は `設計方針_感情の見立て` の決定 (2)〜(9) と「情動と感情の表」から起こす。本物の見立て（`core/turn_emotion.turn_emotion`）に、
生成した文の読み、W の平均、その人の記憶、場面、情動、自尊を流し、1 つだけを変えた 2 回を比べる。期待は向き（上がる、下がる、
変わらない）で書き、式の値をコードの関数で出さない。重さは設定の既定のまま。

範囲の外：材料のそろえ方（`agent._turn_context`・`tests/test_person_view_for_feelings.py`）、Jev の場面の答え、高ぶり（A）、
その回の感情が気分を寄せるところ（決定 (90)・(91)）。
"""

from __future__ import annotations

from dataclasses import replace

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from familiar_agent.config import TurnEmotionConfig
from familiar_agent.core.turn_emotion import PersonView, Scene, turn_emotion
from familiar_agent.drive_register import AiDrivers
from familiar_agent.mood_register import MoodPAD

LAWFUL = settings(
    max_examples=300,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)
K = TurnEmotionConfig()
EPS = 1e-9
#: 文書の境：Seeking は 1/12（平静で 2.5 分ぶん）を境に向きが変わる、Rest は一定（既定 0.5）を超えると不快。
DOC_SEEK_LINE = 1 / 12

U = st.floats(min_value=0.0, max_value=1.0)
PAD = st.builds(MoodPAD, p=U, pn=U, a=U, dom=U)
PERSON = st.one_of(
    st.none(),
    st.builds(
        PersonView,
        n=st.integers(min_value=0, max_value=3000),
        pad=PAD,
        closeness=st.floats(min_value=-1.0, max_value=1.0),
        usual=st.floats(min_value=0.0, max_value=1.0),
        spread=st.one_of(st.just(0.0), st.floats(min_value=0.001, max_value=0.5)),
    ),
)
DRIVES = st.builds(AiDrivers, seeking=U, rest=U, bond=U, safety=U)
SCENE = st.builds(Scene, asked=st.booleans(), learned=st.booleans(), spoken=st.booleans())
CASE = st.fixed_dictionaries(
    {
        "talked": st.booleans(),
        "text": PAD,
        "w": st.one_of(st.none(), PAD),
        "person": PERSON,
        "scene": SCENE,
        "drives": DRIVES,
        "esteem": U,
        "arousal": U,
    }
)


def _run(c: dict) -> MoodPAD:
    return turn_emotion(**c, k=K)


def _calm_text(c: dict) -> dict:
    """文の読みを平静にする（ほかの項だけを見るため）。"""
    return {**c, "text": MoodPAD()}


# ---- 値の範囲と高ぶり ------------------------------------------------------------------------------------------


@LAWFUL
@given(CASE)
def test_the_feeling_stays_in_range_and_keeps_the_given_arousal(c):
    """快、不快、掌握は 0〜1 に収まり、高ぶりは渡された驚きのまま（作った形・高ぶりは変えていない）。"""
    out = _run(c)
    for v in (out.p, out.pn, out.dom):
        assert 0.0 <= v <= 1.0
    assert out.a == c["arousal"]


# ---- 決定 (4)：ベースは Safety で平静と W の平均を混ぜる ------------------------------------------------------------


@LAWFUL
@given(CASE)
def test_without_safety_and_any_push_the_feeling_is_calm(c):
    """決定 (4)：Safety が 0 で、文の読みが平静、ほかに動かすものが無ければ、平静そのもの（W の平均には寄らない）。"""
    quiet = {
        **_calm_text(c),
        "talked": False,
        "person": None,
        "drives": replace(c["drives"], safety=0.0),
    }
    out = _run(quiet)
    calm = MoodPAD()
    assert (out.p, out.pn, out.dom) == (calm.p, calm.pn, calm.dom)


@LAWFUL
@given(PAD, U, U)
def test_at_full_safety_the_base_is_the_w_mean(w, seeking, esteem):
    """決定 (4)：Safety が上限なら、ほかに動かすものが無いとき、W の平均そのものになる。"""
    out = _run(
        {
            "talked": False,
            "text": MoodPAD(),
            "w": w,
            "person": None,
            "scene": Scene(),
            "drives": AiDrivers(safety=1.0, seeking=seeking),
            "esteem": esteem,
            "arousal": 0.0,
        }
    )
    assert abs(out.p - w.p) < EPS and abs(out.pn - w.pn) < EPS and abs(out.dom - w.dom) < EPS


# ---- 決定 (5)：Seeking ---------------------------------------------------------------------------------------


def _scene(c: dict, **kw) -> dict:
    return {**c, "talked": True, "scene": Scene(**kw)}


@LAWFUL
@given(CASE, st.booleans())
def test_high_seeking_raises_pleasure_and_grip_when_asked_or_learning(c, asked):
    """決定 (5)：Seeking が境以上なら、質問されたとき（または新しいことを知ったとき）、快と掌握は下がらず、不快は変わらない。"""
    c = {**c, "drives": replace(c["drives"], seeking=max(c["drives"].seeking, DOC_SEEK_LINE))}
    plain = _run(_scene(c))
    hit = _run(_scene(c, asked=asked, learned=not asked))
    assert hit.p >= plain.p - EPS and hit.dom >= plain.dom - EPS
    assert abs(hit.pn - plain.pn) < EPS


@LAWFUL
@given(CASE)
def test_low_seeking_brings_displeasure_only_when_asked(c):
    """決定 (5)：Seeking が境より下なら、質問されたときだけ不快が上がり掌握が下がる。新しいことを知るだけなら何も変わらない。"""
    seeking = min(c["drives"].seeking, DOC_SEEK_LINE - 0.01)
    c = {**c, "drives": replace(c["drives"], seeking=seeking)}
    plain = _run(_scene(c))
    asked = _run(_scene(c, asked=True))
    learned = _run(_scene(c, learned=True))
    assert asked.pn >= plain.pn - EPS and asked.dom <= plain.dom + EPS
    assert abs(asked.p - plain.p) < EPS
    assert (learned.p, learned.pn, learned.dom) == (plain.p, plain.pn, plain.dom)


# ---- 決定 (6)：Rest ------------------------------------------------------------------------------------------


@LAWFUL
@given(CASE)
def test_rest_brings_displeasure_only_above_the_line_when_spoken_to(c):
    """決定 (6)：家族から話しかけられたとき、Rest が一定以下なら何も変わらず、一定を超えていれば不快が上がる（快と掌握は
    変わらない）。"""
    plain = _run(_scene(c))
    spoken = _run(_scene(c, spoken=True))
    assert abs(spoken.p - plain.p) < EPS and abs(spoken.dom - plain.dom) < EPS
    if c["drives"].rest <= K.rest_gate:
        assert abs(spoken.pn - plain.pn) < EPS
    else:
        assert spoken.pn >= plain.pn - EPS


@LAWFUL
@given(CASE, U, U)
def test_more_rest_over_the_line_brings_more_displeasure(c, r1, r2):
    """決定 (6)：一定を超えた分が大きいほど、話しかけられたときの不快は小さくならない。"""
    lo, hi = sorted((r1, r2))
    low = _run(_scene({**c, "drives": replace(c["drives"], rest=lo)}, spoken=True))
    high = _run(_scene({**c, "drives": replace(c["drives"], rest=hi)}, spoken=True))
    assert high.pn >= low.pn - EPS


# ---- 決定 (7)：Bond ------------------------------------------------------------------------------------------


@LAWFUL
@given(CASE, U, U)
def test_more_bond_brings_more_pleasure_from_talking(c, b1, b2):
    """決定 (7)：会話をしたとき、Bond が高いほど快は小さくならない（不快と掌握は Bond で変わらない）。"""
    lo, hi = sorted((b1, b2))
    low = _run(_scene({**c, "drives": replace(c["drives"], bond=lo)}))
    high = _run(_scene({**c, "drives": replace(c["drives"], bond=hi)}))
    assert high.p >= low.p - EPS
    assert abs(high.pn - low.pn) < EPS and abs(high.dom - low.dom) < EPS


@LAWFUL
@given(CASE)
def test_zero_bond_adds_nothing(c):
    """決定 (7)：Bond が 0 なら、会話をしても Bond からは何も足さない（会話でない回と同じ快）。"""
    c = {**c, "scene": Scene(), "drives": replace(c["drives"], bond=0.0)}
    assert _run({**c, "talked": True}).p == _run({**c, "talked": False}).p


# ---- 自分から話した回は情動の表を引かない ----------------------------------------------------------------------------


@LAWFUL
@given(CASE, SCENE)
def test_a_turn_paju_started_ignores_the_drive_table(c, scene):
    """作った形：家族の言葉が無い回（自分から話した回）は会話ではないので、場面が何でも同じ感情になる。"""
    c = {**c, "talked": False}
    assert _run({**c, "scene": scene}) == _run({**c, "scene": Scene()})


# ---- 決定 (2)：期待との差は、強さは距離、向きは情動 ----------------------------------------------------------------


def _far(c: dict, surprise_closeness: float) -> dict:
    """その人の記憶があり、届いた言葉の近さだけを変えた材料。"""
    p = c["person"] or PersonView(n=300, pad=MoodPAD(), closeness=0.5, usual=0.5, spread=0.1)
    return {**c, "person": replace(p, closeness=surprise_closeness, spread=max(p.spread, 0.05))}


@LAWFUL
@given(CASE, st.floats(min_value=-1.0, max_value=1.0), st.floats(min_value=-1.0, max_value=1.0))
def test_farther_words_push_pleasure_by_seeking_and_displeasure_by_safety(c, x1, x2):
    """決定 (2)：言葉がその人のふだんから遠いほど、快は（Seeking があれば）下がらず、不快は（Safety があれば）下がらない。"""
    near, far = max(x1, x2), min(x1, x2)  # コサインが小さいほど遠い
    a = _run(_far(c, near))
    b = _run(_far(c, far))
    assert b.p >= a.p - EPS
    assert b.pn >= a.pn - EPS


@LAWFUL
@given(CASE)
def test_words_as_close_as_usual_bring_no_distance(c):
    """決定 (2)：ふだんと同じかより近い言葉には、距離の項が効かない（ふだんちょうどと、もっと近い言葉で同じ感情）。"""
    c = _far(c, 0.0)
    usual = c["person"].usual
    at = _run({**c, "person": replace(c["person"], closeness=usual)})
    closer = _run({**c, "person": replace(c["person"], closeness=min(1.0, usual + 0.3))})
    assert at == closer


@LAWFUL
@given(CASE)
def test_without_seeking_or_safety_distance_does_nothing(c):
    """決定 (2)：向きは情動で決めるので、Seeking も Safety も 0 なら、どれだけ遠くても距離からは何も動かない。"""
    c = {**c, "drives": replace(c["drives"], seeking=0.0, safety=0.0)}
    assert _run(_far(c, 1.0)) == _run(_far(c, -1.0))


# ---- 決定 (9)：自尊が低いほど動きが大きい ---------------------------------------------------------------------------


@LAWFUL
@given(CASE, U, U)
def test_lower_esteem_moves_the_feeling_more(c, e1, e2):
    """決定 (9)：ベースからの動きは、自尊が低いほど小さくならない（自尊が高いほど小さい）。"""
    lo, hi = sorted((e1, e2))
    base = turn_emotion(
        **{**c, "esteem": 1.0}, k=replace(K, esteem_gain_at_zero=1.0)
    )  # 倍率 0：ベースそのもの
    low = _run({**c, "esteem": lo})
    high = _run({**c, "esteem": hi})
    for ax in ("p", "pn", "dom"):
        b = getattr(base, ax)
        assert abs(getattr(low, ax) - b) >= abs(getattr(high, ax) - b) - EPS


# ---- 境目ちょうどと、向きが確かに動くこと（生成の「下がらない」だけでは、効かない壊れ方を見逃すので格子で確かめる） -----------


def _plain(**drives) -> dict:
    """ベースが平静で、どの軸も端に届かない材料（足し引きがそのまま見える）。"""
    return {
        "talked": True,
        "text": MoodPAD(),
        "w": None,
        "person": PersonView(n=300, pad=MoodPAD(), closeness=0.5, usual=0.5, spread=0.1),
        "scene": Scene(),
        "drives": AiDrivers(**drives),
        "esteem": 0.5,
        "arousal": 0.0,
    }


def test_high_seeking_moves_for_a_question_and_for_learning_each():
    """決定 (5)：Seeking が境より上なら、質問だけでも、新しいことを知るだけでも、快と掌握が確かに上がる。"""
    for seeking in (0.09, 0.51, 0.7, 1.0):
        c = _plain(seeking=seeking)
        plain = _run(c)
        for kw in ({"asked": True}, {"learned": True}):
            hit = _run({**c, "scene": Scene(**kw)})
            assert hit.p > plain.p and hit.dom > plain.dom, (seeking, kw)


def test_rest_just_over_the_line_brings_displeasure_and_the_line_itself_does_not():
    """決定 (6) の境目ちょうど：Rest が一定ちょうどなら話しかけられても何も変わらず、少しでも超えれば不快が確かに上がる。"""
    for rest, moves in (
        (K.rest_gate, False),
        (K.rest_gate + 0.01, True),
        (K.rest_gate + 0.2, True),
    ):
        c = _plain(rest=rest)
        spoken = _run({**c, "scene": Scene(spoken=True)})
        assert (spoken.pn > _run(c).pn) is moves, rest
    a, b = (
        _run({**_plain(rest=r), "scene": Scene(spoken=True)}).pn
        for r in (K.rest_gate + 0.01, K.rest_gate + 0.2)
    )
    assert b > a  # 超えた分が大きいほど大きい


def test_lower_esteem_moves_a_plain_turn_more():
    """決定 (9)：同じ足し引きでも、自尊が低いほど平静から確かに大きく動き、高いほど小さく動く。"""
    c = _plain(bond=0.8, seeking=0.9)
    c = {**c, "scene": Scene(asked=True)}
    calm = MoodPAD()
    moved = [abs(_run({**c, "esteem": e}).p - calm.p) for e in (0.0, 0.5, 1.0)]
    assert moved[0] > moved[1] > moved[2] > 0


def test_bond_distance_and_low_seeking_each_really_move():
    """決定 (7)・(2)・(5)：Bond が高いほど快が、遠い言葉ほど快（Seeking）と不快（Safety）が、低い Seeking で質問されると不快が
    確かに上がり掌握が下がる（「下がらない」だけでは、項を消しても通るため・見直しの指摘）。"""
    lo, hi = _run(_plain(bond=0.2)), _run(_plain(bond=0.8))
    assert hi.p > lo.p
    c = _plain(seeking=0.4, safety=0.4)
    near = _run(c)
    far = _run({**c, "person": replace(c["person"], closeness=0.2)})
    assert far.p > near.p and far.pn > near.pn
    for seeking, safety, up in (
        (0.8, 0.2, True),
        (0.2, 0.8, False),
    ):  # 掌握は Seeking と Safety の差の向き
        c = _plain(seeking=seeking, safety=safety)
        near = _run(c)
        far = _run({**c, "person": replace(c["person"], closeness=0.2)})
        assert (far.dom > near.dom) is up and (far.dom < near.dom) is not up, (seeking, safety)
    for seeking in (0.08, 0.04, 0.0):
        c = _plain(seeking=seeking)
        asked = _run({**c, "scene": Scene(asked=True)})
        assert asked.pn > _run(c).pn and asked.dom < _run(c).dom, seeking


def _bond_pleasure(bond: float) -> float:
    """Bond だけを変えたときに、会話で足す快（Bond 0 の回との差）。"""
    c = {**_plain(bond=bond), "person": None}
    return _run(c).p - _run({**c, "drives": AiDrivers(bond=0.0)}).p


def test_bond_rises_like_an_s_curve():
    """決定 (7)（2026-12-21 本人「堺ではなくでロジスティクス写像的な動きにしてほしい」）：Bond の快は S 字に立ち上がる。低いうちは
    ほとんど足さず、中心（0.5）でちょうど半分、高いと上限近くまで足す。境のように段で跳ばず、比例のようにまっすぐでもない。"""
    full = _bond_pleasure(1.0)
    assert full > 0
    assert _bond_pleasure(0.2) < 0.1 * full  # 低いうちはほとんど足さない（比例なら 0.2）
    assert abs(_bond_pleasure(0.5) - 0.5 * full) < 1e-9  # 中心でちょうど半分
    assert _bond_pleasure(0.8) > 0.9 * full  # 高いと上限近く（比例なら 0.8）
    steps = [_bond_pleasure(b / 20) for b in range(21)]
    assert all(b > a for a, b in zip(steps, steps[1:]))  # どこでも少しずつ増える（段で跳ばない）
    assert (
        max(b - a for a, b in zip(steps, steps[1:])) < 0.2 * full
    )  # 0.05 刻みで上限の 2 割より大きく跳ばない
