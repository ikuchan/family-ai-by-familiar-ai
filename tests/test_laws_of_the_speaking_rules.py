"""話していいかの決まりが、設計文書の約束を守るか（出-eo 第 15 段・`設計方針_守るべき振る舞いの検証` §4.18）。

law は `設計方針_話していいかの決まり` の §2.1（情動の溜まり方）と §2.3a（名前で起きる基準）の文から起こす。境目ちょうどの
扱い（「以下」「以上」のちょうど、片方の値だけが無い声）は、コードの動きを読んで先に同じ文書に書いた。

本物の名前で起こす判定（`wake_strictness.admits`・`is_name_repeat`）と、本物の入口の段の選び分け
（`InformationProcessing._wake_admits`・`_voice_unknown`）と、本物の溜まり方（`drive_dynamics.accumulate`）と静穏時間の
差し替え（`tonic.effective_drive_cfg`）に、生成した声と気分と時刻を流す。期待は文書の文から書いた模型で出し、コードの
関数で出さない。名前は作り名である。

範囲の外：§2.3 の窓と名前の聞き分け（第 4 段・第 7 段）、§2.2 の話者（第 13 段・第 14 段）、名前だけの声で BOND を
押し上げることと窓を開けること（`tests/test_a_bare_name_opens_quietly.py`）、話しかけるのが BOND と ESTEEM の発火だけで
あること（`tests/test_affect_speaks_only_for_bond_and_esteem.py`）、§2.5 の黙る、§2.6 の独り言。
"""

from __future__ import annotations

import types
from datetime import datetime
from types import SimpleNamespace

from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from familiar_agent.config import AgentConfig, DriveConfig, RecognitionConfig, STTConfig
from familiar_agent.core import drive_dynamics as dd
from familiar_agent.core import wake_strictness as ws
from familiar_agent.core.solitude import Solitude
from familiar_agent.drive_register import AiDrivers
from familiar_agent.loop.event_loop import InformationProcessing
from familiar_agent.loop.tonic import effective_drive_cfg
from familiar_agent.mood_register import MoodPAD

LAWFUL = settings(
    max_examples=300,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)

#: 作り名の呼び名（3 字なので 1 字違いを許す）。
NAMES = ["パスタ", "カキク"]
#: 1 字違いの形（1 字を置き換える）。ゆるい読みでどの呼び名とも同じにならない字を選ぶ。
NEAR = {"パスタ": ["パスミ", "ミスタ"], "カキク": ["カミク", "カキモ"]}

#: 文書 §2.3a の値。
DOC_NAME = {
    False: (0.10, -0.65),
    True: (0.05, -0.60),
}  # 段 → 名前だけの（無音らしさの上限, 確かさの下限）
DOC_WORDS_STRICT = (0.30, -0.90)  # 名前＋言葉・厳しい段
DOC_KNOWN = 0.35  # 誰の声か分かる点数（どれかの家族にこれ以上で当たる）

#: 文書 §2.1 の値。
DOC_FADE = 3.0  # 誰も居ないあいだ、BOND と ESTEEM は溜まる速さの 1/3 で減る
DOC_QUIET_MULT = 0.083  # 静穏時間（23〜7 時）に溜まる速さに掛ける倍率
DOC_QUIET_REST = 3.0  # 静穏時間に REST へ掛ける倍率（逆に募らせる）

#: 値の格子。文書の境目ちょうど（0.05・0.10・0.30・-0.60・-0.65・-0.90）と、その前後を含める。
NO_SPEECH = [0.0, 0.04, 0.05, 0.06, 0.10, 0.11, 0.29, 0.30, 0.31, 0.6]
LOGPROB = [-0.2, -0.59, -0.60, -0.61, -0.65, -0.66, -0.89, -0.90, -0.91, -1.5]

#: 名前のあとの伸ばす音と句読点（名前だけのうち）。
TAILS = ["", "ー", "う", "、", "！", "。", "ーー"]
#: 名前のあとに続く言葉（伸ばす音で始まらない）。
WORDS = ["いま何時？", "電気つけて", "、3 分はかって", " おはよう"]
#: 文頭に置いてよい空白と記号。
HEADS = ["", " ", "、"]


@st.composite
def voices(draw):
    """名前の形（そのまま／1 字違い／無し）と、名前だけか名前＋言葉かを作る。期待に使う形も返す。"""
    name = draw(st.sampled_from(NAMES))
    shape = draw(st.sampled_from(["exact", "near", "none"]))
    if shape == "exact":
        said = name
    elif shape == "near":
        said = draw(st.sampled_from(NEAR[name]))
    else:
        said = draw(st.sampled_from(["ねえ", "おーい", "テレビ"]))
    only = draw(st.booleans())
    text = draw(st.sampled_from(HEADS)) + said + draw(st.sampled_from(TAILS))
    if not only:
        text += draw(st.sampled_from(WORDS))
    measured = draw(st.sampled_from(["both", "none", "ns_only", "lp_only"]))
    ns = draw(st.sampled_from(NO_SPEECH)) if measured in ("both", "ns_only") else None
    lp = draw(st.sampled_from(LOGPROB)) if measured in ("both", "lp_only") else None
    return SimpleNamespace(text=text, shape=shape, only=only, ns=ns, lp=lp)


def _reaches_the_door(v) -> bool:
    """名前で起こす判定に届く声か。1 字違いの名前だけの声は、入口がその前に仮の呼びかけとして預ける（§2.3 v0.29）。"""
    return not (v.shape == "near" and v.only)


def expected(v, *, strict: bool, near_ok: bool) -> bool:
    """文書 §2.3a の文から書いた、名前で窓を開けるかの模型。"""
    if v.shape == "none":
        return False  # 名前が無い
    if v.shape == "near" and not near_ok:
        return False  # 1 字違いでだけ当たる名前は、Jev が宛てと答えたときだけ
    if v.ns is None or v.lp is None:
        return True  # 確かさが無い入力は確かさを見ずに通す（片方だけの声も測れていないとみる）
    if v.only:
        ns_max, lp_min = DOC_NAME[strict]
        return v.ns <= ns_max and v.lp >= lp_min  # 「以下」「以上」なのでちょうどは受ける
    if not strict:
        return True  # 名前＋言葉は、ふだんは確かさを見ない
    return v.ns <= DOC_WORDS_STRICT[0] and v.lp >= DOC_WORDS_STRICT[1]


def test_the_document_values_are_the_defaults():
    """文書の値が設定の既定と同じ（違えば、下の law は別の値を見ている）。"""
    cfg = STTConfig()
    got = {
        False: (cfg.wake_name_no_speech, cfg.wake_name_logprob),
        True: (cfg.wake_strict_name_no_speech, cfg.wake_strict_name_logprob),
    }
    assert got == DOC_NAME
    assert (cfg.wake_strict_no_speech, cfg.wake_strict_logprob) == DOC_WORDS_STRICT
    known = RecognitionConfig().voice_switch_threshold
    assert known == DOC_KNOWN
    drive = DriveConfig()
    assert (dd.SOCIAL_FADE, drive.mult_quiet, drive.mult_quiet_rest) == (
        DOC_FADE,
        DOC_QUIET_MULT,
        DOC_QUIET_REST,
    )
    assert (AgentConfig().quiet_hours_start, AgentConfig().quiet_hours_end) == (23, 7)


@LAWFUL
@given(v=voices(), strict=st.booleans(), near_ok=st.booleans())
def test_the_wake_admits_by_the_documented_rule(v, strict, near_ok):
    """名前で窓を開けるかは、文書の模型と同じ（名前の形・名前だけか・段・値の境目ちょうど・測れていない声）。"""
    assume(_reaches_the_door(v))
    got, why = ws.admits(
        v.text, NAMES, strict=strict, no_speech=v.ns, logprob=v.lp, cfg=STTConfig(), near_ok=near_ok
    )
    want = expected(v, strict=strict, near_ok=near_ok)
    assert got is want, (v.text, v.shape, v.only, v.ns, v.lp, strict, near_ok, why)
    assert (why == "") is got  # 捨てたときだけ理由がある


NAME_SHAPE = st.sampled_from(["exact", "near0", "near1"])


def _said(name: str, shape: str) -> str:
    return name if shape == "exact" else NEAR[name][int(shape[-1])]


@LAWFUL
@given(
    head=st.sampled_from(HEADS),
    first=st.tuples(st.sampled_from(NAMES), NAME_SHAPE),
    rest=st.lists(
        st.tuples(
            st.sampled_from(["", "、", " ", "ー、", "！", "。"]), st.sampled_from(NAMES), NAME_SHAPE
        ),
        min_size=1,
        max_size=3,
    ),
    tail=st.sampled_from(TAILS),
    words=st.sampled_from(["", "いま何時？", "、いま何時？"]),
)
def test_a_repeated_name_is_a_repeat_only_without_words(head, first, rest, tail, words):
    """名前だけを 2 回以上繰り返した声は繰り返し（呼び名が混ざっても、1 字違いが混ざっても）。言葉が続けば繰り返しではない。

    1 字違いは、区切りで分けたかたまりの頭でだけ直す（§2.3a）。区切りの無いところに続く 1 字違いは直らないので、繰り返しにならない。
    """
    text = head + _said(*first)
    fixable = True
    for sep, name, shape in rest:
        text += sep + _said(name, shape)
        if shape != "exact" and sep == "":
            fixable = False  # かたまりの頭でない 1 字違い
    text += tail + words
    assert ws.is_name_repeat(text, NAMES) is (words == "" and fixable), text


@LAWFUL
@given(v=voices(), name=st.sampled_from(NAMES))
def test_a_single_name_is_not_a_repeat(v, name):
    """名前が 1 つの声（名前だけでも、名前＋言葉でも）は繰り返しではない。"""
    del v
    for tail in TAILS:
        assert ws.is_name_repeat(name + tail, NAMES) is False
        for w in WORDS:
            assert ws.is_name_repeat(name + tail + w, NAMES) is False


def _door(*, present: bool, scores):
    """本物の入口の段の選び分け（`_wake_admits`・`_voice_unknown`）を、偽の体と声の点数で動かす。"""
    agent = SimpleNamespace(
        config=SimpleNamespace(stt=STTConfig(), recognition=RecognitionConfig()),
        _someone_here=lambda: present,
    )
    door = SimpleNamespace(_agent=agent, _last_seen_note=lambda: "")

    def _scores(voice):
        if voice is None:
            return {
                "p-yumeko": 0.9
            }  # 声の特徴が無いのに点数を読みに来たら、分かる声として答える（分岐が無いと試験が赤になる）
        if isinstance(scores, Exception):
            raise scores
        return scores

    door._voice_scores = _scores
    door._voice_unknown = types.MethodType(InformationProcessing._voice_unknown, door)
    return door


VOICE_SCORES = st.one_of(
    st.just(None),  # 声の特徴が無い
    st.just(RuntimeError("読めない")),
    st.dictionaries(
        st.sampled_from(["p-yumeko", "p-kakiku"]),
        st.sampled_from([0.0, 0.2, 0.34, 0.35, 0.36, 0.8]),
        max_size=2,
    ),
)


@LAWFUL
@given(v=voices(), present=st.booleans(), scores=VOICE_SCORES, near_ok=st.booleans())
def test_strict_is_only_for_a_voice_nobody_is_known_by(v, present, scores, near_ok):
    """厳しい段になるのは誰の声か分からないときだけで、居るかどうかは段を変えない（知-bg ア）。

    誰の声か分かる＝声の特徴があり、どれかの家族に 0.35 以上で当たる。点数を読めなければ分からないとみる。
    """
    assume(_reaches_the_door(v))
    voice = None if scores is None else object()
    known = isinstance(scores, dict) and any(s >= DOC_KNOWN for s in scores.values())
    trigger = SimpleNamespace(query=v.text, no_speech=v.ns, logprob=v.lp, voice=voice)
    got = InformationProcessing._wake_admits(
        _door(present=present, scores=scores), trigger, NAMES, near_ok=near_ok
    )
    assert got is expected(v, strict=not known, near_ok=near_ok)


AXES = ("seeking", "rest", "bond", "safety", "esteem")
SOCIAL = ("bond", "esteem")
LONELY = ("seeking", "safety", "bond")  # ひとりのときの間延びを持つ軸（§2.1 の境目の扱い）
LEVEL = st.sampled_from([0.0, 0.001, 0.3, 0.5, 0.9, 0.998, 1.0])
PAD = st.sampled_from([0.05, 0.1, 0.3, 0.5, 0.7, 0.95])


@st.composite
def drive_states(draw):
    drives = AiDrivers(**{a: draw(LEVEL) for a in AXES})
    mood = MoodPAD(p=draw(PAD), pn=draw(PAD), a=draw(PAD), dom=draw(PAD))
    dt = draw(st.sampled_from([0.5, 5.0, 30.0, 300.0]))
    hour = draw(st.integers(0, 23))
    lonely = Solitude(**{a: draw(st.integers(0, 3)) for a in LONELY})
    minute = draw(st.sampled_from([0, 30, 59]))  # ちょうど 23:00 と 7:00 を含める
    return drives, mood, dt, (hour, minute), lonely


def _cfg_at(at) -> DriveConfig:
    hour, minute = at
    return effective_drive_cfg(DriveConfig(), datetime(2026, 12, 12, hour, minute))


@LAWFUL
@given(state=drive_states())
def test_bond_and_esteem_grow_only_while_someone_is_here(state):
    """BOND と ESTEEM は、居るあいだだけ溜まり、誰も居なければ溜まる速さの 1/3 の速さで減る。ほかの 3 軸は居るかに関わらない。"""
    drives, mood, dt, hour, lonely = state
    cfg = _cfg_at(hour)
    here = dd.accumulate(drives, mood, dt=dt, cfg=cfg, solitude=lonely, occupied=True)
    gone = dd.accumulate(drives, mood, dt=dt, cfg=cfg, solitude=lonely, occupied=False)
    for axis in AXES:
        before, h, g = getattr(drives, axis), getattr(here, axis), getattr(gone, axis)
        assert 0.0 <= h <= 1.0 and 0.0 <= g <= 1.0
        if axis not in SOCIAL:
            assert h == g, axis
            continue
        assert h >= before and g <= before, (axis, before, h, g)
        if before < 1.0:
            assert h > before, (axis, before, h)  # 居れば溜まる（気分の変調はいつも正）
        if before > 0.0:
            assert g < before, (axis, before, g)  # 居なければ減る
        grow = h - before
        if 0.0 < before + grow < 1.0 and before - grow / DOC_FADE > 0.0:  # 端で切られていない
            assert abs((before - g) - grow / DOC_FADE) < 1e-12, (axis, before, h, g)


@LAWFUL
@given(state=drive_states())
def test_quiet_hours_slow_the_drives_and_raise_rest(state):
    """静穏時間（23 時ちょうどから 7 時ちょうどの前まで）は、居ても BOND と ESTEEM の溜まる速さを 0.083 倍にする。

    SEEKING と SAFETY も 0.083 倍、REST は逆に 3 倍にする（§2.1 の境目の扱い）。
    """
    _, mood, dt, at, _ = state
    start = AiDrivers()  # 0 から溜めれば下の端で切られない。上の端（1）に届いた軸は比べない
    day = dd.accumulate(start, mood, dt=dt, cfg=_cfg_at((12, 0)), occupied=True)
    now = dd.accumulate(start, mood, dt=dt, cfg=_cfg_at(at), occupied=True)
    quiet = at[0] >= 23 or at[0] < 7
    for axis in AXES:
        d, n = getattr(day, axis), getattr(now, axis)
        mult = DOC_QUIET_REST if axis == "rest" else DOC_QUIET_MULT
        want = d * mult if quiet else d
        if d >= 1.0 or want >= 1.0:
            continue
        assert abs(n - want) < 1e-12, (axis, at, d, n)


@LAWFUL
@given(state=drive_states(), occupied=st.booleans())
def test_loneliness_slows_seeking_safety_and_bond_only(state, occupied):
    """ひとりのときの間延びは、SEEKING・SAFETY・BOND の溜まる速さ（居ないときは減る速さ）を 2^(−n) 倍にし、REST と ESTEEM は変えない（§2.1 の境目の扱い）。"""
    _, mood, dt, at, lonely = state
    start = AiDrivers(
        **{a: 0.5 for a in AXES}
    )  # 真ん中から動かせば、増えても減っても端で切られにくい
    cfg = _cfg_at(at)
    base = dd.accumulate(start, mood, dt=dt, cfg=cfg, occupied=occupied)
    slow = dd.accumulate(start, mood, dt=dt, cfg=cfg, solitude=lonely, occupied=occupied)
    for axis in AXES:
        b, s_ = getattr(base, axis) - 0.5, getattr(slow, axis) - 0.5
        if not (0.0 < getattr(base, axis) < 1.0):
            continue
        factor = 0.5 ** getattr(lonely, axis) if axis in LONELY else 1.0
        assert abs(s_ - b * factor) < 1e-12, (axis, getattr(lonely, axis, 0), b, s_)


def test_the_boundaries_hold_on_the_whole_grid():
    """境目ちょうどの値と、居るかと声の点数の組み合わせを、生成に任せずに格子の全部で確かめる。

    生成では、境目ちょうど（0.10・-0.65・0.30・点数 0.35）と、居ないが声は分かる組み合わせが 300 例に出ないことがある。
    """
    for only, text in ((True, "パスター"), (False, "パスタ、いま何時？")):
        for ns in NO_SPEECH:
            for lp in LOGPROB:
                v = SimpleNamespace(text=text, shape="exact", only=only, ns=ns, lp=lp)
                for strict in (False, True):
                    got = ws.admits(
                        text, NAMES, strict=strict, no_speech=ns, logprob=lp, cfg=STTConfig()
                    )[0]
                    assert got is expected(v, strict=strict, near_ok=False), (only, ns, lp, strict)
                for present in (False, True):
                    for scores, known in (
                        (None, False),
                        ({"p-yumeko": 0.34}, False),
                        ({"p-yumeko": DOC_KNOWN}, True),
                        (RuntimeError("読めない"), False),
                    ):
                        trigger = SimpleNamespace(
                            query=text,
                            no_speech=ns,
                            logprob=lp,
                            voice=None if scores is None else object(),
                        )
                        got = InformationProcessing._wake_admits(
                            _door(present=present, scores=scores), trigger, NAMES
                        )
                        want = expected(v, strict=not known, near_ok=False)
                        assert got is want, (only, ns, lp, present, scores)
