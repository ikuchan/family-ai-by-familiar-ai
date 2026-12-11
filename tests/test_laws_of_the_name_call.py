"""名前で呼ばれたかの判定が、設計文書の約束を守るか（出-eo 第 7 段・`設計方針_守るべき振る舞いの検証` §4）。

law は `設計方針_話していいかの決まり` §2.3（ウェイクワードと窓）の文から起こす。名前は作り名（カタカナ 2〜4 字）で、
文の頭に置く言葉・区切り・続く言葉を生成し、`heard_name`（呼ばれたか）・`from_name`（区切りの直後の名前から後ろ）・
`fix_name`（文頭の聞き違いを直す）に流す。破れたら Hypothesis が最短の文に縮める。
"""

from __future__ import annotations

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from familiar_agent.core.wake_window import _head_at, fix_name, from_name, heard_name

LAWFUL = settings(
    max_examples=300,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)

#: 名前に使う字（カタカナ）。下の呼びかけの字とは、ゆるい読み（濁点・かなの種類を落とす）でも重ならない。
NAME_CHARS = "カキクケコタチツテトマミムメモラリルレロヤユ"
#: 濁点と小書きの付く字（聞き違えやすい「パジュ」→「バジュ」「パジユ」の類）。ゆるい読みでは同じで、呼び方では違う。
MARKED = {c: chr(ord(c) + 1) for c in "カキクケコタチツテト"} | {"ヤ": "ャ", "ユ": "ュ"}
#: 名前より前に置く呼びかけの字（ねえ・あのさ の類）。
CALL_CHARS = "ねえあのさよなわ"
#: 文頭で飛ばす空白と記号。
LEAD_CHARS = " 　、。！？「…"
#: 文の区切り（文書：「。？！?!.」と空白）。「、」は区切りにしない。
BREAKS = "。？！?!."

NAME = st.text(alphabet=NAME_CHARS, min_size=2, max_size=4)
LONG_NAME = st.text(alphabet=NAME_CHARS, min_size=3, max_size=4)
LEAD = st.text(alphabet=LEAD_CHARS, max_size=3)
CALL = st.text(alphabet=CALL_CHARS, min_size=2, max_size=4)
#: 名前のあとに続く言葉（区切りも長音も入れない）。
TAIL = st.text(alphabet=NAME_CHARS + CALL_CHARS, max_size=6)


def _hira(ch: str) -> str:
    return chr(ord(ch) - 0x60)


@st.composite
def variant(draw, name: str) -> str:
    """呼び方の違いだけ：字ごとにカタカナかひらがなか、後ろに長音を付けるか。"""
    out = []
    for ch in name:
        out.append(_hira(ch) if draw(st.booleans()) else ch)
        if draw(st.booleans()):
            out.append("ー")
    return "".join(out)


@st.composite
def misheard(draw, name: str) -> "tuple[str, str]":
    """文頭の 1 字違い：置き換え・濁点や小書きの違い・抜け・足しのどれか。返りは（種類, 聞こえた形）。"""
    kind = draw(st.sampled_from(["sub", "mark", "drop", "add"]))
    i = draw(st.integers(0, len(name) - 1))
    if kind == "mark":
        marked = [j for j, c in enumerate(name) if c in MARKED]
        if marked:
            j = draw(st.sampled_from(marked))
            return kind, name[:j] + MARKED[name[j]] + name[j + 1 :]
        kind = "sub"
    if kind == "sub":
        other = draw(st.sampled_from([c for c in NAME_CHARS if c != name[i]]))
        return kind, name[:i] + other + name[i + 1 :]
    if kind == "drop":
        return kind, name[:i] + name[i + 1 :]
    extra = draw(st.sampled_from(NAME_CHARS))
    return kind, name[:i] + extra + name[i:]


@st.composite
def any_text(draw, name: str) -> str:
    """名前・その崩れ・呼びかけ・区切り・空白・長音を混ぜた文。"""
    pieces = st.one_of(
        st.just(name),
        variant(name),
        misheard(name).map(lambda km: km[1]),
        st.text(alphabet=NAME_CHARS + CALL_CHARS, min_size=1, max_size=3),
        st.sampled_from(list(BREAKS + "、 　ー")),
    )
    return "".join(draw(st.lists(pieces, max_size=8)))


@LAWFUL
@given(st.text(max_size=12))
def test_with_no_name_nothing_is_heard(text) -> None:
    """`ME.md` に名前が設定されていなければ、声は何も聞かない。"""
    assert heard_name(text, []) is False
    assert from_name(text, []) == text
    assert fix_name(text, []) == (text, text)


@LAWFUL
@given(st.data(), NAME, LEAD, TAIL)
def test_a_name_at_the_head_is_heard_and_left_as_is(data, name, lead, tail) -> None:
    """文頭の名前は聞く。文頭の空白と記号は飛ばす。長音とかなの違いだけは呼び方の違いで、直さない。"""
    said = data.draw(variant(name))
    text = lead + said + tail
    assert heard_name(text, [name]) is True
    assert from_name(text, [name]) == text
    assert fix_name(text, [name]) == (text, text)


@LAWFUL
@given(st.data(), NAME, CALL, TAIL)
def test_a_call_word_before_the_name_is_not_skipped(data, name, call, tail) -> None:
    """呼びかけの言葉（ねえ・あのさ）は飛ばさない。「、」は区切りにしないので「ねえ、パジュ」も開かない。"""
    comma = data.draw(st.sampled_from(["", "、"]))
    text = call + comma + data.draw(variant(name)) + tail
    assert heard_name(text, [name]) is False
    assert from_name(text, [name]) == text
    assert fix_name(text, [name]) == (text, text)


@LAWFUL
@given(st.data(), NAME, CALL, TAIL)
def test_a_name_right_after_a_break_is_heard_from_the_name_on(data, name, call, tail) -> None:
    """文の区切り（「。？！?!.」と空白）の直後の名前も呼ばれたとみなし、名前から後ろだけを受ける。名前より前は落とす。"""
    gap = data.draw(st.text(alphabet=BREAKS, min_size=0, max_size=2)) + data.draw(
        st.text(alphabet=" 　", max_size=2)
    )
    if not gap:
        gap = data.draw(st.sampled_from(list(BREAKS + " ")))
    said = data.draw(variant(name))
    got = from_name(call + gap + said + tail, [name])
    assert got == said + tail
    assert heard_name(got, [name]) is True


@LAWFUL
@given(st.data(), LONG_NAME, LEAD, TAIL)
def test_one_wrong_sound_at_the_head_is_heard_and_fixed(data, name, lead, tail) -> None:
    """3 字以上の名前は、文頭で 1 字違い（置き換え・抜け・足し）まで聞く。聞き違えた部分だけを名前に直し、画面には
    聞こえたままの形に名前を括弧で添える。"""
    kind, said = data.draw(misheard(name))
    #: 名前の後ろの長音（「バジュー」）。文書には無く、コードの注釈「名前の後ろの長音まで聞き違いに含める」から起こした。
    said += "ー" * data.draw(st.integers(0, 2))
    text = lead + said + tail
    assert heard_name(text, [name]) is True
    fixed, shown = fix_name(text, [name])
    # 置き換えは長さが変わらないので、聞き違えた部分（後ろの長音まで）がそのまま名前に入れ替わる。抜けと足しは、続く言葉の
    # 1 字を名前の 1 字違いとも読めるので（「カク」＋「クテ」は「カクク」の置き換えとも読める）、続く言葉が無いときの抜けだけを見る。
    if kind in ("sub", "mark") or (kind == "drop" and not tail):
        assert fixed == lead + name + tail
        assert shown == lead + said + f"（{name}）" + tail


@LAWFUL
@given(st.data(), NAME, LEAD, TAIL)
def test_a_short_name_must_be_said_whole(data, name, lead, tail) -> None:
    """2 字の名前は 1 字違いを許さない（何にでも当たるため）。3 字以上だけが 1 字違いまで。"""
    short = name[:2]
    i = data.draw(st.integers(0, 1))
    other = data.draw(st.sampled_from([c for c in NAME_CHARS if c != short[i]]))
    said = short[:i] + other + short[i + 1 :]
    text = lead + said + tail
    if text[len(lead) :].startswith(
        short
    ):  # 続く言葉が名前を作った場合は、名前そのものが文頭にある
        return
    assert heard_name(text, [short]) is False


@LAWFUL
@given(st.data(), NAME)
def test_from_name_only_ever_drops_the_front(data, name) -> None:
    """区切りの直後の名前から後ろを返すか、そのまま返す。返したものは呼ばれた文で、もう一度通しても変わらない。"""
    text = data.draw(any_text(name))
    got = from_name(text, [name])
    assert text.endswith(got)
    if heard_name(text, [name]):
        assert got == text
    if got != text:
        assert heard_name(got, [name]) is True
        before = text[: len(text) - len(got)]
        assert before[-1] in BREAKS or before[-1].isspace()
    assert from_name(got, [name]) == got


@LAWFUL
@given(st.data(), LONG_NAME)
def test_fix_name_only_touches_the_misheard_head(data, name) -> None:
    """直すのは文頭の聞き違えた部分だけ。名前が文頭に無ければ何も変えない。画面の文から括弧を外せば聞こえたまま。
    直した文は名前で始まり、もう一度直しても変わらない。"""
    text = data.draw(any_text(name))
    fixed, shown = fix_name(text, [name])
    if not heard_name(text, [name]):
        assert (fixed, shown) == (text, text)
        return
    assert shown.replace(f"（{name}）", "", 1) == text
    if fixed != text:
        assert fixed[_head_at(fixed) :].startswith(name)
        assert text[: _head_at(text)] == fixed[: _head_at(fixed)]
        assert heard_name(fixed, [name]) is True
        assert fix_name(fixed, [name]) == (fixed, fixed)
    else:
        assert shown == text


@LAWFUL
@given(st.data(), LONG_NAME, LEAD, st.text(alphabet=CALL_CHARS, max_size=4))
def test_any_of_my_names_said_as_is_is_not_fixed(data, name, lead, tail) -> None:
    """呼び名が幾つあっても（`ME.md` の名前と呼び方）、どれかをそのまま（長音とかなの違いだけで）言った文は直さない。
    直すのは聞き違えた部分だけで、正しく言った 2 つ目の呼び名を 1 つ目の呼び名に取り替えない。呼び名どうしは 1 字違いに
    することが多い（文書の「パジュ」と「アジュ」）ので、同じ長さで 1 字違いの呼び名を組にする。続く言葉は名前の字と重ならない
    字にする（「カカカ」＋「カ」は、長い呼び名「キカカカ」の 1 字違いとも読め、長いほうに直すのは正しい）。"""
    kind, other = data.draw(misheard(name))
    if kind not in ("sub", "mark"):
        return  # 長さの違う呼び名どうしは、長いほうの 1 字違いとも読めるので、長いほうに直してよい
    names = data.draw(st.permutations([name, other]))
    said = data.draw(variant(data.draw(st.sampled_from(names))))
    text = lead + said + tail
    assert heard_name(text, names) is True
    assert fix_name(text, names) == (text, text)


@LAWFUL
@given(st.data(), LONG_NAME, TAIL)
def test_one_call_sound_before_a_long_name_counts_as_one_wrong_sound(data, name, tail) -> None:
    """呼びかけの言葉は飛ばさないが、3 字以上の名前の前の 1 字だけは、文頭の 1 字の足し（1 字違い）として聞く。2 字以上の
    呼びかけ（ねえ・あのさ）は聞かない（上の law）。"""
    text = data.draw(st.sampled_from(CALL_CHARS)) + name + tail
    assert heard_name(text, [name]) is True


@LAWFUL
@given(st.data(), LONG_NAME, LEAD, TAIL)
def test_a_later_name_only_ever_keeps_the_text_as_said(data, name, lead, tail) -> None:
    """呼び名を後ろに足しても、前の呼び名への直し方は変わらない。変わるのは、足した呼び名をそのまま言っていて直さなくなる
    ときだけ（聞き違いの直しを、足した呼び名の途中で切って音を残したりしない）。"""
    other = data.draw(st.one_of(misheard(name).map(lambda km: km[1]), LONG_NAME))
    if len(other) < 3 or other == name:
        return
    said = data.draw(st.one_of(misheard(name).map(lambda km: km[1]), variant(other)))
    text = lead + said + tail
    alone = fix_name(text, [name])
    both = fix_name(text, [name, other])
    if both != alone:
        assert both == (text, text)
        assert text[len(lead) :].replace("ー", "").startswith(other) or _hira_all(
            text[len(lead) :].replace("ー", "")
        ).startswith(_hira_all(other))


def _hira_all(s: str) -> str:
    return "".join(_hira(c) if "ァ" <= c <= "ヶ" else c for c in s)


@LAWFUL
@given(st.data(), LONG_NAME, LEAD, st.text(alphabet=CALL_CHARS, max_size=4))
def test_a_short_name_inside_a_long_misheard_name_does_not_stop_the_fix(
    data, short, lead, tail
) -> None:
    """長い呼び名の頭が短い呼び名になっている組（「パジュちゃん」と「パジュ」の類）で、長い呼び名の最後の 1 字を聞き違えたら、
    長い呼び名に直す（いままでどおり）。短い呼び名をそのまま言ったとは読まない。"""
    last = data.draw(st.sampled_from(NAME_CHARS))
    long = short + last
    wrong = data.draw(st.sampled_from([c for c in NAME_CHARS if c != last]))
    text = lead + short + wrong + tail
    assert fix_name(text, [long, short]) == (
        lead + long + tail,
        lead + short + wrong + f"（{long}）" + tail,
    )
