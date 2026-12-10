"""調停の約束の見張りが、設計文書の約束を守るか（出-eo・`設計方針_守るべき振る舞いの検証` §4）。

law は `設計方針_判定の段` の「約束した軽い返事は捨てて主LLM へ回す」（出-dl）の文だけから起こす。はいの確率、調べもの中か、
Jev が答えたかを生成して、調停の答え（軽く返すか、主LLM へ回すか）を当てる。例で押さえる試験は
`test_a_promising_light_reply_goes_to_main.py` にある。
"""

from __future__ import annotations

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from familiar_agent.backends.jev import JevAnswer
from tests.test_a_promising_light_reply_goes_to_main import (
    PROMISE,
    _asked_promise,
    _decide,
    _fails_on_the_promise,
    _jev_says,
)

LAWFUL = settings(
    max_examples=200,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)
#: 設計文書の境目（`AgentConfig.arbiter_promise_min`）。
EDGE = 0.6
#: はいの確率。境目ちょうどと、そのすぐ下も選ぶ（`>=` を `>` にした変異が、浮動小数だけでは生き残った）。
PROBS = st.one_of(st.sampled_from([EDGE, 0.59, 0.0, 1.0]), st.floats(0.0, 1.0))
#: Jev の答え方：答えた・欄が無い・失敗を返した・例外を出した。
ANSWERS = st.sampled_from(["answered", "no_field", "failed", "raised"])


def _jev(p: float, how: str):
    if how == "answered":
        return _jev_says(p)
    if how == "no_field":
        return _jev_says(None)
    if how == "failed":
        return _fails_on_the_promise(JevAnswer(ok=False, error="HTTP 500"))
    return _fails_on_the_promise(TimeoutError())


@LAWFUL
@given(p=PROBS, how=ANSWERS, searching=st.booleans())
def test_the_promise_guard_keeps_its_laws(p: float, how: str, searching: bool) -> None:
    """law：(1) 調べもの中は約束を聞かず、書いた文を言う。(2) 聞いて答えが無ければ（欄が無い・失敗・例外）、書いた文を言う。
    (3) 聞いて答えがあれば、はいの確率が境目以上のときだけ文を捨てて主LLM へ回し、境目未満なら書いた文を言う。"""
    jev = _jev(p, how)
    d = _decide(jev, search_in_flight=searching)
    if searching:
        assert not _asked_promise(jev)
        assert (d.branch, d.text) == ("light", PROMISE)
        return
    assert _asked_promise(jev)
    if how != "answered" or p < EDGE:
        assert (d.branch, d.text) == ("light", PROMISE)
    else:
        assert d.branch == "full" and not d.text
