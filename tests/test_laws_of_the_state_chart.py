"""パジュの状態図が、設計文書の縛りを守るか（出-eo・`設計方針_守るべき振る舞いの検証`）。

守るべき振る舞い（law）は `設計方針_パジュの状態` の文だけから起こし、状態図のコードからは起こさない（コードから起こすと、
突き合わせても循環してずれが出ない）。事象の列を生成して本物の状態図に流し、1 つ送るたびに law を確かめる。破れたら
Hypothesis が最短の列に縮める。事象の送り方（環境の模型）も設計文書から取る（§4「頭の事象は求めの答えのときだけ送る」、
決定ジ「求めは 1 つずつ」）。

law を緑に合わせて曲げない。破れたら、文書とコードの食い違いとして記録する（設計方針 §4）。
"""

from __future__ import annotations

import asyncio
import logging

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from familiar_agent.loop.paju_state import PajuState

EVENTS = sorted({e.id for e in PajuState().events})
#: 頭と耳の law に効く事象。ほかの領域の事象に埋もれないよう、半分はここから引く（見直しの指摘）。
HEAD_EAR = [
    "request_opened",
    "quiet_request_opened",
    "speech_began",
    "speech_ended",
    "request_closed",
    "limit_reached",
    "sleep_began",
    "woke",
    "decide_began",
]
STEPS = st.one_of(st.sampled_from(HEAD_EAR), st.sampled_from(EVENTS))
HEADS = ("idle", "thinking", "answering", "sleeping")
#: 回帰テストでは同じ列を毎回試す（揺れない）。広く探すのは一度きりの試し（設計方針 §5）。
LAWFUL = settings(
    max_examples=300,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)


def _head(ids: "set[str]") -> str:
    return next(h for h in HEADS if h in ids)


def _ids(sm: PajuState) -> "set[str]":
    return {s.id for s in sm.configuration}


def _producible(event: str, head: str) -> bool:
    """送り手が送りうるか（設計文書の決まり）。送らない事象は列から外す。"""
    if event == "speech_began":
        # §4：頭の事象は求めの答えのときだけ送る（考えているときだけ言い始める）
        return head == "thinking"
    if event == "speech_ended":
        return head == "answering"  # 言い始めた声の言い終わりだけ
    if event in ("request_opened", "quiet_request_opened"):
        # 決定ジ：求めは 1 つずつ（話しかけない求めは打ち切ってから開く）。寝ているあいだにも送るのは、状態図が寝ている
        # あいだの求めを退けるかを確かめるため（送り手は寝ているあいだ送らない・§4 の 3 行目の縛りを状態図でも見る）。
        return head in ("idle", "sleeping")
    if event == "limit_reached":
        return head == "thinking"  # §3.4：上限は考えているあいだだけ数える
    return True


def _broken_regions(sm: PajuState, ids: "set[str]") -> "list[str]":
    """決定ア：領域は、同時にどれか 1 つの状態だけを取る。並行の領域は、子の領域がみな動いている。"""
    bad = []
    for s in sm.states_map.values():
        if s.id not in ids or not s.states:
            continue
        on = [c.id for c in s.states if c.id in ids]
        if (len(on) != len(s.states)) if s.parallel else (len(on) != 1):
            bad.append(f"{s.id}:{on}")
    return bad


async def _walk(
    events: "list[str]", *, real: bool = False, logged: "list[str] | None" = None
) -> "str | None":
    """列を流し、最初に破れた law を返す（破れなければ None）。

    `real`：ふだんのログから取った本物の列（送り手の決まりで外さない・出-eq）。`logged`：ログに残った、移ったあとの
    状態の 1 行（`PajuState.describe`）。流し直した状態図が同じ 1 行にならなければ、それも破れとして返す。
    """
    sm = PajuState()
    await sm.start()
    deaf = False  # 耳が聞かないはずか（§3.1 の入る・抜ける、§3.3 決定ザ、§4 の 1 行目から）
    for n, e in enumerate(events):
        head = _head(_ids(sm))
        if not real and not _producible(e, head):
            continue
        await sm.fire(e)
        ids = _ids(sm)
        if logged is not None and sm.describe() != logged[n]:
            return f"{n} 番目の {e} のあと、流し直した状態がログと違う"
        if e == "request_opened" and head == "idle":
            deaf = True  # 求めを開くと聞かない（寝ているあいだは開かない・§4 の 3 行目）
        elif e == "speech_began":
            deaf = True  # 答えを言い始めると聞かない
        elif e in ("speech_ended", "limit_reached") or (
            e == "request_closed" and head in ("thinking", "answering")
        ):
            deaf = False  # 言い終える、上限に届く、求めを閉じると聞く側へ
        # 話しかけない求め（quiet_request_opened）は耳を閉じない（決定ザ）ので、deaf を変えない。
        if bad := _broken_regions(sm, ids):
            return f"領域が 1 つの状態でない：{bad}"
        if ("deaf" in ids) != deaf:
            return f"耳が{'聞かない' if 'deaf' in ids else '聞いている'}（頭は {_head(ids)}）"
        if e in ("request_opened", "quiet_request_opened") and head == "sleeping":
            if _head(ids) != "sleeping":  # §4 の 3 行目
                return "寝ているあいだに求めが開いた"
    return None


def _check(events: "list[str]", **kw) -> "str | None":
    before = logging.root.manager.disable
    logging.disable(logging.CRITICAL)  # 捨てた事象のログを列ごとに出さない
    try:
        return asyncio.run(_walk(events, **kw))
    finally:
        logging.disable(before)


@LAWFUL
@given(st.lists(STEPS, max_size=25))
def test_the_chart_keeps_the_laws_of_the_design(events):
    assert _check(events) is None


# ── 歯の確かめ：わざと壊した状態図を、law が捕まえる（設計方針 §4） ─────────────────


def _first_broken(monkeypatch, wrong) -> "list[str]":
    """壊した送り口で列を探し、law が破れた最短の列を返す。"""
    real = PajuState.fire

    async def fire(self, event, **data):
        await real(self, event, **data)
        await wrong(self, event, real)

    monkeypatch.setattr(PajuState, "fire", fire)
    found: list = []

    @settings(LAWFUL, max_examples=600)  # 壊れた所を見つけるまで探す（見つかれば止まる）
    @given(st.lists(STEPS, max_size=25))
    def search(events):
        if (r := _check(events)) is not None:
            found.append(events)
            raise AssertionError(r)

    with pytest.raises(AssertionError):
        search()
    return min(found, key=len)


def test_the_law_catches_an_ear_that_hears_while_answering(monkeypatch):
    """言い始めたのに耳が聞く側へ戻る状態図は、2 つの事象（開く、言い始める）で捕まる。"""

    async def wrong(self, event, real):
        if event == "speech_began":
            await real(self, "limit_reached")

    found = _first_broken(monkeypatch, wrong)
    assert (
        len(found) == 2 and found[-1] == "speech_began"
    )  # 開くのは、話しかける求めでも話しかけない求めでもよい


def test_the_law_catches_a_request_opened_while_asleep(monkeypatch):
    """寝ているのに求めで起きる状態図は捕まる。"""

    async def wrong(self, event, real):
        if event in ("request_opened", "quiet_request_opened") and self.is_sleeping():
            await real(self, "woke")
            await real(self, "request_opened")

    found = _first_broken(monkeypatch, wrong)
    assert len(found) == 2 and found[0] == "sleep_began"


# ── ふだんのログで見つけた破れ（出-eq・`scripts/check_state_log.py`） ─────────────────


@pytest.mark.xfail(
    strict=True,
    reason="出-eq（2026-12-10）：状態図そのものは、見回り（話しかけない求め）のあいだに求めが開くのを止めない（頭は見回りの"
    "まま、耳だけが聞かないへ移る）。止めているのは送り手のループで、投げた調べものを反復が戻る前に飛行中にし、閉じるまで"
    "待たせる（`test_quiet_firing_keeps_listening.py`・`設計方針_守るべき振る舞いの検証` §4.3）。状態図で縛ったら、この印を外す",
)
def test_a_request_opened_during_a_patrol_keeps_the_ear_with_the_head():
    """ふだんのログの起動 33 回のうち 7 回（合流は 10 回）で起きた列を、最短に縮めたもの（2026-12-10）。"""
    assert _check(["quiet_request_opened", "request_opened"], real=True) is None
