"""想起の型を Jev に選ばせる（記-ak・2026-12-13 本人の決定）。

人の言葉への最初の想起で、候補を集めるのと同時に Jev へ「どんな言葉か」を 1 問聞き（会話中・情報収集・ふだん）、採点の段で
答えの型の重みと半減期を使う。候補は 1 回だけ集める（重みと半減期は採点にしか効かない）ので、Jev を待っても遅れない。

- 会話中：窓が開いたばかりで、窓の会話にまだパジュの行が無いときだけ（直前の返事が W に見えていないときだけ効く。
  見えているときに使うと、画面にある会話の近くの記録が席を取り、話題に合う記憶を押し出した・試しの 36 件）。
- 情報収集：天気や試合のような情報は道具で取るので、想起はその話題にまつわる経験を、気持ちに沿って出す（本人）。
- 答えが無い・間に合わない・Jev が使えないときは、ふだん（いまの重み）。
"""

from __future__ import annotations

import asyncio
import concurrent.futures
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from familiar_agent.config import MemoryConfig, RecallWeights
from familiar_agent.core import jev_judges, recall_kind
from familiar_agent.core.window_talk import WindowTalk

BASE = RecallWeights(1.5, 1.0, 0.8, 1.5, 1.5)
KINDS = MemoryConfig().recall_kinds


def test_the_three_kinds_and_their_values():
    assert recall_kind.KINDS == ("会話中", "情報収集", "ふだん")
    way = recall_kind.way_for("会話中", BASE, KINDS, window_fresh=True)
    assert (way.kind, way.weights, way.half_life_days) == (
        "会話中",
        RecallWeights(0.2, 3.0, 0.8, 1.5, 1.5),
        0.04,
    )
    way = recall_kind.way_for("情報収集", BASE, KINDS, window_fresh=True)
    assert (way.kind, way.weights, way.half_life_days) == (
        "情報収集",
        RecallWeights(0.5, 1.0, 2.0, 1.5, 1.5),
        None,
    )


@pytest.mark.parametrize("kind", ["ふだん", None, "知らない型"])
def test_everything_else_is_the_usual_way(kind):
    """**反証の側**：ふだん・答え無し・知らない答えは、渡された重みのまま（半減期も変えない）。"""
    way = recall_kind.way_for(kind, BASE, KINDS, window_fresh=True)
    assert (way.kind, way.weights, way.half_life_days) == ("ふだん", BASE, None)


def test_in_the_conversation_only_when_the_window_just_opened():
    """**反証の側**：窓の会話にもうパジュの行がある（直前の返事が W に見えている）なら、会話中でもふだんで思い出す。"""
    way = recall_kind.way_for("会話中", BASE, KINDS, window_fresh=False)
    assert (way.kind, way.weights, way.half_life_days) == ("ふだん", BASE, None)


def _future(value=None, *, done=True):
    f: concurrent.futures.Future = concurrent.futures.Future()
    if done:
        f.set_result(value)
    return f


def test_the_picker_uses_the_answer_and_waits_only_briefly():
    pick = recall_kind.Picker(
        _future("情報収集"), base=BASE, kinds=KINDS, window_fresh=True, wait_sec=0.5
    )
    assert pick() == (RecallWeights(0.5, 1.0, 2.0, 1.5, 1.5), None)
    assert pick.way.kind == "情報収集"
    late = recall_kind.Picker(
        _future(done=False), base=BASE, kinds=KINDS, window_fresh=True, wait_sec=0.01
    )
    assert late() == (BASE, None)  # 間に合わなければふだん
    assert late.way.kind == "ふだん"


def test_the_picker_takes_an_asyncio_task():
    async def go():
        async def ask():
            return "会話中"

        task = asyncio.ensure_future(ask())
        pick = recall_kind.Picker.of(task, base=BASE, kinds=KINDS, window_fresh=True, wait_sec=1.0)
        return await asyncio.to_thread(pick)

    assert asyncio.run(go()) == (RecallWeights(0.2, 3.0, 0.8, 1.5, 1.5), 0.04)


class _Jev:
    available = True

    def __init__(self, choice):
        self.choice = choice
        self.calls: list = []

    async def ask(self, state, questions):
        self.calls.append((state, questions))
        if self.choice is None:
            return SimpleNamespace(ok=False, answers={})
        return SimpleNamespace(ok=True, answers={"kind": {"choice": self.choice}})


def test_jev_is_asked_what_kind_of_words_these_are():
    jev = _Jev("情報収集")
    got = asyncio.run(
        jev_judges.judge_recall_kind(jev, text="明日の天気は？", recent="- 人：ただいま")
    )
    assert got == "情報収集"
    state, questions = jev.calls[0]
    assert state == {"直前のやりとり": "- 人：ただいま", "いまの言葉": "明日の天気は？"}
    q = questions["kind"]
    assert q["type"] == "choice" and tuple(q["criteria"]) == recall_kind.KINDS
    assert "どんな言葉か" in q["instructions"]
    assert "もう一度言って" in q["criteria"]["会話中"]
    assert "天気" in q["criteria"]["情報収集"] and "調べて答える" in q["criteria"]["情報収集"]
    assert q["criteria"]["ふだん"].startswith("それ以外")


@pytest.mark.parametrize("jev", [None, _Jev(None), _Jev("知らない型")])
def test_no_answer_is_no_kind(jev):
    assert asyncio.run(jev_judges.judge_recall_kind(jev, text="x", recent="")) is None


def test_the_window_talk_knows_whether_paju_has_spoken():
    from datetime import datetime

    talk = WindowTalk(session=1, opened_at=datetime(2026, 12, 12, 20, 51, 15))
    talk.add(datetime(2026, 12, 12, 20, 51, 15), "パパ", "もう1度言って")
    assert not talk.said_by("パジュ")
    talk.add(datetime(2026, 12, 12, 20, 51, 17), "パジュ（パパへ）", "8時51分です")
    assert talk.said_by("パジュ")
    other = WindowTalk(session=2, opened_at=datetime(2026, 12, 12, 20, 52))
    other.add(datetime(2026, 12, 12, 20, 52), "パジュりん", "x")  # 名前の頭が同じだけの別の人
    assert not other.said_by("パジュ")


def test_the_scoring_uses_the_picked_weights():
    """候補は 1 回だけ集め、採点の段で `pick` の重みと半減期を使う（記録は本物の DB に書く）。"""
    import uuid

    from familiar_agent.tools import memory as M

    with patch.object(M._EmbeddingModel, "pre_warm"):
        mem = M.ObservationMemory()
    tag = uuid.uuid4().hex
    e0 = [1.0] + [0.0] * 1023
    with patch.object(M._EmbeddingModel, "encode_document", return_value=[e0]):
        mem.save_with_id("試しの記録 " + tag, materialize_now=True)
    seen: list = []
    real = M._score_breakdown

    def spy(*a, **k):
        seen.append((k["w_r"], k["w_e"], k["half_life_days"]))
        return real(*a, **k)

    picked = RecallWeights(0.5, 1.0, 2.0, 1.5, 1.5)
    pick = MagicMock(return_value=(picked, 0.04))
    with (
        patch.object(M._EmbeddingModel, "encode_query", return_value=[e0]),
        patch.object(M, "_score_breakdown", spy),
    ):
        mem.recall("試し " + tag, n=3, min_score=0.0, weights=BASE, pick=pick)
    assert pick.call_count == 1
    assert seen and all(s == (0.5, 2.0, 0.04) for s in seen)


def _ws_recall(kind_of, *, window_fresh=True):
    from familiar_agent.loop import workspace
    from familiar_agent.loop.request import Request
    from tests.test_recent_window_is_a_workspace_frame import _oif, _said

    # 本番の形：いまの言葉のやりとりは求めを閉じるときに書かれるので、想起の時点の直近には閉じたやりとりだけがある。
    oif = _oif(
        ["q0"],
        {
            "q0": [
                _said("q0", "ただいま", "起点", 0),
                _said("a0", "おかえりなさい", "答え", 0, depth=1),
            ]
        },
    )
    oif.roles = MagicMock(return_value={})
    oif.actors = MagicMock(return_value={})
    views: list = []

    async def recall(cue, view):
        views.append(view)
        if view.pick is not None:
            await asyncio.to_thread(view.pick)
        return []

    oif.recall = recall
    with patch("familiar_agent.loop.schedule_watch.fresh", return_value=None):
        asyncio.run(
            workspace.recall(
                oif, "明日の天気は？", weights=BASE, req=Request(), kind_of=kind_of,
                window_fresh=window_fresh,
            )
        )  # fmt: skip
    return views[0]


def test_the_workspace_asks_alongside_the_recall_with_the_recent_talk():
    asked: list = []

    async def kind_of(*, recent):
        asked.append(recent)
        return "情報収集"

    from familiar_agent.loop import workspace

    real = workspace.render_recent
    calls: list = []

    def spy(oif, chains, n, **kw):
        calls.append((n, kw.get("max_age_sec")))
        return real(
            oif, chains, n, **{**kw, "max_age_sec": 0}
        )  # 試験の時刻は古いので、年齢では切らない

    with patch.object(workspace, "render_recent", spy):
        view = _ws_recall(kind_of)
    assert view.pick is not None and view.pick.way.kind == "情報収集"
    assert view.weights == BASE  # 渡す重みはふだん（時期を指した引き直しもこれを使う）
    cfg = MemoryConfig()
    assert calls[0] == (
        cfg.recent_exchanges_arbiter,
        cfg.recent_exchanges_max_sec,
    )  # 軽量LLM と同じ直近
    # 直前のやりとり（閉じたやりとり）を添える。いまの言葉は「いまの言葉」の欄にだけ入る。
    assert asked and "ただいま" in asked[0] and "おかえりなさい" in asked[0]
    assert "明日の天気は？" not in asked[0]


def test_without_a_question_the_recall_is_as_before():
    """**反証の側**：聞かない反復（完了・2 回目から・Jev が無い）は、`pick` を渡さない。"""
    assert _ws_recall(None).pick is None


def test_only_the_first_recall_for_a_persons_words_asks():
    assert recall_kind.asks(trigger="発話", chain=1, round_=1, jev=_Jev("会話中"), utterance="x")
    assert not recall_kind.asks(
        trigger="完了", chain=1, round_=1, jev=_Jev("会話中"), utterance="x"
    )
    assert not recall_kind.asks(
        trigger="発話", chain=2, round_=1, jev=_Jev("会話中"), utterance="x"
    )
    assert not recall_kind.asks(trigger="発話", chain=1, round_=1, jev=None, utterance="x")
    assert not recall_kind.asks(trigger="発話", chain=1, round_=1, jev=_Jev("会話中"), utterance="")
    # 見直しの指摘：反復の数は主LLM の返りで 0 に戻る。考え直しの反復（主LLM をもう呼んだ）は聞かない。
    assert not recall_kind.asks(
        trigger="発話", chain=1, round_=2, jev=_Jev("会話中"), utterance="x"
    )
    gone = SimpleNamespace(available=False)
    assert not recall_kind.asks(trigger="発話", chain=1, round_=1, jev=gone, utterance="x")


def test_the_loop_hands_the_question_and_whether_the_window_just_opened():
    """`_recall_kind`：人の言葉への最初の想起で、問いと窓の状態を渡す。窓の会話にパジュの行が入れば、窓は開いたばかりでない。"""
    import time
    from datetime import datetime

    from tests.test_window_has_an_owner import _ip

    ip = _ip()
    ip._agent._jev = _Jev("会話中")
    ip._req.utterance = "もう1度言って"
    assert ip._recall_kind("完了", 1) == {}  # 調べた結果が返ったあとの想起は聞かない
    assert ip._recall_kind("発話", 1)["window_fresh"] is False  # 窓の外（直近が W に載っている）

    async def opened():
        await ip._paju().open_window(time.monotonic(), owner="")
        ip._req.window_session = ip._paju().wake.session

    asyncio.run(opened())
    ip._talk_line("パパ", "もう1度言って")
    got = ip._recall_kind("発話", 1)
    assert got["window_fresh"] is True
    assert asyncio.run(got["kind_of"](recent="")) == "会話中"
    ip._window_talk().add(datetime.now(), ip._me("パパ"), "8時51分です")
    assert ip._recall_kind("発話", 1)["window_fresh"] is False


def test_the_loop_does_not_ask_again_after_the_main_llm_was_called():
    """見直しの指摘：主LLM の下書きのあとの考え直しは、反復の数が 1 に戻っていても聞かない。"""
    from tests.test_window_has_an_owner import _ip

    ip = _ip()
    ip._agent._jev = _Jev("会話中")
    ip._req.utterance = "もう1度言って"
    assert ip._recall_kind("発話", 1) != {}
    ip._req.lookups.append(SimpleNamespace(action="主LLM"))
    assert ip._recall_kind("発話", 1) == {}
