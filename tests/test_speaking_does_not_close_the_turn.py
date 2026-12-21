"""話すことと、反復を閉じることを分けた（環-e-に・段4）。

`_speak` は「話す」動作なのに、**反復を閉じるところまで持っていた**。docstring 自身が
「発話して反復を閉じる」と2つを述べており、結末の語（沈黙・保留・発話）を決めるのも
`_speak` だった。`memories` を受け取るのも、自分が使うためではなく `_finish` へ渡すため
だけだった。

核は殻を呼び返さない（Bernhardt, *Functional Core / Imperative Shell*・
`モジュール分割設計`）。**閉じるのは、求めの寿命を持っている側（`_iterate`）の仕事**である。

`_speak` は「何が起きたか」＝ (実際に出した文, 結末) を返すだけにする。
"""

from __future__ import annotations

import time
import ast
import asyncio
import inspect
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

_LOOP = Path(__file__).parent.parent / "src/familiar_agent/loop/event_loop.py"


def _method_src(name: str) -> str:
    text = _LOOP.read_text(encoding="utf-8")
    lines = text.splitlines()
    cls = next(
        n
        for n in ast.parse(text).body
        if isinstance(n, ast.ClassDef) and n.name == "InformationProcessing"
    )
    m = next(
        x
        for x in cls.body
        if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef)) and x.name == name
    )
    return "\n".join(lines[m.lineno - 1 : m.end_lineno])


def _ip(blocked: str = ""):
    from familiar_agent.loop.event_loop import InformationProcessing

    from familiar_agent.loop.request import Request

    ip = InformationProcessing.__new__(InformationProcessing)
    ip._req = Request()  # 起点は既定（人の発話扱い）。独り言の分岐は情-c のテストが見る
    ip._delivery_block_reason = MagicMock(return_value=blocked)
    ip._dif = MagicMock(camera=lambda: None, sensor=lambda: None, speak=AsyncMock())
    ip._emit = MagicMock()
    ip._finish = AsyncMock()
    ip._agent = MagicMock(confirm_alive=lambda: False)  # 確認待ちでない（出-cw で話し終わりに見る）
    ip._wake_window().open(time.monotonic())  # 入口を通った会話として窓を開けておく（出-as 段 4）
    return ip


# ── 返す ───────────────────────────────────────────────────────────────────


def test_speaking_returns_what_happened():
    ip = _ip()
    assert asyncio.run(ip._speak("はい")) == ("はい", "発話")
    ip._dif.speak.assert_awaited_once_with(
        "はい", gain=1.0, careful=False, through_silence=False
    )  # 倍率は既定 1.0（タイマーの声だけ変わる）・声は flash（環-u）
    ip._emit.assert_called_once_with("はい")


def test_nothing_to_say_is_silence():
    ip = _ip()
    assert asyncio.run(ip._speak("")) == ("", "沈黙")
    ip._dif.speak.assert_not_awaited()


def test_a_blocked_delivery_is_a_monologue():
    """止められた発話は独り言（出-as §2.6）。保留には積まない。"""
    ip = _ip(blocked="聞く相手が居ない")
    assert asyncio.run(ip._speak("はい")) == ("はい", "独白")
    ip._dif.speak.assert_not_awaited()


# ── 閉じない ───────────────────────────────────────────────────────────────


def test_speaking_never_closes_the_turn():
    ip = _ip()
    for text, blocked in (("はい", ""), ("", ""), ("はい", "聞く相手が居ない")):
        ip = _ip(blocked=blocked)
        asyncio.run(ip._speak(text))
        ip._finish.assert_not_awaited()


def test_the_source_shows_it_too():
    """docstring は経緯として `_finish` を語るので、**コードの行だけ**を見る。"""
    import io
    import tokenize

    body = _method_src("_speak")
    code = " ".join(
        t.string
        for t in tokenize.generate_tokens(io.StringIO(body.lstrip()).readline)
        if t.type not in (tokenize.COMMENT, tokenize.STRING)
    )
    assert "_finish" not in code


def test_speaking_no_longer_takes_the_memories():
    """`memories` は `_finish` へ渡すためだけに受け取っていた。

    見るのは**求めを閉じる材料を受け取らないこと**であって、引数の数ではない（2026-09-21 に
    文言を狭めた・本人の承認）。`branch` は「どの声で読むか」を決めるためのもので、閉じる材料
    ではない（環-u）。
    """
    from familiar_agent.loop.event_loop import InformationProcessing

    params = set(inspect.signature(InformationProcessing._speak).parameters)
    params.discard("self")
    assert "memories" not in params, params
    assert "outcome" not in params, params
    assert "text" in params, params


def test_only_the_iteration_closes_the_turn():
    """`_finish` を呼ぶのは、1 反復（`Iteration`・環-ab E で `_iterate` から移した）と `_act_on_decision` と
    `_answer_timed_out` だけ。

    `_answer_timed_out` を足したのは環-aw 第 1 段 項目 8（2026-11-10・本人の承認）。時間切れの答えは、
    考えすぎて時間切れになったことを受けて、その求めの終わり方を実行する側なので、決定を実行している側に入る。
    `_react_in_gap` を足したのは環-bd 段 2（2026-12-06・本人の承認）。合間の反応で Jev が「調べものを止める」と
    決めたとき、その決定を実行して求めを閉じる側なので、同じく決定を実行している側に入る。
    `_explain_failed_check` を足したのは知-by ②（2026-12-21・本人の承認）。言い直しも発話前の検査に止まったとき、何が
    うまくいかなかったかを話してその求めを閉じる側なので、同じく決定を実行している側に入る。
    """
    text = _LOOP.read_text(encoding="utf-8")
    lines = text.splitlines()
    cls = next(
        n
        for n in ast.parse(text).body
        if isinstance(n, ast.ClassDef) and n.name == "InformationProcessing"
    )
    callers = set()
    for m in cls.body:
        if not isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) or m.name == "_finish":
            continue
        if "self._finish(" in "\n".join(lines[m.lineno - 1 : m.end_lineno]):
            callers.add(m.name)
    # 環-h・段ろ で、主LLM の返りを実行する部分を `_act_on_decision` へ出した。
    # **閉じるのは、その決定を実行している側**である（話す動作ではない）。
    # 環-aw 第 1 段 項目 8 で、時間切れの答え（`_answer_timed_out`）も、求めの終わり方を実行する側として足した。
    assert callers == {
        "_act_on_decision",
        "_answer_timed_out",
        "_react_in_gap",
        "_explain_failed_check",
    }, callers
    from familiar_agent.loop.iteration import Iteration
    import inspect

    assert "ip._finish(" in inspect.getsource(Iteration)


def test_an_arrival_notice_still_speaks():
    ip = _ip(blocked="")
    ip._req.trigger_kind = "機器"
    ip._req.request_text = "[入室] パパ が来た"
    assert asyncio.run(ip._speak("おかえりなさい")) == ("おかえりなさい", "発話")
