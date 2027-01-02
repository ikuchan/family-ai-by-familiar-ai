"""cl に頼む道具と、答えの見張り（環-bj・`設計方針_clに頼む`）。偽の cl は、チャンネルの口（`mcp/cl_channel`）そのものを
tmp_path のソケットで動かし、返事は口の `reply` を直に呼んで入れる。"""

from __future__ import annotations

import asyncio
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mcp"))

from cl_channel import server as chan  # noqa: E402

from familiar_agent.core import cl_requests as cr  # noqa: E402
from familiar_agent.core.football_watch import WATCH_MARK  # noqa: E402
from familiar_agent.tools.ask_cl import NO_CL, NO_SPEAKER, TOOL_DEF, AskClTool  # noqa: E402

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def state(monkeypatch):
    """agent_state の代わり（DB に触れない）。"""
    box: dict = {}
    monkeypatch.setattr(cr, "_away", False)
    monkeypatch.setattr(cr.state_json, "read_checked", lambda k: (True, box.get(k)))

    def write(k, v):
        box[k] = v
        return True

    monkeypatch.setattr(cr.state_json, "write", write)
    return box


@pytest.fixture
def cl(tmp_path, monkeypatch):
    """偽の cl：口を tmp_path で待ち受ける。`answer(text, done)` で、届いた最新の頼みへ返事を入れる。"""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    asks: list = []
    server = chan.Server(notify=asks.append)
    httpd = chan.listen(server, str(tmp_path / cr.SOCKET_NAME))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def answer(text, done, rid=None):
        rid = rid or asks[-1]["params"]["meta"]["request_id"]
        server.handle(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "reply",
                    "arguments": {"request_id": rid, "text": text, "done": done},
                },
            }
        )

    yield asks, answer
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture(autouse=True)
def _not_mail(monkeypatch):
    """既定の判定の相手の代わり：どの頼みもメールを送る頼みではないと答える（送る頼みの試験は `_judged` で上書き）。"""
    from familiar_agent.core import jev_judges

    async def never(client, *, text):
        return 0.0

    monkeypatch.setattr(jev_judges, "judge_sends_mail", never)


def _tool(who="パパ", wait=0.3):
    return AskClTool(speaker=lambda: who, judge=object(), wait_sec=wait, poll_sec=0.05)


def test_no_speaker_means_nothing_is_sent(cl, state):
    asks, _ = cl
    out, ok = asyncio.run(_tool(who="").call({"request": "調べて"}))
    assert (out, ok) == (NO_SPEAKER, False)
    assert asks == []  # 決定 6：分からない話し手の頼みは送らない


def test_the_machine_puts_the_speaker_not_the_model(cl, state):
    asks, answer = cl

    async def run():
        task = asyncio.create_task(_tool(who="ママ").call({"request": "調べて", "who": "パパ"}))
        while not asks:
            await asyncio.sleep(0.01)
        answer("答えです", True)
        return await task

    out, ok = asyncio.run(run())
    assert asks[0]["params"]["meta"]["who"] == "ママ"
    assert ok and out.endswith("答えです")
    assert not state.get(cr.STATE_KEY)  # その場で答えたので、見張りには残さない


def test_without_cl_it_says_so(tmp_path, monkeypatch, state):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))  # 口が待ち受けていない
    out, ok = asyncio.run(_tool().call({"request": "調べて"}))
    assert (out, ok) == (NO_CL, False)


def test_a_received_but_unanswered_ask_is_remembered_with_the_mark(cl, state):
    asks, answer = cl

    async def run():
        task = asyncio.create_task(_tool().call({"request": "長い調べもの"}))
        while not asks:
            await asyncio.sleep(0.01)
        answer("受けました", False)
        return await task

    out, ok = asyncio.run(run())
    assert ok and WATCH_MARK in out and "受けた" in out
    [kept] = state[cr.STATE_KEY]
    assert kept["id"] == asks[0]["params"]["meta"]["request_id"]


def _remember(rid="r1", at=NOW):
    assert cr.remember(rid, "長い調べもの", at)


def test_the_watch_tells_an_answer_that_came_later(cl, state, monkeypatch):
    # 頼みの時刻は時計から取るので、試験の「いま」に合わせる（合わせないと、12/18 12:00 を過ぎてから未来の頼みに見えて落ちた）
    monkeypatch.setattr("familiar_agent.store.clock.now_utc", lambda: NOW)
    asks, answer = cl
    asyncio.run(_tool(wait=0.0).call({"request": "長い調べもの"}))
    answer("あとの答え", True)
    [n] = asyncio.run(cr.settle(NOW + timedelta(minutes=1)))
    assert n["what"].startswith(cr.TOLD_AS) and n["what"].endswith("あとの答え")
    assert cr.forget([n["id"]], NOW + timedelta(minutes=1))
    assert state[cr.STATE_KEY] == []


def test_the_watch_tells_when_cl_forgot_the_ask(cl, state):
    _remember("never-sent")  # 口が知らない番号（404）＝二度と答えが来ない
    [n] = asyncio.run(cr.settle(NOW + timedelta(minutes=1)))
    assert n["what"].startswith(cr.LOST_AS)


def test_the_watch_keeps_asks_while_cl_is_away(tmp_path, monkeypatch, state):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))  # 口が無い＝外の障害
    _remember()
    assert asyncio.run(cr.settle(NOW + timedelta(minutes=1))) == []
    assert len(state[cr.STATE_KEY]) == 1  # 閉じずに次の回へ


def test_the_watch_drops_asks_older_than_keep(tmp_path, monkeypatch, state):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    _remember()
    assert cr.pending(NOW + cr.KEEP + timedelta(minutes=1)) == []
    assert state[cr.STATE_KEY] == []


def test_the_told_line_is_capped():
    assert len(cr.told("頼み", "あ" * 1000)) == cr.TELL_MAX


def test_the_t_loop_puts_a_later_answer_on_the_notice_list(cl, state, monkeypatch):
    """T の輪：答えを先回りの知らせ待ちに載せ、載せた頼みを頼み中から外す（だれか居れば伝える・2026-12-18 本人）。"""
    from familiar_agent.loop import prefetch
    from familiar_agent.loop.tonic import Tonic

    asks, answer = cl
    monkeypatch.setattr("familiar_agent.store.clock.now_utc", lambda: NOW)
    put: list = []
    monkeypatch.setattr(prefetch, "put", lambda item, now: put.append(item) or True)
    asyncio.run(_tool(wait=0.0).call({"request": "長い調べもの"}))
    answer("あとの答え", True)
    later = NOW + cr.FRESH + timedelta(seconds=1)  # 道具の待ちが終わったあと
    monkeypatch.setattr("familiar_agent.store.clock.now_utc", lambda: later)
    t = Tonic.__new__(Tonic)
    asyncio.run(t._maybe_poll_cl(1000.0))
    [item] = put
    assert item["what"].endswith("あとの答え")
    assert item["until"] == (later + cr.TELL_WITHIN).isoformat()
    assert state[cr.STATE_KEY] == []


def test_an_answer_that_cannot_be_queued_stays_pending(cl, state, monkeypatch):
    """**反証の側**：知らせ待ちに載せられなければ、頼み中から外さない（約束を黙って落とさない）。"""
    from familiar_agent.loop import prefetch
    from familiar_agent.loop.tonic import Tonic

    asks, answer = cl
    monkeypatch.setattr("familiar_agent.store.clock.now_utc", lambda: NOW)
    tried: list = []
    monkeypatch.setattr(prefetch, "put", lambda item, now: tried.append(item) and False)
    asyncio.run(_tool(wait=0.0).call({"request": "長い調べもの"}))
    answer("あとの答え", True)
    later = NOW + cr.FRESH + timedelta(seconds=1)
    monkeypatch.setattr("familiar_agent.store.clock.now_utc", lambda: later)
    t = Tonic.__new__(Tonic)
    asyncio.run(t._maybe_poll_cl(1000.0))
    assert len(tried) == 1  # 載せようとはした
    assert len(state[cr.STATE_KEY]) == 1


def test_an_ask_is_remembered_even_if_the_wait_is_cancelled(cl, state):
    """待ちのあいだに止められても、cl は仕事を続ける。送った直後に覚えるので、答えは見張りが拾える（見直しの指摘）。"""
    asks, _ = cl

    async def run():
        task = asyncio.create_task(_tool(wait=5).call({"request": "長い調べもの"}))
        while not asks:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    [kept] = state[cr.STATE_KEY]
    assert kept["id"] == asks[0]["params"]["meta"]["request_id"]


def test_an_answer_given_on_the_spot_is_not_watched_again(cl, state):
    asks, answer = cl

    async def run():
        task = asyncio.create_task(_tool(wait=5).call({"request": "すぐの頼み"}))
        while not asks:
            await asyncio.sleep(0.01)
        answer("すぐの答え", True)
        return await task

    out, ok = asyncio.run(run())
    assert ok and "すぐの答え" in out
    assert state[cr.STATE_KEY] == []


def test_the_watch_leaves_a_fresh_ask_to_the_tool(cl, state):
    """**反証の側**：道具がまだその場で待っている頼みは、見張りが引かない（2 度知らせない）。"""
    _remember("never-sent", at=NOW)
    assert asyncio.run(cr.settle(NOW + timedelta(seconds=5))) == []
    assert len(asyncio.run(cr.settle(NOW + cr.FRESH + timedelta(seconds=1)))) == 1


def test_ask_cl_runs_only_on_a_family_turn():
    """家族が話しかけた回だけ。自分から話す回に、直前の話し手の名前で cl に頼まない（cl は頼んだ人で書き込みを決める）。"""
    from unittest.mock import AsyncMock, MagicMock

    from familiar_agent.loop.event_loop import InformationProcessing
    from tests.test_event_loop import _agent

    a = _agent(stream_returns=[])
    tool = MagicMock()
    tool.call = AsyncMock(return_value=("cl の答え：x", True))
    a._cl_tool = tool
    ip = InformationProcessing(a)

    async def run(kind):
        ip._req.trigger_kind = kind
        ip._current_speaker_name = lambda: "パパ"
        ip._req.asker = "パパ" if kind == "発話" else ""  # 頼んだ人が話している（出-eo 第 32 段）
        await ip._run_lookup_body("ask_cl", {"request": "x"}, "cl に頼む", None)
        return ip._triggers.get_nowait()

    async def both():
        got = [await run("情動"), await run("発話")]
        await ip.close()
        return got

    selfish, family = asyncio.run(both())
    assert selfish.failed and tool.call.await_count == 1
    assert not family.failed


def test_details_are_asked_again_from_cl():
    """答えは要点だけで来るので、家族が詳しく聞きたがったら、主LLM が前の頼みと答えを添えて cl に頼み直す。

    cl は起動し直すと前の頼みを覚えていないので、覚えている前提にしない（見直しの指摘）。
    """
    said = TOOL_DEF["description"]
    assert "詳しく" in said and "書き添えて" in said


def _judged(monkeypatch, p):
    """判定の相手の代わり：メールを送る頼みかの確率に `p` を返す（None は答えなかった）。"""
    from familiar_agent.core import jev_judges

    seen: list = []

    async def fake(client, *, text):
        seen.append(text)
        return p

    monkeypatch.setattr(jev_judges, "judge_sends_mail", fake)
    return seen


def test_a_request_to_send_mail_is_not_sent_to_cl(cl, state, monkeypatch):
    """メールを送る・転送する・返信する頼みは、だれの頼みでも cl に送らない（環-bl・2026-12-19 本人「両方に置く」）。
    下書きなら作れると返す。**反証の側**：送る頼みでないと判定されたら送る（下の試験）。"""
    from familiar_agent.tools.ask_cl import NO_MAIL_SEND

    asks, _ = cl
    seen = _judged(monkeypatch, 0.92)
    tool = AskClTool(speaker=lambda: "パパ", judge=object(), wait_sec=0.3, poll_sec=0.05)
    out, ok = asyncio.run(tool.call({"request": "先生にお礼のメールを送っておいて"}))
    assert (out, ok) == (NO_MAIL_SEND, False)
    assert "下書き" in NO_MAIL_SEND
    assert asks == [] and seen == ["先生にお礼のメールを送っておいて"]


def test_a_request_that_does_not_send_mail_goes_to_cl(cl, state, monkeypatch):
    asks, answer = cl
    _judged(monkeypatch, 0.08)
    tool = AskClTool(speaker=lambda: "パパ", judge=object(), wait_sec=0.3, poll_sec=0.05)

    async def run():
        task = asyncio.create_task(tool.call({"request": "今日のメールに急ぎのものがあるか見て"}))
        while not asks:
            await asyncio.sleep(0.01)
        answer("急ぎはありません", True)
        return await task

    out, ok = asyncio.run(run())
    assert ok and out.endswith("急ぎはありません")


def test_when_the_judge_does_not_answer_the_request_still_goes_to_cl(cl, state, monkeypatch):
    """判定が答えないときは送る。実際の送信は cl のフック（paju-guard）が止める（取りこぼしはそこで受ける）。"""
    asks, answer = cl
    _judged(monkeypatch, None)
    tool = AskClTool(speaker=lambda: "パパ", judge=object(), wait_sec=0.3, poll_sec=0.05)

    async def run():
        task = asyncio.create_task(tool.call({"request": "メールを送って"}))
        while not asks:
            await asyncio.sleep(0.01)
        answer("フックで止まりました", True)
        return await task

    out, ok = asyncio.run(run())
    assert len(asks) == 1 and ok


def _rounds(monkeypatch, seconds):
    """T の輪を `seconds` の時刻に回し、口へ見に行った時刻を返す。"""
    from familiar_agent.loop.tonic import Tonic

    monkeypatch.setattr(
        "familiar_agent.store.clock.now_utc", lambda: NOW + cr.FRESH + timedelta(seconds=1)
    )
    went: list = []
    real = cr.settle

    async def settle(now, backend=None):
        went.append(t_now[0])
        return await real(now, backend)

    monkeypatch.setattr(cr, "settle", settle)
    t, t_now = Tonic.__new__(Tonic), [0.0]
    for s in seconds:
        t_now[0] = s
        asyncio.run(t._maybe_poll_cl(1000.0 + s))
    return went


def test_the_watch_looks_every_second(cl, state, monkeypatch):
    """来た答えを待たせない（出-fb・2026-12-30 本人「毎秒見る」）。"""
    monkeypatch.setattr("familiar_agent.store.clock.now_utc", lambda: NOW)
    asyncio.run(_tool(wait=0.0).call({"request": "長い調べもの"}))
    assert _rounds(monkeypatch, [0.0, 0.5, 1.0, 1.5, 2.0]) == [0.0, 1.0, 2.0]


def test_an_absent_cl_is_logged_once(tmp_path, monkeypatch, state, caplog):
    """毎秒引いても、つながらないことをログに書くのは変わり目だけ。"""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    _remember()
    with caplog.at_level("INFO"):
        assert _rounds(monkeypatch, [0.0, 1.0, 2.0]) == [0.0, 1.0, 2.0]
    assert caplog.text.count("口につながらない") == 1


def test_a_failing_db_is_not_asked_every_second(monkeypatch, state):
    """DB が落ちているあいだ、毎秒の警告でログを埋めない。"""
    monkeypatch.setattr(cr.state_json, "read_checked", lambda k: (False, None))
    assert _rounds(monkeypatch, [0.0, 1.0, 29.0, 31.0]) == [0.0, 31.0]


def test_a_slow_cl_does_not_hold_the_t_loop(monkeypatch):
    """口が遅くても輪は待たず（タイマーを遅らせない）、引く回は 1 本だけ。止めれば引く回も止まる。"""
    from familiar_agent.loop.tonic import Tonic

    began: list = []

    async def slow(now):
        began.append(now)
        await asyncio.sleep(60)

    t = Tonic.__new__(Tonic)
    t._task = t._cl_task = t._home_task = None
    monkeypatch.setattr(t, "_maybe_poll_cl", slow)

    async def run():
        for now in (1.0, 2.0, 3.0):
            t._start_cl_poll(now)
            await asyncio.sleep(0)
        task = t._cl_task
        await t.close()
        return task

    assert asyncio.run(run()).cancelled()
    assert began == [1.0]


def test_the_answer_and_the_owed_question_take_turns(monkeypatch):
    """cl の答えを送り終えてから、返せていないことを確かめる（同時に走ると、続けて届いて「はい」の相手が分からなくなる）。"""
    from familiar_agent.loop.tonic import Tonic

    steps: list = []

    async def poll(now):
        steps.append("答え始め")
        await asyncio.sleep(0.01)
        steps.append("答え終わり")

    async def ask(now):
        steps.append("確かめる")

    t = Tonic.__new__(Tonic)
    t._cl_task = None
    monkeypatch.setattr(t, "_maybe_poll_cl", poll)
    monkeypatch.setattr(t, "_maybe_ask_owed", ask)

    async def run():
        t._start_cl_poll(1.0)
        await t._cl_task

    asyncio.run(run())
    assert steps == ["答え始め", "答え終わり", "確かめる"]


def test_the_watch_starts_only_after_the_tool_stopped_waiting():
    """道具がその場で待つあいだに見張りも引くと、同じ答えを 2 度知らせる。"""
    from familiar_agent.tools import ask_cl

    longest = ask_cl.WAIT_SEC + ask_cl.POLL_EVERY_SEC + cr.HTTP_TIMEOUT_SEC
    assert longest < cr.FRESH.total_seconds() <= 30
