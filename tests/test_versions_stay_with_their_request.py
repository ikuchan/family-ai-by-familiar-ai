"""出-es：版と「調べ始めた」の印は、並べた時点の求めに付ける（見直しの指摘・2026-12-10 に前からあった）。

版は列に並んで裏で書く（出-bz-ろ）。打ち切り（言い直し・停止）は版の書き込みを止めず、求めの器（`Request`）は次の
求めで使い回す。書く時点の `self._req` を読むと、前の求めの版を次の求めの子として書き、次の求めの生きている版に
してしまう（次の求めの W に、前の求めの版が「いまの求め」として載る）。
"""

from __future__ import annotations

import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock

from familiar_agent.loop.event_loop import InformationProcessing


def _ip():
    from tests.test_event_loop import _agent

    ip = InformationProcessing(_agent(stream_returns=[]))
    oif = MagicMock()
    oif.write = AsyncMock(return_value="v-old")
    oif.append = AsyncMock()
    ip._agent._oif = oif
    return ip, oif


def test_a_version_queued_before_the_next_request_is_not_written():
    ip, oif = _ip()
    ip._req.request_id = "req-1"
    ip._req.live_version_id = "v-0"

    async def go():
        version = ip._queue_version("前の求めの版")
        # 書き始める前に、前の求めが閉じて次の求めが器を使い始めた
        ip._req.request_id = "req-2"
        ip._req.live_version_id = None
        await version
        await ip.close()

    asyncio.run(go())
    oif.write.assert_not_called()  # 閉じた求めの版を、どの版にも畳まれないまま残さない
    assert ip._req.live_version_id is None  # 次の求めの生きている版にしない
    oif.supersede.assert_not_called()


def test_a_version_whose_request_changes_while_writing_does_not_become_live():
    ip, oif = _ip()
    ip._req.request_id = "req-1"

    async def slow_write(*_a, **_k):
        ip._req.request_id = "req-2"  # 書いているあいだに次の求めへ
        return "v-old"

    oif.write = AsyncMock(side_effect=slow_write)

    async def go():
        await ip._queue_version("版")
        await ip.close()

    asyncio.run(go())
    assert oif.write.await_args.args[0].parent_id == "req-1"
    assert ip._req.live_version_id is None


def test_a_version_of_the_same_request_still_becomes_the_live_one():
    """**反証の側**：求めが変わっていなければ、いままでどおり生きている版にし、前の版を畳む。"""
    ip, oif = _ip()
    ip._req.request_id = "req-1"
    ip._req.live_version_id = "v-0"

    async def go():
        await ip._queue_version("版")
        await ip.close()

    asyncio.run(go())
    assert oif.write.await_args.args[0].parent_id == "req-1"
    assert ip._req.live_version_id == "v-old"
    oif.supersede.assert_called_once()


def test_the_lookup_started_note_goes_to_the_request_that_started_it():
    """求めがふつうに閉じ、印を足す前に次の求めが始まった場面。打ち切りでは印の仕事ごと止める（打ち切りの版が、
    打ち切った調べものを一覧で持つ）。"""
    ip, oif = _ip()
    ip._req.request_id = "req-1"
    ip._run_lookup = AsyncMock()  # type: ignore[method-assign]

    async def go():
        ip._start_lookup("", {"query": "x"}, action="recall")
        ip._req.request_id = "req-2"  # 版が書き終わる前に次の求めへ
        await asyncio.sleep(0.05)
        await ip.close()

    asyncio.run(go())
    assert oif.append.await_args.args[0] == "req-1"


def test_a_failed_lookup_version_is_logged_and_the_note_is_still_added(caplog):
    ip, oif = _ip()
    ip._req.request_id = "req-1"
    ip._run_lookup = AsyncMock()  # type: ignore[method-assign]
    oif.write = AsyncMock(side_effect=RuntimeError("書けなかった"))

    async def go():
        ip._start_lookup("", {"query": "x"}, action="recall")
        await asyncio.sleep(0.05)
        await ip.close()

    with caplog.at_level(logging.WARNING):
        asyncio.run(go())
    assert any(r.exc_info for r in caplog.records if "版" in r.getMessage())
    assert oif.append.await_args.args[0] == "req-1"


def _slow_ip():
    ip, oif = _ip()
    ip._req.request_id = "req-1"

    async def slow_write(*_a, **_k):
        await asyncio.sleep(0.05)
        return "v-late"

    oif.write = AsyncMock(side_effect=slow_write)
    return ip, oif


def test_closing_waits_for_every_queued_version():
    """調べ始めの版は `_version_writes` に入らない。閉じる前に列の末尾まで待たないと、閉じたあとに書けた版が
    畳まれずに生きている版のように残る（見直しの指摘）。"""
    ip, _oif = _slow_ip()

    async def go():
        version = ip._queue_version("調べ始めの版")
        await ip._settle_versions()
        done = version.done()
        await ip.close()
        return done

    assert asyncio.run(go()) is True


def test_aborting_drops_queued_versions_without_cancelling_the_chain():
    """打ち切りは世代を進めるので、打ち切る前に並べた版は書かない。調べ始めの印の仕事が止められても、版の列は
    止めずに最後まで流す（止めると、書けたのに id を失った版や、列の前の版まで失う・見直しの指摘）。"""
    ip, oif = _slow_ip()
    ip._run_lookup = AsyncMock()  # type: ignore[method-assign]

    async def close_final(*_a, **_k):
        await asyncio.sleep(
            0.2
        )  # 最終版を書くあいだ（求めの id はまだ残っている）に、並べた版の番が来る
        return None

    ip._close_final = close_final  # type: ignore[method-assign]

    async def go():
        ip._write_version_later()
        ip._start_lookup("", {"query": "x"}, action="recall")
        tail = ip._version_tail
        await asyncio.sleep(0)  # 印の仕事が版を待ち始める
        await ip._abort_lookups()
        await asyncio.sleep(0.1)
        cancelled = tail.cancelled()
        await ip.close()
        return cancelled

    assert asyncio.run(go()) is False
    # 打ち切りの前に書き始めた 1 つ目は書く（最終版が畳む）。並べただけの調べ始めの版は書かない。
    assert oif.write.await_count == 1


def test_a_version_being_written_when_aborted_does_not_become_live():
    """書いている最中に打ち切られた版は、打ち切りの最終版が畳む前の版を差し替えない（見直しの指摘）。"""
    ip, oif = _ip()
    ip._req.request_id = "req-1"
    ip._req.live_version_id = "v-0"

    async def write_while_aborted(*_a, **_k):
        ip._request_generation += 1  # 書いているあいだに停止が押された（求めの id はまだ残る）
        return "v-1"

    oif.write = AsyncMock(side_effect=write_while_aborted)

    async def go():
        await ip._queue_version("版")
        await ip.close()

    asyncio.run(go())
    assert ip._req.live_version_id == "v-0"
    oif.supersede.assert_not_called()


def test_settling_an_aborted_request_does_not_wait_for_the_next_requests_versions():
    """待ちの繰り返しは、待ち始めた求めのあいだだけ。打ち切られた求めの後片付けが、次の求めの版まで待たない。"""
    ip, oif = _ip()
    ip._req.request_id = "req-1"
    started = asyncio.Event()

    async def slow_write(*_a, **_k):
        started.set()
        await asyncio.sleep(0.05)
        return "v"

    oif.write = AsyncMock(side_effect=slow_write)

    async def go():
        ip._queue_version("前の求めの版")
        await started.wait()
        settle = asyncio.ensure_future(ip._settle_versions())
        await asyncio.sleep(0)
        ip._req.request_id = "req-2"  # 待っているあいだに次の求めが始まり、版を並べる
        later = ip._queue_version("次の求めの版")
        await settle
        waited_for_next = later.done()
        await later
        await ip.close()
        return waited_for_next

    assert asyncio.run(go()) is False


def test_finishing_an_aborted_request_does_not_wait_for_the_next_requests_versions():
    """打ち切られた求めの後片付け（`_finish(gen=古い世代)`）が走るとき、器はもう次の求めのもの。並べてある次の求めの
    版を待たない（打ち切られた求めの版は書かずに捨てるので、待つものは無い・見直しの指摘）。"""
    ip, oif = _ip()
    ip._req.request_id = "req-2"
    ip._request_generation = 1  # 打ち切りで進んだ
    gate = asyncio.Event()

    async def held_write(*_a, **_k):
        await gate.wait()
        return "v"

    oif.write = AsyncMock(side_effect=held_write)

    async def go():
        later = ip._queue_version("次の求めの版")
        await asyncio.sleep(0)
        await asyncio.wait_for(ip._settle_versions(gen=0), timeout=0.5)
        waited = later.done()
        gate.set()
        await later
        await ip.close()
        return waited

    assert asyncio.run(go()) is False


def test_a_version_without_a_request_id_is_not_written():
    """求めの番号が無い（空・空文字列）ときの版は書かず、手がかりだけ進める（出-es・見直しの指摘）。

    書くと親の無い版が畳まれずに残り、番号の無い求めどうしが等しく見えて、次の求めの最初の版がそれを畳んだ。
    **反証の側**：求めの版なら、これまでどおり書いて生きている版にする。
    """
    for empty in (None, ""):
        ip, oif = _ip()
        ip._req.request_id = empty

        async def go():
            await ip._queue_version("求めの無い版")
            await ip.close()

        asyncio.run(go())
        oif.write.assert_not_called()
        assert ip._req.live_version_id is None
        assert ip._req.cue == "求めの無い版"

    ip, oif = _ip()
    ip._req.request_id = "req-1"

    async def go2():
        await ip._queue_version("求めの版")
        await ip.close()

    asyncio.run(go2())
    assert ip._req.live_version_id == "v-old"
