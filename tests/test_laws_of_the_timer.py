"""タイマーが、設計文書の約束を守るか（出-eo 第 10 段・`設計方針_守るべき振る舞いの検証` §4）。

law は `設計方針_タイマー` の §1（止め方）・§3（掛け方）・§4（通り抜けと確認）・§5（鳴らし方）・§5a（止める）・§5b（起点）・
§10（掛ける前に確かめる）・§11（同時に 1 本）・§12（一時停止・再開）・§7（仮値）の文だけから起こす。掛ける・止める・全部止める・
一時停止・再開・時間が進む、の操作の列を生成して、本物の道具（`TimerTool`）と本物の器（テスト DB の `timers`）と本物の鳴らす見張り
（`timer_watch.fire_due`）に流し、1 つごとに law を確かめる。黙ることと聞かないことの入口の判定（§9・§5c）は、ループの側なので
ここでは見ない（掛けたときに黙る口を呼ぶことだけ見る）。破れたら Hypothesis が最短の列に縮める。
"""

from __future__ import annotations

import asyncio
import os
import re
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import psycopg2
import psycopg2.extras
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from familiar_agent.core.label_rules import clean_label
from familiar_agent.loop import timer_watch
from familiar_agent.routines import QuietHoursRule
from familiar_agent.store.timers import TimerStore
from familiar_agent.tools.timer import TimerTool

#: 道具は時刻をローカルに直して読むので、期待もローカルで組む。夜の静穏時間（23〜7 時）に届くよう 22 時から始める。
T0 = datetime(2026, 12, 11, 13, 0, tzinfo=timezone.utc).astimezone().replace(hour=22, minute=0)
QUIET = QuietHoursRule(23, 7)
SHOWN_SEC = 180  # §1・§7：鳴った後の表示 180 秒
LATE_SEC = 60  # §5・§7：「遅れて」を添える閾 60 秒
RING_SEC = 30.0
LAWFUL = settings(
    max_examples=300,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)

LABEL = st.sampled_from(["パスタ", "お茶", "カキク", "", "時間を測る"])
#: 掛ける：何分後、名前、「いい」と確かめた後か（機械が立てる）、LLM の入力に confirmed を混ぜるか、
#: 沈黙の依頼が生きているか、人が言ってから道具が呼ばれるまで（秒）。
SET = st.tuples(
    st.just("set"),
    st.sampled_from([0.5, 1, 3, 10, 61, 90]),
    LABEL,
    st.booleans(),
    st.booleans(),
    st.sampled_from([False, False, True]),
    st.integers(0, 5),
)
#: 止める・一時停止・再開：相手（0 は動いているもの、1 は鳴り終わったもの、-1 は読めない id、"all"）、音を止めたか。
WHO = st.sampled_from([0, 0, 1, -1, "all"])
CANCEL = st.tuples(st.just("cancel"), WHO, st.booleans())
PAUSE = st.tuples(st.just("pause"), WHO)
RESUME = st.tuples(st.just("resume"), WHO)
TICK = st.tuples(st.just("tick"), st.one_of(st.integers(1, 120), st.integers(600, 3 * 3600)))
#: 動いているものの鳴る時刻から、ちょうどこの秒数のところまで進む（鳴る時刻と遅れの境目に届かせる）。
NEXT = st.tuples(st.just("next"), st.sampled_from([-1, 0, 1, LATE_SEC - 1, LATE_SEC, 125]))
#: いちばん最近に鳴った・止めた時刻から、ちょうどこの秒数のところまで進む（表示の境目に届かせる）。
AFTER = st.tuples(st.just("after"), st.sampled_from([0, SHOWN_SEC - 1, SHOWN_SEC, SHOWN_SEC + 1]))
OPS = st.lists(
    st.one_of(SET, SET, SET, CANCEL, PAUSE, RESUME, TICK, NEXT, NEXT, AFTER),
    min_size=10,
    max_size=40,
)
#: 振る舞いの設定 3 つ（§8）：黙る・聞かない・掛ける前に確かめる。
FLAGS = st.tuples(st.booleans(), st.booleans(), st.booleans())


def _store() -> TimerStore:
    conn = psycopg2.connect(
        os.environ["DATABASE_URL"], cursor_factory=psycopg2.extras.RealDictCursor
    )
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute("DELETE FROM timers")  # 列ごとに空から始める
    return TimerStore(conn)


def _mmss(sec: float) -> str:
    """§12 の「残り 2:40」の形（分:秒・切り捨て）。"""
    s = max(0, int(sec))
    return f"{s // 60}:{s % 60:02d}"


def _left(r: dict, now: datetime) -> float:
    """§12：残りは鳴る時刻までで、止めている間は止めた瞬間のまま。"""
    at = r["paused"] if r["paused"] is not None else now
    return max(0.0, (r["due"] - at).total_seconds())


def _run(ops: list, store: TimerStore, flags: tuple[bool, bool, bool]) -> None:
    silence, mic_close, confirm = flags
    clock = {"now": T0}
    oif = MagicMock()
    oif.write = AsyncMock(return_value="obs")
    asked: list = []
    hushed: list = []
    unhushed: list = []
    ring = {"stopped": False}
    silenced = {"on": False}

    async def ask(pc):
        asked.append(pc)

    async def hush(who, due, tid):
        hushed.append((who, due, tid))

    async def unhush(which):
        unhushed.append(which)

    tool = TimerTool(
        store=lambda: store,
        oif=oif,
        speaker=lambda: "パパ",
        quiet=lambda: QUIET,
        silence_active=lambda: silenced["on"],
        now=lambda: clock["now"],
        hush=hush,
        unhush=unhush,
        on_cancel=lambda: ring["stopped"],
        ask=ask,
    )
    dif = MagicMock()
    #: 音を鳴らす・求めを積むたびに、そのときまだ鳴っていない（鳴る時刻を過ぎた）ものの数と、それまでに積んだ求めの数を残す。
    seen: list[tuple[str, int, int]] = []

    def _mark(kind):
        def side(*_a, **_k):
            seen.append((kind, len(store.due_now(now=clock["now"])), dif.device.call_count))

        return side

    dif.ring.side_effect = _mark("ring")
    dif.device.side_effect = _mark("device")
    #: 期待する姿：id → {label, due, paused, passes, fired, cancelled}
    model: dict[int, dict] = {}

    def running() -> list[int]:
        live = [w for w, r in model.items() if r["fired"] is None and r["cancelled"] is None]
        return sorted(live, key=lambda w: (model[w]["due"], w))

    def pick(who) -> object:
        live = running()
        if who == "all":
            return "all"
        if who == -1:
            return "x"
        if who == 0:
            return live[0] if live else (max(model) + 1 if model else 1)
        rung = [w for w, r in model.items() if r["fired"] is not None]
        return (
            max(rung, key=lambda w: model[w]["fired"]) if rung else (max(model) + 1 if model else 1)
        )

    for op in ops:
        now = clock["now"]
        oif.write.reset_mock()
        for box in (asked, hushed, unhushed):
            box.clear()
        dif.reset_mock()
        seen.clear()
        if op[0] == "set":
            _, minutes, label, confirmed, smuggled, silent, lag = op
            silenced["on"] = silent
            began = now - timedelta(seconds=lag)
            name = clean_label(label, "タイマー")  # §3a
            said = {"after_minutes": minutes, "label": label} | (
                {"confirmed": True} if smuggled else {}
            )
            before = running()
            text, ok = asyncio.run(tool.call("set_timer", said, now=began, confirmed=confirmed))
            # §5b：起点は人が言った瞬間。鳴る時刻＝言った時刻＋N 分。
            due = began + timedelta(minutes=minutes)
            # §4：鳴る時刻が静穏時間に入るか、沈黙の依頼が生きているなら、設定に関わらず確かめる。
            reason = silent or QUIET.is_quiet(due)
            if before:
                # §11：1 本でも動いて（一時停止中も）いれば掛けない。確認より先に見る。
                assert not ok and asked == [] and running() == before
                r = model[before[0]]
                assert f"「{r['label']}」" in text and f"id={before[0]}" in text
                oif.write.assert_not_called()
            elif not confirmed and (reason or confirm):
                # §10：まだ掛けない。預かりを 1 つ置き、問いは 1 つ。LLM が書いた confirmed は読まない。
                assert ok and "まだ掛けていない" in text
                assert len(asked) == 1 and asked[0].text.count("？") == 1
                assert "confirmed" not in asked[0].tool_input
                if reason:
                    # §4：理由は理由だけで、問いは道具が 1 つ付ける。
                    why = (
                        "いま黙っているよう頼まれている"
                        if silent
                        else (f"{due:%H:%M} は静穏時間（{QUIET.start_hour}〜{QUIET.end_hour} 時）")
                    )
                    assert asked[0].text == f"{why}だけど、「{name}」を鳴らしていい？"
                else:
                    # §10：「3 分のタイマーね。その間は黙って聞かないよ、いい？」。設定に合わせて変わる。
                    m = int(minutes) if float(minutes).is_integer() else minutes
                    q = asked[0].text
                    assert q.startswith(f"{m} 分のタイマーね") and q.endswith("いい？"), q
                    assert ("黙" in q) == silence and ("聞かない" in q) == mic_close, q
                assert running() == before
                oif.write.assert_not_called()
            else:
                # §3：掛けて、返りに id と鳴る時刻。§2：O に `予定`「…に「…」のタイマーを掛けた」。
                assert ok, text
                new = [r for r in store.active(now=now) if int(r["id"]) not in model]
                assert len(new) == 1
                row = new[0]
                assert row["label"] == name and row["due"] == due
                assert row["passes_quiet"] is reason  # §4：確かめて掛けたものだけ通り抜ける
                tid = int(row["id"])
                assert f"id={tid}" in text and f"{due:%H:%M}" in text
                written = oif.write.call_args.args[0]
                assert written.direction == "予定"
                assert f"{due:%H:%M} に「{name}」のタイマーを掛けた" in written.content
                # §5c・§8：`TIMER_SILENCE` なら掛けた瞬間から鳴るまで黙る。
                assert hushed == ([("パパ", due, tid)] if silence else [])
                model[tid] = {
                    "label": name,
                    "due": due,
                    "paused": None,
                    "passes": reason,
                    "fired": None,
                    "cancelled": None,
                }
        elif op[0] == "cancel":
            _, who, stopped = op
            ring["stopped"] = stopped
            live = running()
            target = pick(who)
            text, ok = asyncio.run(tool.call("cancel_timer", {"id": target}))
            gone = live if target == "all" else [w for w in live if w == target]
            # §5a：音を止めたなら返りに「音を止めた」と言う（止めたのに「止めるものが無い」と返さない・出-af）。止めていなければ言わない。
            assert ("音を止めた" in text) == stopped, text
            if stopped:
                assert ok, text
                if not gone:
                    # §7（仮）：止めるタイマーが無ければ、その文は括弧に下げる（「音を止めた。…動いていない」と矛盾させない）。
                    assert text.startswith("音を止めた（") and text.endswith("）"), text
            elif not gone:
                # 止めるものが無い：番号なら使えなかった、全部なら「動いているタイマーは無い」で使えた。
                assert ok == (target == "all"), text
            if gone:
                # §1：止めたことは O に「やめた：「…」のタイマー」。§5c：止めれば黙るのを解く。
                assert ok
                written = [c.args[0] for c in oif.write.call_args_list]
                assert len(written) == 1 and written[0].direction == "予定"
                assert written[0].content.startswith("やめた：")
                for w in gone:
                    assert f"「{model[w]['label']}」" in written[0].content
                    model[w]["cancelled"] = now
                assert unhushed == (["all"] if target == "all" else gone)
            else:
                oif.write.assert_not_called()
                assert unhushed == []
        elif op[0] in ("pause", "resume"):
            pausing = op[0] == "pause"
            live = running()
            target = pick(op[1])
            text, ok = asyncio.run(tool.call(f"{op[0]}_timer", {"id": target}))
            chosen = live if target == "all" else [w for w in live if w == target]
            able = [w for w in chosen if (model[w]["paused"] is None) == pausing]
            if chosen and able == chosen:
                # §12：記録は「止めておく：id=1 「パスタ」 残り 2:00」「再開した：…」。
                head = "止めておく：" if pausing else "再開した："
                for w in chosen:
                    r = model[w]
                    if pausing:
                        r["paused"] = now
                    else:
                        # §12：再開すると、鳴る時刻は止めていた長さだけ伸びる（何度止めても累計に足すだけ）。
                        r["due"] = r["due"] + (now - r["paused"])
                        r["paused"] = None
                assert ok
                part = "・".join(
                    f"id={w} 「{model[w]['label']}」 残り {_mmss(_left(model[w], now))}"
                    for w in chosen
                )
                assert text == head + part
                assert oif.write.call_args.args[0].content == head + part
            else:
                oif.write.assert_not_called()
        elif op[0] == "tick":
            clock["now"] = now + timedelta(seconds=op[1])
        elif op[0] == "next":
            live = [w for w in running() if model[w]["paused"] is None]
            if live:
                clock["now"] = max(now, model[live[0]]["due"] + timedelta(seconds=op[1]))
        elif op[0] == "after":
            marks = [
                r[k] for r in model.values() for k in ("fired", "cancelled") if r[k] is not None
            ]
            if marks:
                clock["now"] = max(now, max(marks) + timedelta(seconds=op[1]))
        # T は毎 tick 鳴らす見張りを呼ぶ（§5）。操作のたびに呼ぶ。
        now = clock["now"]
        quiet_now = QUIET.is_quiet(now)
        due_ids = [w for w in running() if model[w]["paused"] is None and model[w]["due"] <= now]
        n = timer_watch.fire_due(store, dif, now=now, ring_sec=RING_SEC, quiet=quiet_now, gain=1.5)
        # §5：鳴る時刻ちょうどか過ぎた、一時停止でないものを、1 度だけ鳴らす。
        assert n == len(due_ids)
        # §5：先に鳴った印を打ってから、音を鳴らし求めを積む。
        for kind, left, asks_so_far in seen:
            done = asks_so_far + 1 if kind == "ring" else asks_so_far
            assert left <= len(due_ids) - done, seen
        # §5a：静穏時間の音は、確かめて掛けたものだけ。§5：声は確かめて掛けたものだけ通り抜ける。
        assert dif.ring.call_count == sum(1 for w in due_ids if model[w]["passes"] or not quiet_now)
        got = []
        for c in dif.device.call_args_list:
            assert c.args[0] == "タイマー"
            m_ = re.fullmatch(
                r"タイマー：「(.*)」の時間（パパに頼まれたもの）(?:.*?(\d+) 分遅れて鳴っている.*)?",
                c.args[1],
            )
            assert m_, c.args[1]
            got.append((m_.group(1), c.kwargs["passes_gate"], m_.group(2)))
        want = []
        for w in due_ids:
            r = model[w]
            late = (now - r["due"]).total_seconds()
            # §5：60 秒以上遅れたら「N 分遅れて鳴っている」。N は分の切り捨て。
            want.append(
                (
                    r["label"],
                    r["passes"] or not quiet_now,
                    str(int(late // 60)) if late >= LATE_SEC else None,
                )
            )
            r["fired"] = now
        assert sorted(got, key=str) == sorted(want, key=str)
        # 器の姿は期待どおり。§11：同時に動くのは 1 本まで。
        assert [int(r["id"]) for r in store.active(now=now)] == running()
        assert len(running()) <= 1
        for w in running():
            row = next(r for r in store.active(now=now) if int(r["id"]) == w)
            assert row["due"] == model[w]["due"] and row["paused_at"] == model[w]["paused"]
        # §1・§6：枠には、動いているもの、鳴って 180 秒以内と止めて 180 秒以内のものだけ。無ければ出さない。
        shown = [
            w
            for w, r in model.items()
            if any(
                r[k] is not None and (now - r[k]).total_seconds() <= SHOWN_SEC
                for k in ("fired", "cancelled")
            )
        ]
        frame = tool.frame()
        if not running() and not shown:
            assert frame == ""
            continue
        assert frame.startswith("[タイマー]"), frame
        lines = [x for x in frame.splitlines()[1:] if re.search(r"\bid=\d+", x)]
        assert len(lines) == len(running()) + len(shown), frame
        for w in running():
            r = model[w]
            (line,) = [x for x in lines if re.search(rf"\bid={w}(?!\d)", x)]
            # §6・§12：残り m:ss。止めている間は「一時停止中」。
            assert r["label"] in line and f"残り {_mmss(_left(r, now))}" in line, line
            assert ("一時停止中" in line) == (r["paused"] is not None), line
        for w in shown:
            (line,) = [x for x in lines if re.search(rf"\bid={w}(?!\d)", x)]
            assert model[w]["label"] in line
            assert ("鳴った" in line) == (model[w]["fired"] is not None), line


@LAWFUL
@given(OPS, FLAGS)
def test_a_run_of_sets_stops_pauses_and_ticks_keeps_every_promise(ops, flags):
    keys = ("TIMER_SILENCE", "TIMER_MIC_CLOSE", "TIMER_CONFIRM")
    saved = {k: os.environ.get(k) for k in keys}
    for k, v in zip(keys, flags):
        os.environ[k] = "true" if v else "false"
    store = _store()
    try:
        _run(ops, store, flags)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        try:
            with store._conn.cursor() as cur:
                # 後のテストに行を残さない
                cur.execute("DELETE FROM timers")
        finally:
            store._conn.close()  # 例ごとに閉じる。消すのに失敗しても閉じる（閉じないと接続が溜まって DB が断る）
