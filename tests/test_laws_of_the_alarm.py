"""アラームが、設計文書の約束を守るか（出-eo 第 9 段・`設計方針_守るべき振る舞いの検証` §4）。

law は `設計方針_アラーム` の §1（一覧）・§3（掛け方）・§4（鳴らし方）・§5（仮値）の文だけから起こす。掛ける・確かめて
掛ける・止める・全部止める・時間が進む・鳴らす見張り、の操作の列を生成して、本物の道具（`AlarmTool`）と本物の器
（テスト DB の `alarms`）と本物の鳴らす見張り（`alarm_watch.fire_due`）に流し、1 つごとに law を確かめる。
破れたら Hypothesis が最短の列に縮める。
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

from familiar_agent.core import alarm_rules
from familiar_agent.core.label_rules import clean_label
from familiar_agent.loop import alarm_watch
from familiar_agent.routines import QuietHoursRule
from familiar_agent.store.alarms import AlarmStore
from familiar_agent.tools.alarm import AlarmTool

#: いまのローカル時刻で始める（道具は時刻をローカルに直して読むので、期待もローカルで組む）。
T0 = datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc).astimezone()
QUIET = QuietHoursRule(23, 7)  # 静穏時間（23〜7 時）
MOST = 5  # §1・§5：同時 5 本
SHOWN_SEC = 180  # §5：鳴った後の表示 180 秒
LATE_SEC = 60  # §5：「遅れて」を添える閾 60 秒
RING_SEC = 30.0  # §5：`ALARM_RING_SEC` 30 秒
LAWFUL = settings(
    max_examples=300,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)

LABEL = st.sampled_from(["起こす", "薬", "カキク", "ゆめこの塾", "", "時間を測る", "わからない"])
#: §3：「7:00」「21時半」、全角も。
_ZEN = str.maketrans("0123456789:", "０１２３４５６７８９：")


def _say(h: int, m: int, form: int) -> str:
    if form == 0:
        return f"{h}:{m:02d}"
    if form == 1:
        return f"{h}時半"  # m は 30
    text = f"{h}:{m:02d}"
    return text.translate(_ZEN)


@st.composite
def _at(draw) -> tuple[str, int, int]:
    h = draw(st.integers(0, 23))
    form = draw(st.integers(0, 2))
    m = 30 if form == 1 else draw(st.sampled_from([0, 1, 15, 30, 59]))
    return _say(h, m, form), h, m


#: 4 つ目は「いい」と確かめた後か（機械が立てる）。5 つ目は LLM の入力に `"confirmed": true` を混ぜるか（§3：読まない）。
SET = st.tuples(st.just("set"), _at(), LABEL, st.booleans(), st.booleans())
CANCEL = st.tuples(
    st.just("cancel"), st.integers(-1, 6)
)  # 掛かっているものの何番目か（-1 は読めない id）
ALL = st.tuples(st.just("all"))
TICK = st.tuples(st.just("tick"), st.one_of(st.integers(1, 600), st.integers(3600, 12 * 3600)))
#: 次に鳴るものの時刻からちょうどこの秒数のところまで進む（鳴る時刻と遅れの境目に届かせる）。
NEXT = st.tuples(st.just("next"), st.sampled_from([-1, 0, 1, LATE_SEC - 1, LATE_SEC, 61, 125]))
#: いちばん最近に鳴ったものの鳴った時刻から、ちょうどこの秒数のところまで進む（鳴った後の表示の境目に届かせる）。
AFTER = st.tuples(st.just("after"), st.sampled_from([0, SHOWN_SEC - 1, SHOWN_SEC, SHOWN_SEC + 1]))
#: 続けて 6 本掛ける（同時 5 本の上限に届かせる。時間が進むと鳴って減るので、ふつうの列では 5 本たまらない）。
BURST = st.lists(SET, min_size=6, max_size=6).map(tuple)
OPS = st.lists(
    st.one_of(SET, SET, SET, CANCEL, ALL, TICK, NEXT, NEXT, AFTER, BURST),
    min_size=10,
    max_size=40,
).map(lambda ops: [o for op in ops for o in (op if isinstance(op[0], tuple) else (op,))])


def _store() -> AlarmStore:
    conn = psycopg2.connect(
        os.environ["DATABASE_URL"], cursor_factory=psycopg2.extras.RealDictCursor
    )
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute("DELETE FROM alarms")  # 列ごとに空から始める
    return AlarmStore(conn)


def _check_frame(frame: str, waiting: list, shown: list, model: dict, now: datetime) -> None:
    """§1：枠は、次に鳴る時刻（今日／明日）と、鳴って 180 秒以内のもの。"""
    if not waiting and not shown:
        assert frame == ""
        return
    lines = frame.splitlines()
    assert lines[0] == "[アラーム]"
    assert len(lines) == 1 + len(waiting) + len(shown), frame
    for w in waiting:
        r = model[w]
        day = "今日" if r["at"].date() == now.date() else "明日"
        # 行の細かな形は文書に無いので、番号（止めるときに使う・§3）・名前・今日／明日・時刻が 1 行にあることだけを見る。
        got = [x for x in lines if re.search(rf"\bid={w}(?!\d)", x) and r["label"] in x]
        assert len(got) == 1, frame
        assert all(part in got[0] for part in (r["label"], day, f"{r['at']:%H:%M}")), frame
    for w in shown:
        got = [x for x in lines if re.search(rf"\bid={w}(?!\d)", x) and model[w]["label"] in x]
        assert len(got) == 1, frame


def _run(ops: list, store: AlarmStore) -> None:
    clock = {"now": T0}
    oif = MagicMock()
    oif.write = AsyncMock(return_value="obs")
    asked: list = []
    stopped_sound: list = []

    async def ask(pc):
        asked.append(pc)

    tool = AlarmTool(
        store=lambda: store,
        oif=oif,
        speaker=lambda: "パパ",
        quiet=lambda: QUIET,
        now=lambda: clock["now"],
        on_cancel=lambda: stopped_sound.append(1),
        ask=ask,
    )
    dif = MagicMock()
    #: 音を鳴らす・求めを積むたびに、そのときまだ鳴っていない（鳴る時刻を過ぎた）ものの数と、それまでに積んだ求めの数を残す。
    seen: list[tuple[str, int, int]] = []

    def _left(kind):
        def side(*_a, **_k):
            seen.append((kind, len(store.due_now(now=clock["now"])), dif.device.call_count))

        return side

    dif.ring.side_effect = _left("ring")
    dif.device.side_effect = _left("device")
    #: 期待する姿：id → {label, at, passes, fired, cancelled}
    model: dict[int, dict] = {}

    def waiting() -> list[int]:
        live = [w for w, r in model.items() if r["fired"] is None and r["cancelled"] is None]
        return sorted(live, key=lambda w: (model[w]["at"], w))

    for op in ops:
        now = clock["now"]
        oif.write.reset_mock()
        asked.clear()
        stopped_sound.clear()
        dif.reset_mock()
        seen.clear()
        if op[0] == "set":
            _, (said, h, m), label, confirmed, smuggled = op
            name = clean_label(label, "アラーム")  # §3：名前は検めたもの
            said_by_llm = {"at": said, "label": label} | ({"confirmed": True} if smuggled else {})
            text, ok = asyncio.run(tool.call("set_alarm", said_by_llm, confirmed=confirmed))
            # §3：ローカル時刻のその時刻。ちょうどか過ぎていれば翌日。いつも、いまより後の 24 時間以内。
            at = now.replace(hour=h, minute=m, second=0, microsecond=0)
            if at <= now:
                at += timedelta(days=1)
            assert now < at <= now + timedelta(days=1)
            before = waiting()
            quiet = QUIET.is_quiet(at)
            if len(before) >= MOST:
                # §1：同時 5 本。6 本目は掛けない。
                assert not ok and waiting() == before
                assert [int(r["id"]) for r in store.active(now=now)] == before
                oif.write.assert_not_called()
            elif quiet and not confirmed:
                # §3：静穏時間に鳴るなら掛けずに、預かりを 1 つ置いて一度だけ聞く。問いは 1 つ。
                assert ok and "確かめて" in text  # §3：「確かめて」を返す
                assert [int(r["id"]) for r in store.active(now=now)] == before
                assert len(asked) == 1
                assert asked[0].text == (
                    f"{at:%H:%M} は静穏時間（{QUIET.start_hour}〜{QUIET.end_hour} 時）だけど、"
                    f"「{name}」を鳴らしていい？"
                )
                assert asked[0].text.count("？") == 1
                oif.write.assert_not_called()
            else:
                # §3：静穏時間でなければ聞かずに掛ける。確かめて掛けたものだけ静穏時間を通り抜ける。
                # 返りの文の形は文書に無いので見ない。掛けたものは器の行で見る（§2 の列）。
                assert ok, text
                new = [r for r in store.active(now=now) if int(r["id"]) not in model]
                assert len(new) == 1
                row = new[0]
                assert row["label"] == name and row["at"] == at
                assert row["passes_quiet"] is quiet  # 静穏時間に鳴るものは、確かめて掛けたときだけ
                assert asked == []
                written = oif.write.call_args.args[0]
                # §1 の記録：`予定`「…にアラームを掛けた」（「…に」は鳴る時刻）。
                assert written.direction == "予定"
                assert f"{at:%H:%M} に" in written.content and "アラームを掛けた" in written.content
                assert name in written.content
                model[int(row["id"])] = {
                    "label": name,
                    "at": at,
                    "passes": quiet,
                    "fired": None,
                    "cancelled": None,
                }
        elif op[0] in ("cancel", "all"):
            live = waiting()
            if op[0] == "all":
                text, ok = asyncio.run(tool.call("cancel_alarm", {"id": "all"}))
                gone = live
            else:
                if op[1] < 0:
                    target: object = "x"
                elif op[1] < len(live):
                    target = live[op[1]]
                else:
                    target = (max(model) if model else 0) + 1
                text, ok = asyncio.run(tool.call("cancel_alarm", {"id": target}))
                gone = [target] if target in live else []
                if not gone:
                    assert not ok
            # §3：止める頼みは、止める前に鳴っている音を止める（掛かっているものが無くても）。
            assert stopped_sound == [1]
            if gone:
                assert ok
                written = [c.args[0] for c in oif.write.call_args_list]
                assert len(written) == 1 and written[0].direction == "予定"
                assert "やめた" in written[0].content  # §1 の記録
                for w in gone:
                    assert f"「{model[w]['label']}」" in written[0].content
                    model[w]["cancelled"] = now
            else:
                oif.write.assert_not_called()
        elif op[0] == "tick":
            clock["now"] = now + timedelta(seconds=op[1])
        elif op[0] == "next":
            live = waiting()
            if live:
                clock["now"] = max(now, model[live[0]]["at"] + timedelta(seconds=op[1]))
        elif op[0] == "after":
            fired = [r["fired"] for r in model.values() if r["fired"] is not None]
            if fired:
                clock["now"] = max(now, max(fired) + timedelta(seconds=op[1]))
        # T は毎 tick 鳴らす見張りを呼ぶ（§4）。操作のたびに呼ぶ。
        now = clock["now"]
        quiet_now = QUIET.is_quiet(now)
        due = [w for w in waiting() if model[w]["at"] <= now]
        n = alarm_watch.fire_due(store, dif, now=now, ring_sec=RING_SEC, quiet=quiet_now, gain=1.5)
        # §4：鳴る時刻ちょうどか過ぎたものを、1 度だけ鳴らす。
        assert n == len(due)
        # §4：先に鳴った印を打ってから、音を鳴らし求めを積む。音（その回の求めの前）も求め（積んだ後に数える）も、
        # そのアラームの印はもう打ってあるので、まだ鳴っていないものは、印を打った数だけ減っている。
        for kind, left, asks_so_far in seen:
            done = asks_so_far + 1 if kind == "ring" else asks_so_far
            assert left <= len(due) - done, seen
        rings = [c for c in dif.ring.call_args_list]
        asks = [c for c in dif.device.call_args_list]
        assert len(asks) == len(due)
        # §4：静穏時間の音は、確かめて掛けたものだけ。
        assert len(rings) == sum(1 for w in due if model[w]["passes"] or not quiet_now)
        for c in rings:
            assert c.kwargs["seconds"] == RING_SEC
        # 同じ時刻のものの並びは決めないので、中身の組で突き合わせる。
        got = []
        for c in asks:
            assert c.args[0] == "アラーム"
            # §4：求め「アラーム：「起こす」の時刻（パパに頼まれたもの）」。声も、確かめて掛けたものだけ静穏時間を通る。
            m_ = re.fullmatch(
                r"アラーム：「(.*)」の時刻（パパに頼まれたもの）(?:.*?(\d+) 分遅れて鳴っている.*)?",
                c.args[1],
            )
            assert m_, c.args[1]
            got.append((m_.group(1), c.kwargs["passes_gate"], m_.group(2)))
        want = []
        for w in due:
            r = model[w]
            late = (now - r["at"]).total_seconds()
            # §4・§5：60 秒以上遅れたら「N 分遅れて鳴っている」。N は分の切り捨て。
            want.append(
                (
                    r["label"],
                    r["passes"] or not quiet_now,
                    str(int(late // 60)) if late >= LATE_SEC else None,
                )
            )
            r["fired"] = now
        assert sorted(got, key=str) == sorted(want, key=str)
        # 器の姿は期待どおり。§1：同時に掛かっているのは 5 本まで。
        assert [int(r["id"]) for r in store.active(now=now)] == waiting()
        assert len(waiting()) <= MOST
        shown = [
            w
            for w, r in model.items()
            if r["fired"] is not None and (now - r["fired"]).total_seconds() <= SHOWN_SEC
        ]
        _check_frame(tool.frame(), waiting(), shown, model, now)


@LAWFUL
@given(OPS)
def test_a_run_of_sets_cancels_and_ticks_keeps_every_promise(ops):
    store = _store()
    try:
        _run(ops, store)
    finally:
        try:
            with store._conn.cursor() as cur:
                # 後のテストに行を残さない（この表は試験ごとに空にする一覧に無い）
                cur.execute("DELETE FROM alarms")
        finally:
            store._conn.close()  # 例ごとに閉じる。消すのに失敗しても閉じる（閉じないと接続が溜まって DB が断る）


@LAWFUL
@given(_at(), st.integers(0, 24 * 3600 - 1))
def test_a_time_is_read_as_the_next_such_time_within_a_day(said_h_m, sec):
    """§3：「7:00」「21時半」、全角も。その時刻ちょうどか過ぎていれば翌日。"""
    said, h, m = said_h_m
    now = T0.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(seconds=sec)
    at = alarm_rules.resolve_at(said, now=now)
    assert (at.hour, at.minute, at.second) == (h, m, 0)
    assert now < at <= now + timedelta(days=1)
