"""ストップウォッチが、設計文書の約束を守るか（出-eo 第 8 段・`設計方針_守るべき振る舞いの検証` §4）。

law は `設計方針_ストップウォッチ` の §1（一覧）・§3（始め方・止め方）・§4（寿命）・§5（名前の検め）・§6（仮値）の文
だけから起こす。始める・止める・全部止める・時間が進む・寿命の見張り・枠を見る、の操作の列を生成して、本物の道具
（`StopwatchTool`）と本物の器（テスト DB の `stopwatches`）と本物の寿命の見張りに流し、1 つごとに law を確かめる。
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

from familiar_agent.core import stopwatch_rules
from familiar_agent.core.label_rules import clean_label
from familiar_agent.loop import stopwatch_watch
from familiar_agent.store.stopwatches import StopwatchStore
from familiar_agent.tools.stopwatch import StopwatchTool

T0 = datetime(2026, 12, 11, 3, 0, tzinfo=timezone.utc)
MAX_SEC = 6 * 3600.0  # §6：寿命 6 時間（確定）
SHOWN_SEC = 180  # §6：止めた後の表示 180 秒
WARN_SEC = 30 * 60  # §4・§6：寿命の予告 30 分
LONGEST = 20  # §5：名前の上限 20 字（確定）
LAWFUL = settings(
    max_examples=300,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)

#: 物の名（通る）と、§5 が既定名に置き換えると書いた名前（行為や道具の語・「不明」の類・長すぎる）。
GOOD = ["お風呂", "散歩", "カキク", "ゆめこの宿題", "パパがコーヒーを淹れる時間", "あ" * LONGEST]
BAD = [
    "時間を測る",
    "ストップウォッチの開始",
    "タイマー",
    "何のために時間を測るか不明",
    "わからない",
    "特になし",
    "あ" * (LONGEST + 1),
    "",
    "  ",
]
WRAP = st.sampled_from(["", " ", "「", "」", "。", "　", '"', "\n"])
LABEL = st.builds(lambda a, s, b: a + s + b, WRAP, st.sampled_from(GOOD + BAD), WRAP)

START = st.tuples(
    st.just("start"), LABEL, st.integers(0, 30)
)  # 人が言ってから道具が呼ばれるまで（秒）
STOP = st.tuples(
    st.just("stop"), st.integers(-1, 2)
)  # 動いている id からのずれ（-1 は読めない id）
ALL = st.tuples(st.just("all"))
TICK = st.tuples(
    st.just("tick"), st.one_of(st.integers(1, 300), st.integers(3600, 3 * 3600))
)  # 短く進むことも、寿命の近くまで一気に進むこともある
#: 動いているものの寿命の残りがちょうどこの秒数になるところまで進む（予告と寿命の境目に届かせる）。
NEAR = st.tuples(
    st.just("near"), st.sampled_from([WARN_SEC + 1, WARN_SEC, WARN_SEC - 1, 61, 60, 59, 1, 0, -1])
)
#: いちばん最近に止めたものの止めた時刻から、ちょうどこの秒数のところまで進む（止めた後の表示の境目に届かせる）。
AFTER = st.tuples(
    st.just("after"),
    st.sampled_from([0, 60, SHOWN_SEC - 61, SHOWN_SEC - 1, SHOWN_SEC, SHOWN_SEC + 1]),
)
EXPIRE = st.tuples(st.just("expire"))
OPS = st.lists(
    st.one_of(START, START, STOP, ALL, TICK, TICK, NEAR, NEAR, AFTER, EXPIRE),
    min_size=10,
    max_size=40,
)


def _store() -> StopwatchStore:
    conn = psycopg2.connect(
        os.environ["DATABASE_URL"], cursor_factory=psycopg2.extras.RealDictCursor
    )
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute("DELETE FROM stopwatches")  # 列ごとに空から始める
    return StopwatchStore(conn)


def _line(frame: str, wid: int) -> str:
    got = [x for x in frame.splitlines() if x.startswith(f"- id={wid} ")]
    assert len(got) == 1, frame
    return got[0]


def _check_frame(frame: str, live: list, shown: list, model: dict, now: datetime) -> None:
    """§1・§4・§6 の枠の文。"""
    assert frame.splitlines()[0] == "[ストップウォッチ]"
    assert len(frame.splitlines()) == 1 + len(live) + len(shown), frame
    for w in live:
        r = model[w]
        run = (now - r["started"]).total_seconds()
        line = _line(frame, w)
        assert line.startswith(f"- id={w} {r['label']} 経過 {stopwatch_rules.elapsed_text(run)}（")
        left = MAX_SEC - run
        # §4：寿命の残りが 0 より大きく 30 分以下のとき（ちょうど 30 分を含む）だけ「あと N 分で自動で止まる」を添える。N は 1 以上。
        warned = re.search(r"あと (\d+) 分で自動で止まる$", line)
        assert bool(warned) == (0 < left <= WARN_SEC), line
        if warned:
            # N は残りの分の切り捨てで、1 分未満でも 1。
            assert int(warned.group(1)) == max(1, int(left // 60)), line
    for w in shown:
        r = model[w]
        line = _line(frame, w)
        how = "寿命で自動で止めた" if r["expired"] else "止めた"
        kept = (r["stopped"] - r["started"]).total_seconds()
        assert line.endswith(f"{how}（{stopwatch_rules.elapsed_text(kept)}）"), line
        assert ("寿命" in line) == r["expired"]


def _run(ops: list, store: StopwatchStore, left_over: int) -> None:
    clock = {"now": T0}
    oif = MagicMock()
    oif.write = AsyncMock(return_value="obs")
    tool = StopwatchTool(
        store=lambda: store,
        oif=oif,
        speaker=lambda: "パパ",
        max_sec=MAX_SEC,
        now=lambda: clock["now"],
    )
    #: 期待する姿：id → {label, started, stopped, expired}
    model: dict[int, dict] = {}
    # 同時 1 本より前に始めた行（09-16 の 2 本の類）が器に残っていることがある。道具を通さずに置く。
    for i in range(left_over):
        started = T0 - timedelta(minutes=10 * (i + 1))
        wid = store.add(label=f"残り{i}", asked_by="", obs_id=None, now=started)
        model[wid] = {"label": f"残り{i}", "started": started, "stopped": None, "expired": False}

    def running() -> list[int]:
        # 古い順（始めた時刻、同じなら id）
        live = [w for w, r in model.items() if r["stopped"] is None]
        return sorted(live, key=lambda w: (model[w]["started"], w))

    for op in ops:
        now = clock["now"]
        oif.write.reset_mock()
        if op[0] == "start":
            _, label, lag = op
            began = now - timedelta(seconds=lag)
            text, ok = asyncio.run(tool.call("start_stopwatch", {"label": label}, now=began))
            name = clean_label(label, "測る")
            if running():
                # §1・§3：同時 1 本。2 本目は動いているもの（古いほう）の名前と経過を言って断る。何も書かない。
                w = running()[0]
                r = model[w]
                run = (began - r["started"]).total_seconds()
                assert not ok
                assert text == (
                    f"いま「{r['label']}」（id={w}・経過 {stopwatch_rules.elapsed_text(run)}）を測っている。止めてから"
                )
                oif.write.assert_not_called()
            else:
                # §3・§5：起点は人が言った瞬間。名前は検めたもの。O に `予定` を書く。
                m = re.fullmatch(r"測り始めた：id=(\d+) 「(.*)」 (\d\d:\d\d) から", text)
                assert ok and m, text
                assert m.group(2) == name and m.group(3) == f"{began.astimezone():%H:%M}"
                written = oif.write.call_args.args[0]
                assert written.direction == "予定" and f"「{name}」を測り始めた" in written.content
                model[int(m.group(1))] = {
                    "label": name,
                    "started": began,
                    "stopped": None,
                    "expired": False,
                }
        elif op[0] == "stop":
            live = running()
            base = live[0] if live else (max(model) if model else 1)
            target = "x" if op[1] < 0 else base + op[1]
            text, ok = asyncio.run(tool.call("stop_stopwatch", {"id": target}))
            if target == "x":
                assert not ok and text == "id を読めない：x"
            elif target in live:
                # §3：返りは種類と経過を必ず言う。
                r = model[target]
                run = (now - r["started"]).total_seconds()
                assert ok
                assert text == (
                    f"ストップウォッチ「{r['label']}」を止めた（{stopwatch_rules.elapsed_text(run)} 経過）"
                )
                r["stopped"] = now
            else:
                assert not ok and text == f"id={target} のストップウォッチは動いていない"
        elif op[0] == "all":
            live = running()
            text, ok = asyncio.run(tool.call("stop_stopwatch", {"id": "all"}))
            assert ok
            if not live:
                assert text == "動いているストップウォッチは無い"  # §3
            else:
                parts = []
                for w in live:
                    r = model[w]
                    run = (now - r["started"]).total_seconds()
                    parts.append(
                        f"ストップウォッチ「{r['label']}」を止めた（{stopwatch_rules.elapsed_text(run)} 経過）"
                    )
                    r["stopped"] = now
                assert text == "・".join(parts)  # §3：複数なら「・」でつなぐ
        elif op[0] == "tick":
            clock["now"] = now + timedelta(seconds=op[1])
        elif op[0] == "near":
            for w in running():
                to = model[w]["started"] + timedelta(seconds=MAX_SEC - op[1])
                clock["now"] = max(now, to)  # 時間は戻らない
        elif op[0] == "after":
            stops = [r["stopped"] for r in model.values() if r["stopped"] is not None]
            if stops:
                clock["now"] = max(now, max(stops) + timedelta(seconds=op[1]))
        elif op[0] == "expire":
            # §4：寿命（6 時間）以上動いているもの（ちょうど 6 時間を含む）だけを止めて印を立て、O に書く。声は出さない（道具は返りを持たない）。
            due = [w for w in running() if (now - model[w]["started"]).total_seconds() >= MAX_SEC]
            n = asyncio.run(stopwatch_watch.expire(store, oif, now=now, max_sec=MAX_SEC))
            assert n == len(due)
            written = [c.args[0] for c in oif.write.call_args_list]
            assert [m.direction for m in written] == ["予定"] * len(due)
            assert sorted(m.content for m in written) == sorted(
                f"「{model[w]['label']}」のストップウォッチを 6 時間で止めた（止められないまま動いていた）"
                for w in due
            )
            for w in due:
                model[w]["stopped"], model[w]["expired"] = now, True
        # 枠は読むだけで何も変えないので、操作のたびに見る（境目へ進んだ直後にも見るように）。
        frame = tool.frame()
        live = running()
        shown = [
            w
            for w, r in model.items()
            if r["stopped"] is not None
            and (clock["now"] - r["stopped"]).total_seconds() <= SHOWN_SEC
        ]
        # §1・§6：動いているものと、止めて 180 秒以内のものだけが枠に出る。無ければ枠ごと出ない。
        if not live and not shown:
            assert frame == ""
        else:
            _check_frame(frame, live, shown, model, clock["now"])
        # §1：道具が 2 本目を始めることはない（残っていた行は、止めて減るだけ）。器の姿は期待どおり。
        assert len(running()) <= max(1, left_over)
        assert [int(r["id"]) for r in store.active(now=clock["now"])] == running()


@LAWFUL
@given(OPS, st.sampled_from([0, 0, 0, 1, 2]))
def test_a_run_of_starts_stops_and_ticks_keeps_every_promise(ops, left_over):
    store = _store()
    try:
        _run(ops, store, left_over)
    finally:
        try:
            with store._conn.cursor() as cur:
                # 後のテストに行を残さない（この表は試験ごとに空にする一覧に無い）
                cur.execute("DELETE FROM stopwatches")
        finally:
            store._conn.close()  # 例ごとに閉じる。消すのに失敗しても閉じる（閉じないと接続が溜まって DB が断る）


# ── 経過の言い方（§3）─────────────────────────────────────────────────────

_UNITS = {"日": 86400, "時間": 3600, "分": 60, "秒": 1}


@LAWFUL
@given(
    st.one_of(
        st.integers(-100, 200_000),
        st.floats(-10, 400_000, allow_nan=False),
        # 単位の変わり目と、その下の単位が回り切る所
        st.builds(
            lambda e, d: e + d, st.sampled_from([60, 3600, 86400, 2 * 86400]), st.integers(-61, 61)
        ),
    )
)
def test_the_elapsed_text_says_two_units_at_most_and_never_more_than_the_time(sec):
    """1 分未満は秒、1 時間未満は分＋秒、1 日未満は時間＋分、それ以上は日＋時間。切り捨てで、測った長さを越えない。"""
    s = max(0, int(sec))
    text = stopwatch_rules.elapsed_text(sec)
    parts = re.fullmatch(r"(\d+) (日|時間|分|秒)(?: (\d+) (日|時間|分|秒))?", text)
    assert parts, text
    units = [u for u in (parts.group(2), parts.group(4)) if u]
    big = "秒" if s < 60 else "分" if s < 3600 else "時間" if s < 86400 else "日"
    assert units[0] == big
    said = sum(int(parts.group(i)) * _UNITS[parts.group(i + 1)] for i in (1, 3) if parts.group(i))
    if big != "秒":
        # 2 つ目は 1 つ下の単位で、その単位の 1 つ分より小さい。
        small = {"分": "秒", "時間": "分", "日": "時間"}[big]
        assert units == [big, small]
        assert int(parts.group(3)) * _UNITS[small] < _UNITS[big]
        assert said <= s < said + _UNITS[small]
    else:
        assert units == ["秒"] and said == s


# ── 名前の検め（§5）───────────────────────────────────────────────────────

_ACTS = ["測る", "計る", "開始", "スタート", "ストップウォッチ", "タイマー", "アラーム", "セット"]
#: §5 の「不明」の類（「なし」で終わる名前は別に見る）
_UNKNOWNS = ["不明", "わからない", "分からない", "わかりません", "分かりません", "未定", "特になし"]
#: §5 の前後から落とす字：空白（半角と全角の空白とタブと改行）・引用符（「」『』"'）・句読点（。．、,.）
_TRIM = " 　\t\n\r" + "「」『』\"'" + "。．、,."


@LAWFUL
@given(
    st.one_of(
        st.lists(
            st.sampled_from(
                list("お風呂散歩カキクゆめこ宿題の時間砂糖特になし 　\t\n「」『』。．、,.\"'")
                + _ACTS
                + _UNKNOWNS
            ),
            max_size=24,
        ).map("".join),
        # 語の一覧の境目（「なし」が途中にある・終わりにある、前後に改行や読点が付く）
        st.builds(
            lambda a, core, b: a + core + b,
            st.sampled_from(["", "\n", " ", "、", "『"]),
            st.sampled_from(["お風呂", "特になしの件", "砂糖なし", "なしの皮", "分からない"]),
            st.sampled_from(["", "\n", "\t", "。", "』", "\x0b", "\u2028"]),
        ),
        # 上限の 20 字の前後（包む記号は数えない）
        st.builds(
            lambda a, n, b: a + "か" * n + b, WRAP, st.integers(LONGEST - 1, LONGEST + 1), WRAP
        ),
    ),
    st.sampled_from(["測る", "タイマー"]),
)
def test_a_name_is_a_short_noun_or_the_default(raw, fallback):
    """途中の空白の並びを 1 つの空白にし、前後の空白・引用符・句読点を落とす。20 字を超える・「不明」の類・行為や道具の語を
    含む・「なし」で終わるなら既定名。"""
    got = clean_label(raw, fallback)
    trimmed = re.sub(r"\s+", " ", raw).strip(_TRIM)
    bad = (
        not trimmed
        or len(trimmed) > LONGEST
        or any(w in trimmed for w in _ACTS + _UNKNOWNS)
        or trimmed.endswith("なし")
    )
    assert got == (fallback if bad else trimmed)
    if got != fallback:
        assert clean_label(got, fallback) == got  # 検めた名前は、もう一度検めても変わらない
