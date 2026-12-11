"""機器の見張りが、設計文書の約束を守るか（出-eo 第 11 段・`設計方針_守るべき振る舞いの検証` §4）。

law は `設計方針_機器の見張り` の §2（決めたこと (2)(3)(5)(6)(7)(9)）と §3.1（スピーカーの確かめ方と直し方）の文だけから起こす。
本物の見張りの仕事（`io/device_watch.run`・`check_once`・`Fresh`）とスピーカーの確かめと直し（`speaker_ok`・`repair_speaker`）に、
生成した機器の様子を流す。音の命令は偽の口（`wpctl`・`pw-dump` の偽の世界）から返し、本物の機器には触らない。カメラの立て直し
（§3.3・本物のスレッドと `cv2` の上で動く）はここでは見ない。破れたら Hypothesis が最短の例に縮める。
"""

from __future__ import annotations

import asyncio
import json
import logging

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from familiar_agent.config import DeviceWatchConfig
from familiar_agent.io import device_watch

FIRST_SEC = 60.0  # (6)：最初の確かめは起動の 60 秒後
BASE_SEC = 300.0  # (3)：間隔は最初 5 分
MAX_SEC = 4 * 3600.0  # (3)：最大 4 時間
STALE_SEC = 60.0  # (7)：60 秒以内なら取り込めている
SETTLE_SEC = 30  # (9)：直したあと 30 秒まで待つ
LAWFUL = settings(
    max_examples=300,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)


class _Stop(Exception):
    """見張りの仕事を、決めた回数で止めるための印（本物は取り消しで止まる）。"""


class _Logs(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


#: 機器 1 つの 1 回ぶんの様子：確かめない（設定が無い）、使える、直せば使える、直しても使えない、直す手が落ちる。
STATE = st.sampled_from(["none", "ok", "ok", "fixable", "broken", "raises"])
ROUNDS = st.lists(st.lists(STATE, min_size=1, max_size=3), min_size=1, max_size=12)


class _Item:
    """見張る機器の偽（`device_watch.Item` の口）。回ごとの様子は見張りの仕事の外から入れる。"""

    def __init__(self, name: str) -> None:
        self.name = name
        self.state = "ok"
        self.fixed = False
        self.repairs = 0

    def check(self) -> "bool | None":
        if self.state == "none":
            return None
        return self.state == "ok" or self.fixed

    async def repair(self) -> None:
        self.repairs += 1
        if self.state == "raises":
            raise RuntimeError("直す命令が落ちた")
        self.fixed = self.state == "fixable"


@LAWFUL
@given(ROUNDS)
def test_the_watch_checks_repairs_logs_and_paces_as_decided(rounds):
    width = max(len(r) for r in rounds)
    items = [_Item(f"機器{i}") for i in range(width)]
    slept: list[float] = []
    logs = _Logs()
    log = logging.getLogger(device_watch.__name__)
    log.addHandler(logs)
    old = log.level
    log.setLevel(logging.DEBUG)
    seen: list[tuple[list[str], list[int], int]] = []  # 回ごと：様子、直した回数、記録の数

    def arrange(k: int) -> None:
        # k 回目の確かめの前に、機器の様子を入れる（並びの外の機器は使える）。
        for i, it in enumerate(items):
            it.state = rounds[k][i] if i < len(rounds[k]) else "ok"
            it.fixed = False
            it.repairs = 0

    async def sleep(sec: float) -> None:
        slept.append(sec)
        if len(slept) > 1:
            seen.append(
                ([it.state for it in items], [it.repairs for it in items], len(logs.records))
            )
        if len(slept) > len(rounds):
            raise _Stop
        arrange(len(slept) - 1)
        logs.records.clear()

    try:
        asyncio.run(device_watch.run(items, cfg=DeviceWatchConfig(), sleep=sleep))
    except _Stop:
        pass
    finally:
        log.removeHandler(logs)
        log.setLevel(old)
    # (6)：最初の確かめは起動の 60 秒後。そのあと、確かめのたびに間隔だけ待つ。
    assert slept[0] == FIRST_SEC
    assert len(slept) == len(rounds) + 1
    interval = None
    for k, ((states, repairs, _n), wait) in enumerate(zip(seen, slept[1:])):
        assert states[: len(rounds[k])] == rounds[k]
        for st_, n in zip(states, repairs):
            # (2)：使えないものだけを直す。確かめないもの（設定が無い）と使えるものは直さない。
            assert n == (1 if st_ in ("fixable", "broken", "raises") else 0), (states, repairs)
        trouble = any(s in ("fixable", "broken", "raises") for s in states)
        # (3)(5)：間隔は最初 5 分、すべて使えていれば倍（最大 4 時間）、直したときも直せなかったときも 5 分に戻す。
        interval = BASE_SEC if interval is None or trouble else min(interval * 2, MAX_SEC)
        assert wait == interval, (k, states, slept)


def test_logs_say_what_was_repaired_and_warn_only_on_failure():
    # (2)：直したことは INFO、直せなかったときだけ WARNING。使えたものは何も残さない。
    for states in (
        ["ok"],
        ["fixable"],
        ["broken"],
        ["raises"],
        ["none", "ok", "fixable", "broken"],
    ):
        items = []
        for i, s in enumerate(states):
            it = _Item(f"機器{i}")
            it.state = s
            items.append(it)
        logs = _Logs()
        log = logging.getLogger(device_watch.__name__)
        log.addHandler(logs)
        old = log.level
        log.setLevel(logging.DEBUG)
        try:
            res = asyncio.run(device_watch.check_once(items))
        finally:
            log.removeHandler(logs)
            log.setLevel(old)
        for it in items:
            about = [r for r in logs.records if it.name in r.getMessage()]
            levels = sorted({r.levelno for r in about if r.levelno >= logging.INFO})
            if it.state == "fixable":
                assert levels == [logging.INFO] and it.name in res.repaired, (states, about)
            elif it.state in ("broken", "raises"):
                assert logging.WARNING in levels and it.name in res.failed, (states, about)
            else:
                assert levels == [] and it.name not in res.repaired + res.failed, (states, about)


#: 取り込みの機器（マイク、カメラ）：いまの古さ（秒・None は確かめない）、直す手の返り（False は手を打たなかった）、
#: 直したあと新しい映像や音が来るまでの秒（None は来ない）、直す手が非同期か。
FRESH = st.tuples(
    st.one_of(st.none(), st.sampled_from([0.0, 59.0, 60.0, 60.5, 61.0, 3600.0])),
    st.sampled_from([None, True, False]),
    st.one_of(st.none(), st.integers(0, 40)),
    st.booleans(),
)


@LAWFUL
@given(FRESH)
def test_a_fresh_device_is_judged_by_age_and_waited_for_after_repair(case):
    age0, returns, comes_after, is_async = case
    clock = {"t": 0.0, "repaired_at": None}

    def age() -> "float | None":
        if age0 is None:
            return None
        at = clock["repaired_at"]
        if at is not None and comes_after is not None and clock["t"] - at >= comes_after:
            return 0.0
        return age0 + clock["t"]

    def repair_sync():
        clock["repaired_at"] = clock["t"]
        return returns

    async def repair_async():
        return repair_sync()

    async def sleep(sec: float) -> None:
        clock["t"] += sec

    item = device_watch.Fresh(
        "カメラ",
        age,
        repair_async if is_async else repair_sync,
        stale_sec=STALE_SEC,
        settle_sec=float(SETTLE_SEC),
        sleep=sleep,
    )
    # (7)：最後の映像や音が 60 秒以内なら使える（ちょうど 60 秒も）。古さが分からなければ確かめない。
    assert item.check() == (None if age0 is None else age0 <= STALE_SEC)
    if age0 is None or age0 <= STALE_SEC:
        return
    asyncio.run(item.repair())
    waited = clock["t"]
    if returns is False:
        # (9)・§3.3：直す手を打たなかったときは待たない。
        assert waited == 0
    else:
        # (9)：新しい映像や音が来るのを 30 秒まで、1 秒おきに見て待ち、来たらそこでやめる。
        want = SETTLE_SEC if comes_after is None else min(comes_after, SETTLE_SEC)
        assert waited == want, (case, waited)


#: スピーカーの偽の世界：機器があるか、いまの使い方、`pro-audio` が選べるか、その番号、機器の番号、
#: 使い方を変えたあと出口が現れるまでに要る待ちの回数（None は現れない）、既定の出口がスピーカーか。
WORLD = st.tuples(
    st.booleans(),
    st.sampled_from(["off", "pro-audio"]),
    st.booleans(),
    st.integers(1, 9),
    st.integers(30, 90),
    st.one_of(st.none(), st.integers(1, 8)),
    st.booleans(),
)
NAME = "YVC-300"


class _Sound:
    """`wpctl` と `pw-dump` の偽。使い方を変えると、前の出口は消え、新しい番号の出口があとから現れる。"""

    def __init__(self, world) -> None:
        has, profile, enum_pro, pro_index, dev_id, appear, default_is_ours = world
        self.has = has
        self.profile = profile
        self.enum_pro = enum_pro
        self.pro_index = pro_index
        self.dev_id = dev_id
        self.appear = appear
        self.dumps_since_change = 0
        self.sink_id = dev_id + 100 if profile == "pro-audio" and appear is not None else None
        self.old_sink = dev_id + 50  # 使い方を変える前の出口（変えると消える）
        self.default = "ours" if default_is_ours else "other"
        self.calls: list[list[str]] = []
        self.changed = False

    def sinks(self) -> list[dict]:
        out = [
            {
                "id": 7,
                "type": "PipeWire:Interface:Node",
                "info": {
                    "props": {
                        "media.class": "Audio/Sink",
                        "node.description": "内部オーディオ アナログステレオ",
                    }
                },
            }
        ]
        ours = None
        if self.has and self.changed:
            if self.appear is not None and self.dumps_since_change >= self.appear:
                ours = self.dev_id + 100
        elif self.has and self.profile == "pro-audio" and self.sink_id is not None:
            ours = self.sink_id
        elif self.has and not self.changed and self.profile != "pro-audio":
            ours = self.old_sink
        if ours is not None:
            out.append(
                {
                    "id": ours,
                    "type": "PipeWire:Interface:Node",
                    "info": {
                        "props": {"media.class": "Audio/Sink", "node.description": f"{NAME} Pro"}
                    },
                }
            )
        return out

    def __call__(self, cmd: list[str]) -> str:
        self.calls.append(cmd)
        if cmd[0] == "pw-dump":
            if self.changed:
                self.dumps_since_change += 1
            objs = self.sinks()
            if self.has:
                enum = [{"index": 0, "name": "off"}] + (
                    [{"index": self.pro_index, "name": "pro-audio"}] if self.enum_pro else []
                )
                objs.append(
                    {
                        "id": self.dev_id,
                        "type": "PipeWire:Interface:Device",
                        "info": {
                            "props": {"device.description": f"{NAME} USB"},
                            "params": {"Profile": [{"name": self.profile}], "EnumProfile": enum},
                        },
                    }
                )
            return json.dumps(objs)
        if cmd[:2] == ["wpctl", "inspect"]:
            desc = f"{NAME} Pro" if self.default == "ours" else "内部オーディオ アナログステレオ"
            return f'id 7, type PipeWire:Interface:Node\n  * node.description = "{desc}"\n'
        if cmd[:2] == ["wpctl", "set-profile"]:
            self.profile = "pro-audio"
            self.changed = True
            self.dumps_since_change = 0
            return ""
        return ""


@LAWFUL
@given(WORLD)
def test_the_speaker_is_checked_and_repaired_as_written(world):
    sound = _Sound(world)
    # §3.1 確かめ方：既定の出口の説明に、機器の名前が入っているか。名前の設定が無ければ確かめない。
    assert device_watch.speaker_ok(NAME, sound) == (sound.default == "ours")
    assert device_watch.Speaker(lambda: "", sound).check() is None
    sound.calls.clear()
    slept: list[float] = []
    device_watch.repair_speaker(NAME, sound, sleep=slept.append)
    sets = [c for c in sound.calls if c[:2] == ["wpctl", "set-profile"]]
    defaults = [c for c in sound.calls if c[:2] == ["wpctl", "set-default"]]
    has, profile, enum_pro, pro_index, dev_id, appear, _ = world
    if not has:
        # 機器が無ければ、何も変えない。
        assert sets == [] and defaults == [] and slept == []
        return
    if profile != "pro-audio":
        if not enum_pro:
            # `pro-audio` が選べなければ、何も変えない。
            assert sets == [] and defaults == [] and slept == []
            return
        # §3.1 の 1・2：番号は `pw-dump` から引き、`pro-audio` でなければ `wpctl set-profile <機器> <pro-audio>`。
        assert sets == [["wpctl", "set-profile", str(dev_id), str(pro_index)]]
    else:
        assert sets == []
    # §3.1 の 3：出口が現れるのを 1 秒おきに 5 回まで待つ。
    assert all(s == 1.0 for s in slept) and len(slept) <= 5
    if profile == "pro-audio":
        reach = (
            appear is not None
        )  # 使い方がそのままなら、出口はあるか無いか（現れるのを待っても変わらない）
    else:
        # 待つ前に一度引き、待つたびに引き直す。使い方を変えたあとは、変える前の出口の番号を使わない。
        reach = appear is not None and appear <= 5
    # 待つ前に一度引くので、出口がもうあれば待たない。待つのは現れるまで（変えたあとなら要る回数）、現れなければ 5 回。
    if profile == "pro-audio":
        assert len(slept) == (0 if appear is not None else 5), (world, slept)
    else:
        assert len(slept) == (appear if appear is not None and appear <= 5 else 5), (world, slept)
    if reach:
        # §3.1 の 4：現れた出口を既定の出口にする。
        assert defaults == [["wpctl", "set-default", str(dev_id + 100)]], (world, sound.calls)
    else:
        assert defaults == [] and len(slept) == 5, (world, sound.calls)
