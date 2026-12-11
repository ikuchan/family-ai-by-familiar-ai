"""在席と顔ぶれが、設計文書の約束を守るか（出-eo 第 13 段・`設計方針_守るべき振る舞いの検証` §4.16）。

law は `設計方針_在席と顔ぶれ` §3（在席）・§4（顔ぶれ）・§5（居る）の文から起こす。境目ちょうどの扱い（持ち時間・滞留窓の
ちょうど、見立ての中身、名前の分からない人の札）は、コードの動きを読んで先に同じ文書に書いた。

本物の顔ぶれ表（`PersonMemoryManager`）、本物の自律機構の失効（`Tonic._expire_presence`）、本物の写真の見立ての口
（`InformationProcessing._apply_seen_people`）、本物の在席センサと在席の地図（`OccupancySensor`・`OccupancyMap`）に、
印・見立て・在席・時間の進みの列を流す。時計は 2 つのモジュールの `time` だけを偽にし、0.5 秒刻みで進めるので、
「ちょうど 10 秒」は浮動小数の揺れなしに起きる。カメラにも DB にも触らない。名前は作り名である。

範囲の外：数え直す印のうち、声の照合・名乗り・`/voice` が `set_speaker` に届く道と、§6a の状況による閾値の選び分けは
`loop/event_loop` の中にあり、この試験は流さない（`tests/test_voice_without_occupancy.py` などが見る）。ここでは
`set_speaker` と `refresh_signal` に届いたあとを見る。
"""

from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace
from unittest import mock
from unittest.mock import MagicMock

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from familiar_agent import occupancy_sensor as occ_mod
from familiar_agent import person_memory_manager as pmm_mod
from familiar_agent.agent import EmbodiedAgent
from familiar_agent.config import AgentConfig, CameraConfig
from familiar_agent.core.seen_people import SEEN_CONFIDENCE_MAX
from familiar_agent.loop.event_loop import InformationProcessing
from familiar_agent.loop.tonic import Tonic
from familiar_agent.occupancy_map import OccupancyMap
from familiar_agent.occupancy_sensor import OccupancySensor
from familiar_agent.person_memory_manager import PersonMemoryManager

LAWFUL = settings(
    max_examples=300,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)

#: 文書の値（§3 滞留窓 10 秒・§4 持ち時間 10 秒）。下の試験で設定の既定と同じかを確かめる。
DOC_HOLD = 10.0
DOC_DWELL = 10.0

#: 作り名の家族（名前＝呼び方）と、人物表の id。
FAMILY = {"ゆめこ": "p-yumeko", "カキク": "p-kakiku", "パスタ": "p-pasta"}
FAMILY_MD = "# 一緒に暮らす人たち\n\n" + "\n".join(
    f"## {n}\n\n- **名前**：{n}\n- **呼び方**：{n}\n- **関係**：家族\n" for n in FAMILY
)
PIDS = list(FAMILY.values())
POSES = ["まど", "とびら", "つくえ"]
GUESS = PersonMemoryManager.GUESS_SOURCE
UNKNOWN = PersonMemoryManager.UNKNOWN_KEY_PREFIX

#: 時間の進み。ちょうど持ち時間（10）と、その 0.5 秒あと・前を必ず含める。
STEPS = [0.0, 0.5, 1.0, 3.0, 9.5, 10.0, 10.5, 20.0]


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def time(self) -> float:
        return self.t

    def monotonic(self) -> float:
        return self.t


class Body:
    """本物の `EmbodiedAgent` の「居る」の口だけを借りる器（顔ぶれ表と在席センサは本物）。"""

    _someone_here = EmbodiedAgent._someone_here
    _occupancy = EmbodiedAgent._occupancy

    def __init__(self, pmm, sensor, hold: float) -> None:
        self._pmm = pmm
        self._occupancy_sensor = sensor
        self._family_md = FAMILY_MD
        self.config = SimpleNamespace(presence_hold_sec=hold)


def _defaults() -> tuple[float, float]:
    with mock.patch.dict(os.environ):
        os.environ.pop("PRESENCE_HOLD_SEC", None)
        os.environ.pop("CAMERA_OCCUPANCY_DWELL", None)
        return AgentConfig().presence_hold_sec, CameraConfig().occupancy_dwell_sec


def test_the_written_hold_and_dwell_are_the_defaults():
    """§3 の滞留窓 10 秒と §4 の持ち時間 10 秒が、設定の既定である。"""
    hold, dwell = _defaults()
    assert hold == DOC_HOLD
    assert dwell == DOC_DWELL


# ── 操作の列 ──────────────────────────────────────────────────────────────

_conf = st.sampled_from([0.1, 0.3, 0.6, 0.9, 1.0])
_guess_item = st.fixed_dictionaries(
    {
        "name": st.sampled_from([*FAMILY, "だれか", ""]),
        "confidence": _conf,
    }
)
OPS = st.lists(
    st.one_of(
        st.tuples(st.just("advance"), st.sampled_from(STEPS)),
        st.tuples(st.just("expire"), st.none()),
        st.tuples(st.just("speaker"), st.sampled_from(PIDS)),
        st.tuples(st.just("refresh"), st.sampled_from(PIDS)),
        st.tuples(st.just("guess"), st.lists(_guess_item, max_size=4)),
        st.tuples(st.just("seen"), st.sampled_from(POSES)),
        st.tuples(st.just("checked"), st.sampled_from(POSES)),
    ),
    min_size=10,
    max_size=60,
)


@LAWFUL
@given(ops=OPS)
def test_presence_lives_by_its_own_hold_and_here_is_presence_then_occupancy(ops):
    """§3・§4・§5 の約束を、操作のたびに確かめる。

    - **持ち時間**：T の tick は、最後の印から 10 秒を過ぎた人だけを外し（ちょうど 10 秒は残す）、外した鍵を返す。
      tick までは、切れた人も顔ぶれに残る。在席（カメラ）は見ない。
    - **数え直す印**：話者を付ける・印を数え直す・写真に写る、で数え直す。居ない人の印の数え直しは何もしない。
    - **写真の見立て**：写った人を入れるか数え直すだけで、写っていない人を消さず、話者を付けない（顔ぶれが空でも）。
      すでに居る人の由来は変えず、見立てで入った人の確かさだけを新しい見立ての確かさ（上限つき）にする。空の見立ては
      何もしない。名前の分からない人は 1 番からの札で、写った人数より大きい番号の札は消さない。
    - **話者**：話者を付けたときだけ変わる。持ち時間の切れでも見立てでも変わらない。
    - **在席**：どれかの定点で最後に人を見てから 10 秒以内なら居る（ちょうど 10 秒は居る）。
    - **居る**：顔ぶれが 1 人（札も、tick が外すまでの切れた人も含む）でも居れば居る。居なければ在席で決める。
      2 つの口は同じ答え。
    """
    hold, dwell = _defaults()
    clock = Clock()
    fake_time = SimpleNamespace(time=clock.time, monotonic=clock.monotonic)

    async def go() -> None:
        with (
            mock.patch.object(pmm_mod, "time", fake_time),
            mock.patch.object(occ_mod, "time", fake_time),
        ):
            pmm = PersonMemoryManager(MagicMock(), switch_thresholds={})
            pmm._family_md = FAMILY_MD
            pmm.list_persons = lambda: [{"id": pid, "name": n} for n, pid in FAMILY.items()]
            sensor = OccupancySensor(
                camera=None,
                poses_getter=lambda: POSES,
                detector=None,
                tolerance=0.0,
                window_sec=dwell,
                interval_sec=3.0,
            )
            sensor._map = OccupancyMap(list(POSES), window_sec=sensor._window)
            body = Body(pmm, sensor, hold)
            tonic = Tonic(MagicMock(), agent=body, occupancy=sensor)
            ip = InformationProcessing.__new__(InformationProcessing)
            ip._agent = body

            last: dict[str, float] = {}  # 鍵 → 最後の印の時刻（モデル）
            source: dict[str, str] = {}
            conf: dict[str, float] = {}
            seen_at: dict[str, float] = {}
            speaker: str | None = None

            for op, arg in ops:
                now = clock.t
                if op == "advance":
                    clock.t += arg
                elif op == "expire":
                    before = set(pmm.present_keys())
                    tonic._expire_presence()
                    gone = {k for k, t in last.items() if now - t > hold}
                    for k in gone:
                        del last[k]
                        source.pop(k, None)
                        conf.pop(k, None)
                    # 外したのは持ち時間の切れた鍵だけで、在席が居ても居なくても同じ。tick のあとは切れた人が残らない
                    assert before - set(pmm.present_keys()) == gone
                    assert all(
                        now - pmm._present[k].last_signal_at <= hold for k in pmm.present_keys()
                    )
                elif op == "speaker":
                    await pmm.set_speaker(arg, source="voice")
                    if arg not in last:
                        source[arg] = ""
                        conf[arg] = 1.0
                    last[arg] = now
                    speaker = arg
                elif op == "refresh":
                    pmm.refresh_signal(arg)
                    if arg in last:
                        last[arg] = now
                elif op == "guess":
                    await ip._apply_seen_people(arg)
                    if arg:
                        taken: list[str] = []
                        unknown = 0
                        for item in arg:
                            name = item["name"]
                            if name not in FAMILY:
                                unknown += 1
                                continue
                            if name in taken:
                                continue
                            taken.append(name)
                            pid = FAMILY[name]
                            c = min(SEEN_CONFIDENCE_MAX, item["confidence"])
                            if pid not in last:
                                source[pid] = GUESS
                                conf[pid] = c
                            elif source[pid] == GUESS:
                                conf[pid] = c
                            last[pid] = now
                        for i in range(unknown):
                            key = f"{UNKNOWN}{i + 1}"
                            if key not in last:
                                source[key] = ""
                                conf[key] = SEEN_CONFIDENCE_MAX
                            last[key] = now
                elif op == "seen":
                    sensor._map.mark_seen(arg, now)
                    seen_at[arg] = now
                elif op == "checked":
                    sensor._map.mark_checked(arg, now)

                now = clock.t
                table = pmm._present
                # 顔ぶれ表はモデルと同じ鍵・同じ最後の印・同じ由来と確かさ
                assert set(table) == set(last)
                for k, row in table.items():
                    assert row.last_signal_at == last[k]
                    assert row.source == source[k]
                    assert row.confidence == conf[k]
                    assert row.anonymous == k.startswith(UNKNOWN)
                # 話者は話者を付けたときだけ変わる
                assert pmm._speaker_id == speaker
                # 在席：最後に人を見てから dwell 以内の定点があれば居る
                occupied = any(now - t <= dwell for t in seen_at.values())
                assert sensor.room_occupied() is occupied
                # 居る：顔ぶれが先、在席が 2 番目。2 つの口は同じ答え
                here = bool(last) or occupied
                assert body._someone_here() is here
                assert tonic._someone_here() is here

    asyncio.run(go())


@LAWFUL
@given(offset=st.sampled_from([0.0, 0.5, 9.5, 10.0, 10.5, 11.0, 30.0]))
def test_the_exact_edges_of_hold_and_dwell(offset):
    """ちょうど 10 秒は、顔ぶれにも在席にもまだ居る。10 秒を過ぎたら、どちらも居ない（§3・§4 の境目）。"""
    hold, dwell = _defaults()
    clock = Clock()
    fake_time = SimpleNamespace(time=clock.time, monotonic=clock.monotonic)

    async def go() -> None:
        with (
            mock.patch.object(pmm_mod, "time", fake_time),
            mock.patch.object(occ_mod, "time", fake_time),
        ):
            pmm = PersonMemoryManager(MagicMock(), switch_thresholds={})
            await pmm.set_speaker(PIDS[0], source="voice")
            sensor = OccupancySensor(
                camera=None,
                poses_getter=lambda: POSES,
                detector=None,
                tolerance=0.0,
                window_sec=dwell,
                interval_sec=3.0,
            )
            sensor._map = OccupancyMap(list(POSES), window_sec=sensor._window)
            sensor._map.mark_seen(POSES[0], clock.t)
            body = Body(pmm, sensor, hold)
            tonic = Tonic(MagicMock(), agent=body, occupancy=sensor)
            clock.t += offset
            tonic._expire_presence()
            assert (PIDS[0] in pmm.present_keys()) is (offset <= DOC_HOLD)
            assert sensor.room_occupied() is (offset <= DOC_DWELL)
            # 持ち時間で外しても話者の指定は変えない
            assert pmm._speaker_id == PIDS[0]

    asyncio.run(go())
