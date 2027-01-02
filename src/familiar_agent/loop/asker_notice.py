"""頼んだ人に、遅れて来た答えを伝える（環-bw・2027-01-01 本人「次にその人を見たときに話しかける」・`設計方針_clに頼む`）。

頼んだ人だと、声か顔で分かったときだけ中身を言う（`agent.is_here`）。だれかが来たのに、だれか分からなければ、名前だけ呼ぶ。
返事の声でその人だと分かれば、次の回に中身を言う。ほかの家族だと分かっているあいだは、何も言わない。

答えは頼み中の行（`core/cl_requests`）に持ったままにし、声になったのを確かめてから外す。ここが持つのは、いま伝えている最中かと、
だれかが来てからの時刻だけで、消えても同じ答えをもう一度言うだけである（`設計方針_パジュの状態` §3.7 の「伝えている」）。
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from ..core import cl_requests
from . import prefetch

logger = logging.getLogger(__name__)

#: 伝えた求めが閉じた知らせが来ないとき（途中で打ち切られた）、もう一度伝えるまで（秒・仮）。
GIVE_UP_SEC = 600.0
#: 声にならなかったとき、もう一度伝えるまで（秒・仮）。続けて失敗したら倍にし、`GIVE_UP_SEC` まで延ばす。
RETRY_SEC = 60.0
#: 発話前の検査に何回止まったら、口へ返すか（仮）。声の合成や LLM が使えないだけなら数えず、持ち続ける。
TRIES = 3
#: だれも居ない時間がこれより長ければ、次に居るのを「来た」と数える（秒・仮）。カメラの見失いで数えないため。
AWAY_SEC = 300.0
#: 来てから名前を呼ぶまで待つ長さ（秒・仮）。そのあいだに話せば、声でだれか分かる。だれか分かっていた人が見えなくなったときは、
#: 同じ人がまだ居るとみて `AWAY_SEC` のあいだ呼ばない（顔の持ち時間は 10 秒で切れる）。
LOOK_SEC = 5.0
#: 1 つの答えを、主LLM に考えさせる回数（仮・環-bz）。そのあとは届いた文で伝える。
THINK_MAX = 2


@dataclass(frozen=True)
class Relay:
    """主LLM が考えて伝える、遅れた答えの宛先（環-bz）。`device` が空なら家。`request` と `name` は頼みの文と頼んだ相手。"""

    device: str
    person: str
    who: str
    request: str
    name: str
    whole: int = 0  # 詳しく頼まれた答えの字数（縮めずに言う）。縮めてよければ 0


@dataclass(frozen=True)
class Notice:
    """機器の求めに添える印。`still` は始める直前に、まだ伝えてよいかを聞く。`told` は、声になったら真、声に
    ならなければ偽、始めなかったら None で 1 度だけ呼ばれる。`refused` は、発話前の検査に止まったときに `told` の前に呼ばれる。"""

    still: "Callable[[], bool]"
    told: "Callable[[bool | None], None]"
    refused: "Callable[[], None]" = lambda: None
    relay: "Relay | None" = None


def _key(n: dict) -> str:
    return f"{n['id']}#{n['count']}" if n["kind"] == "progress" else str(n["id"])


class AskerNotices:
    def __init__(self, agent: Any, ip: Any, dif: Any, may_notify: "Callable[[], bool]") -> None:
        self._agent, self._ip, self._dif, self._may_notify = agent, ip, dif, may_notify
        self._told: set[str] = set()  # 声になった知らせ。行から外せたら消す
        self._wait_until = 0.0  # この時刻までは、次の知らせを積まない
        self._came = 0.0
        self._here_at: "float | None" = None
        self._known_at: "float | None" = None  # だれか分かっていた最後の時刻
        self._called = False  # 来てから、もう名前を呼んだか
        self._uncounted = False
        self._now = 0.0  # いちばん新しい回の時刻
        self._pushed = 0  # 積んだ数。前に積んだ求めが待ち行列に残っていても、2 度言わない
        self._failed: dict[str, int] = {}  # 発話前の検査に止まった回数
        self._retry = RETRY_SEC
        # 主LLM で伝えられなかった答え。次は考えずに、届いた文で伝える（環-bz）
        self._plain: set[str] = set()
        self._thought: dict[str, int] = {}  # 考える求めにした回数

    async def round(self, notices: "list[dict]", now: float, at: datetime) -> None:
        """知らせを見て、伝えられるものを 1 つだけ積む。"""
        self._now = now
        here = bool(self._agent._someone_here())
        if here:
            if self._here_at is None or now - self._here_at > AWAY_SEC:
                self._came, self._called = now, False
            self._here_at = now
        if self._agent.someone_known():
            self._known_at = now
        if self._uncounted and await asyncio.to_thread(cl_requests.count_call, at):
            self._uncounted = False
        mine = [n for n in notices if n["person"] and not n["device"]]
        told = [n for n in mine if _key(n) in self._told]
        mine = [n for n in mine if n not in told]
        await self._put_away(told, at)
        over = [n for n in mine if self._failed.get(_key(n), 0) >= TRIES]
        if over:
            mine = [n for n in mine if n not in over]
            await self._drop(over)
        if not mine or now < self._wait_until or not self._may_notify():
            return
        ready = [n for n in mine if self._agent.is_here(n["person"])]
        if ready:
            # 声で言わない人の答えは、どれも同じ一文なので、まとめて 1 度だけ言う。
            first = ready[0]
            quiet = [n for n in ready if n["kind"] == "private" and n["person"] == first["person"]]
            self._tell(quiet if first["kind"] == "private" else [first], now)
        elif (
            here
            and not self._called
            and now - self._came >= LOOK_SEC
            and (self._known_at is None or now - self._known_at >= AWAY_SEC)
        ):
            await self._call([n for n in mine if n["kind"] != "progress"], now, at)

    async def _put_away(self, told: "list[dict]", at: datetime) -> None:
        """声になった知らせを行から外す（途中の知らせは、伝えた数だけを書く）。書けなければ、次の回にまた。"""
        for n in told:
            if n["kind"] == "progress":
                ok = await asyncio.to_thread(cl_requests.heard_progress, n["id"], n["count"])
            else:
                ok = await asyncio.to_thread(cl_requests.forget, [n["id"]], at)
            if ok:
                self._told.discard(_key(n))

    async def _drop(self, over: "list[dict]") -> None:
        """何度も発話前の検査に止まる知らせをあきらめる。答えは口へ返し、途中の知らせは伝えたことにする。"""
        logger.warning("cl：発話前の検査に %d 回止まった %d 件をあきらめる", TRIES, len(over))
        for n in over:
            if n["kind"] == "progress":
                ok = await asyncio.to_thread(cl_requests.heard_progress, n["id"], n["count"])
            else:
                ok = await asyncio.to_thread(cl_requests.give_up, [n["id"]])
            if ok:
                self._failed.pop(_key(n), None)

    def _push(
        self,
        content: str,
        now: float,
        still,
        done,
        *,
        keys: "list[str]",
        passes_gate: bool,
        relay: "Relay | None" = None,
    ) -> None:
        self._wait_until = now + GIVE_UP_SEC
        self._pushed += 1
        mine = self._pushed
        if relay is not None:
            # 考えるあいだに相手が居なくなることが続いても、主LLM を何度も呼ばない
            for k in keys:
                self._thought[k] = self._thought.get(k, 0) + 1

        def told(spoken: "bool | None") -> None:
            if spoken:
                self._retry = RETRY_SEC
                done()
            elif relay is not None:
                # 積んだ時に決めると、待っているあいだに届いた文も送って、2 度伝える
                self._plain.update(
                    k for k in keys if spoken is False or self._thought[k] >= THINK_MAX
                )
            if mine != self._pushed:
                return
            # 端末へは、次は届いた文をそのまま送れるので待たない。家は声が出なかったのかもしれないので、あけてやり直す
            wait = spoken is False and (relay is None or not relay.device)
            self._wait_until = self._now + self._retry if wait else 0.0
            if spoken is False:
                self._retry = min(self._retry * 2, GIVE_UP_SEC)

        def refused() -> None:
            for k in keys:
                self._failed[k] = self._failed.get(k, 0) + 1

        self._dif.device(
            prefetch.KIND,
            content,
            passes_gate=passes_gate,
            notice=Notice(
                lambda: mine == self._pushed and self._may_notify() and still(),
                told,
                refused,
                relay,
            ),
        )

    def _tell(self, group: "list[dict]", now: float) -> None:
        person = group[0]["person"]
        keys = [_key(n) for n in group]

        def done() -> None:
            self._told.update(keys)
            self._ip.note_told(person)

        logger.info("cl：頼んだ人だと分かったので、%s %d 件を伝える", group[0]["kind"], len(group))
        # 声で分かった人はカメラに映っていないことがあるので、出口の門（在席）は通り抜ける。
        relay = self._relay(group[0])
        self._push(
            cl_requests.for_asker(group[0]) if relay is None else cl_requests.to_think(group[0]),
            now,
            lambda: self._agent.is_here(person),
            done,
            keys=keys,
            passes_gate=True,
            relay=relay,
        )

    def _relay(self, n: dict) -> "Relay | None":
        """主LLM に考えさせる答えなら宛先。声で言わない人の答え、届かなかった頼み、途中の知らせ、前に主LLM で伝えられなかった
        答えは None（決まった文か、届いた文で伝える）。"""
        if n["kind"] != "answer" or _key(n) in self._plain:
            return None
        whole = len(n["text"]) if n["whole"] else 0
        return Relay(n["device"], n["person"], n["who"], n["request"], n["name"], whole)

    def delivered(self, n: dict) -> bool:
        """端末へ、もう伝えたか。行から外せなくても 2 度伝えないよう、忘れない。"""
        return _key(n) in self._told

    def to_device(self, n: dict, now: float) -> bool:
        """端末から頼まれたことの答えを、主LLM が考えて伝える求めにする（環-bz）。引き受けたら真。

        偽なら、呼び手が届いた文をそのまま送る。家で黙っているあいだと音楽のあいだは引き受けない（求めが入口で止まるため）。
        """
        self._now = now
        key = _key(n)
        relay = self._relay(n)
        if relay is None or not self._may_notify():
            return False
        if now < self._wait_until:
            return True  # ほかの答えを伝えている最中
        logger.info("cl：端末から頼まれたことの答えを、考えてから伝える")
        self._push(
            cl_requests.to_think(n),
            now,
            lambda: self._ip.device_ready(n["device"], n["person"], relaying=True),
            lambda: self._told.add(key),
            keys=[key],
            passes_gate=True,
            relay=relay,
        )
        return True

    def _in_talk(self) -> bool:
        """会話の窓が開いているか。返事を 1 つ終えても、遊びややりとりは続いている。"""
        return self._ip._paju().window_open_at(time.monotonic())

    async def _call(self, waiting: "list[dict]", now: float, at: datetime) -> None:
        """だれか分からない人が居るので、頼んだ人の名前だけを呼ぶ。1 回来るごとに 1 度、1 日 `CALLS_A_DAY` 度まで。"""
        people = {n["person"]: n["who"] for n in waiting if n["who"]}
        if not people or self._uncounted or self._agent.someone_known():
            return
        if self._ip._req.request_id is not None or self._in_talk():
            return  # 話の途中では呼ばない
        if await asyncio.to_thread(cl_requests.calls_today, at) >= cl_requests.CALLS_A_DAY:
            return

        def done() -> None:
            self._called = self._uncounted = True
            self._ip.note_called(people)

        logger.info("cl：だれか分からない人が居るので、頼んだ %d 人の名前を呼ぶ", len(people))
        self._push(
            cl_requests.call_out(list(people.values())),
            now,
            lambda: (
                self._agent._someone_here()
                and not self._agent.someone_known()
                and not self._in_talk()
            ),
            done,
            keys=[],
            passes_gate=False,
        )
