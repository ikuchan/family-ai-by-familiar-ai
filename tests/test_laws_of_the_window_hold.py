"""状態図が会話の窓を保つ道が、設計文書の約束を守るか（出-eo・`設計方針_守るべき振る舞いの検証` §4.7）。

law は設計文書の文だけから起こす。

- 窓は、求めが開いているあいだ（考えているあいだも、答えているあいだも）閉じない。答えのあと 10 秒で閉じるのはいまどおり
  （書き留めのあいだは保たない）。窓が閉じているときに求めが開いても、窓は開けない（`課題9` §7.4・端-b 段 1-い）。
- 話しているあいだ窓を保ち、話し終わりから 10 秒で閉じる。話し始めに窓が閉じていれば触らない（`設計方針_話していいかの決まり`・
  環-aw 第 5 段）。

「保つ」は、閉じる時刻がふつうの窓（10 秒）より先で、上限（600 秒）より先でないこととして見る。上限は、求めの閉じが届かずに
止まったときの安全弁で、いつから数えるかは law にしない（決定 14 を取り下げた・§4.7。保ち始めから数えると、長い答えの
途中で窓が閉じ、10/07 と 11/25 の本人の決定に反する）。
"""

from __future__ import annotations

import asyncio
import logging
import time

from hypothesis import given
from hypothesis import strategies as st

from familiar_agent.loop.paju_state import PajuState
from tests.test_laws_of_the_state_chart import LAWFUL, _head, _ids, _producible

SPAN = 10.0  # 文書の窓の長さ（秒）
SLACK = 1.0  # 事象のあいだに過ぎる時間の余り（秒）
#: 保つときの上限（秒）。`設計方針_パジュの状態` の対応表「上限（`HOLD_CAP_SEC`＝600 秒）の先に置く」「求めの閉じが届かなくても、
#: 上限で閉じる」。いつから数えるかは law にしないが、上限より先には置かない（見直しの指摘）。
CAP = 600.0
STEPS = st.lists(
    st.sampled_from(
        [
            "open",  # 名前を聞いた（窓を開ける）
            "lapse",  # 窓が切れた（切れたあとの列も作る・見直しの指摘）
            "request_opened",
            "speech_began",
            "speech_ended",
            "request_closed",
            "voice_began",
            "voice_ended",
        ]
    ),
    max_size=20,
)


async def _walk(steps: "list[str]") -> "str | None":
    sm = PajuState()
    await sm.start()
    req = answered = voice = False  # 文書の模型：求めが開いているか、答え終えたか、声が話しているか
    held_until = None  # 保っていたときの閉じる時刻（保ち終わりを見分ける）
    for n, e in enumerate(steps):
        now = time.monotonic()
        was_open = sm.wake.is_open(now)
        if e == "open":
            await sm.open_window(now)
        elif e == "lapse":
            if not was_open:
                continue
            sm.wake.close()  # 窓が切れた（上限に届いた・10 秒が過ぎた。時計は進めず、閉じて切れたと送る）
            await sm.fire("window_lapsed")
            held_until = None
            continue
        else:
            head = _head(_ids(sm))
            if e == "voice_began" and voice or e == "voice_ended" and not voice:
                continue  # 声は始まりと終わりの組で送る
            if e not in ("voice_began", "voice_ended") and not _producible(e, head):
                continue
            if e == "request_closed" and not req:
                continue
            await sm.fire(e, played=True) if e == "voice_ended" else await sm.fire(e)
            if e == "request_opened":
                req, answered = True, False
            elif e == "speech_began":
                answered = False  # 同じ求めでもう一度言い始めた（答えているあいだは閉じない）
            elif e == "speech_ended":
                answered = True  # 書き留めに入る（求めはまだ開いている）
            elif e == "request_closed":
                req = False
            elif e == "voice_began":
                voice = True
            elif e == "voice_ended":
                voice = False
        now = time.monotonic()
        is_open = sm.wake.is_open(now)
        left = sm.wake.until - now
        holding = (req and not answered) or voice
        where = f"{n} 番目の {e}"
        if e != "open" and not was_open and is_open:
            return f"{where}：閉じている窓を、求めや声で開けた"
        if was_open and not is_open:
            return (
                f"{where}：開いていた窓が、事象で閉じた"  # 閉じるのは切れたときだけ（見直しの指摘）
            )
        if not is_open:
            held_until = None
            continue
        if holding:
            if left <= SPAN + SLACK:
                return f"{where}：保つときなのに、閉じる時刻が 10 秒のうち（残り {left:.1f} 秒）"
            if left > CAP + SLACK:
                return f"{where}：保つときに、閉じる時刻を上限より先に置いた（残り {left:.1f} 秒）"
            held_until = sm.wake.until
        else:
            if left > SPAN + SLACK:
                return (
                    f"{where}：保つときでないのに、閉じる時刻が 10 秒より先（残り {left:.1f} 秒）"
                )
            if held_until is not None and left < SPAN - SLACK:
                # 保ち終わりは、そこから 10 秒（早く閉じない・見直しの指摘）
                return f"{where}：保ち終えたのに、閉じる時刻が 10 秒より手前（残り {left:.1f} 秒）"
            held_until = None
    return None


def _check(steps: "list[str]") -> "str | None":
    before = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        return asyncio.run(_walk(steps))
    finally:
        logging.disable(before)


@LAWFUL
@given(STEPS)
def test_the_window_hold_keeps_the_laws_of_the_design(steps):
    assert _check(steps) is None
