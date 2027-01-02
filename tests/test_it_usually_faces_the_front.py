"""ふだんは正面を向き、正面を離れて 5 分たったら黙って戻る（知-m・2027-01-02・本人「基本は正面を見ていて…5分でもとに戻してほしい」）。"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from familiar_agent.loop.tonic import Tonic
from familiar_agent.poses import Pose
from familiar_agent.tools.camera import CameraTool

FRONT = Pose("正面", 0.157, -0.143)
WINDOW = Pose("窓", 0.56, -0.143)


class _Home:
    """偽の家：いまの首の向き、頭と窓の様子を持つ。時刻は渡す。"""

    def __init__(self, at=(0.157, -0.143), poses=(FRONT, WINDOW)) -> None:
        self.at, self.idle, self.window = at, True, False
        self.cam = SimpleNamespace(
            position=AsyncMock(side_effect=lambda: self.at),
            move_to=AsyncMock(side_effect=self._go),
            last_turned_at=None,
        )
        sm = SimpleNamespace(
            is_head_idle=lambda: self.idle, window_open_at=lambda _now: self.window
        )
        camera = SimpleNamespace(home_pose="正面", home_return_sec=300.0, pose_tolerance=0.02)
        agent = SimpleNamespace(
            _camera=self.cam,
            _poses=list(poses),
            paju_state=sm,
            config=SimpleNamespace(camera=camera),
        )
        self.tonic = Tonic(MagicMock(), agent=agent)

    async def _go(self, pan: float, tilt: float) -> str:
        self.at = (pan, tilt)
        return "Turned"

    def turn(self, at, now: float) -> None:
        """頼まれたか見回りで、その時刻に首が動いた。"""
        self.at, self.cam.last_turned_at = at, now

    def see(self, *times: float) -> int:
        """その時刻に 1 回ずつ見て、いままでに首を戻した回数を返す。"""
        for now in times:
            asyncio.run(self.tonic._face_home(now))
        return self.cam.move_to.await_count


@pytest.mark.parametrize("away", [(0.56, -0.143), (-0.108, -0.143), (0.157, 0.4)])
def test_it_returns_to_the_front_after_five_minutes(away):
    """名前のある向きでも、名前の無い向きでも、縦だけ違っても戻る。"""
    home = _Home()
    home.turn(away, 10)
    assert home.see(20, 300) == 0
    assert home.see(310) == 1 and home.at == (0.157, -0.143)
    assert home.see(320, 1000) == 1  # 着いたら、もう動かさない


def test_another_turn_starts_the_count_again():
    home = _Home()
    home.turn((0.56, -0.143), 10)
    home.see(190)
    home.turn((0.295, -0.143), 200)
    assert home.see(320, 490) == 0
    assert home.see(500) == 1


@pytest.mark.parametrize("busy", ["考えている", "窓が開いている"])
def test_it_waits_until_the_talk_is_over(busy):
    home = _Home()
    home.turn((0.56, -0.143), 10)
    home.idle, home.window = busy != "考えている", busy == "窓が開いている"
    assert home.see(310, 400) == 0
    home.idle, home.window = True, False
    assert home.see(410) == 1


def test_it_faces_the_front_right_after_starting():
    assert _Home(at=(0.56, -0.143)).see(0) == 1


def test_a_neck_that_refuses_is_not_asked_every_time():
    home = _Home(at=(0.56, -0.143))

    async def refuse(_pan, _tilt):
        home.cam.last_turned_at = 0.0  # 断られても、本物のカメラは試した時刻を残す
        return "Camera move failed: x"

    home.cam.move_to = AsyncMock(side_effect=refuse)
    assert home.see(0, 10, 290) == 1
    assert home.see(300) == 2


def test_a_turn_asked_right_after_starting_is_kept_for_five_minutes():
    """起動してすぐ話しかけられ、正面を向く前に頼まれた向きは、5 分保つ。"""
    home = _Home(at=(0.491, 0.485))
    home.window = True
    assert home.see(0) == 0
    home.turn((0.56, -0.143), 15)
    home.window = False
    assert home.see(30, 300) == 0
    assert home.see(315) == 1


@pytest.mark.parametrize("fails", [False, True])
def test_the_camera_keeps_when_it_last_turned(fails):
    """もう向いている向きを頼まれたときも、断られたときも、そこから数え直せるように時刻を残す。"""

    async def scene():
        cam = CameraTool("x")
        cam._ensure_connected = AsyncMock(return_value=True)
        cam.position = AsyncMock(return_value=(0.56, -0.143))
        cam._ptz = MagicMock()
        cam._ptz.AbsoluteMove = AsyncMock(side_effect=RuntimeError("x") if fails else None)
        before = cam.last_turned_at
        await cam.move_to(0.56, -0.143)
        return before, cam.last_turned_at

    before, after = asyncio.run(scene())
    assert before is None and after is not None


def test_nothing_moves_without_a_front_or_a_reading():
    assert _Home(at=(0.56, -0.143), poses=[WINDOW]).see(0, 400) == 0
    assert _Home(at=None).see(0, 400) == 0


def test_the_loop_does_not_wait_for_the_neck():
    """首は着くまで数秒かかる。待つと、鳴らすタイマーが遅れる。同時に 2 つは動かさない。"""

    async def scene():
        home = _Home(at=(0.56, -0.143))
        gate = asyncio.Event()

        async def slow(_pan, _tilt):
            await gate.wait()
            return "Turned"

        home.cam.move_to = AsyncMock(side_effect=slow)
        home.tonic._start_face_home(0.0)
        await asyncio.sleep(0.01)
        home.tonic._start_face_home(20.0)
        await asyncio.sleep(0.01)
        count = home.cam.move_to.await_count
        gate.set()
        await home.tonic.close()
        return count

    assert asyncio.run(scene()) == 1
