"""「右向いて」「左向いて」は、いまの向きから横に決まった角度だけ回る（知-m・2027-01-02 本人「決まった角度だけ右へ回る」）。

前は、その方向で最も近い定点へ動いた。正面から「左」で高い所のテレビへ向き、窓から「左」では動かなかった。
右は pan が小さい側。縦は変えず、定点には寄せない。
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest

from familiar_agent.config import CameraConfig
from familiar_agent.core.completion_kind import NOT_TURNED, TURNED
from familiar_agent.poses import Pose, beside_a_place
from familiar_agent.tools.camera import CameraTool

POSES = [
    Pose("出入口", -0.548, 0.143),
    Pose("押入", -0.254, -0.143),
    Pose("正面", 0.157, -0.143),
    Pose("窓", 0.56, -0.143),
    Pose("テレビ", 0.491, 0.485),
]
STEP = 45 / 170  # pan の全幅 2.0 が 340 度


class _Neck:
    """頼んだ向きへ動く首。"""

    def __init__(self, pan: float, tilt: float) -> None:
        self.at = (pan, tilt)
        self.cam = CameraTool.__new__(CameraTool)
        self.cam._poses = list(POSES)
        self.cam._turn_degrees = 45.0
        self.cam.position = AsyncMock(side_effect=lambda: self.at)
        self.cam._move_lock = asyncio.Lock()
        self.cam._move_to = AsyncMock(side_effect=self._move)
        self.cam.capture = AsyncMock(return_value=("B64", "/tmp/c.jpg"))

    def _move(self, pan: float, tilt: float) -> str:
        self.at = (pan, tilt)
        return "Turned to"

    def look(self, **kw) -> str:
        return asyncio.run(self.cam.call("look", kw))[0]


def test_the_angle_lives_in_the_config():
    assert CameraConfig().turn_degrees == 45.0


@pytest.mark.parametrize(
    ("pan", "tilt"),
    [(0.56, -0.143), (0.157, -0.143), (0.3, 0.2)],  # 窓・正面・登録の無い向き
)
@pytest.mark.parametrize(("direction", "sign"), [("右", -1), ("左", 1)])
def test_it_turns_by_the_angle_and_keeps_the_tilt(pan, tilt, direction, sign):
    neck = _Neck(pan, tilt)
    text = neck.look(direction=direction)
    assert neck.at == (pytest.approx(pan + sign * STEP), tilt)
    assert f"{direction}{TURNED}" in text and "回れない" not in text
    assert not any(p.name in text for p in POSES)


def test_saying_it_again_turns_further_and_back():
    neck = _Neck(0.157, -0.143)
    neck.look(direction="右")
    neck.look(direction="右")
    assert neck.at[0] == pytest.approx(0.157 - 2 * STEP)
    neck.look(direction="左")
    neck.look(direction="左")
    assert neck.at[0] == pytest.approx(0.157)


@pytest.mark.parametrize(("pan", "direction", "end"), [(-0.9, "右", -1.0), (0.9, "左", 1.0)])
def test_near_the_end_it_goes_to_the_end_and_says_so(pan, direction, end):
    neck = _Neck(pan, -0.143)
    text = neck.look(direction=direction)
    assert neck.at == (end, -0.143)
    assert f"{direction}{TURNED}" in text and f"これより{direction}には回れない" in text
    again = neck.look(direction=direction)  # もう端
    assert NOT_TURNED in again and f"これより{direction}には回れない" in again
    assert TURNED not in again and neck.cam._move_to.await_count == 1


def test_up_and_down_still_go_to_a_known_place():
    neck = _Neck(0.56, -0.143)
    neck.look(direction="上")
    assert neck.at == (0.491, 0.485)


def test_beside_a_named_place_still_goes_to_a_known_place():
    neck = _Neck(0.491, 0.485)
    neck.look(direction="右", to_place=True)
    assert neck.at == (0.157, -0.143)


def test_a_turn_asked_while_the_neck_moves_counts_from_where_it_stops():
    async def scenario():
        neck = _Neck(0.3, 0.1)  # 動いている途中の位置
        async with neck.cam._move_lock:
            job = asyncio.create_task(neck.cam.call("look", {"direction": "右"}))
            await asyncio.sleep(0)
            neck.at = (0.491, 0.485)  # 前の動きが着いた
        await job
        return neck.at

    assert asyncio.run(scenario()) == (pytest.approx(0.491 - STEP), 0.485)


@pytest.mark.parametrize(
    ("said", "beside"),
    [
        ("テレビの右を見て", True),
        ("窓より左を見て", True),
        ("テレビのちょっと右を見て", True),
        ("窓のもう少し左を見て", True),
        ("左を見て、窓は開いてる？", False),
        ("正面じゃなくて右を見て、だれかいる？", False),
        ("右向いて", False),
    ],
)
def test_only_a_side_of_a_named_place_goes_to_a_known_place(said, beside):
    assert beside_a_place(POSES, said, "右" if "右" in said else "左") is beside


async def _look(said, tool_input, *, kind="発話", added=(), request=""):
    """`look` を 1 回走らせ、カメラへ渡した引数と、残した見た印を返す。"""
    from tests.test_turning_where_it_was_asked import _ip_with_camera

    _, ip = _ip_with_camera()
    ip._agent._poses = POSES
    ip._req.trigger_kind, ip._req.utterance, ip._req.see_by = kind, said, "主LLM"
    ip._req.added = list(added)
    ip._req.request_text = request or said
    ip._dif.perceive = AsyncMock(return_value=("右のほうを向いた。", "B64"))
    ip._current_pose_name = AsyncMock(return_value="")
    ip._quick_labels = AsyncMock(return_value=["箱"])
    ip._write_seen_mark = AsyncMock(return_value="")
    await ip._run_camera("look", tool_input)
    got = ip._dif.perceive.await_args.args[1], ip._write_seen_mark.await_args.args[0]
    await ip.close()
    return got


@pytest.mark.parametrize(
    ("kind", "said", "to_place"),
    [
        ("発話", "右を見て、何がある？", False),
        ("発話", "テレビの右を見て", True),
        ("情動", "", True),
    ],
)
def test_both_ways_to_ask_for_a_look_pass_the_same_rule(kind, said, to_place):
    """調停の look も主LLM の look も `_run_camera` を通る。回った先に名前が無くても、向きは記録に残す。"""
    asked, mark = asyncio.run(_look(said, {"direction": "右"}, kind=kind))
    assert bool(asked.get("to_place")) is to_place
    assert mark == "右のほうを見た。見えたもの：箱"


def test_the_end_of_the_range_is_still_told_when_something_was_seen():
    from tests.test_turning_where_it_was_asked import _through_intake

    back = ("右のほうを向いた。そこが端で、これより右には回れない。", "B64")
    result, _ = asyncio.run(_through_intake("右を見て、だれかいる？", back))
    assert "これより右には回れない。" in result and "見えたものは" in result
    # 同じ look がもう一度選ばれ、残した文がもう一度取り込まれても消えない
    again, _ = asyncio.run(_through_intake("右を見て、だれかいる？", (result, None)))
    assert "これより右には回れない。" in again


@pytest.mark.parametrize(
    ("said", "added", "direction", "to_place"),
    [
        ("テレビの右を見て", "やっぱり左向いて", "左", False),
        ("右見て", "テレビの右ね", "右", True),
        ("テレビの右を見て", "早くね", "右", True),
        ("テレビの左はもういいから、右を見て", "", "右", False),
    ],
)
def test_words_added_later_decide_where_it_turns(said, added, direction, to_place):
    asked, _ = asyncio.run(_look(said, {"direction": direction}, added=[("a", added)]))
    assert bool(asked.get("to_place")) is to_place


def test_a_question_asked_again_keeps_its_place():
    """「もう一度調べてみてもいい？」に「はい」と答えたときは、元の問いの言葉で決める。"""
    asked, _ = asyncio.run(
        _look("はい", {"direction": "右"}, request="テレビの右を見て、何がある？")
    )
    assert asked.get("to_place") is True


def test_a_place_it_did_not_reach_is_not_written_down():
    """向きの欄に定点の名前が来て、着かずに撮ったら、その場所を見たとは残さない。"""
    _, mark = asyncio.run(_look("出入口見て", {"direction": "出入口"}))
    assert mark == "見えたもの：箱"
