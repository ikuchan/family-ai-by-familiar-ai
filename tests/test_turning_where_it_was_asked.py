"""「窓のほう向いて」「右向いて」に、頼まれた所へ、すぐ向く（知-m・2027-01-01 実機 22:32、22:33）。

- 「窓のほう向いて」に書き手が行き先を「左」と書き、隣の押入で止まった。言葉に定点の名前があれば、機械がそれを使う。
- 「向いて」だけのときは写真の読み取り（約 2.3 秒）を待たず、見えたものも長く話さない。
- 右端で「右向いて」と言うと首は動かない。その帰りを Jev に聞き、時間切れで主LLM へ回って約 10 秒かかった。
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from familiar_agent.core.completion_kind import kind_of
from familiar_agent.poses import Pose, asked_pose, asked_target, only_turn

from tests.test_look_returns_like_see import _ip_with_camera

POSES = [
    Pose("出入口", -0.548, 0.143),
    Pose("押入", -0.254, -0.143),
    Pose("正面", -0.078, -0.143),
    Pose("窓", 0.194, -0.143),
]


@pytest.mark.parametrize(
    ("said", "name"),
    [
        ("窓のほう向いて", "窓"),
        ("パジュ、窓のほう見て", "窓"),
        ("押入を見て", "押入"),
        ("右向いて", ""),
        ("窓の右を見て", ""),  # 名前と向きの両方：書き手の読みに任せる
        ("窓と押入を見て", ""),  # 名前が 2 つ：任せる
        ("窓の反対を向いて", ""),  # 名前は目印でしかない
        ("窓の隣を見て", ""),
        ("窓のほう見ないで", ""),  # 断りの形
        ("窓のほう見てないで", ""),
        ("窓のほう向いて下さい", "窓"),  # 「下」の字が向きではない
        ("窓のほう見てなにがあるか教えて", "窓"),
        ("窓じゃなくて別のほう向いて", ""),
    ],
)
def test_the_place_in_the_words_is_found(said, name):
    assert asked_pose(POSES, said) == name


@pytest.mark.parametrize(
    ("said", "only"),
    [
        ("右向いて", True),
        ("窓のほう向いて", True),
        ("カメラ、左に向けて", True),
        ("窓のほう見て", False),
        ("右を向いて、何があるか教えて", False),
        ("右向いて。だれかいる？", False),
        ("パジュ、もっと右を向いてください。", True),
        ("右向いて下さい", True),
        ("右向いて、鍵を探して", False),
        ("鍵を探して、右向いて", False),
        ("窓のほう向いて、雨が降ってるか確かめて", False),
        ("", False),
    ],
)
def test_turning_only_is_told_from_looking(said, only):
    assert only_turn(POSES, said) is only


def _dispatched(said: str, tool_input: dict, kind: str = "発話") -> dict:
    from familiar_agent.loop.arbiter import Decision

    _, ip = _ip_with_camera()
    ip._agent._poses = POSES
    ip._req.trigger_kind = kind
    with patch.object(ip, "_start_lookup") as start:
        asyncio.run(
            ip._dispatch_arbiter_action(
                Decision(branch="action", action="look", tool_input=tool_input), utterance=said
            )
        )
    return start.call_args.args[1]


def test_the_named_place_wins_over_a_wrong_direction():
    assert _dispatched("窓のほう向いて", {"direction": "左"}) == {"pose": "窓"}


def test_a_plain_direction_is_left_alone():
    assert _dispatched("右向いて", {"direction": "右"}) == {"direction": "右"}


def test_a_patrol_is_not_changed_by_words():
    assert _dispatched("窓のほう向いて", {"pose": "押入"}, kind="情動") == {"pose": "押入"}


def test_a_second_look_may_go_elsewhere():
    from familiar_agent.loop.event_loop import Lookup

    _, ip = _ip_with_camera()
    ip._agent._poses = POSES
    ip._req.trigger_kind = "発話"
    ip._req.lookups.append(Lookup(index=1, action="look", query="窓を見に行く", generation=0))
    assert ip._fill_look_target({"pose": "押入"}, said="窓のほう見て") == {"pose": "押入"}


def test_words_added_later_may_change_the_place():
    _, ip = _ip_with_camera()
    ip._agent._poses = POSES
    ip._req.trigger_kind = "発話"
    ip._req.added.append("やっぱり押入のほう見て")
    assert ip._fill_look_target({"pose": "押入"}, said="窓のほう見て") == {"pose": "押入"}


def _looked(said: str):
    async def scenario():
        a, ip = _ip_with_camera()
        a._poses = POSES
        ip._req.see_by = "調停"
        ip._req.utterance = said
        ip._write_seen_mark = AsyncMock()
        ip._apply_seen_people = AsyncMock()
        gate = asyncio.Event()

        async def read(*_a, **_kw):
            await gate.wait()
            return ["閉じたふすま"], [{"name": "パパ", "confidence": 0.9}]

        with patch("familiar_agent.loop.event_loop.read_photo", read):
            job = asyncio.create_task(ip._run_camera("look", {"direction": "右"}))
            done, _ = await asyncio.wait({job}, timeout=0.3)
            waited = not done
            gate.set()
            out = await job
            await asyncio.gather(*ip._background_tasks)
        marks, people = ip._write_seen_mark.await_count, ip._apply_seen_people.await_count
        await ip.close()
        return out, waited, marks, people

    return asyncio.run(scenario())


def test_turning_only_does_not_wait_for_the_photo():
    out, waited, marks, people = _looked("右向いて")
    assert not waited and "押入のほうを向いた" in out and "見えたもの" not in out
    assert marks == 1 and people == 1  # 見た印と顔ぶれは、裏で残る


def test_looking_still_waits_for_the_photo():
    out, waited, _, _ = _looked("右を見て")
    assert waited and "閉じたふすま" in out


async def _through_intake(
    said: str, back: "tuple[str, str | None]", *, added: str = "", kind: str = "発話"
):
    """道具を投げてから、返りが取込を通って完了の分けに届くまで（取込は写真つきの返りを決まった文に替える）。"""
    from familiar_agent.loop.event_loop import Lookup
    from familiar_agent.loop.workspace import returned_lookups

    a, ip = _ip_with_camera()
    a._poses = POSES
    a._camera.call = AsyncMock(return_value=back)
    ip._req.see_by = "調停"
    ip._req.utterance = said
    ip._req.trigger_kind = kind
    look = Lookup(index=1, action="look", query="右を見に行く", generation=ip._request_generation)
    ip._req.lookups.append(look)
    with patch("familiar_agent.loop.event_loop.read_photo", AsyncMock(return_value=(["机"], []))):
        await ip._run_lookup("look", {"direction": "右"}, "右を見に行く", None, 1)
    if added:
        ip._req.added.append(added)
    ip._drained_completions.append(ip._triggers.get_nowait())
    await ip._intake()
    action, failed, result = returned_lookups(ip._req)[-1]
    await ip.close()
    got = kind_of(action, failed=failed, result=result, origin=kind)
    assert got is not None
    return result, got[1]


TURNED = ("右のほうを向いた。", "B64")
STAYED = ("首は動かさなかった。これより右には回れない。", None)


def test_after_the_intake_a_bare_turn_is_answered_without_asking_jev():
    result, actions = asyncio.run(_through_intake("右向いて", TURNED))
    assert actions == ("reply_light",) and "右のほうを向いた" in result


def test_a_bare_turn_without_a_photo_is_still_answered_at_once():
    back = ("右のほうを向いた。写真は撮れなかった。", None)
    assert asyncio.run(_through_intake("右向いて", back))[1] == ("reply_light",)
    result, actions = asyncio.run(_through_intake("右を見て、だれかいる？", back))
    assert "写真は撮れなかった" in result and actions == ("reply_light", "look")


def test_a_patrol_that_failed_is_not_handed_to_the_writer():
    result, _ = asyncio.run(_through_intake("", ("首を動かせなかった。", None), kind="情動"))
    assert "動かせなかった" not in result


def test_no_place_further_that_way_does_not_mark_the_neck_as_broken():
    from familiar_agent.loop.arbiter import _what_happened

    async def scenario():
        _, ip = _ip_with_camera()
        ip._agent._camera.call = AsyncMock(return_value=STAYED)
        ip._req.trigger_kind = "発話"
        await ip._run_lookup("look", {"direction": "右"}, "右を見に行く", None, 1)
        got = ip._triggers.get_nowait()
        await ip.close()
        return got.failed

    assert asyncio.run(scenario()) is False  # 続けて左を見に行ける
    assert "できなかった" in _what_happened("k", "look", True, STAYED[0])


def test_a_neck_that_did_not_move_is_told_lightly():
    for said in ("右向いて", "右を見て、だれかいる？"):
        result, actions = asyncio.run(_through_intake(said, STAYED))
        assert actions == ("tell_light",) and "動かさなかった" in result


def test_words_added_while_turning_keep_the_choice_to_look():
    _, actions = asyncio.run(_through_intake("右向いて", TURNED, added="だれかいる？"))
    assert actions == ("reply_light", "look")


def test_after_the_intake_what_was_seen_is_pointed_to():
    result, actions = asyncio.run(_through_intake("右を見て", TURNED))
    assert "見えたものは" in result and actions == ("reply_light", "look")


@pytest.mark.parametrize("target", [{"pose": "窓"}, {"direction": "右"}])
def test_a_camera_that_refuses_to_move_does_not_say_it_turned(target):
    from familiar_agent.tools.camera import CameraTool

    cam = CameraTool.__new__(CameraTool)
    cam._poses = list(POSES)
    cam._turn_degrees = 45.0
    cam._move_lock = asyncio.Lock()
    cam._move_to = AsyncMock(return_value="Camera move failed: x")
    cam.position = AsyncMock(return_value=(-0.078, -0.143))
    cam.move_to = AsyncMock(return_value="Camera move failed: x")
    cam.capture = AsyncMock(return_value=("B64", "/tmp/c.jpg"))
    text, image = asyncio.run(cam.call("look", target))
    assert "動かせなかった" in text and "向いた" not in text and image is None


def _sent(said: str, *, action: str = "see", added: str = "", kind: str = "発話"):
    """調停が `see` を選んだとき、実際に投げた動作と行き先。"""
    from familiar_agent.loop.arbiter import Decision

    _, ip = _ip_with_camera()
    ip._agent._poses = POSES
    ip._req.trigger_kind = kind
    if added:
        ip._req.added.append(added)
    with patch.object(ip, "_start_lookup") as start:
        asyncio.run(
            ip._dispatch_arbiter_action(Decision(branch="action", action=action), utterance=said)
        )
    return start.call_args.kwargs["action"], start.call_args.args[1]


@pytest.mark.parametrize(
    ("said", "target"),
    [
        ("パジュ、正面向いて。", {"pose": "正面"}),  # 2027-01-02 実機 09:24
        ("右向いて", {"direction": "右"}),
        ("窓のほう見て", {"pose": "窓"}),
    ],
)
def test_a_named_place_turns_the_neck_even_if_the_choice_was_to_see(said, target):
    assert _sent(said) == ("look", target)


@pytest.mark.parametrize(
    ("said", "more"),
    [
        ("これ見て", {}),  # 目の前を見る頼み
        ("窓見てる人だれ？", {}),  # 名前と「見て」が並んでも、向く頼みではない
        ("窓見てくれてありがとう", {}),
        ("窓見てた？これ見て", {}),  # 頼みの「見て」は、窓に付いていない
        ("窓の反対を向いて", {}),  # 名前は目印でしかない
        ("正面向いて", {"added": "やっぱり押入"}),
        ("正面向いて", {"kind": "情動"}),
    ],
)
def test_seeing_without_a_clear_place_is_left_alone(said, more):
    assert _sent(said, **more)[0] == "see"


def test_names_that_overlap_are_left_to_the_writer():
    twice = [*POSES, Pose("窓", 0.6, 0.0), Pose("窓側", 0.4, 0.0), Pose("右の押入", 0.1, 0.1)]
    for said in ("窓のほう向いて", "窓側向いて", "右の押入向いて"):
        assert asked_target(twice, said) == {}


def test_seeing_without_turning_is_told_as_such():
    got = kind_of("see", failed=False, result="見えたもの：机", origin="発話")
    assert got is not None and "首は動かさず" in got[0]


@pytest.mark.parametrize(
    ("here", "already"),
    [((0.194, -0.143), True), ((-0.078, -0.143), False), (None, False)],
)
def test_a_camera_already_facing_there_says_so(here, already):
    from familiar_agent.tools.camera import CameraTool

    cam = CameraTool("192.0.2.1", "u", "p", 2020)
    cam._poses = list(POSES)
    cam._turn_degrees = 45.0
    cam._ensure_connected = AsyncMock(return_value=True)
    cam._ptz = AsyncMock()
    cam._settle = AsyncMock()
    cam.position = AsyncMock(return_value=here)
    cam.capture = AsyncMock(return_value=("B64", "/tmp/c.jpg"))
    text, image = asyncio.run(cam.call("look", {"pose": "窓"}))
    assert image == "B64" and ("もう向いていた" in text) is already
    assert ("を向いた" in text) is not already


def test_a_camera_that_is_off_is_tried_only_once():
    from familiar_agent.tools.camera import CameraTool

    cam = CameraTool("192.0.2.1", "u", "p", 2020)
    cam._poses = list(POSES)
    cam._turn_degrees = 45.0
    cam._ensure_connected = AsyncMock(return_value=False)
    text, _ = asyncio.run(cam.call("look", {"pose": "窓"}))
    assert "動かせなかった" in text and cam._ensure_connected.await_count == 1


@pytest.mark.parametrize("image", ["B64", None])
def test_already_facing_there_is_answered_at_once_and_not_as_a_failure(image):
    from familiar_agent.loop.arbiter import _what_happened

    back = ("窓のほうは、もう向いていた。", image)
    result, actions = asyncio.run(_through_intake("窓のほう向いて", back))
    assert actions == ("reply_light",) and "もう向いていた" in result
    got = kind_of("look", failed=False, result=result, origin="発話")
    assert got is not None and "もう向いていた" in got[0]
    assert "できたと言う" not in _what_happened(got[0], "look", False, result)
