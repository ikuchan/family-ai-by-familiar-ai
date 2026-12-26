"""車の端末の求めでは、言われた行き先を、頼んだ端末の画面へ渡す（課題9 §8.15・2026-12-26 本人・g-bowl の依頼）。

- 本人「まずは声で地点を伝えて、目的地とそこまでの所要時間を今の円の真ん中に大きく分単位で出す」。所要時間を引いて出すのは
  端末で、機体は行き先の名前だけを `destination` で送る。空の名前は、行き先を消す。
- 機体は所要時間を知らないので、返りに「分や距離は言わない」と書く。
- 道具を出すのは、車の中だと添えた端末の求めだけ。家の求めと、車の中でない端末には出さない。
- 行き先の名前はログに出さない。
"""

from __future__ import annotations

import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock

import pytest

from familiar_agent.backends.jev import JevAnswer
from familiar_agent.core import utterance_meaning as um
from familiar_agent.core.device_place import DESTINATION_MAX, Where, destination_order, where
from familiar_agent.loop.actions import _query_label
from familiar_agent.loop.arbiter import assemble
from familiar_agent.loop.event_loop import InformationProcessing
from tests._arbiter_fakes import decide, writer_says

pytestmark = pytest.mark.real_window

CAR = "car-1"


def test_the_place_name_is_handed_over_as_said():
    assert destination_order({"name": "  駅前の 本屋\n"}) == {"name": "駅前の 本屋"}
    assert destination_order({"name": "家"}) == {"name": "家"}
    assert destination_order({"clear": True}) == {"name": ""}  # 端末へは空の名前で送る
    assert destination_order({"name": "家", "clear": False}) == {"name": "家"}
    # 「いまのは消して、本屋にして」。消すと名前が両方なら、名前を出す
    assert destination_order({"name": "本屋", "clear": True}) == {"name": "本屋"}
    assert destination_order({"name": 109}) == {"name": "109"}  # 数字だけの名前は数で届くことがある


@pytest.mark.parametrize(
    "bad", [{}, {"name": None}, {"name": True}, {"name": " "}, {"name": "あ" * 101}, {"clear": "x"}]
)
def test_what_is_not_a_place_name_is_told_back(bad):
    """名前の無い入力を「消す」と読まない（言われた行き先を落として、出ている行き先を消さない）。"""
    got = destination_order(bad)
    assert isinstance(got, str) and got
    assert DESTINATION_MAX == 100


def test_the_place_remembers_whether_it_is_in_a_car():
    in_car = where(in_car=True, town=None)
    assert in_car is not None and in_car.in_car
    assert not Where("x").in_car


def _ip(device: str = CAR, *, in_car: bool = True):
    a = MagicMock()
    a.config.agent_names = ["パジュ"]
    a.config.tts_gain = 1.0
    a._pmm.presence_status = MagicMock(return_value=[])
    ip = InformationProcessing(a)
    ip._dif = MagicMock()
    ip._req.trigger_kind = "発話"
    ip._req.device = device
    ip._req.place = Where("車の中", None, in_car)
    got: list = []
    ip.set_device_listener(lambda dev, kind, payload: got.append((dev, kind, payload)))
    return ip, got


def _run(ip, inp):
    asyncio.run(ip._run_lookup_body("set_destination", inp, "q", None))
    return ip._triggers.get_nowait()


def test_the_destination_goes_to_the_device_and_the_minutes_are_not_spoken(caplog):
    ip, got = _ip()
    with caplog.at_level(logging.INFO):
        done = _run(ip, {"name": "架空中央公園"})
    assert got == [(CAR, "destination", {"name": "架空中央公園"})]
    assert done.kind == "完了" and not done.failed
    assert "画面" in done.result and "分や距離は言わない" in done.result
    assert "架空中央公園" not in caplog.text


def test_the_destination_can_be_cleared():
    ip, got = _ip()
    done = _run(ip, {"clear": True})
    assert got == [(CAR, "destination", {"name": ""})]
    assert not done.failed and "消" in done.result


def test_without_a_name_it_asks_and_stays_usable():
    """場所を言わない「あと何分？」。渡さず、時間を作らず、どこまで行くのかを聞く。失敗にすると、この求めで二度と使えない。"""
    ip, got = _ip()
    done = _run(ip, {})
    assert got == [] and not done.failed
    assert "聞く" in done.result and "時間は知らない" in done.result
    assert _query_label("set_destination", {}) != _query_label("set_destination", {"clear": True})


def test_going_back_to_an_earlier_destination_reaches_the_screen(caplog):
    """公園 → 本屋 → やっぱり公園。同じ見出しでも、いま出ているのは本屋なので投げる。続けて同じ名前なら投げない。"""
    ip, got = _ip()

    async def go():
        for name in ("公園", "本屋", "公園", "公園"):
            ip._dispatch_lookup("set_destination", {"name": name}, f"行き先「{name}」", None)
            await asyncio.sleep(0.05)
            for lk in ip._req.lookups:
                lk.result = lk.result or "渡した"

    asyncio.run(go())
    assert [p["name"] for _d, _k, p in got] == ["公園", "本屋", "公園"]


def test_an_aborted_destination_is_not_named_in_the_log(caplog):
    ip, _ = _ip()

    async def go():
        ip._req.request_id = "r"
        ip._dispatch_lookup("set_destination", {"name": "架空医院"}, "行き先「架空医院」", None)
        await ip._abort_lookups()

    with caplog.at_level(logging.INFO):
        asyncio.run(go())
    assert "打ち切る" in caplog.text and "架空医院" not in caplog.text


def test_a_destination_said_again_in_the_same_request_replaces_the_first():
    ip, got = _ip()
    _run(ip, {"name": "公園"})
    assert not _run(ip, {"name": "本屋"}).failed
    assert [p["name"] for _d, _k, p in got] == ["公園", "本屋"]


@pytest.mark.parametrize(("device", "in_car"), [("", True), ("tablet-1", False)])
def test_only_a_device_in_a_car_takes_it(device, in_car):
    ip, got = _ip(device, in_car=in_car)
    assert _run(ip, {"name": "公園"}).failed and got == []
    assert "set_destination" not in ip._extra_actions()
    assert ip._ACTIONS["set_destination"](ip) == []


def test_a_device_in_a_car_is_offered_it():
    ip, _ = _ip()
    ip._gated = lambda defs: defs
    assert "set_destination" in ip._extra_actions()
    assert ip._ACTIONS["set_destination"](ip)[0]["name"] == "set_destination"


@pytest.mark.parametrize("meaning", ["time", "research", "other"])
def test_jev_can_choose_it_only_when_it_is_offered(meaning):
    """本物の Jev（2026-12-26・15 問）は「〜まで何分？」を時間、「行き先は〜」をその他と読んだ。どの意味からも選べる。"""

    def keys(tools):
        qs = um.fanout_questions(music=False, camera=False, family=["ママ"], tools=tools)
        return set(qs[f"action_{meaning}"]["criteria"])

    assert "set_destination" in keys({"set_destination"})
    assert "set_destination" not in keys(set())


@pytest.mark.parametrize(
    ("inp", "want"), [({"name": "公園"}, {"name": "公園"}), ({"clear": True}, {"clear": True})]
)
def test_the_arbiter_starts_it_with_the_name(inp, want):
    data = {"branch": "action", "action": "set_destination", "tool_input": inp}
    d = assemble(data, can_see=False, origin="発話", extra_actions=("set_destination",))
    assert d is not None and (d.action, d.tool_input) == ("set_destination", want)
    assert d.query  # 消すときも、投げるための見出しがある


@pytest.mark.parametrize("inp", [None, {"name": None}, {"name": ""}, {"clear": False}])
def test_the_arbiter_lets_the_tool_ask_when_no_place_was_said(inp):
    """主LLM に回すと、記憶に何も無いまま「あと少しで着く」と作った（2026-12-26 の箱）。道具が聞くよう返す。"""
    data = {"branch": "action", "action": "set_destination", "tool_input": inp}
    d = assemble(data, can_see=False, origin="発話", extra_actions=("set_destination",))
    assert d is not None and d.action == "set_destination"
    assert isinstance(destination_order(d.tool_input or {}), str)


@pytest.mark.parametrize(("research", "moves"), [(0.2, True), (0.42, False)])
def test_a_split_reading_does_not_change_the_screen(research, moves):
    """道具を動かす意味が弱く、返す側に置き換えた回（出-db 段 A・本人の決定ア）では、行き先も動かさない。"""
    other = 0.7 if moves else 0.3
    meaning = {"research": research, "other": other, "answerable": 0.2}
    top = max(meaning, key=lambda k: meaning[k])
    acts = {"set_destination": 0.55, "reply_light": 0.45}
    answers = {
        "meaning": {"choice": top, "confidence": meaning[top], "probabilities": meaning},
        "action_other": {"choice": "set_destination", "confidence": 0.55, "probabilities": acts},
    }
    jev = MagicMock()
    jev.available = True
    jev.ask = AsyncMock(return_value=JevAnswer(ok=True, answers=answers))
    d = asyncio.run(
        decide(
            jev=jev,
            writer=writer_says({"text": "いいね。", "tool_input": {"name": "公園"}}),
            utterance="公園のほうかな",
            origin="発話",
            extra_actions=("set_destination",),
        )
    )
    assert (d.action == "set_destination" and d.branch == "action") is moves
