"""端末が言葉に添えた居場所（地名と車の中）を、その求めのあいだだけ主LLM と調停の書き手に渡す（2026-12-13 本人
「聞かれたことを答える時の参考にしてください。聞いてる人は今「」にいる、という説明でいい」・g-bowl の依頼）。

- 端末は `say` に `place`（`name`＝地名・`in_car`＝車の中）を添える。地名にするのは端末で、緯度経度は送らない。
- 機体は検めて一言にする（`core/device_place.note`）。地名は短く、引用符・改行・制御文字を落とす。形が崩れていれば
  居場所だけを捨てる（言葉は受ける）。
- 一言は求めが持ち（`Request.place`）、端末の求めのあいだだけ読む。家の求めでは読まない。
- 話し手の欄に添えるので、主LLM・調停の書き手・Jev が読む。Jev の文は調停の記録として DB に残る（本人「DBに記録したり
  Jevの判断には必要」・2026-12-13）。ログには出さない。
"""

from __future__ import annotations

import pytest

from familiar_agent.core import device_place

# 作った地名（実在の地名・座標は書かない）
TOWN = "みどり町"


@pytest.mark.parametrize(
    ("raw", "want"),
    [
        (
            {"name": TOWN, "in_car": True},
            f"聞いている人はいま「{TOWN}」にいる（車の中）。聞かれたことに答えるときの参考にする",
        ),
        (
            {"name": TOWN},
            f"聞いている人はいま「{TOWN}」にいる。聞かれたことに答えるときの参考にする",
        ),
        ({"in_car": True}, "聞いている人はいま車の中にいる。聞かれたことに答えるときの参考にする"),
        ({"name": "", "in_car": False}, ""),
        (None, ""),
        ("みどり町", ""),
        (["x"], ""),
        ({"name": 3, "in_car": "yes"}, ""),
    ],
)
def test_the_place_becomes_one_note(raw, want):
    assert device_place.note(raw) == want


def test_quotes_newlines_and_controls_are_dropped_from_the_name():
    got = device_place.note({"name": '「みどり\n町"\x00」', "in_car": False})
    assert got == f"聞いている人はいま「{TOWN}」にいる。聞かれたことに答えるときの参考にする"


def test_a_too_long_name_is_dropped_but_the_car_stays():
    long = "あ" * (device_place.NAME_MAX + 1)
    assert device_place.note({"name": long, "in_car": True}) == (
        "聞いている人はいま車の中にいる。聞かれたことに答えるときの参考にする"
    )
    assert device_place.note({"name": long}) == ""


# ── 求めが持ち、話し手の欄に添える ─────────────────────────────────────────────

NOTE = device_place.note({"name": TOWN, "in_car": True})


def _ip_with(place: str, *, device: bool):
    from tests.test_device_speaker_is_the_requests import TAB, _agent

    a, ip = _agent()
    if device:
        ip._req.device = TAB
        ip._req.speaker = ip._resolve_device_speaker("ママ")
    ip._req.place = place
    return a, ip


def test_the_place_is_read_only_in_a_device_request():
    from familiar_agent.loop.generator import _present_ctx

    a, ip = _ip_with(NOTE, device=True)
    assert ip._device_place() == NOTE
    assert NOTE in _present_ctx(a)  # 話し手の欄（主LLM・調停の書き手・Jev が読む）に添える
    a, ip = _ip_with(NOTE, device=False)
    assert ip._device_place() == "" and NOTE not in _present_ctx(a)


def test_the_writer_and_jev_both_get_the_place():
    """本人「DBに記録したりJevの判断には必要」（2026-12-13）。Jev の文は調停の記録として DB に残る。"""
    import asyncio
    from unittest.mock import AsyncMock, MagicMock

    from familiar_agent.loop.arbiter import Arbiter, ArbiterInput
    from familiar_agent.loop.generator import _present_ctx

    a, ip = _ip_with(NOTE, device=True)
    w = MagicMock()
    w.complete = AsyncMock(return_value='{"text": "うん"}')
    inp = ArbiterInput(
        utterance="近くに何がある？",
        workspace_ctx="（なし）",
        present_ctx=_present_ctx(a),
        now_ctx="（いま）",
    )
    arb = Arbiter(jev=None, writer=w, timeout=5.0)
    asyncio.run(arb._write(inp, {"branch": "light"}))
    assert NOTE in w.complete.await_args.args[0]
    assert NOTE in arb._state(inp)


def test_the_request_takes_the_place_from_its_trigger():
    import asyncio

    from unittest.mock import AsyncMock, MagicMock

    from tests.test_device_speaker_is_the_requests import TAB

    a, ip = _ip_with("", device=False)
    ip._open_request = AsyncMock()
    ip._write_origin = AsyncMock(return_value="obs-1")
    ip._note_origin = MagicMock()
    ip._confirm_frame = MagicMock(return_value="")
    ip._paju().window_owner_at = MagicMock(return_value=TAB)
    ip._pending_device, ip._pending_place = TAB, NOTE
    asyncio.run(
        ip._begin_request(kind="発話", text="近くに何がある？", utterance="近くに何がある？")
    )
    assert ip._req.place == NOTE
    ip._pending_device, ip._pending_place = "", NOTE  # 家の言葉なら、残っていても持たない
    asyncio.run(ip._begin_request(kind="発話", text="やあ", utterance="やあ"))
    assert ip._req.place == ""


def test_a_request_that_falls_through_drops_the_place():
    """閉じる所に届かずに終わった求め（例外・中断）でも、居場所を外す（見直しの指摘・2026-12-13）。"""
    import asyncio
    from unittest.mock import AsyncMock

    a, ip = _ip_with(NOTE, device=True)
    ip._to_state = AsyncMock()
    asyncio.run(ip._hear_again())
    assert ip._req.place == ""


def test_the_gate_judges_do_not_see_the_place_of_the_open_request():
    """入口と宛先の判定は届いた言葉を判定する。いまの端末の求めの居場所を、家の声に添えない（見直しの指摘）。"""
    import asyncio
    from unittest.mock import patch

    from familiar_agent.loop.event_loop import Trigger

    a, ip = _ip_with(NOTE, device=True)
    seen: list = []

    async def judge(_jev, **kw):
        seen.append(kw["present"])
        return ""

    home = Trigger(kind="会話入力", query="やあ")
    with patch("familiar_agent.loop.event_loop.jev_judges.judge_addressee", judge):
        asyncio.run(ip._ask_addressee(home, recent=""))
    assert seen and NOTE not in seen[0]
