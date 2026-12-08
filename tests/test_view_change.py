"""見えが変わったかの足切りと、前と今の見比べ（知-i 段 2）。

足切りは安く、見比べは高い。足切りが拾うのは「人が映っていない・見えが落ち着いている・前の見えから遠い・
しばらく見比べていない」回だけで、物が変わったか明るさだけかは、前と今を並べた 1 枚を見せて聞く。
"""

from __future__ import annotations

import asyncio
import base64
import io
from unittest.mock import AsyncMock, MagicMock

from PIL import Image

from familiar_agent import view_change as vc

_A = [1.0] + [0.0] * 383
_B = [0.0, 1.0] + [0.0] * 382  # _A から遠い（距離 1）


def _cand(**kw):
    args = dict(
        ref=_A,
        seen=_B,
        surprise=0.001,
        boxes=0,
        checked_at=None,
        now=1_000_000.0,
        threshold=0.15,
        settled=0.02,
        cooldown_sec=6 * 3600,
    )
    args.update(kw)
    return vc.is_candidate(**args)


def test_a_settled_empty_view_far_from_the_earlier_one_is_a_candidate():
    assert _cand() is True


def test_a_view_close_to_the_earlier_one_is_not():
    assert _cand(seen=_A) is False


def test_a_view_with_any_box_is_not():
    """座っている人は動く人に数えないので、枠の数で見る（人が映った見えを前の見えと比べない）。"""
    assert _cand(boxes=1) is False


def test_a_view_still_moving_is_not():
    """移動平均からまだ遠い（いま変わっている最中・明かりが付いた直後）回は、落ち着くまで待つ。"""
    assert _cand(surprise=0.3) is False
    assert _cand(surprise=None) is False


def test_a_pose_checked_recently_is_not_checked_again():
    assert _cand(checked_at=1_000_000.0 - 3600) is False
    assert _cand(checked_at=1_000_000.0 - 7 * 3600) is True


def _jpeg(color) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), color).save(buf, format="JPEG")
    return buf.getvalue()


def test_the_two_views_are_put_side_by_side_before_on_the_left():
    b64 = vc.side_by_side(_jpeg((255, 0, 0)), _jpeg((0, 0, 255)))
    img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    assert img.size[0] >= 2 * 64 and img.size[1] >= 48
    left, right = img.getpixel((10, 24)), img.getpixel((img.size[0] - 10, 24))
    assert left[0] > 200 and left[2] < 60  # 前（赤）が左
    assert right[2] > 200 and right[0] < 60  # 今（青）が右


def test_the_judge_reads_the_kind_and_what_changed():
    backend = MagicMock()
    backend.complete_with_image = AsyncMock(
        return_value='{"kind": "物", "what": "窓のところに花瓶が増えた"}'
    )
    assert asyncio.run(vc.judge(backend, "B64")) == ("物", "窓のところに花瓶が増えた")


def test_an_unreadable_or_unknown_answer_is_no_verdict():
    backend = MagicMock()
    backend.complete_with_image = AsyncMock(return_value="よく分からない")
    assert asyncio.run(vc.judge(backend, "B64")) is None
    backend.complete_with_image = AsyncMock(return_value='{"kind": "猫", "what": ""}')
    assert asyncio.run(vc.judge(backend, "B64")) is None
    backend.complete_with_image = AsyncMock(side_effect=RuntimeError("down"))
    assert asyncio.run(vc.judge(backend, "B64")) is None


def test_a_broken_picture_is_no_verdict_rather_than_an_error():
    backend = MagicMock()
    backend.complete_with_image = AsyncMock(return_value='{"kind": "物", "what": "x"}')
    assert asyncio.run(vc.compare(backend, b"not a jpeg", _jpeg((0, 0, 0)))) is None
    backend.complete_with_image.assert_not_awaited()


def test_large_pictures_are_shrunk_before_they_are_put_side_by_side():
    buf = io.BytesIO()
    Image.new("RGB", (2560, 1440), (0, 0, 0)).save(buf, format="JPEG")
    img = Image.open(io.BytesIO(base64.b64decode(vc.side_by_side(buf.getvalue(), buf.getvalue()))))
    assert img.size == (2048, 576)


def test_a_backend_without_pictures_cannot_judge():
    class Text:
        async def complete(self, prompt):
            return ""

    assert vc.can_judge(Text()) is False
    assert vc.can_judge(MagicMock()) is True


# ── 物の変化を、次の話しかけで 1 回だけ渡す（知-i 段 2b・2026-12-08 本人「作る」）──────────────────────
# 見比べが「物」と答えた変化を知らせ待ちに置き、人の言葉の求めの始まりに 1 回だけ取り出して、書き手と主LLM の
# [いま] に添える。言うかどうかは書き手が決める。

from datetime import datetime, timedelta, timezone  # noqa: E402

import pytest  # noqa: E402

_NOW = datetime(2026, 12, 8, 14, 0, tzinfo=timezone(timedelta(hours=9)))


@pytest.fixture
def box(monkeypatch):
    store: dict = {}
    monkeypatch.setattr(vc.state_json, "read_checked", lambda k: (True, store.get(k)))
    monkeypatch.setattr(vc.state_json, "write", lambda k, v: store.__setitem__(k, v) or True)
    return store


def test_a_noted_change_is_taken_once(box):
    assert vc.note("窓", "棚に花瓶が増えた", now=_NOW) is True
    got = vc.take(now=_NOW + timedelta(hours=1), max_hours=24)
    assert [(p, w) for p, w, _at in got] == [("窓", "棚に花瓶が増えた")]
    assert vc.take(now=_NOW + timedelta(hours=2), max_hours=24) == []  # 2 回目は無い


def test_a_newer_change_at_the_same_pose_replaces_the_older_one(box):
    vc.note("窓", "棚に花瓶が増えた", now=_NOW)
    vc.note("テレビ", "台の上の箱が無くなった", now=_NOW)
    vc.note("窓", "花瓶が無くなった", now=_NOW + timedelta(minutes=30))
    got = vc.take(now=_NOW + timedelta(hours=1), max_hours=24)
    assert sorted((p, w) for p, w, _at in got) == [
        ("テレビ", "台の上の箱が無くなった"),
        ("窓", "花瓶が無くなった"),
    ]


def test_an_old_change_is_dropped_without_being_told(box):
    """**反証の側**：古くなった変化は渡さずに捨てる。"""
    vc.note("窓", "棚に花瓶が増えた", now=_NOW)
    assert vc.take(now=_NOW + timedelta(hours=25), max_hours=24) == []
    assert box[vc.STATE_KEY] == []


def test_an_unreadable_or_unwritable_store_gives_nothing(box, monkeypatch):
    """**反証の側**：読めなければ書かない（空として上書きしない）。書けなければ渡さない（毎回同じことを渡さない）。"""
    vc.note("窓", "棚に花瓶が増えた", now=_NOW)
    monkeypatch.setattr(vc.state_json, "write", lambda k, v: False)
    assert vc.take(now=_NOW, max_hours=24) == []
    monkeypatch.setattr(vc.state_json, "read_checked", lambda k: (False, None))
    assert vc.note("テレビ", "x", now=_NOW) is False
    assert vc.take(now=_NOW, max_hours=24) == []


def test_the_note_for_the_writer_names_the_pose_and_time_and_leaves_it_to_the_writer():
    text = vc.note_text([("窓", "棚に花瓶が増えた", _NOW)])
    assert text.startswith("\n")  # [いま] の行の後ろに添える
    assert "窓" in text and "棚に花瓶が増えた" in text and "2026-12-08（火）14:00" in text
    assert "任せる" in text
    assert vc.note_text([]) == ""


def test_the_judge_is_asked_without_left_right_or_photo_words():
    """書き手へ渡る文に「左の写真では…」が混じらないよう、見比べの頼みで部屋の言葉で書かせる（ログの 30 件中 23 件が写真の言葉）。"""
    assert "左・右・写真" in vc._PROMPT


def test_a_talk_request_takes_the_changes_once_when_it_begins(monkeypatch):
    """人の言葉の求めの始めに 1 回だけ取り出す（反復や引き直しのたびに取り出すと、2 回目の反復で消える）。
    **反証の側**：情動・機器の求めは取り出さない（話しかけでないので、使い切らない）。"""
    from familiar_agent.loop.event_loop import InformationProcessing
    from tests.test_event_loop import _agent as loop_agent

    taken: list = []
    monkeypatch.setattr(
        vc, "take", lambda *, now, max_hours: taken.append(now) or [("窓", "花瓶が増えた", _NOW)]
    )
    ip = InformationProcessing(loop_agent(stream_returns=[]))
    asyncio.run(ip._begin_request(kind="発話", text="ただいま", utterance="ただいま"))
    assert len(taken) == 1 and "花瓶が増えた" in ip._req.noticed
    for kind in ("情動", "機器"):
        asyncio.run(ip._begin_request(kind=kind, text="x"))
        assert ip._req.noticed == ""
    assert len(taken) == 1
    # **反証の側（見直しの指摘）**：端末（アプリ）の言葉では使い切らない（家に居る家族に届かなくなる）。
    ip._pending_device = "phone"
    asyncio.run(ip._begin_request(kind="発話", text="x", utterance="x"))
    assert ip._req.noticed == "" and len(taken) == 1
    # 見回りのセンサが無い家では DB を読まない。
    monkeypatch.setattr(ip._dif, "sensor", lambda: None)
    asyncio.run(ip._begin_request(kind="発話", text="x", utterance="x"))
    assert ip._req.noticed == "" and len(taken) == 1


def test_the_writer_and_the_main_llm_both_see_it_in_their_now_line():
    import inspect

    from familiar_agent.loop.event_loop import InformationProcessing

    assert "self._req.noticed" in inspect.getsource(InformationProcessing._build_system)
    assert "self._req.noticed" in inspect.getsource(InformationProcessing._arbiter_input)
