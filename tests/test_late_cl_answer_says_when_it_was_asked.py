"""時間がたって端末へ届く cl の答えは、「さっき」でなく頼んだ時刻を言う（環-bj・2026-12-28 本人「A」）。"""

from datetime import datetime, timedelta

import pytest

from familiar_agent.core import cl_requests as cr
from familiar_agent.store import clock


def _at(day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 12, day, hour, minute, tzinfo=clock.local_tz())


@pytest.mark.parametrize(
    "asked, now, said",
    [
        (_at(28, 8), _at(28, 8, 59), "さっき"),
        (_at(28, 8, 5), _at(28, 9, 5), "午前8時5分に"),
        (_at(28, 0), _at(28, 19), "午前0時に"),
        (_at(28, 12, 30), _at(28, 19), "午後0時30分に"),
        (_at(27, 21), _at(28, 7), "きのうの午後9時に"),
        (_at(27, 23, 50), _at(28, 0, 10), "さっき"),
        (None, _at(28, 7), "さっき"),
    ],
)
def test_when_it_was_asked(asked, now, said):
    assert cr.asked_when(asked, now) == said


@pytest.mark.asyncio
@pytest.mark.parametrize("held", [True, False])
async def test_a_late_answer_to_a_device_says_the_time(monkeypatch, held):
    now = _at(28, 19)
    row = {"id": "a", "request": "x", "at": (now - timedelta(hours=11)).isoformat()}
    row |= {"device": "phone", "person": "p"} | ({"answer": "三通あります"} if held else {})
    monkeypatch.setattr(cr, "pending", lambda _now: [row])
    monkeypatch.setattr(cr, "_hold", lambda *_a: None)

    async def _replies(_id, after=0):
        return [{"text": "三通あります", "done": True}]

    monkeypatch.setattr(cr, "replies", _replies)
    (notice,) = await cr.settle(now)
    assert notice["what"] == "午前8時に頼まれたことの答えです。三通あります"


@pytest.mark.asyncio
async def test_a_lost_request_says_the_time_too(monkeypatch):
    now = _at(28, 19)
    row = {"id": "a", "at": _at(28, 8).isoformat(), "device": "phone", "person": "p"}
    monkeypatch.setattr(cr, "pending", lambda _now: [row])

    async def _replies(_id, after=0):
        return None

    monkeypatch.setattr(cr, "replies", _replies)
    (notice,) = await cr.settle(now)
    assert notice["what"].startswith("午前8時に頼まれたことが、cl に届かなかった")
