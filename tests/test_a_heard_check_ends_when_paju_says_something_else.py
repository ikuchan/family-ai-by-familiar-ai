"""聞き返しのあとにパジュが別のことを話したら、聞き返しの見立てを消す（12/05 本人「全部」直す・会話の③）。

12/05 09:13:57 に「今の時間のこと？」と聞き返し、見立てのアラームを預けた。09:14:10 にパジュは別のこと（時刻とピアノの話）を
話したが、預かりは残り、09:14:13 の「はい」（その話への相づち）で、頼まれていないアラームを掛けた。「はい」は、パジュが
いちばん最後に言ったことへの答えとして読む。
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

from tests.test_the_window_governs_the_reply import _ip

ASKED = "今の時間のこと？"
CHECK = {
    "action": "set_alarm",
    "utterance": "今何時かわかってる?",
    "question": ASKED,
    "request": "r-asked",
}


def _speaking_ip(monkeypatch, request="r-asked"):
    _a, ip = _ip(window_open=True, monkeypatch=monkeypatch)
    ip._dif.speak = AsyncMock(return_value=True)
    asyncio.run(ip._paju().ask_heard(dict(CHECK)))
    ip._req.request_id = request
    return ip


def test_saying_something_else_drops_the_heard_check(monkeypatch):
    """ほかの求め（09:14:10 は、パパが来た知らせの求め）で話したら消す。"""
    ip = _speaking_ip(monkeypatch, request="r-came-in")
    _spoken, outcome = asyncio.run(ip._speak("いま9時13分だよ"))
    assert outcome == "発話"
    assert asyncio.run(ip._paju().take_heard()) is None


def test_saying_the_ask_back_itself_keeps_the_heard_check(monkeypatch):
    """**反証の側**：聞き返した求めのなかの声（聞き返しそのもの）は残す。文が整えられて変わっても残す。"""
    ip = _speaking_ip(monkeypatch)
    asyncio.run(ip._speak("ねえ、" + ASKED))
    assert asyncio.run(ip._paju().take_heard()) == CHECK


def test_a_spoken_line_that_was_not_said_aloud_keeps_it(monkeypatch):
    """**反証の側**：声に出さなかった（独り言・沈黙）なら、家族は何も聞いていないので残す。"""
    ip = _speaking_ip(monkeypatch, request="r-came-in")
    asyncio.run(ip._speak(""))
    assert asyncio.run(ip._paju().take_heard()) == CHECK
