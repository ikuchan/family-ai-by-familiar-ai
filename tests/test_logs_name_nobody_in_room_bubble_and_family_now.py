"""INFO のログに、家族の名前とパジュの言葉の頭を出さない（出-dm・出-dn の追補・2026-12-09）。

出-dm・出-dn は 11/21 に済んでいたが、11/22〜12/09 のログを FAMILY.md の名前の形で数えると、3 つの口が残っていた。
番人（`test_logs_do_not_carry_family_words.py`）は書式（`%.40s`・`%r`）と引数の名前で見るので、関数の返りや
Python の切り出し（`[:30]`）で渡す所を見落とす。
- 顔ぶれ（`PersonMemoryManager._names_of`）：「顔ぶれの持ち時間が切れた：〇〇」など 61 行
- 吹き出し（`gui` の `_log_added`）：パジュの言葉の頭 30 字
- いまの様子（`rest_family_now`）：呼び方を鍵にした辞書。REST の内省の行（`rest.py`）にも同じ並び
"""

from __future__ import annotations

import logging
from unittest.mock import MagicMock

from familiar_agent.core.redact import tag

NAME = "一郎"


def test_the_room_lists_marks_not_names() -> None:
    from familiar_agent.person_memory_manager import PersonMemoryManager

    me = MagicMock()
    me.UNKNOWN_KEY_PREFIX = PersonMemoryManager.UNKNOWN_KEY_PREFIX
    me.get_person_name = MagicMock(return_value=NAME)
    out = PersonMemoryManager._names_of(me, ["pid-papa", "unknown:1"])
    assert NAME not in out and "pid-papa" not in out
    # 同じ人はいつも同じ印（名前が引けても引けなくても鍵で印にする）。名前の分からない席はそのまま
    assert out == f"{tag('pid-papa')}・unknown:1"
    assert PersonMemoryManager._names_of(me, []) == "誰も居ない"


def test_a_bubble_log_gives_only_the_length(caplog, monkeypatch) -> None:
    from familiar_agent import gui

    monkeypatch.setattr(gui.QTimer, "singleShot", lambda _ms, fn: fn())
    me = MagicMock()
    sb = MagicMock()
    sb.value.return_value = 0
    sb.maximum.return_value = 10
    me.verticalScrollBar.return_value = sb
    me._vbox.count.return_value = 3
    row = MagicMock()
    row.isVisible.return_value = True
    text = f"{NAME}さん、おかえりなさい"
    with caplog.at_level(logging.INFO, logger="familiar_agent.gui"):
        gui.ChatLog._log_added(me, row, text)
    msgs = [r.getMessage() for r in caplog.records if "吹き出し" in r.getMessage()]
    assert len(msgs) == 2
    assert all(NAME not in m and "おかえり" not in m for m in msgs)
    assert all(f"{len(text)} 字" in m for m in msgs)


def test_family_now_tells_how_many_not_who() -> None:
    from familiar_agent.loop import rest_family_now as rfn

    r = rfn.FamilyNowResult(rewrites={NAME: 2, "パパ": 1})
    told = r.told()
    assert NAME not in told and "パパ" not in told
    assert told == "2 人・3 回"
    assert rfn.FamilyNowResult().told() == "書き直しなし"
