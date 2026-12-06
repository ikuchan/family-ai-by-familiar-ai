"""呼んでも起きなかった声を見分けるため、名前に似た語がある捨てた声を、期限つきで調停の記録に残す（2026-12-06 本人の選択 3）。

12/02〜12/06 に名前で起きたのは 11 回、1 字違いの名前で「パジュ宛てでない」と起こさなかったのは 16 回だった。捨てた声の
中身はどこにも残らず、どれが本当の呼びかけだったか分からない（名前が落ちた声・文の途中の名前は、数えることもできない）。
窓の外の声は記録しない決まり（出-as 段 3）を、期限まで一時的に変える。記憶には混ぜない（`arbiter_records`・道
「名前に似た声」）。あとで本人が、呼んだ声か呼んでいない声かを分ける。
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from familiar_agent.config import STTConfig
from familiar_agent.core.wake_window import sounds_like_name
from tests.test_voice_nudges_bond_or_safety import _drop, _ip

pytestmark = pytest.mark.real_window

NAMES = ["パジュ"]


def test_a_word_like_the_name_anywhere_counts():
    assert sounds_like_name(
        "ねえパジュ、天気は？", NAMES
    )  # 文の途中の名前（いまは呼んだことにならない）
    assert sounds_like_name("アージュ", NAMES)  # 頭が崩れた名前
    assert sounds_like_name("じゅー、明日は", NAMES)  # 頭が落ちた名前


def test_other_talk_does_not_count():
    """**反証の側**：名前に似た語が無い家族の話は残さない。名前が設定されていなければ何も残さない。"""
    assert not sounds_like_name("ごはんまだ？", NAMES)
    assert not sounds_like_name("パジュ", [])


def _kept(text, *, source="voice", until="2099-01-01"):
    ip, a = _ip(here=True)
    a.config.stt.name_like_record_until = until
    with patch("familiar_agent.store.arbiter_records.record") as rec:
        _drop(ip, text, source=source)
    return rec.call_args_list


def test_a_dropped_voice_like_the_name_is_kept():
    calls = _kept("ねえパジュ、天気は？")
    assert len(calls) == 1
    kw = calls[0].kwargs
    assert kw["path"] == "名前に似た声" and kw["utterance"] == "ねえパジュ、天気は？"
    assert kw["outcome"] == "窓の外" and kw["final"] == "捨てた"


def test_other_drops_are_not_kept():
    """**反証の側**：名前に似ない声・キーボードの入力・期限を過ぎた日は残さない。"""
    assert _kept("ごはんまだ？") == []
    assert _kept("ねえパジュ、天気は？", source="keyboard") == []
    assert _kept("ねえパジュ、天気は？", until="2026-01-01") == []


def test_the_record_stops_by_itself():
    """期限は 1 週間（本人「数日」）。過ぎたら何もしなくても止まる。"""
    assert STTConfig().name_like_record_until == "2026-12-13"


def test_a_latin_name_is_compared_without_case():
    """見直しの指摘：英字の名前は大文字・小文字をそろえて比べる。"""
    assert sounds_like_name("hey PAJU", ["Paju"])


def test_a_strangers_words_are_not_kept():
    """**反証の側**（見直しの指摘）：知らない声（客）の言葉は残さない（知-ar）。"""
    from tests.test_voice_nudges_bond_or_safety import STRANGER

    ip, a = _ip(here=True)
    a.config.stt.name_like_record_until = "2099-01-01"
    ip._voice_stranger = lambda v: v == STRANGER  # type: ignore[method-assign]
    with patch("familiar_agent.store.arbiter_records.record") as rec:
        _drop(ip, "ねえパジュ、天気は？", voice=STRANGER)
    assert rec.call_args_list == []


def test_a_failed_record_does_not_stop_the_drop():
    """**反証の側**（見直しの指摘）：記録に失敗しても、声は捨てて呼び手を待たせない。"""
    ip, a = _ip(here=True)
    a.config.stt.name_like_record_until = "2099-01-01"
    with patch("familiar_agent.store.arbiter_records.record", side_effect=RuntimeError("DB")):
        assert _drop(ip, "ねえパジュ、天気は？") is True


def _kept_after_talk(seconds_ago, *, why="パジュ宛てでない", text="うん、いいよ"):
    """自分から話しかけた直後に、Jev がパジュ宛てでないと外した声（2026-12-06 本人の決定「記録する」）。"""
    from datetime import datetime, timedelta, timezone

    from familiar_agent.loop.event_loop import Trigger

    ip, a = _ip(here=True)
    a.config.stt.name_like_record_until = "2099-01-01"
    last = datetime.now(timezone.utc) - timedelta(seconds=seconds_ago)
    with (
        patch("familiar_agent.core.self_talk.last_talked_at", return_value=last),
        patch("familiar_agent.store.arbiter_records.record") as rec,
    ):
        ip._keep_name_like(Trigger(kind="会話入力", query=text, source="voice"), why)
    return rec.call_args_list


def test_a_voice_turned_away_right_after_paju_talked_is_kept():
    """11/25〜12/06 に、自分から話しかけて 15 秒以内の声を 19 件、Jev がパジュ宛てでないと外した。返事の取りこぼしかを分けるため。"""
    calls = _kept_after_talk(5)
    assert len(calls) == 1
    assert calls[0].kwargs["outcome"] == "パジュ宛てでない（話しかけた直後）"


def test_other_turned_away_voices_are_not_kept():
    """**反証の側**：話しかけてから 15 秒を過ぎた声と、ほかの門で捨てた名前に似ない声は残さない。"""
    assert _kept_after_talk(60) == []
    assert _kept_after_talk(5, why="窓の外") == []
