"""沈黙依頼の機械の守り（`core/silence_rules.py`・2026-09-16 実機）。

軽量LLM の読みだけに任せると両方向で外れた：「待てぃ」（11:47）「しなよ」（15:12・STT の断片）
を沈黙の依頼と読んで 60 分黙り、「話していいよ」（15:16）を解除と読まなかった。設計は「名前で
呼ばれたときだけ受ける」（`test_silence_by_name`）だが、プロンプトの指示だけだった。

- 掛ける側：`silence_minutes` が立っても、発話に自分の名前（`ME.md` の名前・呼び方）が無ければ受けない。
- 解く側：黙っているあいだに本人が「話していい／しゃべっていい」と言えば、調停の返りに依らず解く。
- 調停へ、いま黙っていること（誰から・いつまで）を渡す。黙っている前提が無いと「解かれた」と読めない。
"""

from __future__ import annotations

import time
from unittest.mock import MagicMock

from types import SimpleNamespace

from familiar_agent.core.silence_rules import (
    _loose,
    is_release,
    mentions_me,
    names_me,
    silence_note,
    starts_like_me,
)
from familiar_agent.loop.arbiter import Decision
from familiar_agent.silence_state import SilenceRequest

NAMES = ["パジュ", "ぱじゅ"]


def test_a_request_counts_only_when_she_is_named():
    assert names_me("パジュ、ちょっと静かにして", NAMES)
    # 名前は文頭だけ（2026-09-30・本人の決定）。後ろに置いた名前では呼ばれたことにならない。
    assert not names_me("静かにしてぱじゅ", NAMES)
    assert not names_me("しなよ", NAMES)
    assert not names_me("待てぃ", NAMES)
    assert not names_me("ちょっと静かにして", NAMES)


def test_a_name_the_stt_mangled_still_counts():
    """STT は「パジュ」を はじゅ／パチュー と書く（2026-09-17 15:32 実機）。ゆるい読みで拾う。"""
    assert names_me("はじゅ、静かにして", NAMES)
    # 09-17 15:32 の実機の書き起こし。STT が名前の前に言葉を足した形で、名前は文頭だけに決めたので
    # 通らなくなった（2026-09-30・本人が承知のうえで「許さない」に決めた）。
    assert not names_me("大好きなのはパチュー静かにして", NAMES)
    assert names_me("パジュー、黙って", NAMES)


def test_loose_reading_does_not_open_the_door_to_anything():
    """守りの目的（「待てぃ」「しなよ」で黙らない）は変わらない。別の語も名前にしない。"""
    assert not names_me("待てぃ", NAMES)
    assert not names_me("しなよ", NAMES)
    assert not names_me("体重を静かにして", NAMES)
    assert not names_me("はい、静かにして", NAMES)


def test_short_names_stay_exact():
    """2 文字以下の名前は 1 文字違いを許すと何にでも当たるので、完全一致のまま。"""
    assert names_me("ゆき、静かにして", ["ゆき"])
    assert not names_me("ゆめ、静かにして", ["ゆき"])


def test_saying_she_may_talk_is_a_release():
    for text in ("話していいよ", "もうしゃべっていいよ", "喋ってもいいよ", "話してもいいです"):
        assert is_release(text), text
    for text in ("話して", "静かにして", "もう1週間経ったのにな", "話しかけないで"):
        assert not is_release(text), text


def test_the_note_tells_the_arbiter_who_asked_and_until_when():
    req = SilenceRequest(person="パパ", until=time.time() + 1800)
    note = silence_note(req, now=time.time())
    assert "黙っているよう頼まれている" in note and "パパ" in note and "分" in note
    assert silence_note(None, now=time.time()) == ""
    assert silence_note(SilenceRequest(person="パパ", until=time.time() - 1), now=time.time()) == ""


# ── ループ側の適用 ──────────────────────────────────────────────────────────


def _ip(speaker="パパ"):
    from familiar_agent.loop.event_loop import InformationProcessing

    a = MagicMock()
    a.config.agent_names = NAMES
    a._pmm.presence_status = MagicMock(
        return_value=[{"name": speaker, "is_speaker": True, "confidence": 1.0}]
    )
    ip = InformationProcessing(a)
    calls: list[str] = []

    async def accept(m):
        calls.append(f"掛ける{m}")

    async def release():
        calls.append("解く")

    ip._accept_silence = accept
    ip._release_silence = release
    return ip, calls


def _apply(ip, decision, *, utterance=""):
    import asyncio

    asyncio.run(ip._apply_silence(decision, utterance=utterance))


def test_an_unnamed_request_is_accepted_inside_the_window():
    """名前の関門は入口の窓にまとめた（出-as §2.5・2026-09-26）。ここへ来るのは窓を通った入力だけ。"""
    ip, calls = _ip()
    _apply(ip, Decision(branch="light", silence_minutes=-1), utterance="しなよ")
    assert calls == ["掛ける-1"]


def test_a_named_request_is_accepted():
    ip, calls = _ip()
    _apply(ip, Decision(branch="light", silence_minutes=5), utterance="パジュ、5分静かにして")
    assert calls == ["掛ける5"]


def test_a_release_phrase_lifts_even_if_the_arbiter_missed_it():
    ip, calls = _ip()
    _apply(ip, Decision(branch="full"), utterance="話していいよ")
    assert calls == ["解く"]


def test_the_arbiters_release_flag_still_works():
    ip, calls = _ip()
    _apply(ip, Decision(branch="light", lift_silence=True), utterance="もういいよ")
    assert calls == ["解く"]


# ── 変異テストが教えた穴（出-ep・2026-12-10）──────────────────────────────────────


def test_long_vowel_marks_and_waves_are_ignored():
    """ゆるい読みは長音と波線（〜・～）を落とす。1 字違いを許さない厳しい基準でも、波線をはさんだ名前は名前。"""
    for text in ("パ〜ジュ", "パ～ジュ", "パージュ"):
        assert names_me(text, NAMES, fuzzy=False), text


def test_latin_letters_are_read_without_case():
    """ゆるい読みは大文字と小文字を分けない（書き起こしがローマ字で名前を書いたとき）。"""
    assert names_me("PAJU, hello", ["paju"], fuzzy=False)


def test_small_katakana_at_both_ends_of_the_range_become_hiragana():
    """カタカナ → ひらがなは、範囲の両端（小さいァ・ヶ）も含む。"""
    assert _loose("ァ") == _loose("ぁ")
    assert _loose("ヶ") == _loose("ゖ")


def test_the_next_name_is_still_tried():
    """名前が複数あれば、前の名前が空でも、2 文字で 1 字違いを許さなくても、次の名前を見る。"""
    assert names_me("パジュ、聞いて", ["", "パジュ"])
    assert names_me(
        "パチュ、聞いて", ["ぽち", "パジュ"]
    )  # 2 文字の名前を飛ばして、次の名前の 1 字違い


def test_one_dropped_or_added_sound_still_names_me():
    """3 文字以上の名前は、文頭で 1 文字の抜け・足しまで許す（`names_me` の注釈）。"""
    # どれも、同じ長さの置き換え 1 つでは当たらず、抜け・足しの道でだけ当たる形
    assert names_me("パジ", NAMES)  # 1 文字の抜け（文がそこで終わる）
    assert names_me("パアジュ、音楽かけて", NAMES)  # 1 文字の足し
    # **反証の側**：2 文字の抜け・足しは名前ではない
    assert not names_me("パ、音楽かけて", NAMES)
    assert not names_me("パアアジュ、音楽かけて", NAMES)


def test_a_line_of_only_marks_is_not_a_name():
    """文頭の記号を飛ばす（`_head`）。記号だけの文でも止まらず、名前ではない。記号が続いたあとの名前は名前。"""
    assert not names_me("、。！", NAMES)
    assert names_me("、、パジュ", NAMES)


def test_mentions_me_finds_my_name_anywhere_but_exactly():
    """`mentions_me`：文のどこかに名前があるか。ゆるい読みで比べ、1 文字違いは許さない。"""
    assert mentions_me("ママ、音楽かけてってパジューに言って", NAMES)
    assert not mentions_me("ママ、ジュース取って", NAMES)
    assert not mentions_me("ママ、パチュに言って", NAMES)


def test_starts_like_me_accepts_a_misheard_sound_of_the_same_length():
    """`starts_like_me`：取り違える音（し⇔ち）の 1 字の置き換えは、文が名前と同じ長さで終わっても当たる。"""
    assert starts_like_me("パチュ", NAMES)
    assert not starts_like_me("パジャ", NAMES)  # ほかの音の置き換えは当たらない


def test_the_note_counts_whole_minutes_left():
    """残りは分の切り捨てで、1 分未満でも「約 1 分」。切れる時刻ちょうどは、もう黙っていない。"""
    now = 1_000_000.0
    assert "あと約 30 分" in silence_note(SilenceRequest(person="パパ", until=now + 1830), now=now)
    assert "あと約 1 分" in silence_note(SilenceRequest(person="パパ", until=now + 59), now=now)
    assert "あと約 60 分" in silence_note(SilenceRequest(person="パパ", until=now + 3600), now=now)
    assert silence_note(SilenceRequest(person="パパ", until=now), now=now) == ""


def test_the_note_says_when_a_timer_keeps_me_quiet():
    """タイマーで黙っているときは、そう書く。由来を持たない依頼（古い形）でも落ちない。"""
    now = 1_000_000.0
    timer = SilenceRequest(person="ママ", until=now + 600, reason="timer:1")
    assert "タイマーが鳴るまで" in silence_note(timer, now=now)
    old = SimpleNamespace(person="パパ", until=now + 600)  # reason の無い形
    assert "黙っているよう頼まれている" in silence_note(old, now=now)
