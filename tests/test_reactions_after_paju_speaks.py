"""パジュが話したあとの反応を記録する（記-al 段 1・2026-12-13 本人の決定）。

窓が閉じたら、窓の会話のパジュの声ごとに、反応を声の記録に結ぶ。

- **返事**：パジュの声の次に、家族の言葉が来た。声と返事を関係「反応」で結ぶ。
- **返事なし**：自分から話しかけた声・先回りの知らせ（返事を求める声）が最後の声で、窓の中で家族の返事が 1 つも
  無かった。パジュは失敗したと感じる（本人「3も4も、反応がなければ失敗したと感じて欲しい」）。
- **途切れ**：家族の返事が 1 回以上あったあと、パジュの最後の声に返事が無いまま窓が閉じた。パジュは寂しがる
  （本人「反応があった直後に黙って窓が閉じたら少し寂しがるような反応を作りたい」）。

家族の言葉への答えに家族が黙るのは、用が済んだだけなので数えない。
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock

from familiar_agent.core import reaction as rx
from familiar_agent.core import window_talk as wt
from familiar_agent.store.relations import KIND_REACTION
from tests.test_a_named_request_reopens_the_window import _closed_ip

AT = datetime(2026, 12, 13, 10, 0, 0)


def _paju(obs_id: str, text: str = "晴れだよ", *, asks: bool = False) -> wt.Turn:
    return wt.Turn(paju=True, obs_id=obs_id, text=text, asks=asks)


def _family(obs_id: str, text: str = "そうなんだ") -> wt.Turn:
    return wt.Turn(paju=False, obs_id=obs_id, text=text)


# --- 声ごとの反応（純関数）---


def test_a_reply_to_a_greeting_is_a_reply():
    got = rx.outcomes([_paju("s1", "いま話していい？", asks=True), _family("f1", "いいよ")])
    assert got == [
        rx.Outcome(rx.REPLY, "s1", "いま話していい？", reply_id="f1", reply_text="いいよ")
    ]


def test_a_greeting_nobody_answers_is_a_failure():
    got = rx.outcomes([_paju("s1", "いま話していい？", asks=True)])
    assert got == [rx.Outcome(rx.NO_REPLY, "s1", "いま話していい？")]


def test_silence_after_an_answer_is_satisfaction():
    """言い切りの答えのあとの無言は、家族が満足して黙った（決定 150）。"""
    assert rx.outcomes([_family("f1", "晴れる？"), _paju("s1")]) == [
        rx.Outcome(rx.SATISFIED, "s1", "晴れだよ")
    ]


def test_silence_after_an_answer_that_asks_back_counts_for_nothing():
    """**反証の側**：問いかけで終えた答えに、一度も返事が無いまま閉じたら、これまでどおり数えない。"""
    assert rx.outcomes([_family("f1", "晴れる？"), _paju("s1", "晴れだよ。お出かけ？")]) == []


def test_a_last_statement_answer_after_replies_is_satisfaction_not_a_fade():
    turns = [
        _family("f1", "晴れる？"),
        _paju("s1", "晴れだよ"),
        _family("f2", "何度？"),
        _paju("s2", "18度だよ"),
    ]
    assert [o.kind for o in rx.outcomes(turns)] == [rx.REPLY, rx.SATISFIED]


def test_silence_after_a_reply_is_a_fade():
    turns = [
        _family("f1", "晴れる？"),
        _paju("s1", "晴れだよ"),
        _family("f2", "よかった"),
        _paju("s2", "お出かけ？"),
    ]
    assert rx.outcomes(turns) == [
        rx.Outcome(rx.REPLY, "s1", "晴れだよ", reply_id="f2", reply_text="よかった"),
        rx.Outcome(rx.FADED, "s2", "お出かけ？"),
    ]


def test_a_greeting_answered_then_left_hanging_fades_not_fails():
    """返事が 1 回でもあれば、最後の声への無言は失敗でなく途切れ。パジュから始めた会話（遊びなど）の言い切りの声も
    途切れで、満足にはしない（満足は、家族の問いへの答え・決定 150）。"""
    turns = [
        _paju("s1", "しりとりしない？", asks=True),
        _family("f1", "いいよ"),
        _paju("s2", "りんご"),
    ]
    assert [o.kind for o in rx.outcomes(turns)] == [rx.REPLY, rx.FADED]


def test_a_voice_without_a_record_is_not_paired():
    """記録の無い声（確認の問い・深く調べるかの問い）の次の言葉は、前の声への返事にしない。"""
    turns = [_paju("s1", asks=True), _paju("", "タイマーを掛けていい？"), _family("f1", "はい")]
    assert rx.outcomes(turns) == []


def test_notes_say_what_happened():
    assert (
        rx.note(rx.NO_REPLY, "いま話していい？") == "話しかけたが返事がなかった：いま話していい？"
    )
    assert rx.note(rx.FADED, "お出かけ？") == "話したあと会話が途切れた：お出かけ？"


# --- 窓の会話が声と言葉の順を持つ ---


def test_the_talk_keeps_the_turns_in_order():
    talk = wt.WindowTalk(session=1, opened_at=AT)
    talk.add(AT, "パパ", "晴れる？", "f1", turn=_family("f1", "晴れる？"))
    talk.add(AT, "パジュ", "調べた（天気）：晴れ")  # 調べた結果の行は声ではない
    talk.add(AT, "パジュ（パパへ）", "晴れだよ", "s1", turn=_paju("s1"))
    assert talk.turns == [_family("f1", "晴れる？"), _paju("s1")]
    assert len(talk.lines) == 3


# --- 先回りの知らせのあとも窓を開ける ---


def test_a_prefetched_notice_opens_the_window_after_it(monkeypatch):
    ip = _closed_ip(monkeypatch, named=False, kind="機器")
    ip._req.fired_axis = ""
    ip._req.request_text = "[調べておいたこと] 明日は雨"
    asyncio.run(ip._speak("明日は雨だって"))
    assert ip._wake_window().is_open(1006.0 + 9.0)


# --- 窓が閉じたら結ぶ ---


def _settle(monkeypatch, turns: "list[wt.Turn]", *, feedback: bool = False):
    ip = _closed_ip(monkeypatch, named=False)
    if not feedback:
        ip._note_feedback = AsyncMock()  # type: ignore[method-assign]  # 手応えは段 3 の試験で見る
    oif = ip._agent._oif = MagicMock()
    oif.link = MagicMock(return_value=1)
    ip._write_said = AsyncMock(return_value="n1")  # type: ignore[method-assign]
    ip._reappraise = AsyncMock()  # type: ignore[method-assign]  # 付け直しは段 2 の試験で見る
    asyncio.run(ip._settle_reactions(turns))
    return ip, oif


def test_a_reply_is_linked_to_the_voice(monkeypatch):
    ip, oif = _settle(monkeypatch, [_paju("s1", asks=True), _family("f1")])
    oif.link.assert_called_once_with(KIND_REACTION, [("s1", rx.ROLE_SAID, 0), ("f1", rx.REPLY, 1)])
    ip._write_said.assert_not_awaited()


def test_settling_goes_on_to_reappraise(monkeypatch):
    """結んだら、声の記憶の付け直しへ進む（記-al 段 2）。"""
    turns = [_paju("s1", asks=True), _family("f1")]
    ip, _ = _settle(monkeypatch, turns)
    ip._reappraise.assert_awaited_once_with(turns, rx.outcomes(turns))


def test_a_failure_is_written_and_linked(monkeypatch):
    ip, oif = _settle(monkeypatch, [_paju("s1", "いま話していい？", asks=True)])
    content = ip._write_said.await_args.args[0]
    assert content == "話しかけたが返事がなかった：いま話していい？"
    oif.link.assert_called_once_with(
        KIND_REACTION, [("s1", rx.ROLE_SAID, 0), ("n1", rx.NO_REPLY, 1)]
    )


def _closing(monkeypatch):
    # 待ちの眠りは 0 秒にする（試験は時計を止めているので、眠ると起きない）。
    monkeypatch.setattr("familiar_agent.loop.event_loop.SETTLE_QUIET_SEC", 0.0)
    ip = _closed_ip(monkeypatch, named=False)
    ip._settle_reactions = AsyncMock()  # type: ignore[method-assign]
    return ip


def _drain(ip, act=None) -> None:
    async def run():
        if act is not None:
            act()
        for _ in range(5):
            await asyncio.sleep(0)

    asyncio.run(run())


def test_the_quiet_wait_outlasts_the_device_grace():
    """端末の続きを受ける猶予の終わり際に届いた続きも、結ぶ前に会話へ入る。"""
    from familiar_agent.loop import event_loop as el

    assert el.SETTLE_QUIET_SEC > el.DEVICE_LATE_SEC


def test_the_window_closing_settles_the_talk(monkeypatch):
    """窓が切れた知らせ（持ち主 None）で待ち始めて結ぶ。開いた・延ばした知らせ（持ち主あり）では待たない。"""
    ip = _closing(monkeypatch)
    ip._window_talk().add(AT, "パジュ", "晴れだよ", "s1", turn=_paju("s1", asks=True))
    _drain(ip, lambda: ip._tell_window_owner(""))
    ip._settle_reactions.assert_not_awaited()
    _drain(ip, lambda: ip._tell_window_owner(None))
    ip._settle_reactions.assert_awaited_once_with([_paju("s1", asks=True)])


def test_a_talk_is_settled_once_however_often_the_window_closes(monkeypatch):
    ip = _closing(monkeypatch)
    ip._window_talk().add(AT, "パジュ", "晴れだよ", "s1", turn=_paju("s1", asks=True))
    _drain(ip, lambda: (ip._tell_window_owner(None), ip._tell_window_owner(None)))
    assert ip._settle_reactions.await_count == 1


def test_an_open_window_or_a_running_request_keeps_the_talk(monkeypatch):
    """**反証の側**：窓が開いている・その窓で始まった求めが答えているあいだは、会話を途中で切って結ばない。"""
    ip = _closing(monkeypatch)
    talk = ip._window_talk()
    ip._wake_window().open(1000.0, resume=True)
    assert ip._talk_busy(talk)
    ip._wake_window().until = 999.0  # 閉じた（いまは 1000）
    assert not ip._talk_busy(talk)
    ip._req.window_session = talk.session
    ip._paju().head_state = lambda: "answering"  # type: ignore[method-assign]
    assert ip._talk_busy(talk)
    ip._paju().head_state = lambda: "idle"  # type: ignore[method-assign]
    assert not ip._talk_busy(talk)


def test_a_new_window_settles_the_old_talk(monkeypatch):
    """閉じた知らせより先に次の窓が開いても、前の窓の反応を落とさない。"""
    ip = _closing(monkeypatch)
    ip._window_talk().add(
        AT, "パジュ", "しりとりしない？", "s1", turn=_paju("s1", "しりとりしない？", asks=True)
    )

    def swap():
        ip._wake_window().open(2000.0)  # 前の窓は切れていて、新しい窓（番号が進む）
        ip._window_talk()

    _drain(ip, swap)
    ip._settle_reactions.assert_awaited_once_with([_paju("s1", "しりとりしない？", asks=True)])


def test_satisfaction_writes_no_note_and_links_nothing(monkeypatch):
    """満足は独白を書かない（「会話が途切れた」を思い出して沈まない・決定 150）。付け直しへは渡す（行を残すため）。"""
    turns = [_family("f1", "晴れる？"), _paju("s1")]
    ip, oif = _settle(monkeypatch, turns)
    ip._write_said.assert_not_awaited()
    oif.link.assert_not_called()
    ip._reappraise.assert_awaited_once_with(turns, rx.outcomes(turns))


def test_a_game_started_later_in_the_window_still_fades():
    """**反証の側**：家族のあいさつで始まっても、パジュから誘った遊びの言い切りの声は満足にしない。"""
    turns = [
        _family("f1", "おはよう"),
        _paju("s1", "おはよう"),
        _paju("s2", "しりとりしよう？", asks=True),
        _family("f2", "いいよ"),
        _paju("s3", "りんご"),
    ]
    assert rx.outcomes(turns)[-1].kind == rx.FADED
