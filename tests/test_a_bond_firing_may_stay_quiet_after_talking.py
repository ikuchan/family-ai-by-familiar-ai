"""bond の発火で、少し前に自分から話しかけていれば、Jev が黙るを選べる（出-ee・2026-12-02・本人の決定 A）。

11/30 17:11 に bond で話しかけて答えてもらったあと、近くの家族の声で bond が 9 分半で溜まり直し、17:21 に同じ一言を
もう一度言った。bond の 2 回目の選択肢は「軽く／考えて話しかける」の 2 つだけで、黙るが無かった。前の話しかけが W に
載るのも、似ている順に引いた記憶に入ったときだけだった（近い 8 件中 3 件）。

- bond の選択肢に「黙る（前に自分から話しかけてから、まだ間がない）」を足す（完了の「黙る」の説明は変えない）。
- 話しかける軸（bond・esteem）の求めで声が出たら、その時刻を DB（`agent_state` の鍵 `self_talk`）に残す。
- bond の求めでは、Jev への [いま湧いたこと] の頭に「前に自分から話しかけたのは N 分前。」を載せる。残っていなければ載せない。
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

from familiar_agent.backends.jev import JevAnswer
from familiar_agent.core import self_talk as st
from familiar_agent.loop.arbiter import Arbiter, ArbiterInput
from familiar_agent.loop.event_loop import InformationProcessing
from tests._arbiter_fakes import decide, writer_says
from tests.test_event_loop import _agent

NOW = datetime(2026, 11, 30, 8, 21, tzinfo=timezone.utc)
QUIET = "黙る（前に自分から話しかけてから、まだ間がない）"


def _jev_picks(choice: str) -> MagicMock:
    jev = MagicMock()
    jev.available = True
    jev.ask = AsyncMock(
        return_value=JevAnswer(ok=True, answers={"action": {"choice": choice, "confidence": 0.5}})
    )
    return jev


def _bond(jev, **kw):
    return asyncio.run(
        decide(
            jev=jev,
            writer=writer_says({"text": "少しお話ししてもいいですか？"}),
            utterance="[内的な促し:bond] 誰かと居たい",
            origin="情動",
            fired_axis="bond",
            talking=True,
            **kw,
        )
    )


def test_bond_may_choose_to_stay_quiet():
    jev = _jev_picks("silent")
    d = _bond(jev)
    criteria = jev.ask.await_args.args[1]["action"]["criteria"]
    assert set(criteria) == {"talk_light", "talk_full", "silent"}
    assert criteria["silent"] == QUIET
    assert (d.branch, d.text) == (
        "light",
        "",
    )  # 黙る＝文の無い light（ループは主LLM を呼ばずに閉じる）


def test_bond_still_talks_when_jev_says_so():
    """**反証の側**：話しかけるを選べば、いままでどおり話しかける。"""
    d = _bond(_jev_picks("talk_light"))
    assert (d.branch, d.text) == ("light", "少しお話ししてもいいですか？")


def test_the_completion_silent_keeps_its_own_words():
    """**反証の側**：完了の道の「黙る」の説明は bond の説明に変わらない（自分で見に行った結果の黙る）。"""
    jev = _jev_picks("silent")
    asyncio.run(
        decide(
            jev=jev,
            writer=writer_says(),
            utterance="[内的な促し:seeking] したい",
            origin="情動",
            fired_axis="seeking",
            returned=(("look", False, "部屋に誰もいない"),),
        )
    )
    assert jev.ask.await_args.args[1]["action"]["criteria"]["silent"] != QUIET


def test_the_state_carries_the_last_talk_under_the_urge():
    a = Arbiter(jev=None, writer=None)
    inp = ArbiterInput(
        utterance="[内的な促し:bond] 誰かと居たい",
        workspace_ctx="",
        origin="情動",
        fired_axis="bond",
        self_talk_note="前に自分から話しかけたのは 10 分前。",
    )
    assert "[いま湧いたこと]\n前に自分から話しかけたのは 10 分前。\n[内的な促し:bond]" in a._state(
        inp
    )
    # **反証の側**：残っていなければ何も足さない。
    bare = a._state(
        ArbiterInput(utterance="[内的な促し:bond] 誰かと居たい", workspace_ctx="", origin="情動")
    )
    assert "[いま湧いたこと]\n[内的な促し:bond]" in bare


def test_the_note_says_how_long_ago():
    assert st.note(NOW, NOW - timedelta(minutes=10)) == "前に自分から話しかけたのは 10 分前。"
    assert st.note(NOW, NOW - timedelta(seconds=20)) == "前に自分から話しかけたのは 1 分前。"
    assert (
        st.note(NOW, NOW - timedelta(hours=20, minutes=26))
        == "前に自分から話しかけたのは 20 時間前。"
    )
    assert st.note(NOW, NOW - timedelta(days=2, hours=3)) == "前に自分から話しかけたのは 2 日前。"
    assert st.note(NOW, None) == ""  # **反証の側**
    assert (
        st.note(NOW, NOW + timedelta(hours=2)) == ""
    )  # **反証の側**：時計が戻っても「1 分前」と言わない


def _ip(monkeypatch, *, kind: str, axis: str, last=None):
    ip = InformationProcessing(_agent(stream_returns=[]))
    ip._agent._music_tool = None
    ip._req.trigger_kind = kind
    ip._req.fired_axis = axis
    saved: list = []
    monkeypatch.setattr(st, "store_talked_at", lambda at: saved.append(at) or True)
    monkeypatch.setattr(st, "last_talked_at", lambda: last)
    return ip, saved


def _speaking_ip(monkeypatch, *, kind: str, axis: str, answered_while_speaking: bool = False):
    """窓が開いていて、声が鳴る器。`answered_while_speaking` なら、声のあいだに人の言葉の求めが始まる。"""
    from tests.test_the_window_governs_the_reply import _ip as window_ip

    _a, ip = window_ip(kind, window_open=True, monkeypatch=monkeypatch)
    ip._req.fired_axis = axis
    saved: list = []
    monkeypatch.setattr(st, "store_talked_at", lambda at: saved.append(at) or True)

    async def speak(text, **kw):
        if (
            answered_while_speaking
        ):  # 「なんですか」が声の終わる前に届いた（`_begin_request` が `_req` を書き換える）
            ip._req.trigger_kind = "発話"
            ip._req.fired_axis = ""
        return True

    ip._dif.speak = AsyncMock(side_effect=speak)
    return ip, saved


def test_a_talking_firing_records_when_it_spoke(monkeypatch):
    for axis in ("bond", "esteem"):
        ip, saved = _speaking_ip(monkeypatch, kind="情動", axis=axis)
        _spoken, outcome = asyncio.run(ip._speak("少しお話ししてもいいですか？"))
        assert outcome == "発話"
        assert len(saved) == 1 and saved[0].tzinfo is not None, axis


def test_an_answer_during_the_voice_still_records_the_talk(monkeypatch):
    """声のあいだに答えが届いて求めが入れ替わっても、話しかけた時刻は残る（見直しの指摘）。"""
    ip, saved = _speaking_ip(monkeypatch, kind="情動", axis="bond", answered_while_speaking=True)
    asyncio.run(ip._speak("少しお話ししてもいいですか？"))
    assert len(saved) == 1


def test_a_reply_or_a_quiet_firing_records_nothing(monkeypatch):
    """**反証の側**：人への返事と、声にしない軸の発火は「自分から話しかけた」に数えない。"""
    for kind, axis in (("発話", ""), ("情動", "seeking"), ("機器", "")):
        ip, saved = _speaking_ip(monkeypatch, kind=kind, axis=axis)
        asyncio.run(ip._speak("晴れだよ"))
        assert saved == [], (kind, axis)


def _ip(monkeypatch, *, kind: str, axis: str, last=None):
    ip = InformationProcessing(_agent(stream_returns=[]))
    ip._req.trigger_kind = kind
    ip._req.fired_axis = axis
    monkeypatch.setattr(st, "last_talked_at", lambda: last)
    return ip


def test_only_a_bond_firing_reads_the_last_talk(monkeypatch):
    last = datetime.now(timezone.utc) - timedelta(minutes=10)
    ip = _ip(monkeypatch, kind="情動", axis="bond", last=last)
    assert ip._self_talk_note() == "前に自分から話しかけたのは 10 分前。"
    ip = _ip(monkeypatch, kind="情動", axis="esteem", last=last)
    assert ip._self_talk_note() == ""  # **反証の側**：esteem の選択肢には黙るを足していない
    ip = _ip(monkeypatch, kind="発話", axis="", last=last)
    assert ip._self_talk_note() == ""
