"""家の記録との接続の law（出-eo 第 32 段・`設計方針_家の記録との接続` §3・§9・§10）。

個人の道具は、その人のターン以外では存在しない。メモの変わり目は失わず、起きていないことを記録しない。
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from familiar_agent.core.completion_kind import NOT_OPENED
from familiar_agent.core.tool_gate import gate_personal_tools, personal_action
from familiar_agent.io.dif import strip_session_mark
from familiar_agent.loop import notes_watch

LAW = settings(max_examples=200, deadline=None, derandomize=True, database=None)

MEMBERS = [
    {"name": "いちろう", "display_name": "パパ、いっちゃん", "latin": "ichiro"},
    {"name": "はなこ", "display_name": "ママ", "latin": "hanako"},
    {"name": "さぶろう", "display_name": "さぶろう", "latin": "saburo"},
    {"name": "ももこ", "display_name": "ももこ", "latin": ""},
]
HOUSE = ["get_house_rules", "get_family_schedule", "search_notion", "get_journal"]
PERSONAL = [
    f"{p}{who}"
    for p in ("ask_vault_", "get_journal_")
    for who in ("ichiro", "hanako", "saburo", "zzz")
]
SPEAKERS = [
    "",
    "いちろう",
    "パパ",
    "いっちゃん",
    "はなこ",
    "ママ",
    "さぶろう",
    "ももこ",
    "知らない人",
]
tools = st.lists(st.sampled_from(HOUSE + PERSONAL), unique=True)
families = st.lists(st.sampled_from(MEMBERS), unique_by=lambda m: m["name"])


def _kept(names, speaker, members):
    return [
        d["name"]
        for d in gate_personal_tools([{"name": n} for n in names], speaker=speaker, members=members)
    ]


@LAW
@given(tools, st.sampled_from(SPEAKERS), families)
def test_a_personal_tool_is_there_only_for_its_known_owner(names, speaker, members):
    """残った個人の道具の持ち主は、必ず FAMILY.md に英字があり、いま話している人である。"""
    for name in _kept(names, speaker, members):
        if personal_action(name):
            latin = name.rsplit("_", 1)[1]
            owner = [m for m in members if m["latin"] == latin]
            assert owner, name
            assert speaker in {owner[0]["name"], *owner[0]["display_name"].split("、")}


@LAW
@given(tools, st.sampled_from(SPEAKERS), families)
def test_house_tools_and_the_owners_own_tools_always_stay_in_order(names, speaker, members):
    mine = {
        m["latin"]
        for m in members
        if m["latin"] and speaker in {m["name"], *m["display_name"].split("、")}
    }
    want = [n for n in names if not personal_action(n) or n.rsplit("_", 1)[1] in mine]
    assert _kept(names, speaker, members) == want


# ---- 求めの中（聞いた人と、いま話している人） ------------------------------------

FAMILY = (
    "## いちろう\n- **名前**：いちろう\n- **呼び方**：パパ、いっちゃん\n- **英字**：Ichiro Yamada\n\n"
    "## さぶろう\n- **名前**：さぶろう\n- **英字**：Saburo Yamada\n"
)


def _ip(*, kind: str, asker: str, now: str, device: str = ""):
    from familiar_agent.loop.event_loop import InformationProcessing
    from tests.test_event_loop import _agent

    a = _agent(stream_returns=[])
    a._family_md = FAMILY
    ip = InformationProcessing(a)
    ip._current_speaker_name = lambda: now  # type: ignore[method-assign]
    ip._req.trigger_kind, ip._req.asker, ip._req.device = kind, asker, device
    ip._dif = MagicMock(camera=lambda: None, sensor=lambda: None)
    ip._dif.tool_defs_with_prefix = lambda prefix: [
        {"name": n, "description": "…", "input_schema": {"type": "object"}}
        for n in ("ask_vault_ichiro", "get_journal_ichiro")
        if n.startswith(prefix)
    ]
    ip._dif.call_tool = AsyncMock(return_value=("中身", True))
    return ip


@pytest.mark.parametrize("asker", ["", "パパ", "さぶろう"])
@pytest.mark.parametrize("now", ["", "パパ", "さぶろう"])
@pytest.mark.parametrize("device", ["", "phone"])
def test_the_record_opens_when_the_owner_asked_whoever_is_talking_now(asker, now, device):
    """候補・主LLM の道具・実際の呼び出しの 3 つが、同じ条件でそろって開くか閉じる。決めるのは頼んだ人（本人・2026-12-25）。"""
    opened = asker == "パパ" and not device
    ip = _ip(kind="発話", asker=asker, now=now, device=device)
    assert ("vault" in ip._extra_actions()) is opened
    assert bool(ip._tools(actions=("vault",))) is opened
    for action in ("vault", "ask_vault_ichiro", "journal", "get_journal_ichiro"):
        ip._dif.call_tool.reset_mock()
        asyncio.run(ip._run_lookup_body(action, {"question": "x"}, "x", "i", 1))
        assert ip._dif.call_tool.await_count == (1 if opened else 0), action
        done = ip._triggers.get_nowait()
        # 開けないのは故障ではない。失敗にすると、本人が話し直しても同じ求めでは使えなくなる。
        assert done.failed is False
        assert (done.result == NOT_OPENED) is not opened


def test_the_same_owner_under_two_names_keeps_the_record_open():
    """`/speaker` で付けた名前と顔ぶれの呼び方は違う文字になりうるが、同じ人である。"""
    assert _ip(kind="発話", asker="いちろう", now="パパ")._vault_tool_name() == "ask_vault_ichiro"


@pytest.mark.parametrize(
    "score, turned, opened", [(0.9, "パパ", True), (0.0, "パパ", False), (0.9, "ママ", True)]
)
def test_the_owner_who_names_themselves_in_the_request_gets_the_record(score, turned, opened):
    """「パパだよ、記録を見て」は、声が本人に当たったときだけ、その求めで開く。

    聞いた人に入るのは声で確かめた人である。話者の表が別の人のままでも（顔の照合が先に付けたとき）、頼んだ人で開く。
    """
    ip = _ip(kind="発話", asker="", now="")

    async def _set(name, why):
        ip._current_speaker_name = lambda: turned

    ip._set_speaker = _set
    ip._claim_score = lambda pid, voice: score
    ip._learn_voice = MagicMock()
    ip._req.voice = object()
    ip._agent._pmm.find_person_id_by_name = lambda name: "p1"
    ip._agent.config.recognition.voice_claim_threshold = 0.3
    asyncio.run(ip._apply_speaker_claim(MagicMock(speaker_claim="パパ")))
    assert bool(ip._vault_tool_name()) is opened
    ip._current_speaker_name = lambda: "さぶろう"  # 確かめた人が聞いた人で、いまの話者ではない
    assert ip._req.asker == ("パパ" if score > 0.3 else "")


WHO = st.sampled_from(["", "パパ", "いちろう", "さぶろう"])


@settings(LAW, max_examples=60)
@given(WHO, st.lists(WHO, max_size=3), WHO)
def test_only_the_one_who_asked_decides_the_record_and_everyone_decides_cl(asker, added, now):
    """待たせた言葉も言い足しも、届いたときの話者で見る。始めるときや添えるときの話者（ここでは本人）では見ない。"""
    from familiar_agent.loop.event_loop import Trigger

    ip = _ip(kind="発話", asker="", now="パパ")
    ip._write_origin = AsyncMock(return_value="o1")  # type: ignore[method-assign]

    async def _talk():
        ip._pending_asker = asker
        await ip._begin_request(kind="発話", text="x", utterance="x")
        for who in added:
            await ip._attach_to_request(Trigger(kind="会話入力", query="y", asker=who))

    asyncio.run(_talk())
    ip._current_speaker_name = lambda: now  # type: ignore[method-assign]
    everyone = {asker, now, *added}
    assert bool(ip._vault_tool_name()) is (asker in {"パパ", "いちろう"})
    assert ip._one_speaker() is (
        everyone <= {"パパ", "いちろう"} or everyone == {"さぶろう"} or everyone == {""}
    )
    asyncio.run(ip._begin_request(kind="発話", text="z", utterance="z"))  # 次の求めへ持ち越さない
    assert ip._req.added_askers == set() and ip._req.asker == now


def test_a_word_remembers_who_was_speaking_when_it_arrived():
    ip = _ip(kind="発話", asker="", now="")
    ip._home_speaker_name = lambda: "さぶろう"  # type: ignore[method-assign]
    ip._ensure_driver = MagicMock()
    ip._swallow_if_unheard = AsyncMock(return_value=False)
    ip._match_voice = AsyncMock()

    async def _arrive():
        task = asyncio.create_task(ip.push_utterance("ねえ"))
        trigger = await asyncio.wait_for(ip._triggers.get(), 5)
        task.cancel()
        return trigger

    assert asyncio.run(_arrive()).asker == "さぶろう"


def test_a_refused_record_is_no_result_and_can_be_asked_again():
    from familiar_agent.loop import event_loop as ev
    from familiar_agent.loop import workspace

    ip = _ip(kind="発話", asker="さぶろう", now="パパ")
    lk = ip._open_lookup("journal", "日次記録を見る")
    asyncio.run(ip._run_lookup_body("journal", {}, lk.query, lk.intent_id, lk.index))
    lk.result = ip._triggers.get_nowait().result
    ip._ledger.close(lk.intent_id, state="返った", failed=False, result=lk.result)
    assert lk.result == NOT_OPENED
    assert ev._has_result(lk) is False
    assert ip._asked_before(lk.query, net=lk.net) is None
    row = "\n".join(workspace.lookup_lines(ip._req))
    assert "見ていない" in row and "届いた" not in row


@pytest.mark.parametrize("asker, sent", [("パパ", 1), ("いちろう", 1), ("さぶろう", 0), ("", 0)])
def test_a_request_to_cl_goes_out_only_in_the_name_of_the_one_who_asked(asker, sent):
    ip = _ip(kind="発話", asker=asker, now="パパ")
    ip._agent._cl_tool = MagicMock(call=AsyncMock(return_value=("頼んだ", True)))
    asyncio.run(ip._run_lookup_body("ask_cl", {"request": "x"}, "x", "i", 1))
    assert ip._agent._cl_tool.call.await_count == sent


@pytest.mark.parametrize(
    "denied, opened", [("パパ", False), ("いちろう", False), ("さぶろう", True)]
)
def test_the_record_closes_when_the_one_who_asked_says_it_is_not_them(denied, opened):
    """「パパじゃないよ」と言われたら、声の聞き違いなので、頼んだ人からも外す。"""
    ip = _ip(kind="発話", asker="パパ", now="")
    ip._agent._pmm.find_person_id_by_name = lambda name: None  # 人物表に無くても外す
    asyncio.run(ip._apply_not_person(denied))
    assert bool(ip._vault_tool_name()) is opened


def test_a_request_nobody_asked_follows_the_one_who_is_talking():
    assert _ip(kind="情動", asker="", now="パパ")._vault_tool_name() == "ask_vault_ichiro"
    assert _ip(kind="情動", asker="", now="さぶろう")._vault_tool_name() == ""


@pytest.mark.parametrize("kind", ["発話", "機器"])
@pytest.mark.parametrize("who, opened", [("パパ", True), ("さぶろう", False), ("", False)])
def test_words_heard_while_silent_count_as_speakers_too(kind, who, opened):
    """黙っていたあいだの子どもの問いは、本人が解いた求めや、タイマーが鳴った求めでまとめて答える。"""
    from familiar_agent.core.silence_hold import Heard

    ip = _ip(kind=kind, asker="パパ" if kind == "発話" else "", now="パパ")
    ip._req.heard_while_silent = [Heard(kind="会話入力", text="x", who=who)]
    assert bool(ip._vault_tool_name()) is opened
    ip._req.heard_while_silent = [Heard(kind="機器", text="x")]  # 人の言葉でない知らせは数えない
    assert ip._vault_tool_name() == "ask_vault_ichiro"


def test_one_persons_question_never_goes_to_another_persons_record():
    ip = _ip(kind="情動", asker="", now="さぶろう")
    ip._dif.tool_defs_with_prefix = lambda prefix: [
        {"name": n} for n in ("ask_vault_ichiro", "ask_vault_saburo")
    ]
    asyncio.run(ip._run_lookup_body("ask_vault_ichiro", {"question": "x"}, "x", "i", 1))
    assert ip._dif.call_tool.await_count == 0
    asyncio.run(ip._run_lookup_body("ask_vault_saburo", {"question": "x"}, "x", "i", 1))
    assert ip._dif.call_tool.await_args.args[0] == "ask_vault_saburo"


def test_a_disconnected_record_is_a_failure_not_a_refusal():
    ip = _ip(kind="発話", asker="パパ", now="パパ")
    ip._dif.tool_defs_with_prefix = lambda prefix: []
    asyncio.run(ip._run_lookup_body("vault", {"question": "x"}, "x", "i", 1))
    done = ip._triggers.get_nowait()
    assert done.failed is True and NOT_OPENED not in done.result


@pytest.mark.parametrize("action", ["vault", "ask_vault_ichiro", "journal", "get_journal_ichiro"])
def test_a_refusal_is_never_told_as_done_nor_searched_on_the_web(action):
    from familiar_agent.core.completion_kind import kind_of

    asked = kind_of(action, failed=False, result=NOT_OPENED, origin="発話")
    own = kind_of(action, failed=False, result=NOT_OPENED, origin="情動")
    assert asked is not None and asked[1] == ("reply_full",)
    assert own is not None and own[1] == ("silent",)


# ---- 素性の印 -------------------------------------------------------------------


@LAW
@given(st.text(max_size=60), st.sampled_from(["新規", "継続"]), st.sampled_from(["", "\n", " \n"]))
def test_the_session_mark_never_reaches_a_person(body, how, tail):
    marked = f"{body}\n\n──（2026-09-15 のセッション／{how}）{tail}"
    assert strip_session_mark(marked) == strip_session_mark(body)


# ---- パジュ宛てのメモ -----------------------------------------------------------

lines = st.lists(st.sampled_from(["- あ", "- い", "- う", ""]), max_size=5)


def _read(monkeypatch, before, after):
    """前回値 `before` の状態で 1 回読む。(記録した文か None, 覚えた値の列) を返す。"""
    saved: list = []
    monkeypatch.setattr(notes_watch, "_load_state", lambda: before)
    monkeypatch.setattr(notes_watch, "_save_state", lambda b, added=None: saved.append(b))
    dif = MagicMock(call_tool=AsyncMock(return_value=(f"【いま】x\n## メモ\n{after}", True)))
    ip = MagicMock(_dif=dif, record_device=AsyncMock())
    asyncio.run(notes_watch.check_notes(ip))
    call = ip.record_device.await_args
    return (call.args[1] if call else None), saved


@LAW
@given(lines, lines)
def test_only_what_really_changed_is_recorded(old, new):
    before, after = "\n".join(old).strip(), "\n".join(new).strip()
    olds, news = (sorted(x for x in t.splitlines() if x.strip()) for t in (before, after))
    with pytest.MonkeyPatch.context() as mp:
        said, saved = _read(mp, before, after)
    if olds == news:
        assert said is None  # 並べ替えと空行だけでは、何も起きていない
    else:
        assert said is not None
        assert ("新しく書かれたこと" in said) == any(news.count(x) > olds.count(x) for x in news)
        assert ("消えた" in said) == all(news.count(x) <= olds.count(x) for x in news)
    assert (saved[-1] if saved else before) == after


@LAW
@given(st.data(), st.lists(st.sampled_from(["- あ", "- い", "- う"]), min_size=2, max_size=5))
def test_moving_lines_around_records_nothing(data, old):
    new = data.draw(st.permutations(old))
    with pytest.MonkeyPatch.context() as mp:
        said, _ = _read(mp, "\n".join(old), "\n\n".join(new))
    assert said is None


def test_a_failed_read_of_the_last_note_does_not_lose_the_change(monkeypatch):
    """前回値を読めない回を「初回」と取ると、変わった中身を黙って覚えてしまい、二度と記録されない。"""

    class Broken:
        lock = MagicMock()

        def conn(self):
            raise RuntimeError("つながらない")

    saved: list = []
    monkeypatch.setattr(notes_watch, "get_db", lambda: Broken())
    monkeypatch.setattr(notes_watch, "_save_state", lambda b, added=None: saved.append(b))
    dif = MagicMock(call_tool=AsyncMock(return_value=("## メモ\n- 新しい", True)))
    ip = MagicMock(_dif=dif, record_device=AsyncMock())
    assert asyncio.run(notes_watch.check_notes(ip)) is False
    assert saved == []
