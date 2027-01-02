"""軽量LLM が人の言葉に軽く返す・聞き返すときは、返すか黙るかを先に決めさせる（出-db 段 E・2026-10-25・本人の決定ウ・形 2）。

返しようのない言葉（テレビや動画の声、家族どうしの話、崩れた書き起こし）に、軽量LLM は何か一言を返してしまう。書く呼び出しの
中で確かめさせると 12 件中 5 件しか黙らず、短い指示で「返す／黙る」だけを先に聞くと 9 件黙った（gemini-3.1-flash-lite）。
2026-12-19（本人）から、判定には調停の Jev と同じ状態・窓の前のやりとりを渡し、理由を書いてから判定させる。気分は、2026-12-20 から
いまの掌握と沈んで黙る線だけを渡す（快や不快の数字は見せない）。
判定と書く呼び出しは同時に走らせ、黙るなら書いた文を捨てる（判定は理由を書くぶん遅く、軽い返事は 1〜2 秒遅れる）。黙るときは主LLM に回さない（文が空だと
「書けなかった」として主LLM に回っていた）。判定が失敗したら返す。入れるのは人の言葉への軽く返す・聞き返すだけ。
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock
import pytest

from familiar_agent.backends.jev import JevAnswer
from familiar_agent.loop.workspace import BEFORE_WINDOW_HEADING
from tests._arbiter_fakes import decide


def _jev(answers: dict) -> MagicMock:
    jev = MagicMock()
    jev.available = True
    jev.ask = AsyncMock(return_value=JevAnswer(ok=True, answers=answers))
    return jev


def _a(choice: str, confidence: float = 0.9) -> dict:
    return {"choice": choice, "confidence": confidence}


def _writer(
    *, judge: str = "判定：返す", text: str = "うん、いいよ。", judge_raises=None, delay=0.0
):
    """判定の呼び出し（system に「判定：」の書き方がある）と、書く呼び出しを分けて答える偽の軽量LLM。"""
    calls: list = []

    async def complete(prompt, max_tokens=300, *, system=None):
        is_judge = "「判定：返す」か「判定：黙る」" in (system or "")
        calls.append(("judge" if is_judge else "write", asyncio.get_running_loop().time()))
        if delay:
            await asyncio.sleep(delay)
        if is_judge:
            if judge_raises is not None:
                raise judge_raises
            return judge
        return json.dumps({"text": text}, ensure_ascii=False)

    w = MagicMock()
    w.complete = AsyncMock(side_effect=complete)
    w.calls = calls
    return w


_LIGHT = {"meaning": _a("other"), "action_other": _a("reply_light")}
_ASK = {"meaning": _a("other"), "action_other": _a("ask_back")}


def _run(answers, writer, **inp):
    inp.setdefault("origin", "発話")
    return asyncio.run(
        decide(jev=_jev(answers), writer=writer, utterance="きょうも退屈してたんだ", **inp)
    )


def test_a_light_reply_judged_silent_is_silent_without_the_main_llm():
    w = _writer(judge="判定：黙る")
    d = _run(_LIGHT, w)
    assert (d.branch, d.text) == ("light", "")


def _narrow(silent: float = 0.55) -> dict:
    probs = {"silent": silent, "reply_light": round(1 - silent, 2)}
    return {"meaning": _a("other"), "action_other": {**_a("silent"), "probabilities": probs}}


def test_a_narrow_silence_is_settled_by_the_judge():
    """Jev が僅差で黙るを選んだ言葉は、判定が返すと言えば返す（出-fk）。"""
    d = _run(_narrow(), _writer(text="どういたしまして。"))
    assert d.text == "どういたしまして。"


@pytest.mark.parametrize(
    "writer",
    [{"judge": "判定：黙る"}, {"judge_raises": RuntimeError("x")}, {"judge": "わからない"}],
)
def test_a_narrow_silence_stays_silent_and_makes_no_sound_unless_the_judge_replies(writer):
    """判定が黙るか、決められなければ黙る。合図は「黙る」だけを知らせ、一言は書かせない。"""
    told: list = []
    w = _writer(**writer)
    d = _run(_narrow(), w, on_decided=told.append)
    assert (d.branch, d.text) == ("light", "") and told == ["silent"]
    assert [c[0] for c in w.calls] == ["judge"]


@pytest.mark.parametrize("silent, inp", [(0.8, {}), (0.55, {"silenced": True})])
def test_a_clear_silence_and_an_asked_for_silence_are_not_judged(silent, inp):
    w = _writer()
    assert _run(_narrow(silent), w, **inp).text == "" and w.calls == []


def test_an_ask_back_judged_silent_is_silent_and_keeps_no_heard_check():
    w = _writer(judge="判定：黙る", text="しりとりのこと？")
    d = _run(_ASK, w)
    assert (d.branch, d.text) == ("light", "")
    assert d.heard_check is None


def test_a_light_reply_judged_to_reply_is_spoken():
    """**反証の側**：返すと決めたら、書いた文をそのまま話す。"""
    d = _run(_LIGHT, _writer(judge="判定：返す"))
    assert (d.branch, d.text) == ("light", "うん、いいよ。")


def test_a_failed_judgement_replies():
    d = _run(_LIGHT, _writer(judge_raises=RuntimeError("時間切れ")))
    assert (d.branch, d.text) == ("light", "うん、いいよ。")


def test_the_judgement_and_the_writing_run_at_once():
    """待ちを足さない：判定と書く呼び出しは同時に始まる（どちらも 0.2 秒かかっても、合わせて 0.2 秒ほど）。"""
    w = _writer(delay=0.2)
    _run(_LIGHT, w)
    kinds = sorted(k for k, _t in w.calls)
    assert kinds == ["judge", "write"]
    starts = [t for _k, t in w.calls]
    assert abs(starts[0] - starts[1]) < 0.1


def _judge_call(w):
    return next(c for c in w.complete.await_args_list if "判定：" in (c.kwargs.get("system") or ""))


def test_the_judge_reads_the_names_the_recent_talk_and_the_words():
    """直近のやりとりは、Jev と同じ W に載ったものを読む（2026-12-19 から。それまでは `recent_ctx` を別に渡していた）。"""
    w = _writer()
    _run(
        _LIGHT,
        w,
        agent_names=("パジュ", "パチュ"),
        workspace_ctx="[直近のやりとり]\n- 18:42 パパ：しりとりしよう",
    )
    judge_call = _judge_call(w)
    prompt, system = judge_call.args[0], judge_call.kwargs["system"]
    assert "パジュ、パチュ" in system
    assert "しりとりしよう" in prompt and "きょうも退屈してたんだ" in prompt


def test_the_judge_reads_what_jev_read_the_talk_before_the_window_and_the_hold():
    """返すか黙るかには、調停の Jev と同じ状態（W・窓の会話）と、窓の前のやりとり、いまの掌握と線を渡す（2026-12-19 本人「軽量にも
    Jev と同じ情報を渡していないのが問題」）。12/19 20:28 のアプリの会話で、思い出したことも窓の前のパジュの言葉も見ずに黙った。"""
    w = _writer()
    _run(
        _LIGHT,
        w,
        workspace_ctx=f"{BEFORE_WINDOW_HEADING}\n- 20:20:00 パジュ：朝9時が重なっています\n\n"
        "[窓の会話（20:27:54 から）]\n- 20:27:54 パパ：もう書いてあるわ\n\n"
        "[思い出したこと]\n- 10/18 フットサルの予定",
        mood_ctx="快 0.17・不快 0.10（ふだんの幅 快 0.08〜0.17）",
        hold_now="0.50",
        quiet_line="掌握 0.45",
    )
    prompt = _judge_call(w).args[0]
    assert "10/18 フットサルの予定" in prompt  # Jev の W
    assert "もう書いてあるわ" in prompt  # 窓の会話
    assert "[窓の前のやりとり" in prompt and "朝9時が重なっています" in prompt
    assert "[いまの掌握]\n0.50" in prompt and "[沈んで黙る線]\n0.45" in prompt
    assert (
        "快 0.17" not in prompt and "[いまの気分]" not in prompt
    )  # **反証の側**：快や不快の数字は見せない
    assert prompt.index("[窓の前のやりとり") < prompt.index("[窓の会話")
    assert prompt.rstrip().endswith("きょうも退屈してたんだ")


def test_greetings_and_thanks_are_left_to_the_mood_and_reasons_come_first():
    """お礼・あいさつ・パジュの言葉への短い返事に返すかは、気分で決める（2026-12-19 本人「判定にいまの気分を渡して決めさせる」。
    2026-12-20 から、いまの掌握で）。
    1 行だけの判定は揺れたので、三つの確かめの理由を書いてから判定させる。書ける長さを与える。"""
    w = _writer()
    _run(_LIGHT, w)
    call = _judge_call(w)
    system = call.kwargs["system"]
    assert "[いまの掌握]で決める" in system
    assert "理由とともに書いてから" in system
    assert (call.args[1] if len(call.args) > 1 else call.kwargs.get("max_tokens")) >= 300


def test_the_last_verdict_after_the_reasons_is_read():
    """理由の中に「判定：」の語が出ても、最後の判定の行を読む。"""
    reasons = "1. 判定：返すと言える程度に通る\n2. 向いていない\n3. 中身なし\n判定：黙る"
    assert _run(_LIGHT, _writer(judge=reasons)).text == ""
    # **反証の側**：最後が返すなら返す
    reasons2 = "1. 判定：黙るか迷う\n2. 向いている\n3. ある\n判定：返す"
    assert _run(_LIGHT, _writer(judge=reasons2)).text == "うん、いいよ。"


def test_other_light_words_are_not_judged():
    """**反証の側**：状態を伝える・道具の結果が返ったとき・内からの求めには入れない（本人の決定イ・ア）。"""
    w = _writer(judge="判定：黙る")
    d = _run({"meaning": _a("accepted_check"), "action_accepted_check": _a("state_light")}, w)
    assert d.text == "うん、いいよ。"
    assert all(k == "write" for k, _t in w.calls)
    w2 = _writer(judge="判定：黙る")
    # 検索の帰りはいつも主LLM（2026-12-21）なので、軽く返すが残る思い出すの帰りで試す。
    d2 = _run({"action": _a("reply_light")}, w2, returned=(("recall", False, "晴れ"),))
    assert all(k == "write" for k, _t in w2.calls)
    assert d2.text == "うん、いいよ。"


def test_typed_words_are_not_judged():
    """キーボードで打った言葉には、テレビも崩れた書き起こしも来ないので判定しない。"""
    w = _writer(judge="判定：黙る")
    d = _run(_LIGHT, w, typed=True)
    assert d.text == "うん、いいよ。" and all(k == "write" for k, _t in w.calls)


def test_a_denial_reply_is_not_judged():
    """名乗り・否定・黙る依頼の受け答えは、頼まれたことへの返事なので判定しない（欄だけ入れて黙ることがない）。"""
    w = _writer(judge="判定：黙る")
    answers = {"meaning": _a("deny"), "action_deny": _a("other")}
    d = _run(answers, w)
    assert d.text == "うん、いいよ。" and all(k == "write" for k, _t in w.calls)


def test_a_reason_with_asking_back_still_reads_the_verdict():
    """答えに「聞き返す」が混じっても、「判定：」の行だけを読む。"""
    d = _run(_LIGHT, _writer(judge="判定：黙る（迷って聞き返すより黙る）"))
    assert d.text == ""
    d2 = _run(_LIGHT, _writer(judge="よく分からない"))
    assert d2.text == "うん、いいよ。"  # **反証の側**：読めない答えは返す


@pytest.mark.parametrize(
    ("source", "device", "typed"),
    [
        ("keyboard", "", True),  # 家のキーボードで打った言葉は、判定せずに返す
        ("voice", "", False),
        # 端末の言葉も、家の声と同じく判定する（2026-12-12・本人の決定。締めの「了解」に「はい、了解です。」と返した）
        ("voice", "tab", False),
    ],
)
def test_only_the_home_keyboard_skips_the_silence_judge(source, device, typed):
    from familiar_agent.loop.event_loop import InformationProcessing
    from tests.test_event_loop import _agent

    ip = InformationProcessing(_agent(stream_returns=[]))
    ip._req.source = source
    ip._req.device = device
    assert ip._arbiter_input(utterance="了解", workspace_ctx="", present_ctx="").typed is typed


def test_when_jev_could_not_take_the_state_the_judge_still_reads_the_window_talk():
    """Jev の W が長すぎて組めないときの予備でも、窓の会話を読む（書き手の W には窓の会話が載らない・見直しの指摘）。"""
    from familiar_agent.loop.arbiter import Arbiter, ArbiterInput, _silence_prompt

    inp = ArbiterInput(
        utterance="大丈夫だよ",
        workspace_ctx="[思い出したこと]",
        window_ctx="- 20:27:54 パパ：もう書いてあるわ",
        jev_workspace=lambda room: None,  # 収まらない
    )
    prompt = _silence_prompt(Arbiter(jev=None, writer=None), inp, inp.utterance)
    assert "もう書いてあるわ" in prompt and prompt.rstrip().endswith("大丈夫だよ")


def test_the_judge_waits_its_own_time_not_the_arbiter_time(monkeypatch):
    """返すか黙るかは 1.3〜2.6 秒かかる。内省が縮める調停の時間切れ（12/19 は 1.5 秒）ではなく、専用の秒を待つ。"""
    from familiar_agent.config import AgentConfig
    from familiar_agent.loop.arbiter import Arbiter, _silence_timeout_of

    arbiter = Arbiter(jev=None, writer=None)
    assert _silence_timeout_of(arbiter) == AgentConfig().silence_judge_timeout_sec >= 3.0


def test_a_mood_silence_says_it_does_not_want_to_talk():
    """沈んだ気分でお礼やあいさつに黙るときは、決定 137 と同じく「話したくない」と言う（無視ではなく気分で黙ったと分かる・
    2026-12-19 本人「気分で黙るのは残し、『話したくない』を言う」）。"""
    from familiar_agent.loop.arbiter import MOOD_QUIET_WORDS

    d = _run(
        _LIGHT,
        _writer(judge="1. 通る\n2. 向いている\n3. ある\n判定：気分で黙る"),
        hold_now="0.38",
        quiet_line="掌握 0.45",
    )
    assert (d.branch, d.text) == ("light", MOOD_QUIET_WORDS)
    assert not d.judged_silent  # **反証の側**：返しようがなくて黙るのとは別（無言にしない）


def test_the_judge_is_told_it_can_stay_quiet_by_mood():
    w = _writer()
    _run(_LIGHT, w)
    assert "「判定：気分で黙る」" in _judge_call(w).kwargs["system"]


def test_a_failure_while_building_the_judge_prompt_replies(monkeypatch):
    """判定の文を組む所（W を組み直す）で失敗しても、調停は落ちずに返す（見直しの指摘）。"""
    from familiar_agent.loop import arbiter

    def broken(*a) -> str:
        raise RuntimeError("組めない")

    monkeypatch.setattr(arbiter, "_silence_prompt", broken)
    d = _run(_LIGHT, _writer(judge="判定：黙る"))
    assert (d.branch, d.text) == ("light", "うん、いいよ。")


def test_a_mood_silence_on_a_guessed_ask_back_keeps_no_heard_check(monkeypatch):
    """見立てつきの聞き返しで気分で黙ったときは、聞き返しの確認を残さない（次の「うん」で見立ての動作が走る・見直しの指摘）。"""
    from familiar_agent.loop.arbiter import MOOD_QUIET_WORDS
    from familiar_agent.store import arbiter_records

    monkeypatch.setattr(arbiter_records, "record", lambda **kw: None)
    ask = {
        "choice": "ask_back",
        "confidence": 0.75,
        "probabilities": {"ask_back": 0.75, "set_timer": 0.2, "silent": 0.05},
    }
    answers = {"meaning": _a("time", 0.5), "action_time": ask}
    d = asyncio.run(
        decide(
            jev=_jev(answers),
            writer=_writer(judge="判定：気分で黙る"),
            utterance="3分測って",
            origin="発話",
            hold_now="0.38",
            quiet_line="掌握 0.45",
        )
    )
    assert d.text == MOOD_QUIET_WORDS
    assert d.heard_check is None
    # **反証の側**：返すと決めたなら、見立ての確認はいまどおり付く（この形で見立てが立つことの確かめ）
    d2 = asyncio.run(
        decide(
            jev=_jev(answers),
            writer=_writer(judge="判定：返す", text="3分のタイマーのこと？"),
            utterance="3分測って",
            origin="発話",
        )
    )
    assert d2.heard_check == {"action": "set_timer", "utterance": "3分測って"}


def test_without_a_mood_it_does_not_say_it_does_not_want_to_talk():
    """掌握が測れていない（起動の直後など）のに「話したくない」とは言わない。返す（見直しの指摘）。"""
    d = _run(_LIGHT, _writer(judge="判定：気分で黙る"), hold_now="", quiet_line="掌握 0.45")
    assert d.text == "うん、いいよ。"


def test_without_a_quiet_line_it_does_not_say_it_does_not_want_to_talk():
    """沈んで黙る線が測れていないのに「話したくない」とは言わない。返す。"""
    d = _run(_LIGHT, _writer(judge="判定：気分で黙る"), hold_now="0.38", quiet_line="")
    assert d.text == "うん、いいよ。"


def test_greetings_go_quiet_by_the_hold_line_not_by_pleasure_or_displeasure():
    """お礼・あいさつに気分で黙るかも、掌握と沈んで黙る線で見る（2026-12-20 本人「お礼や挨拶も同じで」・決定 158）。
    判定には、いまの掌握と線の数字だけを渡す（2026-12-20 本人「判定の文をもう少し直して試す」）。"""
    w = _writer()
    dm = _decider("返す")
    _run(_LIGHT, w, mood_ctx="快 0.04・不快 0.20", hold_now="0.50", quiet_line="掌握 0.45")
    _run(_LIGHT, _writer(), decider=dm, mood_ctx="快 0.04", hold_now="0.50", quiet_line="掌握 0.45")
    call = _judge_call(w)
    system, prompt = (
        call.kwargs["system"],
        call.args[0] if call.args else call.kwargs.get("prompt", ""),
    )
    for rules in (system, dm.ask.call_args.args[1]["verdict"]["instructions"]):
        assert "[いまの掌握]が[沈んで黙る線]より下にあれば「判定：気分で黙る」" in rules
        assert "線と同じか上なら短く返す" in rules
        assert (
            "快がふだんの幅より低い" not in rules
        )  # **反証の側**：12/19 の快・不快の決まりは消えた
    for text in (str(prompt), dm.ask.call_args.args[0]):
        assert "[いまの掌握]\n0.50" in text and "[沈んで黙る線]\n0.45" in text
        assert "快 0.04" not in text  # **反証の側**：快や不快の数字は見せない
    assert "[沈んで黙る線]より下" in dm.ask.call_args.args[1]["verdict"]["criteria"]["気分で黙る"]


def test_the_judge_reads_the_state_the_arbiter_already_built():
    """返すか黙るかは、調停が Jev へ送った状態をそのまま読む（W を組み直すと DB を読む待ちに上限が無い・見直しの指摘）。"""
    calls: list = []

    def workspace(room):
        calls.append(room)
        return "[作業状態の中身]"

    w = _writer()
    _run(_LIGHT, w, jev_workspace=workspace)
    assert len(calls) == 1  # 調停の 1 回だけ
    assert "[作業状態の中身]" in _judge_call(w).args[0]


def test_the_extra_wait_of_the_judge_is_kept_out_of_the_arbiter_time(monkeypatch):
    """判定が書く呼び出しより長くかかった分は、調停の秒（内省が調停の待ち時間を決める材料）から外し、別の行に残す。"""
    from familiar_agent.core import measure

    rows: list = []
    monkeypatch.setattr(measure, "record", lambda kind, **f: rows.append((kind, f)))

    async def slow_judge_fast_write(prompt, max_tokens=300, *, system=None):
        if "「判定：返す」か「判定：黙る」" in (system or ""):
            await asyncio.sleep(0.3)
            return "判定：返す"
        return json.dumps({"text": "うん、いいよ。"}, ensure_ascii=False)

    w = MagicMock()
    w.complete = AsyncMock(side_effect=slow_judge_fast_write)
    _run(_LIGHT, w)
    arbiter_secs = [float(f["秒"]) for k, f in rows if k == "調停"]
    judge_secs = [float(f["秒"]) for k, f in rows if k == "返すか黙るか"]
    assert judge_secs and judge_secs[0] >= 0.3
    assert arbiter_secs and arbiter_secs[0] < 0.2  # 判定の余分な 0.3 秒は入らない


# ── 返すか黙るかは Gemini Decision 2 に先に聞く（2026-12-19 本人「はい」）────────────────────────────────
#
# 家の 35 回で、Gemini Decision 2 は Haiku の直した案と同じくテレビや崩れた言葉に全部黙り、今日のアプリの言葉に返し、
# 秒は中央 0.27（Haiku 1.60）だった。聞けない・答えが読めないときは、これまでの Haiku の判定に回す。


@pytest.fixture(autouse=True)
def _decider_is_up():
    """聞けなかったあとの間は部品の側に残るので、試験ごとに戻す。"""
    from familiar_agent.loop import arbiter

    arbiter._DECIDER_DOWN["until"] = 0.0
    yield
    arbiter._DECIDER_DOWN["until"] = 0.0


def _decider(
    choice: "str | None" = "返す",
    *,
    ok: bool = True,
    raises=None,
    confidence: float = 0.9,
    answers: "dict | None" = None,
    delay: float = 0.0,
) -> MagicMock:
    d = MagicMock()
    d.available = True
    if raises is not None:
        d.ask = AsyncMock(side_effect=raises)
        return d
    got = (
        answers
        if answers is not None
        else {"verdict": {"choice": choice, "confidence": confidence}}
    )

    async def ask(state, questions):
        if delay:
            await asyncio.sleep(delay)
        return JevAnswer(ok=ok, answers=got if ok else {}, model="gemini-decision-2")

    d.ask = AsyncMock(side_effect=ask)
    return d


def test_the_decision_model_is_asked_first_and_haiku_is_not_called(monkeypatch):
    from familiar_agent.core import measure

    got: list = []
    monkeypatch.setattr(measure, "record", lambda kind, **f: got.append((kind, f)))
    w = _writer(judge="判定：返す")
    d = _run(_LIGHT, w, decider=_decider("黙る"))
    assert (d.branch, d.text) == ("light", "")
    assert [c for c in w.calls if c[0] == "judge"] == []
    assert ("返すか黙るか", "gemini-decision-2") in [(k, f.get("担い手")) for k, f in got]
    # **反証の側**：返すなら、書いた文を話す
    assert _run(_LIGHT, _writer(), decider=_decider("返す")).text == "うん、いいよ。"


def test_the_decision_model_reads_the_same_state_and_rules_as_haiku():
    dm = _decider("返す")
    _run(_LIGHT, _writer(), decider=dm, hold_now="0.50", quiet_line="掌握 0.45")
    state, questions = dm.ask.call_args.args
    assert "[いまの掌握]\n0.50" in state
    assert state.rstrip().endswith("きょうも退屈してたんだ")
    q = questions["verdict"]
    assert q["type"] == "choice"
    assert set(q["criteria"]) == {"返す", "黙る", "気分で黙る"}
    assert "[いまの掌握]で決める" in q["instructions"]
    assert "テレビや動画の声" in q["instructions"]


@pytest.mark.parametrize(
    "dm",
    [
        _decider(ok=False),
        _decider("わからない"),
        _decider(raises=RuntimeError("試用版")),
    ],
    ids=["聞けない", "選択肢の外", "例外"],
)
def test_when_the_decision_model_fails_haiku_judges(dm):
    w = _writer(judge="判定：黙る")
    assert _run(_LIGHT, w, decider=dm).text == ""
    assert [c for c in w.calls if c[0] == "judge"]


def test_mood_quiet_from_the_decision_model_says_it_does_not_want_to_talk():
    d = _run(
        _LIGHT,
        _writer(),
        decider=_decider("気分で黙る"),
        hold_now="0.38",
        quiet_line="掌握 0.45",
    )
    assert d.text == "話したくない"


def test_haiku_reads_the_rules_the_family_chose():
    """Haiku の判定の指示（2026-12-19 本人と直した案）。"""
    w = _writer()
    _run(_LIGHT, w)
    system = _judge_call(w).kwargs["system"]
    assert "あなたの問いや言葉への返事" in system
    assert "短く返すことが中身になる" in system
    assert "それ以外の言葉には「判定：気分で黙る」を使わない" in system


def test_the_loop_gives_the_arbiter_the_decision_model():
    from familiar_agent.backends.gemini_decision import GeminiDecisionClient
    from tests.test_search_twice_then_answer import _ip

    ip = _ip()
    ip._agent.config.tts.gemini_api_key = "鍵"
    ip._agent.config.jev_timeout_sec = 2.0
    dm = ip._arbiter()._decider
    assert isinstance(dm, GeminiDecisionClient)
    assert dm.available and dm.model == "gemini-decision-2" and dm.timeout == 2.0
    # **反証の側**：鍵が無ければ作らない（軽量LLM だけが判定する・偽の設定で本物へつながない）
    ip._agent.config.tts.gemini_api_key = ""
    assert ip._arbiter()._decider is None


def test_the_decision_model_is_told_the_robot_names():
    dm = _decider("返す")
    _run(_LIGHT, _writer(), decider=dm, agent_names=("パジュ", "パチュ"))
    _state, questions = dm.ask.call_args.args
    assert "パジュ、パチュ" in questions["verdict"]["instructions"]


@pytest.mark.parametrize(
    "dm",
    [
        _decider("黙る", confidence=0.4),
        _decider(answers={"verdict": "返す"}),
        _decider(answers={"verdict": {"choice": ["黙る"], "confidence": 0.9}}),
    ],
    ids=["確信度が低い", "答えが文字列", "選択肢が一覧"],
)
def test_an_unusable_answer_goes_to_haiku_without_raising(dm):
    w = _writer(judge="判定：返す")
    assert _run(_LIGHT, w, decider=dm).text == "うん、いいよ。"
    assert [c for c in w.calls if c[0] == "judge"]


def test_after_a_failure_the_decision_model_is_skipped_for_a_while():
    _run(_LIGHT, _writer(), decider=_decider(ok=False))
    again = _decider("黙る")
    assert _run(_LIGHT, _writer(judge="判定：返す"), decider=again).text == "うん、いいよ。"
    again.ask.assert_not_called()
    # **反証の側**：確信度が低いだけ（答えはあった）なら、次も聞く
    from familiar_agent.loop import arbiter

    arbiter._DECIDER_DOWN["until"] = 0.0
    _run(_LIGHT, _writer(), decider=_decider("黙る", confidence=0.4))
    later = _decider("黙る")
    assert _run(_LIGHT, _writer(), decider=later).text == ""
    later.ask.assert_called_once()


def test_a_hanging_decision_model_does_not_stretch_the_wait():
    """判断の口と軽量LLM は、返すか黙るかの待つ秒を分け合う（遅れの上限を変えない）。判断の口は 4 分の 1 まで。"""
    import time

    from tests._arbiter_fakes import decide

    started = time.monotonic()
    d = asyncio.run(
        decide(
            jev=_jev(_LIGHT),
            writer=_writer(judge="判定：黙る", delay=0.2),
            utterance="きょうも退屈してたんだ",
            origin="発話",
            timeout=0.5,
            decider=_decider("黙る", delay=5.0),
        )
    )
    assert time.monotonic() - started < 1.5
    # 止まった口は待つ秒の 4 分の 1 しか取らないので、軽量LLM が黙ると決められる（「返す」に倒れてテレビに返さない）
    assert d.text == ""


def _called(utterance: str, replies_if, *, named: bool = True, **inp):
    """名前を呼んだ言葉を流す。判定は、渡った文が `replies_if` に当たれば返す、当たらなければ黙る。決定と判定の文を返す。"""
    judged: list[str] = []
    written: list[str] = []

    async def complete(prompt, max_tokens=300, *, system=None):
        if "「判定：返す」か「判定：黙る」" in (system or ""):
            judged.append(prompt)
            return "判定：返す" if replies_if(prompt) else "判定：黙る"
        written.append(prompt)
        return json.dumps({"text": "うん。"}, ensure_ascii=False)

    w = MagicMock()
    w.complete = AsyncMock(side_effect=complete)
    d = asyncio.run(
        decide(
            jev=_jev(_LIGHT),
            writer=w,
            utterance=utterance,
            origin="発話",
            agent_names=("パジュ",),
            named=named,
            **inp,
        )
    )
    return d, judged, written


_NOISE = "それはあっちに置いといてね。もう行くよ。"


def test_a_question_to_paju_is_answered_though_talk_is_mixed_in_behind():
    """名前を呼んだ問いの後ろに家の話し声が混ざっても、問いの文だけで返すと読めれば返す（出-fp・2027-01-02 18:22）。

    後ろの言葉は捨てない。返事を書く呼び出しには全部渡す。
    """
    d, _, written = _called("パジュ、何時?" + _NOISE, lambda p: "あっちに" not in p)
    assert d.text == "うん。"
    assert "あっちに" in written[0]


def test_the_mixed_in_talk_is_hidden_in_the_window_line_too():
    """窓の会話の行は日付を言い直してあり、いま届いた言葉と字が同じとは限らない。前の行には触らない。"""
    window = (
        "- 18:20:00 パパ：パジュ、おはよう。\n- 18:20:05 パジュ：おはよう。\n"
        "- 18:22:38 パパ：パジュ、1月3日（日）の天気は?それはあっちに置いといてね。もう行くよ。"
    )
    d, judged, _ = _called(
        "パジュ、明日の天気は?" + _NOISE, lambda p: "あっちに" not in p, workspace_ctx=window
    )
    assert d.text == "うん。"
    assert all("18:20:00 パパ：パジュ、おはよう。" in p for p in judged)


def test_a_sunken_silence_in_the_part_wins_over_a_plain_silence(monkeypatch):
    """名前の文が「気分で黙る」なら、混ざった声で全体が「黙る」でも「気分で黙る」（「話したくない」と言う）。"""
    from familiar_agent.loop import arbiter as ar

    async def judged(_arbiter, inp, said, _failed):
        return "黙る" if said == inp.utterance else "気分で黙る"

    monkeypatch.setattr(ar, "_judged_silence", judged)
    inp = MagicMock(utterance="パジュ、ありがとう。" + _NOISE, agent_names=("パジュ",), named=True)
    assert asyncio.run(ar._stays_silent(MagicMock(), inp)) == "気分で黙る"


@pytest.mark.parametrize(
    "words",
    ["パジュ、明日の天気は？", "パジュ。明日の天気は？", "パジュちゃん。明日の天気は？"]
    + ["パジュ、あのね。明日の天気は？", "パジュ、ありがとう。明日の天気は？"],
)
def test_a_request_after_a_pause_or_a_filler_is_still_answered(words):
    """最初の文に頼みが無くても、後ろの頼みで返すと読めれば返す（見直しの指摘）。"""
    d, _, _ = _called(words + _NOISE, lambda p: "天気" in p)
    assert d.text == "うん。"


def test_when_both_say_silent_it_is_silent():
    d, judged, _ = _called("パジュ、何時?" + _NOISE, lambda p: False)
    assert d.text == "" and len(judged) == 2


def test_words_not_to_paju_are_judged_once_and_whole():
    """名前に似ただけの言葉（「ジュース…」）は切らない。"""
    _, judged, _ = _called("パジュスこぼした。拭くものどこ？", lambda p: True, named=False)
    assert len(judged) == 1 and "拭くもの" in judged[0]


@pytest.mark.parametrize(
    "text, part",
    [
        ("パジュ、雨？" + _NOISE, "パジュ、雨？"),
        ("パジュ。明日は？いいね。", "パジュ。明日は？"),
        ("パジュ、3.5度って寒い？うん。", "パジュ、3.5度って寒い？"),
        ("パジュ、明日の天気", "パジュ、明日の天気"),
        ("ねえ。今日はね。", "ねえ。今日はね。"),
    ],
)
def test_the_part_with_the_name(text, part):
    from familiar_agent.core.wake_window import called_part

    assert called_part(text, ("パジュ",)) == part
