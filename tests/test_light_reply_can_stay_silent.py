"""軽量LLM が人の言葉に軽く返す・聞き返すときは、返すか黙るかを先に決めさせる（出-db 段 E・2026-10-25・本人の決定ウ・形 2）。

返しようのない言葉（テレビや動画の声、家族どうしの話、崩れた書き起こし）に、軽量LLM は何か一言を返してしまう。書く呼び出しの
中で確かめさせると 12 件中 5 件しか黙らず、短い指示で「返す／黙る」だけを先に聞くと 9 件黙った（gemini-3.1-flash-lite）。
2026-12-19（本人）から、判定には調停の Jev と同じ状態・窓の前のやりとり・いまの気分を渡し、理由を書いてから判定させる。
判定と書く呼び出しは同時に走らせ、黙るなら書いた文を捨てる（判定は理由を書くぶん遅く、軽い返事は 1〜2 秒遅れる）。黙るときは主LLM に回さない（文が空だと
「書けなかった」として主LLM に回っていた）。判定が失敗したら返す。入れるのは人の言葉への軽く返す・聞き返すだけ。
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock
import pytest

from familiar_agent.backends.jev import JevAnswer
from familiar_agent.loop.arbiter import BEFORE_WINDOW_HEADING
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


def test_the_judge_reads_what_jev_read_the_talk_before_the_window_and_the_mood():
    """返すか黙るかには、調停の Jev と同じ状態（W・窓の会話）と、窓の前のやりとり、いまの気分を渡す（2026-12-19 本人「軽量にも
    Jev と同じ情報を渡していないのが問題」）。12/19 20:28 のアプリの会話で、思い出したことも窓の前のパジュの言葉も見ずに黙った。"""
    w = _writer()
    _run(
        _LIGHT,
        w,
        workspace_ctx="[窓の会話（20:27:54 から）]\n- 20:27:54 パパ：もう書いてあるわ\n\n"
        "[思い出したこと]\n- 10/18 フットサルの予定",
        before_window=lambda: f"{BEFORE_WINDOW_HEADING}\n- 20:20:00 パジュ：朝9時が重なっています",
        mood_ctx="快 0.17・不快 0.10（ふだんの幅 快 0.08〜0.17）",
    )
    prompt = _judge_call(w).args[0]
    assert "10/18 フットサルの予定" in prompt  # Jev の W
    assert "もう書いてあるわ" in prompt  # 窓の会話
    assert "[窓の前のやりとり" in prompt and "朝9時が重なっています" in prompt
    assert "[いまの気分]" in prompt and "快 0.17" in prompt
    assert prompt.index("[窓の前のやりとり") < prompt.index("[窓の会話")
    assert prompt.rstrip().endswith("きょうも退屈してたんだ")


def test_greetings_and_thanks_are_left_to_the_mood_and_reasons_come_first():
    """お礼・あいさつ・パジュの言葉への短い返事に返すかは、気分で決める（2026-12-19 本人「判定にいまの気分を渡して決めさせる」）。
    1 行だけの判定は揺れたので、三つの確かめの理由を書いてから判定させる。書ける長さを与える。"""
    w = _writer()
    _run(_LIGHT, w)
    call = _judge_call(w)
    system = call.kwargs["system"]
    assert "[いまの気分]で決める" in system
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
    d2 = _run({"action": _a("reply_light")}, w2, returned=(("search_deferred", False, "晴れ"),))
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
    prompt = _silence_prompt(Arbiter(jev=None, writer=None), inp)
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
        mood_ctx="快 0.04・不快 0.20（ふだんの幅 快 0.08〜0.17・不快 0.06〜0.11）",
    )
    assert (d.branch, d.text) == ("light", MOOD_QUIET_WORDS)
    assert not d.judged_silent  # **反証の側**：返しようがなくて黙るのとは別（無言にしない）


def test_the_judge_is_told_it_can_stay_quiet_by_mood():
    w = _writer()
    _run(_LIGHT, w)
    assert "「判定：気分で黙る」" in _judge_call(w).kwargs["system"]


def test_a_failure_while_building_the_judge_prompt_replies():
    """判定の文を組む所（W を組み直し、DB を読む）で失敗しても、調停は落ちずに返す（見直しの指摘）。"""

    def broken() -> str:
        raise RuntimeError("DB が読めない")

    d = _run(_LIGHT, _writer(judge="判定：黙る"), before_window=broken)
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
            mood_ctx="快 0.04・不快 0.20",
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
    """気分が測れていない（起動の直後など）のに「話したくない」とは言わない。返す（見直しの指摘）。"""
    d = _run(_LIGHT, _writer(judge="判定：気分で黙る"), mood_ctx="")
    assert d.text == "うん、いいよ。"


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
