"""端末から話しかけられて、主LLM が残高切れか利用額の上限で断られたら、その端末へ知らせを返す（環-z・2026-12-21・本人の決定）。

実機 2026-12-21 18:17〜、Anthropic の利用額の上限で主LLM が断られ、話しかけても黙って終わった。家の知らせ（人が来たら録音を
鳴らす）は端末へ届かない。本人の決定：端末から話しかけられたときだけ、その端末へ知らせの文を、ふつうの返事と同じ形（say）で
1 回返す。声は家で鳴らすのと同じ録音を送る（Gemini に頼まない）。アプリと g-bowl は同じ声の部品で受ける。
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from familiar_agent.core import credit
from tests.test_beeps_while_waiting import _ip
from tests.test_device_reply_voice import _connect, _frames, _kinds, _run, _Synth

LIMIT = RuntimeError(
    "Error code: 400 - {'type': 'error', 'error': {'type': 'invalid_request_error', 'message': "
    "'You have reached your specified API usage limits. You will regain access on 2027-01-01 at "
    "00:00 UTC.'}}"
)
CREDIT = RuntimeError("400 credit balance is too low")


def test_the_notice_key_follows_the_kind_of_refusal():
    assert credit.notice_key("anthropic", LIMIT) == "anthropic_limit"
    assert credit.notice_key("anthropic", CREDIT) == "anthropic"
    assert (
        credit.notice_key("openai", LIMIT) == "openai"
    )  # 上限の録音が無い担い手は残高切れの知らせ
    assert credit.notice_key("anthropic", RuntimeError("503 UNAVAILABLE")) is None
    assert credit.notice_key("", LIMIT) is None


def _failing_ip(err, device):
    ip, _ = _ip()
    ip._agent.config.main_llm_timeout_sec = 5.0
    ip._agent.backend.credit_name = "anthropic"

    async def fail(**_kw):
        raise err

    ip._agent.backend.stream_turn = fail
    sent: list = []
    ip._on_device = lambda dev, kind, payload: sent.append((dev, kind, payload))
    ip._req = SimpleNamespace(device=device)
    return ip, sent


def test_a_device_request_refused_by_the_limit_gets_the_notice_once():
    ip, sent = _failing_ip(LIMIT, "tab")
    result = asyncio.run(ip._main_llm_turn("sys", [], [], 100, None))
    assert result.text == "" and not result.tool_calls
    s = "クロードの利用額が上限に届きました。"
    assert sent == [("tab", "say", {"text": s, "display": s, "recorded": "credit_anthropic_limit"})]
    asyncio.run(
        ip._main_llm_turn("sys", [], [], 100, None)
    )  # 同じ求めで 2 度目に断られても、もう送らない
    assert len(sent) == 1


def test_running_out_of_credit_tells_the_credit_sentence():
    ip, sent = _failing_ip(CREDIT, "tab")
    asyncio.run(ip._main_llm_turn("sys", [], [], 100, None))
    s = "クロードのクレジットが足りなくなりました。"
    assert sent == [("tab", "say", {"text": s, "display": s, "recorded": "credit_anthropic"})]


@pytest.mark.parametrize(("err", "device"), [(LIMIT, ""), (RuntimeError("503 UNAVAILABLE"), "tab")])
def test_home_requests_and_other_failures_send_nothing(err, device):
    """家の求め（端末が無い）では送らない（家は人が来たら鳴らす）。ほかの失敗では送らない。"""
    ip, sent = _failing_ip(err, device)
    asyncio.run(ip._main_llm_turn("sys", [], [], 100, None))
    assert sent == []


# ── 端末の口：声は録音を送る ──────────────────────────────────────────────


def test_the_recorded_voice_is_sent_instead_of_a_synthesised_one():
    synth = _Synth()
    s = "クロードの利用額が上限に届きました。"

    async def body(link, session, url):
        ws = await _connect(session, url, "raw")
        link.send("tab", "say", {"text": s, "display": s, "recorded": "credit_anthropic_limit"})
        link.send("tab", "closed", {})
        return await _frames(ws)

    got = _run(body, synth)
    kinds = _kinds(got)
    assert kinds[0] == "say" and "recorded" not in got[0]  # 録音の名前は端末へ送らない
    assert kinds[1] == "voice" and got[1] == {"type": "voice", "format": "pcm_s16le", "rate": 24000}
    assert kinds[-2:] == ["voice_end", "closed"]
    pcm = b"".join(m for m in got if isinstance(m, bytes))
    assert 2.0 < len(pcm) / 48000 < 3.5  # 録音の長さ（2.5〜2.8 秒）を 24 kHz・16 bit で
    assert got[-2]["seconds"] == pytest.approx(len(pcm) / 48000, abs=0.05)
    assert synth.texts == []  # 合成には頼まない


def test_without_a_voice_request_only_the_words_go():
    synth = _Synth()
    s = "クロードの利用額が上限に届きました。"

    async def body(link, session, url):
        ws = await _connect(session, url, None)
        link.send("tab", "say", {"text": s, "display": s, "recorded": "credit_anthropic_limit"})
        link.send("tab", "closed", {})
        return await _frames(ws)

    got = _run(body, synth)
    assert _kinds(got) == ["say", "closed"]
    assert "recorded" not in got[0]
