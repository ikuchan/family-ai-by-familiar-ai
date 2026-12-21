"""利用額の上限に届いたことも、残高切れとは別の録音で知らせる（環-z・2026-12-21・本人の決定・`設計方針_クレジット切れの知らせ`）。

実機 2026-12-21 18:17、Anthropic が 400「You have reached your specified API usage limits.」を返し続け、主LLM も
調停の文章も断られた。残高切れの見分け（`core/credit.is_credit_exhausted`）にこの文が無く、知らせは鳴らなかった。
本人の決定：上限は残高切れと分け、「クロードの利用額が上限に届きました。」を録音で鳴らす。印は `<担い手>_limit`
として残高切れと同じ置き場に立ち、その担い手の呼び出しが通れば一緒に消える。
"""

from __future__ import annotations

import pathlib

import pytest

from familiar_agent.backends import shared
from familiar_agent.core import credit

#: 実機で返った文（2026-12-21・Anthropic の 400 `invalid_request_error`）。
LIMIT = type("BadRequestError", (Exception,), {})(
    "Error code: 400 - {'type': 'error', 'error': {'type': 'invalid_request_error', 'message': "
    "'You have reached your specified API usage limits. You will regain access on 2027-01-01 at "
    "00:00 UTC.'}, 'request_id': 'req_x'}"
)
CREDIT = RuntimeError("400 credit balance is too low")


@pytest.fixture
def db(monkeypatch):
    stored: dict = {"v": None}
    monkeypatch.setattr(credit.state_json, "read", lambda key: stored["v"])
    monkeypatch.setattr(credit.state_json, "write", lambda key, v: stored.update(v=v) or True)
    monkeypatch.setattr(credit.state_json, "clear", lambda key: stored.update(v=None) or True)
    credit.forget_cache()
    yield stored
    credit.forget_cache()


def test_the_real_limit_reply_is_recognised_apart_from_running_out():
    assert credit.is_limit_reached(LIMIT) is True
    assert credit.is_credit_exhausted(LIMIT) is False
    assert credit.is_limit_reached(CREDIT) is False
    assert credit.is_limit_reached(RuntimeError("503 UNAVAILABLE")) is False


def test_the_limit_raises_its_own_alert_and_a_success_clears_it(db):
    assert credit.note_failure("anthropic", LIMIT) is True
    assert set(credit.pending()) == {"anthropic_limit"}
    credit.note_success("anthropic")
    assert credit.pending() == {}


def test_a_success_clears_both_the_limit_and_running_out(db):
    credit.note_failure("anthropic", LIMIT)
    credit.note_failure("anthropic", CREDIT)
    assert set(credit.pending()) == {"anthropic_limit", "anthropic"}
    credit.note_success("anthropic")
    assert credit.pending() == {}


def test_the_limit_is_not_retried():
    assert shared._is_transient_error(LIMIT) is False


def test_the_limit_sentence():
    assert credit.sentence("anthropic_limit") == "クロードの利用額が上限に届きました。"
    assert credit.sentence("anthropic") == "クロードのクレジットが足りなくなりました。"


def test_the_limit_recording_exists_in_both_voices():
    """録音は `scripts/gen_credit_voices.py` が作る。SBV2 の声と、既定の声（ja-jp-commercial-3）。"""
    sounds = pathlib.Path(__file__).resolve().parents[1] / "src" / "familiar_agent" / "sounds"
    for wav in (
        sounds / "credit_anthropic_limit.wav",
        sounds / "voices" / "ja-jp-commercial-3" / "credit_anthropic_limit.wav",
    ):
        assert wav.exists() and wav.stat().st_size > 10_000, wav
        assert wav.read_bytes()[:4] == b"RIFF"


def test_the_workspace_limit_reply_is_recognised_too():
    """ワークスペースに決めた上限の言い方（「specified workspace API usage limits」・見直しの指摘・2026-12-21）も上限とする。"""
    ws = RuntimeError(
        "Error code: 400 - {'type': 'error', 'error': {'type': 'invalid_request_error', 'message': "
        "'You have reached your specified workspace API usage limits. You will regain access on "
        "2027-01-01 at 00:00 UTC.'}}"
    )
    assert credit.is_limit_reached(ws) is True
    assert credit.is_credit_exhausted(ws) is False


@pytest.mark.parametrize(
    "words",
    [
        "specified organization-level API usage limits",
        "specified monthly workspace API usage limits",
        "specified API usage limit",
        "specified organization's API usage limits",
        "API usage limits",
    ],
)
def test_other_wordings_of_the_limit_are_recognised(words):
    """言い回しの揺れ（ハイフンの語、2 語、単数）も上限とする（2 回目の見直しの指摘・2026-12-21）。"""
    assert credit.is_limit_reached(RuntimeError(f"400 You have reached your {words}.")) is True


def test_a_provider_without_a_limit_recording_is_told_by_its_credit_recording(db):
    """上限の録音が無い担い手（`LIMITED` の外）は、上限でも残高切れの印を立て、残高切れの録音で知らせる（黙らない）。"""
    assert "openai" not in credit.LIMITED
    assert credit.note_failure("openai", LIMIT) is True
    assert set(credit.pending()) == {"openai"}
