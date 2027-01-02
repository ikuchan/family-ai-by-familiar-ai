"""箱の試しは、家のパジュと同じ回数の枠を使わない（環-bx・2027-01-02）。

箱の試し 13 本が、家と同じ鍵で声を 66 回作り、1 日 100 回の枠が尽きて、家のパジュが黙った。箱には家の鍵を渡さず、声は無音の写しにする。
本物は `--real-voice 回数` のときだけ、試験用の鍵で、1 日 5 回まで。
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import time
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

BOX = Path(__file__).resolve().parents[1] / ".claude/skills/verify-paju"
ENV = """PLATFORM=anthropic
API_KEY="main"
UTILITY_API_KEY=home-gemini
GEMINI_TTS_API_KEY=home-voice
GEMINI_TTS_TEST_API_KEY='test-voice'
API_FOOTBALL_KEY=home-football
SPOTIFY_CLIENT_ID=home-spotify
JEV_API_KEY=jev
"""


@pytest.fixture
def box(tmp_path):
    """写しの箱。docker と bwrap は偽物で、bwrap は渡された環境と引数を書き出す。"""
    here = tmp_path / "repo/.claude/skills/verify-paju"
    shutil.copytree(BOX, here)
    (tmp_path / "repo/.env").write_text(ENV)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in (("docker", "exit 0"), ("bwrap", 'env; echo "ARGS $*"')):
        (bin_dir / name).write_text(f"#!/bin/sh\n{body}\n")
        (bin_dir / name).chmod(0o755)
    (tmp_path / "s.txt").write_text("! 1\n")

    def run(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["bash", str(here / "sandbox.sh"), *args, str(tmp_path / "s.txt"), str(tmp_path / "o")],
            env={"PATH": f"{bin_dir}:{os.environ['PATH']}", "HOME": str(tmp_path)},
            capture_output=True,
            text=True,
            timeout=30,
        )

    return run


def test_no_key_of_the_home_quota_enters_the_box(box):
    got = box()
    assert got.returncode == 0 and "API_KEY=main" in got.stdout
    assert "home-" not in got.stdout and "test-voice" not in got.stdout
    assert "REAL_VOICE=0" in got.stdout


def test_a_real_voice_uses_only_the_test_key(box):
    got = box("--real-voice", "2")
    assert got.returncode == 0 and "REAL_VOICE=2" in got.stdout
    assert "GEMINI_TTS_API_KEY=test-voice" in got.stdout and "home-" not in got.stdout


def test_a_sixth_real_voice_in_a_day_is_refused(box):
    assert box("--real-voice", "3").returncode == 0
    refused = box("--real-voice", "3")
    assert refused.returncode != 0 and "ARGS" not in refused.stdout
    assert "残り 2 回" in refused.stderr
    assert box("--real-voice", "2").returncode == 0
    assert box("--real-voice", "1").returncode != 0
    assert box().returncode == 0  # 無音の箱は、いつでも流せる


@pytest.mark.parametrize("wrong", ["-1", "x", "", "6"])
def test_a_wrong_count_is_refused(box, wrong):
    assert box("--real-voice", wrong).returncode != 0


@pytest.fixture
def quota(monkeypatch):
    from google import genai

    from familiar_agent.backends.gemini_decision import GeminiDecisionClient

    calls: list[str] = []

    class Real:
        """本物と同じく、捨てられると接続が閉じ、閉じたあとの逐次の呼び出しは例外になる（google-genai 1.64.0）。"""

        def __init__(self, **_kw):
            self._open = opened = [True]
            self.models = SimpleNamespace(generate_content_stream=self._make(opened))

        def __del__(self):
            self._open[0] = False

        @staticmethod
        def _make(opened):
            def stream(*, model, contents, config=None):
                if not opened[0]:
                    raise RuntimeError("client has been closed")
                calls.append(contents)
                blob = SimpleNamespace(data=b"\x01\x02" * 2400, mime_type="audio/L16;rate=24000")
                part = SimpleNamespace(inline_data=blob)
                yield SimpleNamespace(
                    candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))]
                )

            return stream

    monkeypatch.setattr(genai, "Client", Real)
    monkeypatch.setattr(GeminiDecisionClient, "available", GeminiDecisionClient.available)
    spec = importlib.util.spec_from_file_location("box_quota", BOX / "quota.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, calls


def _say(text: str) -> bytes:
    """本物の部品（`TTSTool` と同じ口）で合成する。"""
    from familiar_agent.tools import tts

    tts._gemini_clients.clear()
    try:
        cfg = SimpleNamespace(gemini_api_key="k", gemini_model="m")
        return tts.gemini_wav(cfg, text, "v")
    finally:
        tts._gemini_clients.clear()


def test_the_voice_is_silence_of_about_the_same_length(quota):
    module, calls = quota
    module.install()
    wav = _say("きょうは晴れです。")
    seconds = (len(wav) - 44) / 2 / 24000
    assert calls == [] and 1.0 < seconds < 2.0 and not any(wav[44:])


def test_only_the_given_number_of_real_voices_is_made_and_kept(quota, tmp_path):
    module, calls = quota
    module.install(1, tmp_path)
    assert any(_say("いち")[44:]) and not any(_say("に")[44:])
    assert calls == ["いち"]
    kept = list(tmp_path.glob("voice_*.wav"))  # 聞けるように残す
    assert len(kept) == 1 and any(kept[0].read_bytes()[44:])


def test_the_stand_in_player_takes_as_long_as_the_voice(tmp_path):
    player = str(BOX / "bin/pw-play")
    half = bytes(24000)  # 0.5 秒
    with wave.open(str(tmp_path / "a.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(half)
    for args in (["--raw", "--rate=24000", "-"], ["--volume=1", str(tmp_path / "a.wav")]):
        began = time.monotonic()
        assert subprocess.run([player, *args], input=half, timeout=20).returncode == 0
        assert 0.5 <= time.monotonic() - began < 5.0


def test_the_box_finds_the_stand_in_player_first(box):
    line = next(x for x in box().stdout.splitlines() if x.startswith("PATH="))
    assert line.split("=", 1)[1].split(":")[0].endswith("verify-paju/bin")


def test_the_gemini_judge_is_closed(quota):
    from familiar_agent.backends.gemini_decision import GeminiDecisionClient

    module, _ = quota
    module.install()
    assert GeminiDecisionClient(api_key="k").available is False


def test_the_box_closes_the_mouth_before_building_paju():
    text = (BOX / "drive.py").read_text(encoding="utf-8")
    assert 0 < text.index("quota.install(") < text.index("EmbodiedAgent(config)")
