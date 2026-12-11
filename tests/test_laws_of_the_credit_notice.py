"""クレジット切れの知らせが、設計文書の約束を守るか（出-eo 第 12 段・`設計方針_守るべき振る舞いの検証` §4）。

law は `設計方針_クレジット切れの知らせ` の §2〜§5 の文だけから起こす。境目ちょうどの扱い（文の大小を分けない・
立ても消しもしない場合・伝えたことにする場合）は、コードの動きを読んで先に文書へ書いた。

- 見分ける（§2）：表の返り方なら残高切れ、そうでなければ残高切れでない（両向き）。残高切れはやり直さない。
- 立つ・消える（§3）：担い手の口を流れる呼び出しの列を、偽の担い手と本物の Jev の口に流す。置き場は偽の DB で、
  書くのは変わったときだけ、再起動のあとも残る。
- 伝える（§4）：居る・居ない、切れる・戻る、黙っていて・明けた、録音がある・無い、の列を、本物の自律機構の輪と
  本物の dif と状態図に流す。音は偽の鳴らし口で受ける（家で音を出さない）。
- 録音（§5）：担い手ごとの読みと文。

破れたら Hypothesis が最短の列に縮める。
"""

from __future__ import annotations

import asyncio
import logging
import time
from unittest import mock
from unittest.mock import AsyncMock, MagicMock

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from familiar_agent.backends import shared
from familiar_agent.core import credit

LAWFUL = settings(
    max_examples=300,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)

#: 文書 §2 の表の返り方の文（「balance is insufficient」はコードの動きから文書に書いた）。
DOC_MARKERS = (
    "credits are depleted",
    "prepayment credits",
    "credit balance is too low",
    "insufficient_quota",
    "insufficient balance",
    "balance is insufficient",
)
#: 文書 §5 の読みの表。
DOC_READINGS = {
    "anthropic": "クロード",
    "gemini": "ジェミニ",
    "openai": "チャットジーピーティー",
    "glm": "ジーエルエム",
    "kimi": "キミ",
    "jev": "ジェブ",
}


class _Err(Exception):
    def __init__(self, text: str, **attrs) -> None:
        super().__init__(text)
        for k, v in attrs.items():
            setattr(self, k, v)


# ── 見分ける（§2）────────────────────────────────────────────────────────────

#: 表の文を作れる語と作れない語を混ぜる（隣り合って表の文になることもある。期待は文全体で見る）。
WORDS = st.sampled_from(
    [
        "Error",
        "RESOURCE_EXHAUSTED",
        "429",
        "503",
        "rate limit",
        "quota",
        "credit",
        "credits",
        "balance",
        "is",
        "too",
        "low",
        "insufficient",
        "UNAVAILABLE",
        "prepayment",
        "are",
        "depleted",
        "insufficient_quota",
    ]
)
CASE = st.sampled_from([str.lower, str.upper, str.title, lambda s: s])
TEXT = st.tuples(
    st.lists(WORDS, max_size=8), st.lists(st.sampled_from(DOC_MARKERS), max_size=1), CASE
)
CODE = st.sampled_from([None, 400, 402, 429, 503])
#: 例外の `code` は、番号のほか文のこともある（OpenAI 系は「rate_limit」などの文）。
EXC_CODE = st.sampled_from([None, 400, 402, 429, 503, "rate_limit", "insufficient_quota"])
FORM = st.sampled_from(["text", "int", "exc"])


@LAWFUL
@given(
    text=TEXT,
    code=CODE,
    form=FORM,
    at=st.integers(0, 8),
    exc_code=EXC_CODE,
    status=CODE,
)
def test_credit_is_recognised_both_ways_and_never_retried(
    text, code, form, at, exc_code, status
) -> None:
    words, marker, case = text
    words = list(words)
    words[min(at, len(words)) : min(at, len(words))] = marker
    msg = case(" ".join(words))
    if form == "int":
        if code is None:
            return
        err: object = code
        expected = code == 402
    elif form == "text":
        err = msg
        expected = any(m in msg.lower() for m in DOC_MARKERS)
    else:
        attrs = {k: v for k, v in (("code", exc_code), ("status_code", status)) if v is not None}
        err = _Err(msg, **attrs)
        # 例外の `code` か `status_code` のどちらかが 402 なら残高切れ（片方が別の値でも）。
        expected = 402 in attrs.values() or any(m in msg.lower() for m in DOC_MARKERS)
    got = credit.is_credit_exhausted(err)
    assert got is expected, (err, expected)
    if isinstance(err, BaseException) and expected:
        # 残高切れは一時的な失敗ではないので、やり直さない（RESOURCE_EXHAUSTED・429・503 を含んでいても）。
        assert shared._is_transient_error(err) is False


# ── 立つ・消える（§3）──────────────────────────────────────────────────────────

LLM_NAMES = ["gemini", "anthropic"]
CREDIT_ERR = "402 RESOURCE_EXHAUSTED Your prepayment credits are depleted"

#: 偽の担い手の口が、中で何をするか。
LLM_DO = st.sampled_from(
    ["raise_credit", "raise_other", "ok", "swallow_credit", "swallow_other", "cancel"]
)
LLM_OP = st.tuples(st.just("llm"), st.sampled_from(LLM_NAMES), LLM_DO)
#: Jev の返り：状態の番号と、返りの形が正しいか。None は送りが例外で終わったとき。
JEV_OP = st.tuples(
    st.just("jev"),
    st.sampled_from([200, 200, 402, 402, 400, 500, None]),
    st.booleans(),
)
RESTART = st.tuples(st.just("restart"))
ALERT_OPS = st.lists(st.one_of(LLM_OP, LLM_OP, JEV_OP, RESTART), min_size=5, max_size=40)


def _fake_backend(name: str):
    class Fake:
        credit_name = name

        @shared.watch_credit
        async def complete(self, do: str) -> str:
            if do == "raise_credit":
                raise _Err(CREDIT_ERR)
            if do == "raise_other":
                raise _Err("503 UNAVAILABLE", code=503)
            if do == "cancel":
                raise asyncio.CancelledError
            if do == "swallow_credit":
                credit.note_failure(self.credit_name, _Err(CREDIT_ERR))
                return ""
            if do == "swallow_other":
                credit.note_failure(self.credit_name, _Err("500 INTERNAL"))
                return ""
            return "はい"

    return Fake()


class _Store:
    """偽の DB（`agent_state` の 1 つの鍵）。読み書きの回数を数える。"""

    def __init__(self) -> None:
        self.value: object = None
        self.reads = 0
        self.writes = 0

    def read(self, key: str) -> object:
        assert key == credit.KEY
        self.reads += 1
        return dict(self.value) if isinstance(self.value, dict) else self.value

    def write(self, key: str, value: object) -> bool:
        assert key == credit.KEY
        self.writes += 1
        self.value = dict(value) if isinstance(value, dict) else value
        return True

    def clear(self, key: str) -> bool:
        assert key == credit.KEY
        self.writes += 1
        self.value = None
        return True


def _patched_store(store: _Store):
    return (
        mock.patch.object(credit.state_json, "read", store.read),
        mock.patch.object(credit.state_json, "write", store.write),
        mock.patch.object(credit.state_json, "clear", store.clear),
    )


@LAWFUL
@given(ops=ALERT_OPS)
def test_alerts_rise_and_fall_as_written(ops) -> None:
    from familiar_agent.backends.jev import JevClient

    store = _Store()
    backends = {n: _fake_backend(n) for n in LLM_NAMES}
    jev_reply: dict = {}

    async def post(url, headers, payload, timeout):
        if jev_reply["status"] is None:
            raise OSError("つながらない")
        body = {"answers": {"q": {"answer": True}}} if jev_reply["good"] else {"oops": 1}
        return jev_reply["status"], body

    jev = JevClient(api_key="k", post=post)
    first: dict[str, str] = {}  # 担い手 → 立ったときの時刻（立っているあいだ変わらない）
    p1, p2, p3 = _patched_store(store)
    credit.forget_cache()
    try:
        with (
            p1,
            p2,
            p3,
            mock.patch.object(credit.logger, "warning"),
            mock.patch.object(credit.logger, "info"),
        ):

            async def go() -> None:
                cold = True  # 写しを持っていない（始めと再起動のあと）
                for op in ops:
                    before = dict(first)
                    writes, reads = store.writes, store.reads
                    restarted = op[0] == "restart"
                    if restarted:
                        credit.forget_cache()
                        cold = True
                    elif op[0] == "llm":
                        _, name, do = op
                        try:
                            await backends[name].complete(do)
                        except (Exception, asyncio.CancelledError):
                            pass
                        if do in ("raise_credit", "swallow_credit"):
                            first.setdefault(name, "立つ")
                        elif do == "ok":
                            first.pop(name, None)
                        # raise_other・swallow_other・cancel は立ても消しもしない
                    else:
                        _, status, good = op
                        jev_reply.update(status=status, good=good)
                        with mock.patch("familiar_agent.backends.jev.logger"):
                            await jev.ask("s", {"q": {"type": "noul", "instructions": "?"}})
                        if status == 402:
                            first.setdefault("jev", "立つ")
                        elif status == 200 and good:
                            first.pop("jev", None)

                    now = credit.pending()
                    # 立っている担い手は、文書のとおりに立った・消えたものとちょうど同じ（両向き）。
                    assert set(now) == set(first), (op, now, first)
                    # 時刻は立ったときのまま（また切れても最初のまま）。
                    for name in first:
                        if first[name] == "立つ":
                            first[name] = now[name]
                        assert now[name] == first[name], (op, name)
                    # 置き場（DB）は写しと同じ。空なら鍵ごと消えている。
                    assert (store.value or {}) == now
                    # 書くのは変わったときだけ。
                    changed = set(before) != set(first)
                    assert (store.writes > writes) is changed, (op, before, first)
                    # 読むのは写しを持っていないときの 1 回だけ（呼び出しのたびには読まない）。
                    assert store.reads - reads == (1 if cold else 0), op
                    cold = False

            asyncio.run(go())
    finally:
        credit.forget_cache()


def test_every_mouth_of_every_provider_is_watched() -> None:
    """担い手の口（`stream_turn`・`complete`・`complete_with_image`）は、どれも `watch_credit` で包まれている。"""
    import importlib
    import inspect
    import pkgutil

    import familiar_agent.backends as pkg

    mouths = ("stream_turn", "complete", "complete_with_image")
    # 手で並べると、足した担い手が漏れる。口を持つ組を、担い手のモジュールから全部拾う。
    found: dict[str, str] = {}
    for mod in pkgutil.iter_modules(pkg.__path__):
        module = importlib.import_module(f"{pkg.__name__}.{mod.name}")
        for cls_name, cls in inspect.getmembers(module, inspect.isclass):
            if cls.__module__ != module.__name__ or not any(hasattr(cls, m) for m in mouths):
                continue
            if cls_name == "CLIBackend":
                # 文書 §3 の担い手に無い（コマンド行の道具を呼ぶ口で、残高切れの返り方が決まっていない）。
                assert not hasattr(cls, "credit_name")
                continue
            found[cls_name] = cls.credit_name
            for mouth in mouths:
                fn = getattr(cls, mouth, None)
                if fn is not None:
                    assert getattr(fn, "_watches_credit", False), f"{cls_name}.{mouth}"
    # 担い手の名前は、文書 §3 のとおり（同じ担い手が別の名前で持たれない）。
    assert found == {
        "AnthropicBackend": "anthropic",
        "GeminiBackend": "gemini",
        "OpenAICompatibleBackend": "openai",
        "GLMBackend": "glm",
        "KimiBackend": "kimi",
    }, found
    assert set(found.values()) | {"jev"} == set(DOC_READINGS)


# ── 録音（§5）────────────────────────────────────────────────────────────────


def test_the_readings_and_sentences_are_as_written() -> None:
    assert credit.READINGS == DOC_READINGS
    for name, reading in DOC_READINGS.items():
        assert credit.sentence(name) == f"{reading}のクレジットが足りなくなりました。"


# ── 伝える（§4）──────────────────────────────────────────────────────────────

TELL_NAMES = ["anthropic", "gemini", "jev"]
TELL_OP = st.one_of(
    st.tuples(
        st.sampled_from(["arrive", "leave", "hush", "unhush", "tick", "tick", "tick", "tick"])
    ),
    st.tuples(
        st.sampled_from(["fail", "fail", "recover", "rec_on", "rec_off"]),
        st.sampled_from(TELL_NAMES),
    ),
    #: 録音を鳴らした結果：鳴った、鳴らなかった、鳴らす口が例外を出した。
    st.tuples(st.just("play"), st.sampled_from(["ok", "ok", "false", "raise"])),
)
#: 下限を置かないと列は 17 操作ほどで終わり、輪が 3 回ほどしか回らず、「来て伝える → 出て行く → また来る」まで
#: 届かない（測ると、出て行ったあとに伝え直さないように壊したコードが捕まらなかった）。
TELL_OPS = st.lists(TELL_OP, min_size=30, max_size=70)
GAIN = 0.4


class _Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.warnings: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        if record.levelno == logging.WARNING:
            self.warnings.append(record.getMessage())


@LAWFUL
@given(ops=TELL_OPS)
def test_it_is_told_when_someone_comes_once_per_stay_and_after_the_silence(
    ops, tmp_path_factory
) -> None:
    from familiar_agent.io import dif
    from familiar_agent.loop.paju_state import PajuState
    from familiar_agent.loop.tonic import Tonic
    from familiar_agent.silence_state import SilenceRequest

    sounds = tmp_path_factory.mktemp("sounds")
    store = _Store()
    world = {"here": False, "hushed": False, "play": "ok"}

    async def play_wav(path, gain):
        if world["play"] == "raise":
            raise OSError("鳴らせない")
        return world["play"] == "ok"

    played = AsyncMock(side_effect=play_wav)
    cap = _Capture()
    dif_logger = logging.getLogger(dif.__name__)
    old_level = dif_logger.level
    dif_logger.setLevel(logging.DEBUG)
    dif_logger.addHandler(cap)
    p1, p2, p3 = _patched_store(store)
    credit.forget_cache()
    try:
        with (
            p1,
            p2,
            p3,
            mock.patch.object(dif, "_SOUNDS", sounds),
            mock.patch.object(dif, "_play_wav", played),
            mock.patch.object(credit.logger, "warning"),
            mock.patch.object(credit.logger, "info"),
        ):

            async def go() -> None:
                sm = PajuState()
                await sm.start()
                ip = MagicMock()
                ip._paju = lambda: sm
                agent = MagicMock()
                agent.config.tts_gain = GAIN
                t = Tonic(MagicMock(), agent=agent)
                t._someone_here = lambda: world["here"]  # type: ignore[method-assign]
                t._dif = dif.DIF(ip=ip)
                real_say = t._dif.say_credit
                said: list[tuple[str, object]] = []

                async def spy(name, *, gain):
                    got = await real_say(name, gain=gain)
                    said.append((name, got))
                    return got

                t._dif.say_credit = spy  # type: ignore[method-assign]
                told: set[str] = set()  # この居るあいだに伝えたことにした担い手
                for op in ops:
                    kind = op[0]
                    if kind == "arrive":
                        world["here"] = True
                    elif kind == "leave":
                        world["here"] = False
                    elif kind == "hush":
                        await sm.hush_with(
                            SilenceRequest(person="パパ", until=time.time() + 600, reason="")
                        )
                        world["hushed"] = True
                    elif kind == "unhush":
                        await sm.unhush()
                        world["hushed"] = False
                    elif kind == "fail":
                        credit.note_failure(op[1], 402)
                    elif kind == "recover":
                        credit.note_success(op[1])
                    elif kind == "rec_on":
                        (sounds / f"credit_{op[1]}.wav").write_bytes(b"RIFF")
                    elif kind == "play":
                        world["play"] = op[1]
                    elif kind == "rec_off":
                        (sounds / f"credit_{op[1]}.wav").unlink(missing_ok=True)
                    else:
                        pending = set(credit.pending())
                        said.clear()
                        played.reset_mock()
                        cap.warnings.clear()
                        await t._maybe_tell_credit()
                        tried = [n for n, _ in said]
                        assert len(tried) == len(set(tried)), (
                            said
                        )  # 1 つの輪で同じ担い手を 2 度言わない
                        if not world["here"]:
                            # 居ないあいだは伝えない。出て行ったら、次に来た人にまた伝える。
                            assert said == []
                            told.clear()
                            continue
                        # 戻ったもの（消えた知らせたい）は忘れる。また切れたら伝え直す。
                        told &= pending
                        # 居れば、立っていてまだ伝えていない担い手を、ちょうど伝えようとする（両向き）。
                        assert set(tried) == pending - told, (op, said, pending, told)
                        for name, got in said:
                            has_rec = (sounds / f"credit_{name}.wav").exists()
                            if not has_rec:
                                assert got is False  # 録音が無ければ鳴らさず、落とさない
                            elif world["hushed"]:
                                assert got is None  # 黙っていてのあいだは控える
                            else:
                                # 鳴らせたら真、鳴らせなかったら（例外でも）偽で、落とさない
                                assert got is (world["play"] == "ok")
                            if got is not None:
                                told.add(name)
                        wavs = [c.args for c in played.await_args_list]
                        expect = [
                            (sounds / f"credit_{n}.wav", GAIN)
                            for n, got in said
                            if got is not None and (sounds / f"credit_{n}.wav").exists()
                        ]
                        # 鳴らすのは、その担い手の録音を、倍率 TTS_GAIN で。
                        assert sorted(map(str, wavs)) == sorted(map(str, expect)), (wavs, expect)
                        missing = [
                            n
                            for n, got in said
                            if got is False
                            and (
                                not (sounds / f"credit_{n}.wav").exists()
                                or world["play"] == "raise"
                            )
                        ]
                        # 録音が無いとき、鳴らす口が例外を出したときは警告を残す。
                        assert len(cap.warnings) >= len(missing), (missing, cap.warnings)
                await sm.unhush()

            asyncio.run(go())
    finally:
        dif_logger.removeHandler(cap)
        dif_logger.setLevel(old_level)
        credit.forget_cache()
