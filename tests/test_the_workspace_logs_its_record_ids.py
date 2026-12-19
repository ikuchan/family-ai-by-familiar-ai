"""記-an：W に載せた記録の番号をログに 1 行残す（2026-12-19 本人「すすめて」・`設計方針_想起を測る評価` §8）。

本人が付けた 12 件で測ると、いまの想起は 12 件中 11 件で正解を W に入れていた。家で思い出せなかった場面で、正解が W に載って
いたのに主LLM が使わなかったのか、載っていなかったのかを、あとからログで分けるため。出すのは番号だけで、家族の言葉は出さない。
"""

from __future__ import annotations

import logging
from datetime import datetime
from unittest.mock import MagicMock

from familiar_agent.io.oif import MI, Recalled
from familiar_agent.loop import workspace
from familiar_agent.loop.request import Request


def _r(obs_id: str, content: str) -> Recalled:
    return Recalled(
        mi=MI(
            id=obs_id,
            obs_id=obs_id,
            content=content,
            timestamp=datetime(2026, 12, 18, 20, 0),
            direction="発話",
        ),
        fit=0.5,
        groundedness=1.0,
        confidence=0.8,
    )


def test_only_the_w_sent_to_the_main_llm_logs_its_ids_split_by_frame(caplog):
    """主LLM に渡す W を組むときだけ、思い出した列と直近の枠に分けて番号を出す。**反証の側**：書き手に渡す W、下組み、
    `compose` を呼ぶだけでは出さない（1 回の反復に何行も出て、どれが主LLM に見せた W か分からなくなる）。直近の枠に載せて列から
    外した記録も、直近の側に出す（主LLM には見えているので、W に無かったと読み違えない）。記録の言葉は出さない。"""
    oif = MagicMock()
    oif.actors.return_value = {}
    caplog.set_level(logging.INFO, logger="familiar_agent.loop.workspace")
    workspace.compose(oif, [_r("aaa-1", "架空の言葉その一")], Request())
    ws = workspace.Workspace.__new__(workspace.Workspace)
    seen: dict = {}

    def fake_render(self, n, **kw):
        seen.update(kw)
        return ""

    import types

    ws.render = types.MethodType(fake_render, ws)
    ws.n_main = 7
    ws.sent_to_main()
    assert seen.get("log_as") == "主LLM"
    seen.clear()
    _ = ws.for_main
    assert not seen.get("log_as")
    assert not [r for r in caplog.records if "W の記録" in r.getMessage()]


def test_the_line_splits_recalled_and_recent_ids(caplog):
    """行は、思い出した列と直近の枠（主LLM に見えるやりとり）に分けて番号を出す。直近の枠の記録（q1）は直近の側に出る。"""
    from tests.test_jev_gets_a_measured_state import _ws

    ws = _ws([_r("m-9", "架空の言葉その九")])
    caplog.set_level(logging.INFO, logger="familiar_agent.loop.workspace")
    ws.sent_to_main()
    lines = [r.getMessage() for r in caplog.records if "W の記録" in r.getMessage()]
    assert len(lines) == 1
    assert lines[0].startswith("W の記録（主LLM）：思い出した ")
    recalled, recent = lines[0].split("｜")
    assert "m-9" in recalled and "q1" in recent and "q1" not in recalled
    assert "架空の言葉" not in lines[0]


def test_the_w_sent_to_the_writer_logs_its_ids_too(caplog):
    """書き手（軽量LLM）に渡す W も、組むときに番号を 1 行出す（2026-12-19・相談役の指摘）。「覚えてないの？」への返事が軽い
    書き手の道で閉じると、主LLM の行が出ず、W に正解があったかを分けられない。**反証の側**：`for_arbiter` を読むだけでは出さない。
    ループは書き手が文を書いた回だけ呼ぶ（`test_the_loop_logs_the_writer_w_only_when_the_writer_wrote`）。"""
    from tests.test_jev_gets_a_measured_state import _ws

    ws = _ws([_r("m-9", "架空の言葉その九")])
    caplog.set_level(logging.INFO, logger="familiar_agent.loop.workspace")
    _ = ws.for_arbiter
    assert not [r for r in caplog.records if "W の記録" in r.getMessage()]
    assert ws.sent_to_writer() == ws.for_arbiter
    lines = [r.getMessage() for r in caplog.records if "W の記録" in r.getMessage()]
    assert len(lines) == 1
    assert lines[0].startswith("W の記録（書き手）：思い出した ") and "m-9" in lines[0]
    assert "架空の言葉" not in lines[0]


def _decide_to(decision):
    """偽の調停が `decision` を返したとき、ループが書き手の W の番号を出したか（`sent_to_writer` を呼んだ回数）。"""
    import asyncio
    from unittest.mock import patch

    from tests._arbiter_fakes import ws_of
    from tests.test_deep_research import _ip

    ip = _ip()
    ws = ws_of(text="W")
    calls: list = []
    ws.sent_to_writer = lambda: calls.append(1) or "W"

    async def fake_decide(self, inp, on_decided=None):
        assert inp.workspace_ctx == "W"
        return decision

    with patch("familiar_agent.loop.arbiter.Arbiter.decide", new=fake_decide):
        asyncio.run(ip._decide(utterance="ねえ", ws=ws, present_ctx="", capped=False, round_=1))
    return len(calls)


def test_the_loop_logs_the_writer_w_only_when_the_writer_wrote():
    """書き手が文を書いた回（light で文あり）だけ、書き手の W の番号を出す（2026-12-19 見直しの指摘）。**反証の側**：主LLM へ
    回した回、文の無い light では出さない（書き手が見ていない W を「書き手に渡した」と読ませない）。"""
    from familiar_agent.loop.arbiter import Decision

    assert _decide_to(Decision(branch="light", text="うん")) == 1
    assert _decide_to(Decision(branch="full")) == 0
    assert _decide_to(Decision(branch="light", text="")) == 0
