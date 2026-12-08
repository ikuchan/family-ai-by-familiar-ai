"""夜のまとめ（日次の畳み込み）の書き手に、話した人を渡す（12/06 本人の決定ア）。

12/06 08:08 に「試合の結果を教えて」と聞かれ、声では誰か分からなかった（`actor` は 048 によりパジュ自身の印）。
前の晩 22:08 に同じ試合のことで呼んだのは子A。それでも 12:15 の人ごとのまとめは、このやりとりをパパの欄に書いた。
書き手に渡す材料の行は時刻・向き・中身だけで、誰が話したかが無く、書き手が推し量っていた。今朝の材料で試すと、
今の形では 2 回ともパパの欄に入り、話した人を付けて「分からない話はどの人の欄にも書かない」を足すと 3 回とも
入らず、日記にだけ残った。
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

from familiar_agent.io.oif import MI
from familiar_agent.loop import rest_fold
from familiar_agent.person_memory_manager import AGENT_SELF_ID

_T0 = datetime(2026, 12, 5, 23, 0, tzinfo=timezone.utc)


def _mi(i: int, content: str, direction: str = "発話") -> MI:
    return MI(
        id=f"o{i}",
        obs_id=f"o{i}",
        content=content,
        timestamp=_T0 + timedelta(minutes=i),
        direction=direction,
    )


ROWS = [
    _mi(1, "パジュ試合の結果を教えて"),
    _mi(2, "自分が答えた：0対3で負けました。"),
    _mi(3, "パジュー、今日はなに"),
    _mi(4, "ももこが話している", direction="聞こえた"),
    _mi(5, "窓を見た。", direction="観察"),
    _mi(6, "おはよう"),
]
SPEAKERS = {"o1": AGENT_SELF_ID, "o3": "パパ、いちろう", "o4": "さぶろう"}


def _prompt(speakers: dict) -> str:
    backend = AsyncMock()
    backend.complete = AsyncMock(return_value='{"episode": "今日は話した。", "persons": {}}')
    batch = rest_fold.Batch(day="2026-12-06", rows=list(ROWS), speakers=speakers)
    asyncio.run(rest_fold.ask_summaries(backend, batch, family_names=("パパ", "さぶろう")))
    return backend.complete.call_args.args[0]


def _line(prompt: str, body: str) -> str:
    return next(ln for ln in prompt.splitlines() if ln.endswith(body))


def test_each_spoken_line_says_who_spoke():
    p = _prompt(SPEAKERS)
    assert "（話した人：パパ） パジュー、今日はなに" in _line(p, "パジュー、今日はなに")
    assert "（話した人：さぶろう） ももこが話している" in _line(p, "ももこが話している")


def test_an_unresolved_speaker_is_said_to_be_unknown_not_paju():
    """**反証の側**：話者が分からない発話（印はパジュ自身・面が無い）は「分からない」と書き、パジュの言葉にしない。"""
    p = _prompt(SPEAKERS)
    assert "（話した人：分からない） パジュ試合の結果を教えて" in _line(
        p, "パジュ試合の結果を教えて"
    )
    assert "（話した人：分からない） おはよう" in _line(p, "おはよう")


def test_pajus_own_lines_and_other_kinds_carry_no_speaker():
    p = _prompt(SPEAKERS)
    assert "話した人" not in _line(p, "自分が答えた：0対3で負けました。")
    assert "話した人" not in _line(p, "窓を見た。")


def test_a_speaker_outside_the_family_is_not_named():
    """**反証の側**（見直しの指摘）：家族でない人の名前を出すと、書き手がその欄を作り、検査でその回ごと書かなくなる。"""
    p = _prompt({**SPEAKERS, "o6": "おきゃくさん"})
    assert "（話した人：家族でない人） おはよう" in _line(p, "おはよう")


def test_pajus_own_words_keep_the_prefix_the_fold_reads():
    """パジュ自身の言葉は頭の「自分が答えた：」で見分ける。書く側（event_loop の `_finish`）が変われば、ここで気づく。"""
    import inspect

    from familiar_agent.loop import event_loop

    assert 'f"{rest_fold._OWN_WORDS}{text}"' in inspect.getsource(event_loop) or (
        'f"自分が答えた：{text}"' in inspect.getsource(event_loop)
    )
    assert rest_fold._OWN_WORDS == "自分が答えた："


def test_a_failed_lookup_does_not_stop_the_night():
    """**反証の側**（見直しの指摘）：話した人が読めなくても、その晩のまとめは止めず、分からないとして頼む。"""
    rows = [_mi(1, "パジュー、今日はなに")]
    agent = MagicMock()
    agent.config.memory.distill_min_a0 = 0.0
    agent._oif.fold_materials = MagicMock(
        side_effect=lambda directions, *, before: [] if directions == ("聞こえた",) else rows
    )
    agent._oif.actors = MagicMock(side_effect=RuntimeError("DB"))
    agent._oif.supersede = MagicMock(return_value=True)
    agent._oif.write = AsyncMock(return_value="ep-1")
    agent._evaluator.emotion_for_turn = AsyncMock(side_effect=Exception("未測定"))
    agent._observation_perspective = MagicMock(return_value={})
    asked: list[dict] = []

    async def _ask(backend, batch, *, family_names):
        asked.append(dict(batch.speakers))
        return rest_fold.Summaries(episode="今日は話した。", persons={})

    with (
        patch("familiar_agent.loop.rest_fold.ask_summaries", new=_ask),
        patch("familiar_agent.loop.rest_fold.family_names_of", return_value=("パパ",)),
    ):
        result = asyncio.run(rest_fold.fold_since_last_rest(agent))
    assert asked == [{}] and result.written == 1


def test_unknown_talk_goes_to_no_ones_column():
    """分からない人とのやりとりは、どの人の欄にも書かず、日記にだけ書く（本人の決定ア）。"""
    p = _prompt({})
    assert "どの人の欄にも書かない" in p and "推し量" in p


def test_a_name_in_pajus_own_lines_is_not_taken_as_the_speaker():
    """12/06：08:08 の分からない人とのやりとり（負けを伝えて悔しそうだった）を、直したあとも 7 回中 3 回パパの欄に書いた。
    同じ朝の独白と会話のまとめが、パパに呼びかけていたため。名前がそこにあっても話した人の証拠にしないと言う（記-ai）。"""
    p = _prompt({})
    assert "そのときの相手の様子" in p
    assert "独白" in p and "話した人の証拠にはならない" in p


def test_the_fold_reads_who_spoke_for_the_batch():
    rows = [_mi(1, "パジュー、今日はなに"), _mi(5, "窓を見た。", direction="観察")]
    agent = MagicMock()
    agent.config.memory.distill_min_a0 = 0.0
    agent._oif.fold_materials = MagicMock(
        side_effect=lambda directions, *, before: [] if directions == ("聞こえた",) else rows
    )
    agent._oif.actors = MagicMock(return_value={"o1": "パパ"})
    agent._oif.supersede = MagicMock(return_value=True)
    agent._oif.write = AsyncMock(return_value="ep-1")
    agent._evaluator.emotion_for_turn = AsyncMock(side_effect=Exception("未測定"))
    agent._observation_perspective = MagicMock(return_value={})
    seen: list[dict] = []

    async def _ask(backend, batch, *, family_names):
        seen.append(dict(batch.speakers))
        return rest_fold.Summaries(episode="今日は話した。", persons={})

    with (
        patch("familiar_agent.loop.rest_fold.ask_summaries", new=_ask),
        patch("familiar_agent.loop.rest_fold.family_names_of", return_value=("パパ",)),
    ):
        asyncio.run(rest_fold.fold_since_last_rest(agent))
    assert seen == [{"o1": "パパ"}]
    assert set(agent._oif.actors.call_args.args[0]) == {"o1"}  # 発話・聞こえたの行だけ引く
