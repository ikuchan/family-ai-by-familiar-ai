"""REST 内省の起動（#2・順1＝骨格）。

設計は `直近の進め方と進捗` v0.14 が定める折衷型で、起動は T の純粋欠乏発火（日次）。
1パスは 読み込み → 蒸留 → open 棚卸し → Config 自己調整 で、圧縮系は量ベース。
**ここで作るのは起動条件と骨格だけ**で、パスの中身は後続で足す。

在/不在は `OccupancySensor`（YOLO・登録が要らない）で見る。`_occupancy()`
は PMM（顔の照合）と直近の発話しか見ないので使わない（#15 で判明した欠陥）。
**出-ay 段 5a（2026-10-10）から、REST の発火は人が居ても内省へ回す**（在/不在を見ない・本人の決定ウ）。
"""

from __future__ import annotations

import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from familiar_agent.core.drive_dynamics import DriveFiring
from familiar_agent.drive_register import AiDrivers
from familiar_agent.loop.paju_state import PajuState
from familiar_agent.loop.tonic import Tonic


@pytest.fixture(autouse=True)
def _no_layer_four():
    """層 4 は実装の docstring・`.env`・DB を読む。層 4 自身の試験は `test_rest_capabilities.py`。"""
    with patch(
        "familiar_agent.loop.rest.redefine_capabilities",
        new=AsyncMock(return_value="能力は見送った"),
    ):
        yield


@pytest.fixture(autouse=True)
def _no_experience_links():
    """経験繋がりは実 DB を読む。この段自身の試験は `test_rest_links.py`。"""
    from familiar_agent.loop.rest_links import Outcome

    with patch(
        "familiar_agent.loop.rest.link_experiences",
        new=AsyncMock(return_value=Outcome(0, 0, 0)),
    ):
        yield


@pytest.fixture(autouse=True)
def _no_season_layer():
    """季節の層は fetch と Jev と LLM を呼ぶ。季節の層自身の試験は `test_rest_season.py`。"""
    from familiar_agent.loop.rest_season import Outcome

    with patch(
        "familiar_agent.loop.rest.update_season",
        new=AsyncMock(return_value=Outcome(False, "今日はもう書いた")),
    ):
        yield


_REST = DriveFiring(seeking=False, rest=True, bond=False, safety=False)
_SEEKING = DriveFiring(seeking=True, rest=False, bond=False, safety=False)


def _ip():
    ip = MagicMock()
    ip.push_affect = MagicMock()
    return ip


def _sensor(*, occupied: bool):
    s = MagicMock()
    s.room_occupied = MagicMock(return_value=occupied)
    return s


def _run_until(firing, *, occupancy, predicate, timeout_ticks: int = 400):
    """発火を1回起こし、`predicate` が真になるまで待つ（T は 0.01 秒周期）。"""
    ip = _ip()
    rest_pass = AsyncMock(return_value="内省した")

    async def scenario():
        with (
            patch(
                "familiar_agent.loop.tonic.step_drives",
                new=AsyncMock(return_value=(firing, AiDrivers())),
            ),
            patch("familiar_agent.loop.tonic.run_rest_pass", new=rest_pass),
        ):
            agent = MagicMock()
            # 状態図を持つ装置（眠いを置いて、次の輪で眠る・環-aw 第 4 段）
            agent.paju_state = PajuState()
            t = Tonic(ip, agent=agent, period=0.01, occupancy=occupancy)
            t.start()
            for _ in range(timeout_ticks):
                if predicate(ip, rest_pass):
                    break
                await asyncio.sleep(0.005)
            await t.close()

    asyncio.run(scenario())
    return ip, rest_pass


def test_rest_starts_the_introspection_pass_when_nobody_is_present():
    """誰も居ないときの REST 発火は、自発ターンではなく内省パスへ入る。"""
    ip, rest_pass = _run_until(
        _REST,
        occupancy=_sensor(occupied=False),
        predicate=lambda ip, rp: rp.await_count > 0,
    )
    assert rest_pass.await_count == 1
    assert not ip.push_affect.called  # 人へ話しかける自発ターンにはしない


def test_rest_starts_the_introspection_pass_even_when_someone_is_present():
    """人が居ても REST は内省へ回す（出-ay 段 5a・2026-10-10 本人の決定ウ）。

    休みたい気持ちを人に話しかける場面は少ない。人が居るときに回すと、その日の要約が途中で切れうる
    （畳み込みは「まだ畳まれていない」をいまの時刻までで畳む）こと、約 2 分半ほかの情動が発火しないことを受け入れた。
    """
    ip, rest_pass = _run_until(
        _REST,
        occupancy=_sensor(occupied=True),
        predicate=lambda ip, rp: rp.await_count > 0,
    )
    assert rest_pass.await_count == 1
    assert not ip.push_affect.called


def test_rest_starts_the_introspection_pass_without_an_occupancy_sensor():
    """在席を見る仕組みが無い構成（カメラ無し）でも、REST は内省へ回す（段 5a）。"""
    ip, rest_pass = _run_until(
        _REST,
        occupancy=None,
        predicate=lambda ip, rp: rp.await_count > 0,
    )
    assert rest_pass.await_count == 1
    assert not ip.push_affect.called


def test_other_drives_are_unaffected_by_absence():
    """REST 以外は、誰も居なくても従来どおり QA へ積む（内省は REST の役目）。"""
    ip, rest_pass = _run_until(
        _SEEKING,
        occupancy=_sensor(occupied=False),
        predicate=lambda ip, rp: ip.push_affect.call_count > 0,
    )
    assert ip.push_affect.call_args.args[0] == "SEEKING"
    assert rest_pass.await_count == 0


def test_rest_pass_folds_the_day_and_records_what_it_did():
    """内省パスは層 1 の畳み込み（記-a-ろ-は）を呼び、何をしたかを O に残す。"""
    from unittest.mock import patch

    from familiar_agent.loop.rest import run_rest_pass
    from familiar_agent.loop.rest_fold import FoldResult

    agent = MagicMock()
    agent._oif.write = AsyncMock(return_value="obs1")
    agent._observation_perspective = MagicMock(return_value={})

    with patch(
        "familiar_agent.loop.rest.fold_since_last_rest",
        new=AsyncMock(
            return_value=FoldResult(materials=12, batches=1, written=3, folded=12, skipped=0)
        ),
    ) as fold:
        content = asyncio.run(run_rest_pass(agent))

    fold.assert_awaited_once()
    assert agent._oif.write.await_count == 1  # 書く口は OIF（記-u 段 3）
    assert "12 件を畳" in content and "3" in content
    assert agent._oif.write.call_args.args[0].direction == "内省"


def test_rest_pass_says_when_there_was_nothing_to_fold():
    from unittest.mock import patch

    from familiar_agent.loop.rest import run_rest_pass
    from familiar_agent.loop.rest_fold import FoldResult

    agent = MagicMock()
    agent._oif.write = AsyncMock(return_value="obs1")
    agent._observation_perspective = MagicMock(return_value={})
    with patch(
        "familiar_agent.loop.rest.fold_since_last_rest",
        new=AsyncMock(
            return_value=FoldResult(materials=0, batches=0, written=0, folded=0, skipped=0)
        ),
    ):
        content = asyncio.run(run_rest_pass(agent))
    assert "畳むものが無" in content


def test_a_failing_fold_does_not_break_the_pass():
    """畳み込みが落ちても内省パスは記録を残して終わる（次の晩に持ち越す）。"""
    from unittest.mock import patch

    from familiar_agent.loop.rest import run_rest_pass

    agent = MagicMock()
    agent._oif.write = AsyncMock(return_value="obs1")
    agent._observation_perspective = MagicMock(return_value={})
    with patch(
        "familiar_agent.loop.rest.fold_since_last_rest",
        new=AsyncMock(side_effect=RuntimeError("LLM が落ちた")),
    ):
        content = asyncio.run(run_rest_pass(agent))
    assert "畳めなかった" in content


def test_rest_pass_runs_layer_two_with_what_layer_one_wrote():
    """層 1 が書いた自己エピソードと関係のまとめを、そのまま層 2 の材料にする（記-a-へ）。"""
    from unittest.mock import patch

    from familiar_agent.loop.rest import run_rest_pass
    from familiar_agent.loop.rest_fold import FoldResult, Written
    from familiar_agent.loop.rest_self_image import Proposal

    agent = MagicMock()
    agent._oif.write = AsyncMock(return_value="obs1")
    agent._observation_perspective = MagicMock(return_value={})
    written = (
        Written("ep-1", "記憶", "今日は…"),
        Written("ps-1", "人物", "ももこは…"),
    )
    with (
        patch(
            "familiar_agent.loop.rest.fold_since_last_rest",
            new=AsyncMock(
                return_value=FoldResult(
                    materials=5, batches=1, written=2, folded=5, skipped=0, records=written
                )
            ),
        ),
        patch(
            "familiar_agent.loop.rest.update_self_image",
            new=AsyncMock(return_value=Proposal(image=MagicMock(), applied=True, changed=2)),
        ) as upd,
    ):
        content = asyncio.run(run_rest_pass(agent))
    materials = upd.await_args.args[1]
    assert [(m.obs_id, m.direction) for m in materials] == [
        ("ep-1", "記憶"),
        ("ps-1", "人物"),
    ]
    assert "自己像" in content and "2 行" in content


def test_rest_pass_runs_layer_three_after_layer_two_and_reports_it():
    from unittest.mock import patch

    from familiar_agent.loop.rest import run_rest_pass
    from familiar_agent.loop.rest_fold import FoldResult
    from familiar_agent.loop.rest_self_image import Proposal

    agent = MagicMock()
    agent._oif.write = AsyncMock(return_value="obs1")
    agent._observation_perspective = MagicMock(return_value={})
    order: list[str] = []
    with (
        patch(
            "familiar_agent.loop.rest.fold_since_last_rest",
            new=AsyncMock(side_effect=lambda a: (order.append("1"), FoldResult(0, 0, 0, 0, 0))[1]),
        ),
        patch(
            "familiar_agent.loop.rest.update_self_image",
            new=AsyncMock(
                side_effect=lambda a, m: (
                    order.append("2"),
                    Proposal(image=MagicMock(), applied=False, changed=0, reason="材料なし"),
                )[1]
            ),
        ),
        patch(
            "familiar_agent.loop.rest.adjust_settings",
            new=AsyncMock(side_effect=lambda a: (order.append("3"), 2)[1]),
        ),
    ):
        content = asyncio.run(run_rest_pass(agent))
    assert order == ["1", "2", "3"]
    assert "設定値を 2 件" in content


def test_rest_pass_runs_layer_four_last_and_tells_it_whether_the_self_image_changed():
    from unittest.mock import patch

    from familiar_agent.loop.rest import run_rest_pass
    from familiar_agent.loop.rest_fold import FoldResult
    from familiar_agent.loop.rest_self_image import Proposal

    agent = MagicMock()
    agent._oif.write = AsyncMock(return_value="obs1")
    agent._observation_perspective = MagicMock(return_value={})
    order: list[str] = []
    seen: dict = {}

    async def _four(a, *, self_image_changed):
        order.append("4")
        seen["self_image_changed"] = self_image_changed
        return "要約を作り直した"

    with (
        patch(
            "familiar_agent.loop.rest.fold_since_last_rest",
            new=AsyncMock(side_effect=lambda a: (order.append("1"), FoldResult(0, 0, 0, 0, 0))[1]),
        ),
        patch(
            "familiar_agent.loop.rest.update_self_image",
            new=AsyncMock(
                side_effect=lambda a, m: (
                    order.append("2"),
                    Proposal(image=MagicMock(), applied=True, changed=1),
                )[1]
            ),
        ),
        patch(
            "familiar_agent.loop.rest.adjust_settings",
            new=AsyncMock(side_effect=lambda a: (order.append("3"), 0)[1]),
        ),
        patch("familiar_agent.loop.rest.redefine_capabilities", new=_four),
    ):
        content = asyncio.run(run_rest_pass(agent))
    assert order == ["1", "2", "3", "4"]
    assert seen["self_image_changed"] is True
    assert "要約を作り直した" in content


def test_rest_pass_measures_and_decays_before_folding():
    """層 1 の順は 計測→減り→①（`出来事を畳む` §4・記-a-ろ-ろ）。一文は `内省` の記録に載る。"""
    from unittest.mock import patch

    from familiar_agent.loop.rest import run_rest_pass
    from familiar_agent.loop.rest_fold import FoldResult
    from familiar_agent.loop.rest_self_image import Proposal

    agent = MagicMock()
    agent._oif.write = AsyncMock(return_value="obs1")
    agent._observation_perspective = MagicMock(return_value={})
    order: list[str] = []
    with (
        patch(
            "familiar_agent.loop.rest.measure_and_decay",
            new=AsyncMock(
                side_effect=lambda a: (
                    order.append("計測"),
                    "使われる情報量 9 bit・Δ=1 で根づきを 2 件下げた",
                )[1]
            ),
        ),
        patch(
            "familiar_agent.loop.rest.fold_since_last_rest",
            new=AsyncMock(side_effect=lambda a: (order.append("1"), FoldResult(0, 0, 0, 0, 0))[1]),
        ),
        patch(
            "familiar_agent.loop.rest.update_self_image",
            new=AsyncMock(
                return_value=Proposal(
                    image=MagicMock(), applied=False, changed=0, reason="材料なし"
                )
            ),
        ),
        patch("familiar_agent.loop.rest.adjust_settings", new=AsyncMock(return_value=0)),
    ):
        content = asyncio.run(run_rest_pass(agent))
    assert order == ["計測", "1"]
    assert "Δ=1 で根づきを 2 件下げた" in content


def test_rest_pass_folds_the_core_after_the_decay_and_feeds_layer_two():
    """順は 計測→減り→核→①→層 2。核の産物（まとめ）も層 2 の材料に入る（記-a-ろ-に）。"""
    from unittest.mock import patch

    from familiar_agent.loop.rest import run_rest_pass
    from familiar_agent.loop.rest_core import CoreResult
    from familiar_agent.loop.rest_fold import FoldResult, Written
    from familiar_agent.loop.rest_self_image import Proposal

    agent = MagicMock()
    agent._oif.write = AsyncMock(return_value="obs1")
    agent._observation_perspective = MagicMock(return_value={})
    order: list[str] = []
    core = CoreResult(
        identical_groups=1,
        identical_folded=3,
        total_bits=9.0,
        excess_bits=1.0,
        bundles=1,
        written=1,
        folded=3,
        records=(Written("cs-1", "まとめ", "パパとよく話した。"),),
    )
    with (
        patch(
            "familiar_agent.loop.rest.measure_and_decay",
            new=AsyncMock(side_effect=lambda a: (order.append("計測"), "…")[1]),
        ),
        patch(
            "familiar_agent.loop.rest.fold_core",
            new=AsyncMock(side_effect=lambda a: (order.append("核"), core)[1]),
        ),
        patch(
            "familiar_agent.loop.rest.fold_since_last_rest",
            new=AsyncMock(
                side_effect=lambda a: (
                    order.append("1"),
                    FoldResult(1, 1, 1, 1, 0, (Written("ep-1", "記憶", "x"),)),
                )[1]
            ),
        ),
        patch(
            "familiar_agent.loop.rest.update_self_image",
            new=AsyncMock(
                side_effect=lambda a, m: (
                    order.append("2"),
                    Proposal(image=MagicMock(), applied=False, changed=0, reason="材料なし"),
                )[1]
            ),
        ) as upd,
        patch("familiar_agent.loop.rest.adjust_settings", new=AsyncMock(return_value=0)),
    ):
        content = asyncio.run(run_rest_pass(agent))
    assert order == ["計測", "核", "1", "2"]
    materials = upd.await_args.args[1]
    assert [(m.obs_id, m.direction) for m in materials] == [
        ("cs-1", "まとめ"),
        ("ep-1", "記憶"),
    ]
    assert "同じ記録 3 件" in content and "固めて 3 件" in content


# ── 季節の層（知-ac 段 3・2026-09-26・`設計方針_季節の層` v0.1） ───────────────


def _pass_with_season(season):
    """層 1 → 季節の層 → 層 2 の順を記録しながら 1 パス回す。"""
    from familiar_agent.loop.rest import run_rest_pass
    from familiar_agent.loop.rest_fold import FoldResult, Written
    from familiar_agent.loop.rest_self_image import Proposal

    agent = MagicMock()
    agent._oif.write = AsyncMock(return_value="obs1")
    agent._observation_perspective = MagicMock(return_value={})
    order: list[str] = []

    async def _season(a, records, **kw):
        order.append("季節")
        return await season(a, records)

    with (
        patch("familiar_agent.loop.rest.measure_and_decay", new=AsyncMock(return_value="…")),
        patch(
            "familiar_agent.loop.rest.fold_since_last_rest",
            new=AsyncMock(
                side_effect=lambda a: (
                    order.append("1"),
                    FoldResult(1, 1, 1, 1, 0, (Written("ep-1", "記憶", "運動会"),)),
                )[1]
            ),
        ),
        patch("familiar_agent.loop.rest.update_season", new=_season),
        patch(
            "familiar_agent.loop.rest.update_self_image",
            new=AsyncMock(
                side_effect=lambda a, m: (
                    order.append("2"),
                    Proposal(image=MagicMock(), applied=False, changed=0, reason="材料なし"),
                )[1]
            ),
        ),
        patch("familiar_agent.loop.rest.adjust_settings", new=AsyncMock(return_value=0)),
    ):
        content = asyncio.run(run_rest_pass(agent))
    return order, content


def test_the_season_layer_runs_between_layer_one_and_layer_two():
    from familiar_agent.loop.rest_season import Outcome

    seen: list = []

    async def season(a, records):
        seen.extend(r.obs_id for r in records)  # 層 1 がその晩に書いたものを材料に受ける
        return Outcome(True)

    order, content = _pass_with_season(season)
    assert order == ["1", "季節", "2"]
    assert "ep-1" in seen
    assert "季節とまわりを書いた" in content


def test_a_failing_season_layer_does_not_stop_layer_two():
    async def season(a, records):
        raise RuntimeError("検索が落ちた")

    order, content = _pass_with_season(season)
    assert order == ["1", "季節", "2"]
    assert "季節とまわりを書けなかった" in content


def _pass_with_links(links):
    from familiar_agent.loop.rest import run_rest_pass

    agent = MagicMock()
    agent._oif.write = AsyncMock(return_value="obs1")
    agent._observation_perspective = MagicMock(return_value={})
    with patch("familiar_agent.loop.rest.link_experiences", new=links):
        return agent, asyncio.run(run_rest_pass(agent))


def test_rest_pass_reports_the_experience_links():
    """経験繋がり（出-bq）：書いた・入れ替えた・外した本数を内省の記録に載せる。"""
    from familiar_agent.loop.rest_links import Outcome

    links = AsyncMock(return_value=Outcome(2, 1, 1))
    _, content = _pass_with_links(links)
    links.assert_awaited_once()
    assert "経験繋がりを 2 本書き、1 本入れ替え、1 本外した" in content


def test_rest_pass_says_when_there_was_no_jump():
    from familiar_agent.loop.rest_links import Outcome

    _, content = _pass_with_links(AsyncMock(return_value=Outcome(0, 0, 0)))
    assert "経験繋がりは張るものが無かった" in content


def test_a_failing_experience_link_does_not_break_the_pass():
    agent, content = _pass_with_links(AsyncMock(side_effect=RuntimeError("DB が落ちた")))
    assert "経験繋がりを張れなかった" in content
    assert agent._oif.write.await_count == 1  # 内省の記録は残る


def test_the_closing_line_does_not_show_a_source_the_model_wrote(caplog):
    """季節の層を書かなかった理由は、記録（内省）には残し、ログには印で出す（出-eo 第 37 段の見直し）。"""
    from familiar_agent.loop.rest import run_rest_pass
    from familiar_agent.loop.rest_season import Outcome

    agent = MagicMock()
    agent._oif.write = AsyncMock(return_value="obs1")
    agent._observation_perspective = MagicMock(return_value={})
    why = "家の話題の出典「ひみつの言葉」が今夜の出来事に無い"
    with (
        patch("familiar_agent.loop.rest.fold_since_last_rest", new=AsyncMock(side_effect=OSError)),
        patch(
            "familiar_agent.loop.rest.update_season",
            new=AsyncMock(return_value=Outcome(False, why)),
        ),
        caplog.at_level(logging.INFO, logger="familiar_agent.loop.rest"),
    ):
        content = asyncio.run(run_rest_pass(agent))
    [line] = [r.getMessage() for r in caplog.records if "内省パス" in r.getMessage()]
    assert why in content and "季節とまわりは書かなかった" in line and "ひみつ" not in line
