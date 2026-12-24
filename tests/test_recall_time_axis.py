"""時間軸（基準時刻からの隔たり）。

軸が表すのは「新しいこと」ではなく**基準時刻からの隔たり**である。既定では基準が
「いま」なので結果として新しさになるが、それは特別な場合にすぎない。調停（軽量LLM）が
人の言葉から**基準時刻と幅**を読み取り、想起の出発点を毎回動かせるようにする。

- 「去年の夏の話なんだけど」→ 基準＝去年の8月あたり、幅＝数十日
- 何も手がかりが無ければ基準＝いま、幅＝既定（3日）

**幅はそのまま半減期**にする（案A）。幅の内側は $t \\ge 0.5$、幅の2倍で $t \\approx 0.25$。
換算の係数を新たに置かずに済む。

一次絞りは幅の指定の有無にかかわらず**作られた日（`timestamp`）**で基準の前後から取る
（2026-09-14・記-a-ろ-い。以前は `last_recalled_at` も鍵にしていた）。
書かれた時刻（その頃の出来事）と使った時刻（その頃に思い出していたこと）は別の手がかりで、
時期を指定されたときはどちらも要る。
"""

from __future__ import annotations

import inspect

from familiar_agent.store.observations import ObservationStore
from familiar_agent.time_decay import DecayState


def _state(origin: float, half_life_seconds: float = 3 * 86400.0) -> DecayState:
    return DecayState(origin_epoch=origin, half_life_seconds=half_life_seconds, floor=0.001)


def test_distance_is_symmetric_around_the_reference():
    # 現行は max(0, now - origin) と負を切り捨てており、基準が過去へ動くと
    # それ以降の記録が全部 t=1 になる。基準からの隔たりは絶対値で測る。
    ref = 1_000_000.0
    before = _state(ref - 86400.0).score(ref)
    after = _state(ref + 86400.0).score(ref)
    assert abs(before - after) < 1e-9
    assert before < 1.0  # 1日離れていれば 1 より小さい


def test_the_reference_itself_scores_one():
    ref = 1_000_000.0
    assert _state(ref).score(ref) == 1.0


def test_span_is_the_half_life():
    # 案A：幅をそのまま半減期にする。幅ちょうど離れたら 0.5。
    span = 30 * 86400.0
    ref = 1_000_000.0
    assert abs(_state(ref - span, half_life_seconds=span).score(ref) - 0.5) < 1e-6


def test_time_axis_orders_by_creation_time_only():
    """時間軸の一次想起は**作られた日**（`o.timestamp`）だけで並べる（記-a-ろ-い・2026-09-14）。

    以前は `COALESCE(s.last_recalled_at, o.timestamp)` で「古いが最近使った記憶」を候補に
    入れていた（強化B）。時刻の役割を分けた——作られた日は「いつ起きたか」で採点の $t$・
    一次想起・時期指定に、思い出した時（`last_recalled_at`）は関連想起の並びにだけ使う。
    """
    src = inspect.getsource(ObservationStore.by_time)
    assert "COALESCE(s.last_recalled_at, o.timestamp)" not in src
    assert "s.last_recalled_at" not in src.split('"""')[2]  # 本文（docstring の外）で参照しない


def test_time_axis_scans_both_sides_of_the_reference():
    # 基準が過去へ動くと、その前後どちらも近い。片側だけでは取りこぼす。
    src = inspect.getsource(ObservationStore.by_time)
    assert "<=" in src and ">" in src
    assert "DESC" in src and "ASC" in src


def test_time_axis_with_a_span_also_uses_creation_time_only():
    # 時期の指定（「去年の夏の話」）も作られた日で「その頃」を集める。
    src = inspect.getsource(ObservationStore.by_time)
    assert "o.timestamp" in src
    assert "span" not in inspect.signature(ObservationStore.by_time).parameters  # 鍵は 1 つ


def test_time_axis_skips_dead_records_and_keeps_the_perspective_scope():
    src = inspect.getsource(ObservationStore.by_time)
    # 畳む印は関係にある（段 2）。述語は `not_hidden` が1箇所で組む。
    assert "not_hidden(" in src and "{live}" in src
    assert "s.person_id {self._ctx.is_face()}" in src


def test_the_half_life_cannot_be_extended_by_use():
    """強化A（想起回数で実効半減期を伸ばす）の入口がもう無い。

    `課題5` F節が廃止と確定させ（重要さは根づきの n が担い、t は純粋な時間減衰）、
    043 で `recall_count` を列ごと落とした。かつて効いていた頃は想起回数が 20 なら
    半減期が 3×2^20 日＝8600年になり、**何度も想起された古い記録が永久に t=1** だった
    （実機で 47日前の挨拶が t=1.000 で上位を占め、5秒前の自分の発話を押し出した）。

    伸ばす手立てが無いことは、採点の正本が回数を受け取らないことで固定する。
    残る t は純粋な時間減衰なので、47日前は半減期3日でほぼ 0 になる。
    """
    import datetime as dt
    import inspect

    from familiar_agent.tools.memory import _score_breakdown

    # 回数を受け取る口が無い（引数に戻すと、また半減期を伸ばせてしまう）
    assert "recall_count" not in inspect.signature(_score_breakdown).parameters

    ref = dt.datetime(2026, 7, 27, tzinfo=dt.timezone.utc)
    old_ts = ref - dt.timedelta(days=47)
    parts = _score_breakdown(
        0.5,
        old_ts,
        None,
        1.0,
        0,
        half_life_days=3.0,
        floor=0.001,
        reference_epoch=ref.timestamp(),
    )
    assert parts.t < 0.01  # 47日前は半減期3日でほぼ 0
