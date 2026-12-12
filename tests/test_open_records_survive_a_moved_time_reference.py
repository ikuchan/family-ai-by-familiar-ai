"""調停が想起の時期を過去へ移しても、いまの求めの開いた記録は W の席を取る（出-es・記録は本物の DB に書く）。

開いた記録（いまの求めの言葉と生きている版）は `_seat_open_records` が先に席を取るが、候補に無いものは席を取れない。
新しさの軸は基準時刻の近くを集めるので、基準を過去へ移すと、書いたばかりの版は言葉が似ていない限り候補から外れ、
調べた結果ごと W から落ちていた（`設計方針_守るべき振る舞いの検証` §4.8 第 8 段で残した 1 件）。
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import numpy as np

from familiar_agent.tools import memory as M


def _unit(seed: int) -> list[float]:
    v = np.random.default_rng(seed).standard_normal(1024)
    return (v / np.linalg.norm(v)).tolist()


def test_an_open_record_keeps_its_seat_when_the_time_reference_moves_to_the_past():
    with patch.object(M._EmbeddingModel, "pre_warm"):
        mem = M.ObservationMemory()
    # Ruri の頭は休ませる（Ruri が無いときの動き）。試験の DB は記録が少なく、Ruri の軸（50 件）が全部を拾ってしまう。
    # 家の DB では、言葉の似ていない版は Ruri の軸の上位にも入らない。
    mem._ruri = None
    tag = uuid.uuid4().hex
    seed = int(tag[:8], 16)
    q = _unit(seed)
    long_ago = datetime.now(timezone.utc) - timedelta(days=400)
    for i in range(4):  # 問いに似た昔の記録（基準時刻の近く）
        with patch.object(M._EmbeddingModel, "encode_document", return_value=[q]):
            mem.save_with_id(f"昔の旅の話 {tag} {i}", at=long_ago + timedelta(minutes=i))
    with patch.object(M._EmbeddingModel, "encode_document", return_value=[_unit(seed + 1)]):
        ask_id, _ = mem.save_with_id(f"いまの言葉 {uuid.uuid4().hex}", direction="発話")
        seen_id, _ = mem.save_with_id(f"見えたもの {uuid.uuid4().hex}", direction="見た")
        # いまの求めの版（向き「求め」・親はいまの言葉。言葉は問いに似ていない）
        open_id, _ = mem.save_with_id(
            f"調べた結果 {uuid.uuid4().hex}", direction="求め", parent_id=ask_id
        )
    assert open_id and ask_id and seen_id
    with (
        # 一次絞りを狭め、昔の記録で候補を埋める
        patch.dict("os.environ", {"RECALL_PRIMARY_N": "3"}),
        patch.object(M._EmbeddingModel, "encode_query", return_value=[q]),
    ):
        got = mem.recall(
            f"昔の旅 {tag}",
            n=3,
            min_score=0.0,
            time_ref=long_ago.timestamp(),
            open_ids=[ask_id, open_id, seen_id],
        )
    ids = [r.get("memory_id") for r in got]
    assert open_id in ids
    # 足すのは版だけ。言葉と見た印まで足すと、頼まれた頃（400 日前）の記録の席を開いた記録が埋める（見直しの指摘）。
    assert ask_id not in ids and seen_id not in ids
    assert len(ids) == 3
