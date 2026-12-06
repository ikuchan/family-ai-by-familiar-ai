"""声の特徴のモデル（ECAPA-TDNN）を、ほかのモデルと同じ錠の中で読み、重みを float32 にそろえる（出-dr の続き・2026-12-06）。

12/04 16:28 の起動で、ECAPA を読み終えた 1 秒後から「声の特徴を取り出せなかった」が 12/05 0:37 の起動し直しまで 873 回
続いた（例外は毎回「mixed dtype (CPU): expect parameter to have scalar type of Float」）。そのあいだ話した人はいつも分からない
だった。Hugging Face のモデルは 1 つずつ読む錠（`model_resource._HF_LOAD_LOCK`）の中で読むが、ECAPA（speechbrain）は錠の外で、
別のスレッドで bf16 のモデルを読んでいる最中（torch の既定の型が bf16）に読むと、重みが bf16 で作られうる。
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")

from familiar_agent.core import model_resource  # noqa: E402
from familiar_agent.recognition import voice  # noqa: E402


class _Fake(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(2, 2).to(torch.bfloat16)  # 既定の型が bf16 の最中に作られた重み


@pytest.fixture(autouse=True)
def _fresh():
    voice._MODEL = None
    yield
    voice._MODEL = None


def _load(held: list):
    def from_hparams(**_kw):
        held.append(model_resource._HF_LOAD_LOCK.locked())
        return _Fake()

    with patch(
        "speechbrain.inference.speaker.EncoderClassifier.from_hparams", side_effect=from_hparams
    ):
        return voice._get_model()


def test_the_voice_model_is_read_under_the_shared_lock():
    held: list = []
    _load(held)
    assert held == [True]


def test_the_weights_end_up_float32():
    """**反証の側**：bf16 で作られた重みでも、読み終えたら float32 にそろっている（落ちる形の 873 回を作らない）。"""
    model = _load([])
    assert {p.dtype for p in model.parameters()} == {torch.float32}
