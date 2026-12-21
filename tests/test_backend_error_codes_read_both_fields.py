"""担い手のエラーの番号は、`code` が文でも `status_code` を見て判定する（出-es 第 10 段の 4・2026-12-13）。

OpenAI 互換の SDK では、`code` に文（"rate_limit_exceeded" など）が入り、番号は `status_code` にある。前は
`code or status_code` で読んだので、`code` が文だと番号を見ず、文に印が無ければ一時的とも形の誤りとも分からなかった。
"""

from __future__ import annotations

import pytest

from familiar_agent.backends.shared import _is_invalid_argument, _is_transient_error


class _Err(Exception):
    def __init__(self, code: object, status_code: object) -> None:
        super().__init__("boom")
        self.code = code
        self.status_code = status_code


@pytest.mark.parametrize("status", [429, 502, 503])  # 502 は出-es 第 13 段
def test_a_transient_status_counts_even_when_code_is_text(status: int) -> None:
    assert _is_transient_error(_Err("some_text", status))


def test_a_bad_request_status_counts_even_when_code_is_text() -> None:
    assert _is_invalid_argument(_Err("some_text", 400))


def test_other_statuses_are_neither() -> None:
    e = _Err("some_text", 401)
    assert not _is_transient_error(e) and not _is_invalid_argument(e)
    # 504 は向こうが長く待って切ったあと。やり直すと待ちが数倍に延びるので、やり直さない（見直しの指摘）
    assert not _is_transient_error(_Err("some_text", 504))
    # 500 は送った文が長すぎるときにも返り、送り直しても同じ（見直しの指摘）
    assert not _is_transient_error(_Err("some_text", 500))


def test_an_unhashable_code_does_not_break_the_check() -> None:
    e = _Err({"type": "x"}, 429)
    assert _is_transient_error(e) and not _is_invalid_argument(e)
