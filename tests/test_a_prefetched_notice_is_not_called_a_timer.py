"""先回りして調べておいたことの知らせを、タイマーとアラームの知らせと呼ばない（出-em・2026-12-09）。

先回りの知らせ（`prefetch.KIND`）は機器の求めとして届き、書き手は機器の先導文（`_LEAD_DEVICE`）を読む。先導文が届く知らせを
「タイマー・アラーム・音楽」とだけ書いていたので、12/03 09:54 と 18:15 に、タイマーもアラームも無いのに試合結果の知らせを
「タイマーとアラームのお知らせです。」で始めた（書き手の道・「機器・機械で決めた：軽く知らせる」）。
並びに「調べておいたこと」を足し、中身から話し始めることを知らせの中身に書く（避ける語は名指ししない。
名指しすると言わせやすく、知らせの記録〔O〕にも残る）。書き手が書けず主LLM へ倒れても、中身は同じく届く。
タイマー・アラーム・音楽の知らせの言い方は変えない（種類の名前で始めてよい）。
"""

from __future__ import annotations

from familiar_agent.loop import prefetch
from familiar_agent.loop.arbiter import _LEAD_DEVICE


def test_the_device_lead_names_the_prefetched_notice() -> None:
    assert f"・{prefetch.KIND}）" in _LEAD_DEVICE


def test_the_prefetched_notice_asks_to_open_with_what_was_found() -> None:
    body = prefetch.content(["試合は 1 対 1 の引き分けだった"])
    assert prefetch.OPEN_WITH in body
    assert "試合は 1 対 1 の引き分けだった" in body
    # 避ける語を名指ししない（言わせやすく、O の記録に残る）
    assert "タイマー" not in body and "アラーム" not in body


def test_timer_notices_are_not_told_to_hide_their_kind() -> None:
    """**反証の側**：機器の先導文は、知らせの種類を言うなとは書かない（タイマーなら、どれが鳴ったか言えなくなる）。"""
    assert "タイマー" in _LEAD_DEVICE
    assert not any(
        w in _LEAD_DEVICE for w in ("呼ばない", "言わない", "始めない", prefetch.OPEN_WITH)
    )


def test_the_writer_still_receives_the_prefetched_kind() -> None:
    """書き手には先導文を書き換えて渡す（`_for_writer`）。書き換えのあとも並びが残る。"""
    from familiar_agent.loop.arbiter import _for_writer

    assert f"・{prefetch.KIND}）" in _for_writer(_LEAD_DEVICE)
