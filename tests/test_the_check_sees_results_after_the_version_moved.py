"""発話前の検査に、この求めの調べものの結果を、想起に頼らず必ず渡す（知-bn・2026-12-09）。

検査は「届いた結果」を、想起した記憶の中にいまの版（`live_version_id`）があるときだけ渡していた。版は想起のあとにも
書かれ、中身が少しでも違えば新しい id になる（同じ中身なら 30 秒は同じ id・`observations.append_and_reembed`）。
調べものの返りが短い回は版が毎回変わるので、検査の時にはいまの版が記憶に無く、届いた結果が 0 件になった。
11/03〜12/07 の会話の差し戻し 14 件のうち 13 件で、検査の事実に届いた結果が無く、調べた返事を「知っているふり」として
差し戻した（返りが長く版が 8,192 字で切れて同じ中身になった回だけ通っていた）。
"""

from __future__ import annotations

import pytest

from familiar_agent.core.completion_kind import SEARCH_SPENT

from tests.test_words_fit_the_time import _ip_with, _searching_req
from tests.test_workspace_is_the_core import _rec


def test_results_reach_the_check_when_the_version_moved_after_recall() -> None:
    req = _searching_req()
    req.turn_records.append(("v-old", "版"))
    req.turn_records.append(("v-live", "版"))
    ip = _ip_with(req)
    # 想起した記憶には、想起の時の版（v-old）しか無い。いまの版（v-live）はそのあと書かれた
    got = ip._arrived([_rec("v-old", "前の版の中身", fit=0.9)])
    assert len(got) == 1 and "結果が届いた：晴れ" in got[0]


def test_the_version_text_is_not_added_twice() -> None:
    """いまの版が記憶にあっても、版の文（頭＝頼みと結果の行）は重ねない。"""
    ip = _ip_with(_searching_req())
    got = ip._arrived([_rec("v-live", "「明日の天気は？」と聞かれた。版の中身", fit=0.9)])
    assert len(got) == 1 and "結果が届いた：晴れ" in got[0]
    assert all("聞かれた" not in a for a in got)


def test_results_reach_the_check_when_no_version_was_recalled() -> None:
    ip = _ip_with(_searching_req())
    got = ip._arrived([])
    assert len(got) == 1 and "結果が届いた：晴れ" in got[0]


def test_without_lookups_nothing_is_made_up() -> None:
    """**反証の側**：調べものの無い求めでは、届いた結果を作らない。いまの版（頭＝頼み）も根拠に入れない。"""
    req = _searching_req()
    req.lookups.clear()
    ip = _ip_with(req)
    assert ip._arrived([]) == []
    assert ip._arrived([_rec("v-live", "「明日の天気は？」と聞かれた", fit=0.9)]) == []


@pytest.mark.parametrize("state", ["main", "camera", "replaced", "empty"])
def test_rows_that_are_not_lookups_are_left_out(state) -> None:
    """**反証の側**：主LLM の行・カメラ（中身は見た記録にある）・言い直されてやめた器・中身の無い返りは載せない
    （「結果が届いた」と読める文になる）。"""
    from familiar_agent.loop.event_loop import RECEIVED_EMPTY, REPLACED_BY_REACTION

    req = _searching_req()
    lk = req.lookups[0]
    if state == "main":
        lk.action = "主LLM"
    elif state == "camera":
        lk.action = "see"
    elif state == "replaced":
        lk.result = REPLACED_BY_REACTION
    else:
        lk.result = RECEIVED_EMPTY
    assert _ip_with(req)._arrived([]) == []


@pytest.mark.parametrize(
    ("state", "said"),
    [
        ("in_flight", "を起動中"),
        ("failed", "道具が使えず失敗した"),
        ("spent", "使い切ったので投げなかった"),
    ],
)
def test_the_state_of_a_lookup_still_reaches_the_check(state, said) -> None:
    """起動中・失敗・使い切った行は、その文のまま渡す。「調べられなかった」「いま調べている」は本当のことで、差し戻さない。"""
    req = _searching_req()
    lk = req.lookups[0]
    if state == "in_flight":
        lk.result = None
    elif state == "failed":
        lk.failed = True
    else:
        lk.result = f"検索：{SEARCH_SPENT}"
    got = _ip_with(req)._arrived([])
    assert len(got) == 1 and said in got[0] and "結果が届いた" not in got[0]
