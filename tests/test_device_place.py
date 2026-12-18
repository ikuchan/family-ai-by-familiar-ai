"""端末が言葉に添えた居場所（緯度経度と車の中）を、その求めのあいだだけ答えの参考にし、天気もその場所で引く。

2026-12-13 本人「聞かれたことを答える時の参考にしてください。聞いてる人は今「」にいる、という説明でいい」「DBに記録したり
Jevの判断には必要」「端末から緯度経度だけ送らせて、必要なら市町村名を取り出せばいい」・g-bowl の依頼。

- 端末は `say` に `place`（`lat`・`lon`・`in_car`）を添える。機体は検めて（有限の数で範囲の中・真偽でない）丸め、国土地理院で
  市区町村のコードと名前を引く（`io/reverse_geo`）。形が崩れていれば居場所だけを捨てる（言葉は受ける）。
- 一言（「聞いている人はいま「…」にいる」）とコードを求めが持ち（`Request.place`）、端末の求めのあいだだけ読む。
- 一言は話し手の欄に添える（主LLM・調停の書き手・Jev。Jev の文は調停の記録として DB に残る）。入口と宛先の判定には添えない。
  コードは天気の道具に渡す。
- 緯度経度はログにも DB にも残さない（一言には市区町村名だけ）。
"""

from __future__ import annotations

import asyncio
import math
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from familiar_agent.core import device_place
from familiar_agent.core.device_place import Town

# 公の地点（東京駅のあたり）。家族の居場所は書かない
LAT, LON = 35.6812, 139.7671
CITY, NAME = "13101", "東京都千代田区"
TOWN = Town(CITY, NAME)


@pytest.mark.parametrize(
    ("raw", "want"),
    [
        ({"lat": LAT, "lon": LON, "in_car": True}, (35.681, 139.767)),
        ({"lat": -90, "lon": 180}, (-90.0, 180.0)),
        ({"lat": 91, "lon": LON}, None),
        ({"lat": LAT, "lon": -181}, None),
        ({"lat": True, "lon": LON}, None),
        ({"lat": math.nan, "lon": LON}, None),
        ({"lat": math.inf, "lon": LON}, None),
        ({"lat": "35.6", "lon": LON}, None),
        ({"lat": LAT}, None),
        ({"in_car": True}, None),
        (None, None),
        ("x", None),
    ],
)
def test_coordinates_are_checked_and_rounded(raw, want):
    """1000 分の 1 度（約 100 m）より細かくは使わない（市区町村を引くのに要らない）。"""
    assert device_place.coords(raw) == want


def test_in_car_must_be_true_itself():
    assert device_place.in_car({"in_car": True}) is True
    assert device_place.in_car({"in_car": "yes"}) is False
    assert device_place.in_car({"in_car": 1}) is False
    assert device_place.in_car(None) is False


@pytest.mark.parametrize(
    ("in_car", "town", "note"),
    [
        (
            True,
            TOWN,
            f"聞いている人はいま「{NAME}」にいる（車の中）。聞かれたことに答えるときの参考にする",
        ),
        (False, TOWN, f"聞いている人はいま「{NAME}」にいる。聞かれたことに答えるときの参考にする"),
        (True, None, "聞いている人はいま車の中にいる。聞かれたことに答えるときの参考にする"),
    ],
)
def test_the_place_becomes_one_note_and_a_town(in_car, town, note):
    got = device_place.where(in_car=in_car, town=town)
    assert got is not None and got.note == note and got.town == town


def test_nothing_known_is_no_place():
    assert device_place.where(in_car=False, town=None) is None
    # 名前が引けなければ市区町村も使わない（どこの天気か言えない）
    assert device_place.where(in_car=True, town=Town(CITY, "")) == device_place.where(
        in_car=True, town=None
    )


def test_the_municipality_table_is_read_by_code_with_the_parent_city():
    table = (
        "GSI.MUNI_ARRAY = {};\n"
        "GSI.MUNI_ARRAY[\"13101\"] = '13,東京都,13101,千代田区';\n"
        "GSI.MUNI_ARRAY[\"14100\"] = '14,神奈川県,14100,横浜市';\n"
        "GSI.MUNI_ARRAY[\"14104\"] = '14,神奈川県,14104,横浜市　中区';\n"
        "GSI.MUNI_ARRAY[\"1395\"] = '1,北海道,1395,ニセコ町';\n"
    )
    names = device_place.municipalities(table)
    assert names["13101"] == Town("13101", "東京都千代田区")
    # 政令市の区は全角の空白を落とし、親の市のコードを付ける（家の地点と気象庁の一覧は市で持つことがある）
    assert names["14104"] == Town("14104", "神奈川県横浜市中区", "14100")
    assert names["01395"] == Town(
        "01395", "北海道ニセコ町"
    )  # 北海道は頭の 0 が無いので、5 桁にそろえる
    assert device_place.municipalities("形の違う字") == {}


# ── 求めが持ち、話し手の欄に添える ─────────────────────────────────────────────

WHERE = device_place.where(in_car=True, town=TOWN)
assert WHERE is not None
NOTE = WHERE.note


def _ip_with(place, *, device: bool):
    from tests.test_device_speaker_is_the_requests import TAB, _agent

    a, ip = _agent()
    if device:
        ip._req.device = TAB
        ip._req.speaker = ip._resolve_device_speaker("ママ")
    ip._req.place = place
    return a, ip


def test_the_place_is_read_only_in_a_device_request():
    from familiar_agent.loop.generator import _present_ctx

    a, ip = _ip_with(WHERE, device=True)
    assert ip._device_place() == WHERE
    assert NOTE in _present_ctx(a)  # 話し手の欄（主LLM・調停の書き手・Jev が読む）に添える
    assert str(LAT)[:5] not in _present_ctx(a)  # 緯度経度は書かない
    a, ip = _ip_with(WHERE, device=False)
    assert ip._device_place() is None and NOTE not in _present_ctx(a)


def test_the_writer_and_jev_both_get_the_place():
    """本人「DBに記録したりJevの判断には必要」（2026-12-13）。Jev の文は調停の記録として DB に残る。"""
    from familiar_agent.loop.arbiter import Arbiter, ArbiterInput
    from familiar_agent.loop.generator import _present_ctx

    a, ip = _ip_with(WHERE, device=True)
    w = MagicMock()
    w.complete = AsyncMock(return_value='{"text": "うん"}')
    inp = ArbiterInput(
        utterance="近くに何がある？",
        workspace_ctx="（なし）",
        present_ctx=_present_ctx(a),
        now_ctx="（いま）",
    )
    arb = Arbiter(jev=None, writer=w, timeout=5.0)
    asyncio.run(arb._write(inp, {"branch": "light"}))
    assert NOTE in w.complete.await_args.args[0]
    assert NOTE in arb._state(inp)


def test_the_request_takes_the_place_from_its_trigger():
    from tests.test_device_speaker_is_the_requests import TAB

    a, ip = _ip_with(None, device=False)
    ip._open_request = AsyncMock()
    ip._write_origin = AsyncMock(return_value="obs-1")
    ip._note_origin = MagicMock()
    ip._confirm_frame = MagicMock(return_value="")
    ip._paju().window_owner_at = MagicMock(return_value=TAB)
    ip._pending_device, ip._pending_place = TAB, WHERE
    asyncio.run(
        ip._begin_request(kind="発話", text="近くに何がある？", utterance="近くに何がある？")
    )
    assert ip._req.place == WHERE
    ip._pending_device, ip._pending_place = "", WHERE  # 家の言葉なら、残っていても持たない
    asyncio.run(ip._begin_request(kind="発話", text="やあ", utterance="やあ"))
    assert ip._req.place is None


def test_a_request_that_falls_through_drops_the_place():
    """閉じる所に届かずに終わった求め（例外・中断）でも、居場所を外す（見直しの指摘・2026-12-13）。"""
    a, ip = _ip_with(WHERE, device=True)
    ip._to_state = AsyncMock()
    asyncio.run(ip._hear_again())
    assert ip._req.place is None


def test_the_gate_judges_do_not_see_the_place_of_the_open_request():
    """入口と宛先の判定は届いた言葉を判定する。いまの端末の求めの居場所を、家の声に添えない（見直しの指摘）。"""
    from familiar_agent.loop.event_loop import Trigger

    a, ip = _ip_with(WHERE, device=True)
    seen: list = []

    async def judge(_jev, **kw):
        seen.append(kw["present"])
        return ""

    home = Trigger(kind="会話入力", query="やあ")
    with patch("familiar_agent.loop.event_loop.jev_judges.judge_addressee", judge):
        asyncio.run(ip._ask_addressee(home, recent=""))
    assert seen and NOTE not in seen[0]


def test_one_devices_words_reach_the_entrance_in_the_order_they_came():
    """居場所を引くあいだに、あとの言葉（居場所なし）が先に入口へ入らない（端末ごとに順番を守る）。"""
    from familiar_agent.io.device_link import DeviceLink

    got: list = []

    async def push(device, text, speaker, place):
        got.append(text)

    async def slow(lat, lon):
        await asyncio.sleep(0.05)
        return TOWN

    async def go():
        link = DeviceLink(push, {}, host="127.0.0.1", port=0, locate=slow)
        a = asyncio.ensure_future(
            link._locate_then_push("t", "一つ目", "", {"lat": LAT, "lon": LON})
        )
        b = asyncio.ensure_future(link._locate_then_push("t", "二つ目", "", None))
        await asyncio.gather(a, b)

    asyncio.run(go())
    assert got == ["一つ目", "二つ目"]


def test_a_device_place_is_turned_into_a_where():
    from familiar_agent.io.device_link import DeviceLink

    got: list = []

    async def push(device, text, speaker, place):
        got.append(place)

    async def locate(lat, lon):
        assert (lat, lon) == (35.681, 139.767)  # 丸めてから引く
        return TOWN

    link = DeviceLink(push, {}, host="127.0.0.1", port=0, locate=locate)
    asyncio.run(link._locate_then_push("t", "x", "", {"lat": LAT, "lon": LON, "in_car": True}))
    asyncio.run(link._locate_then_push("t", "x", "", {"lat": "x", "in_car": False}))
    assert got == [WHERE, None]


def test_a_new_request_forgets_the_previous_recall_exclusion():
    """前の求めで自分の調べ始めの版を想起から除いた印は、次の求めに持ち越さない（出-es・見直しの指摘）。

    印は求めの器の外にあり、求めの変わり目で消していなかったので、次の求めで版がまだ無いあいだ、前の求めの版を
    思い出せなかった。**反証の側**：同じ求めのあいだは印を残す（自分の版を拾わないため）。
    """
    a, ip = _ip_with(None, device=False)
    ip._open_request = AsyncMock()
    ip._write_origin = AsyncMock(return_value="obs-1")
    ip._note_origin = MagicMock()
    ip._confirm_frame = MagicMock(return_value="")
    ip._recall_exclude_id = "ver-前の求め"
    asyncio.run(ip._begin_request(kind="発話", text="やあ", utterance="やあ"))
    assert ip._recall_exclude_id is None


def test_an_aborted_request_drops_the_recall_exclusion():
    """打ち切った求めでも、想起から除く印を外す（求めの外で走る想起が前の版を除かない・見直しの指摘）。"""
    a, ip = _ip_with(None, device=False)
    ip._to_state = AsyncMock()
    ip._close_final = AsyncMock(return_value=None)
    ip._close_exchange = MagicMock(return_value=[])
    ip._req.request_id = "obs-1"  # 開いている求めを打ち切る
    ip._recall_exclude_id = "ver-前の求め"
    asyncio.run(ip._abort_lookups())
    assert ip._recall_exclude_id is None


def test_a_late_version_without_a_request_id_sets_no_exclusion():
    """求めの番号が空の版が遅れて書けても、印を置かない（空どうしは求めをまたいで等しく見える・見直しの指摘）。

    **反証の側**：同じ求めの版なら、これまでどおり印を置く。
    """
    a, ip = _ip_with(None, device=False)
    a._oif.append = AsyncMock()

    async def go(request_id, now_id):
        ip._req.request_id = now_id
        ip._recall_exclude_id = None
        done: asyncio.Future = asyncio.get_running_loop().create_future()
        done.set_result("ver-1")
        await ip._write_lookup_version(done, request_id)
        return ip._recall_exclude_id

    assert asyncio.run(go(None, None)) is None
    assert asyncio.run(go("obs-1", "obs-1")) == "ver-1"
