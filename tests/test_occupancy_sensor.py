"""在/不在を実際に測る器（撮る → 定点を特定 → YOLO → マップ更新）。

`知覚在席` §3-2 の在/不在は **G（T 側・連続）** が担う。ここが部品を束ねる場所で、
S3a（`occupancy_map`・`person_detector`）と S2（定点）と S3b（動体イベント）を繋ぐ。

起こされ方は2つある。**カメラが「動いた」と言ってきたとき**と、**一定間隔（30秒）**。
動体だけでは足りない。静止している人は動体を出さないので、動きが無いあいだも確かめる。

**どの定点を見ているか分からないときは、何も記録しない。** 向きが読めない、または定点から
離れている（移動中）ときに記録すると、別の場所の映像でその定点の在席が汚れる
（`知覚在席` §3-3 の振動中ゲート）。
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

from familiar_agent.poses import Pose
from familiar_agent.occupancy_sensor import OccupancySensor

_POSES = [Pose("窓側", 0.0, -0.5), Pose("出入り口", -0.129, -0.5)]


def _sensor(*, position=(-0.129, -0.5), people=0, capture=("BASE64", "/tmp/f.jpg"), poses=None):
    camera = MagicMock()
    camera.position = AsyncMock(return_value=position)
    camera.capture = AsyncMock(return_value=capture)
    detector = MagicMock()
    detector.count = AsyncMock(return_value=people)
    # センサは数でなく枠で受ける（知-v）。人数ぶんの互いに離れた枠を作る。
    detector.boxes = AsyncMock(
        return_value=[(i * 200.0, 0.0, i * 200.0 + 100.0, 300.0) for i in range(people)]
    )
    s = OccupancySensor(
        camera=camera,
        poses_getter=AsyncMock(return_value=_POSES if poses is None else poses),
        detector=detector,
        tolerance=0.02,
        window_sec=120.0,
        interval_sec=30.0,
    )
    return s, camera, detector


# --- 1回の確認 -------------------------------------------------------------


def test_seeing_a_person_marks_that_pose_as_occupied():
    s, _, _ = _sensor(people=1)
    assert asyncio.run(s.check_once()) == "出入り口"
    assert s.room_occupied() is True
    assert s.poses_seen() == ["出入り口"]


def test_seeing_nobody_leaves_the_room_empty():
    s, _, _ = _sensor(people=0)
    assert asyncio.run(s.check_once()) == "出入り口"
    assert s.room_occupied() is False


def test_the_frame_is_only_analysed_once_per_check():
    s, camera, detector = _sensor(people=1)
    asyncio.run(s.check_once())
    assert camera.capture.await_count == 1
    assert detector.boxes.await_count == 1  # 枠で受ける（知-v）。数は呼ばない
    detector.count.assert_not_awaited()


# --- 振動中ゲート ---------------------------------------------------------


def test_a_position_between_poses_records_nothing():
    # 移動中の映像は、どの定点のものでもない。
    s, _, detector = _sensor(position=(-0.30, -0.5), people=1)
    assert asyncio.run(s.check_once()) is None
    assert s.room_occupied() is False
    detector.count.assert_not_awaited()


def test_an_unreadable_position_records_nothing():
    # 向きが読めないのに記録すると、別の場所の映像で在席が汚れる。
    s, _, detector = _sensor(position=None, people=1)
    assert asyncio.run(s.check_once()) is None
    detector.count.assert_not_awaited()


def test_without_any_poses_nothing_is_recorded():
    s, _, _ = _sensor(people=1, poses=[])
    assert asyncio.run(s.check_once()) is None


def test_poses_that_arrive_late_reach_the_map():
    """定点は毎回受け取る（知-bw・2026-11-24）。カメラの ONVIF があとから繋がってプリセットが足されると、地図も付いていく。

    以前は地図を一度作ると定点を聞き直さなかった。設定の定点で地図ができたあとに届いたプリセットの向きは、
    いつまでも「移動中」になり、記録されなかった。足される前に見た時刻は持ち越す（「居なくなった」を誤って出さない）。
    """
    s, camera, _ = _sensor(people=1, position=(0.0, -0.5))
    s._poses_getter = AsyncMock(side_effect=[_POSES[:1], _POSES])
    assert asyncio.run(s.check_once()) == "窓側"
    camera.position = AsyncMock(return_value=(-0.129, -0.5))
    assert asyncio.run(s.check_once()) == "出入り口"
    assert s.poses_seen() == ["窓側", "出入り口"]


def test_poses_that_arrive_after_none_start_the_map():
    """起動のときは定点 0 件（カメラがまだ繋がらない）。あとで届けば、次の確かめから記録する。"""
    s, _, _ = _sensor(people=1)
    s._poses_getter = AsyncMock(side_effect=[[], _POSES])
    assert asyncio.run(s.check_once()) is None
    assert asyncio.run(s.check_once()) == "出入り口"


# --- 壊れたときの振る舞い -------------------------------------------------


def test_a_failed_capture_records_nothing_rather_than_absence():
    # 撮れなかったことを「誰も居ない」にすると、カメラの不調で人が消える。
    s, camera, detector = _sensor(people=1, capture=(None, None))
    assert asyncio.run(s.check_once()) is None
    detector.count.assert_not_awaited()


def test_a_camera_that_raises_does_not_kill_the_caller():
    s, camera, _ = _sensor()
    camera.position = AsyncMock(side_effect=RuntimeError("ptz offline"))
    assert asyncio.run(s.check_once()) is None


# --- 見た映像の受け渡し ---------------------------------------------------


def test_the_latest_frame_is_kept_for_the_gui():
    """GUI は在席確認のカメラ映像として直近フレームを表示する。

    顔ベースの常駐（`presence_watcher`）を止めるので、その供給元をここが引き継ぐ。
    止めたまま供給しないと、GUI から映像が消える。
    """
    s, _, _ = _sensor(people=0)
    asyncio.run(s.check_once())
    assert s.latest_frame_b64() == "BASE64"


# --- 起こされ方 -----------------------------------------------------------


def test_motion_triggers_a_check_without_waiting_for_the_interval():
    s, camera, _ = _sensor(people=1)

    async def go():
        await s.start()
        s.on_motion()  # カメラが「動いた」と言ってきた
        await asyncio.sleep(0.05)
        await s.stop()

    asyncio.run(go())
    assert camera.capture.await_count >= 1


def test_stopping_leaves_no_task_behind():
    s, _, _ = _sensor()

    async def go():
        await s.start()
        await s.stop()
        return s._task

    assert asyncio.run(go()) is None


# --- 確認の下限間隔 -------------------------------------------------------


def test_the_first_event_fires_at_once():
    """動き始めには即座に気づきたい。前回の確認から間が空いていれば待たない。"""
    from familiar_agent.occupancy_sensor import _delay_before

    assert _delay_before(last_check=0.0, now=10.0, min_gap=3.0) == 0.0


def test_events_that_keep_coming_are_thinned_out():
    """動いているあいだイベントは毎秒何件も飛ぶ。

    そのたびに撮って YOLO を回すと、実機では 0.15 秒ごとに確認していた（電力と発熱の面で
    放置できない）。前回の確認からの残り時間だけ待つ。
    """
    from familiar_agent.occupancy_sensor import _delay_before

    assert abs(_delay_before(last_check=10.0, now=10.2, min_gap=3.0) - 2.8) < 1e-9


def test_the_wait_never_goes_negative():
    from familiar_agent.occupancy_sensor import _delay_before

    assert _delay_before(last_check=0.0, now=100.0, min_gap=3.0) == 0.0


# --- 見えの「普通」 -------------------------------------------------------


def _sensor_with_norm(*, people=0, norm=None, observations=0, embedding=None):
    s, camera, detector = _sensor(people=people)
    encoder = MagicMock()
    encoder.embed = AsyncMock(return_value=embedding if embedding is not None else [0.5] * 384)
    store = MagicMock()
    store.load = MagicMock(return_value=(norm, observations))
    store.save = MagicMock()
    s.attach_visual_norm(encoder, store)
    return s, encoder, store


def test_the_norm_grows_on_every_check():
    s, _, store = _sensor_with_norm(norm=[0.5] * 384, observations=3)
    asyncio.run(s.check_once())
    assert store.save.call_args.kwargs["observations"] == 4


def test_no_surprise_is_reported_before_the_norm_has_grown():
    """5回見るまでは比較対象として使わない。

    最初の1枚をそのまま「普通」にすると、そのとき写っていたものが基準になる。
    """
    s, _, _ = _sensor_with_norm(norm=[0.5] * 384, observations=1)
    asyncio.run(s.check_once())
    assert s.scene_surprise() is None


def test_a_grown_norm_yields_a_distance():
    s, _, _ = _sensor_with_norm(
        norm=[1.0] + [0.0] * 383, observations=5, embedding=[0.0, 1.0] + [0.0] * 382
    )
    asyncio.run(s.check_once())
    assert s.scene_surprise() is not None and s.scene_surprise() > 0.9


def test_the_distance_is_logged_with_the_boxes_for_measuring(caplog):
    """知-i 段 1 の測り：見回りのたびに隔たりを残す。人が映った回を外せるよう、枠の数と動く人の数も残す。
    段 2 で足切りを決めたので、毎回の行は debug に戻した（info では 1 日約 3 MB）。"""
    import logging

    s, _, _ = _sensor_with_norm(
        people=1, norm=[1.0] + [0.0] * 383, observations=5, embedding=[0.0, 1.0] + [0.0] * 382
    )
    with caplog.at_level(logging.DEBUG, logger="familiar_agent.occupancy_sensor"):
        asyncio.run(s.check_once())
    lines = [r for r in caplog.records if "見えの隔たり" in r.getMessage()]
    assert len(lines) == 1 and lines[0].levelno == logging.DEBUG
    pose, distance, boxes, people = lines[0].args
    assert pose == "出入り口" and distance > 0.9 and (boxes, people) == (1, 1)


def test_a_failed_view_leaves_no_distance_from_the_last_pose():
    """見えが取れなかった回は隔たりを無しにする（前の定点の値を、いまの定点のものとして残さない）。"""
    s, encoder, _ = _sensor_with_norm(
        norm=[1.0] + [0.0] * 383, observations=5, embedding=[0.0, 1.0] + [0.0] * 382
    )
    asyncio.run(s.check_once())
    assert s.scene_surprise() is not None
    encoder.embed = AsyncMock(return_value=None)
    asyncio.run(s.check_once())
    assert s.scene_surprise() is None


def test_an_encoder_that_fails_does_not_stop_the_presence_check():
    # 見えが取れなくても、人が居るかどうかは分かる。
    s, encoder, store = _sensor_with_norm(people=1, norm=[0.5] * 384, observations=5)
    encoder.embed = AsyncMock(return_value=None)
    assert asyncio.run(s.check_once()) == "出入り口"
    assert s.room_occupied() is True
    store.save.assert_not_called()


def test_without_an_encoder_the_sensor_works_as_before():
    s, _, _ = _sensor(people=1)
    assert asyncio.run(s.check_once()) == "出入り口"
    assert s.scene_surprise() is None


# --- 前の見えと見比べ（知-i 段 2） -----------------------------------------

_FAR = [0.0, 1.0] + [
    0.0
] * 382  # 見えの普通（_NEAR）と同じで落ち着いているが、前の見え（_OLD）から遠い
_OLD = [1.0] + [0.0] * 383


def _sensor_with_views(*, earlier=None, verdict=None, people=0, tmp_path=None):
    from familiar_agent.store.pose_views import EarlierView

    path = tmp_path / "patrol.jpg"
    path.write_bytes(b"\xff\xd8NOW")
    s, camera, detector = _sensor(people=people, capture=("BASE64", str(path)))
    encoder = MagicMock()
    encoder.embed = AsyncMock(return_value=_FAR)
    norms = MagicMock()
    norms.load = MagicMock(return_value=(_FAR, 10))  # 普通と同じ＝落ち着いている（隔たり 0）
    norms.save = MagicMock()
    s.attach_visual_norm(encoder, norms)
    views = MagicMock()
    views.load = MagicMock(
        return_value=None if earlier is None else EarlierView(earlier, b"\xff\xd8OLD", None)
    )
    views.save = MagicMock()
    views.mark_checked = MagicMock()
    judge = AsyncMock(return_value=verdict)
    changed = AsyncMock()
    s.attach_view_change(
        views, judge, threshold=0.15, settled=0.02, cooldown_sec=6 * 3600.0, on_change=changed
    )
    s._test_changed = changed
    return s, views, judge


async def _check_and_settle(s):
    await s.check_once()
    await s.settle_view()


def test_the_first_settled_empty_view_becomes_the_earlier_view(tmp_path):
    s, views, judge = _sensor_with_views(tmp_path=tmp_path)
    asyncio.run(_check_and_settle(s))
    views.save.assert_called_once_with("出入り口", _FAR, b"\xff\xd8NOW")
    judge.assert_not_awaited()


def test_a_view_far_from_the_earlier_one_is_compared_and_a_moved_thing_replaces_it(
    tmp_path, caplog
):
    import logging

    s, views, judge = _sensor_with_views(
        earlier=_OLD, verdict=("物", "棚に箱が増えた"), tmp_path=tmp_path
    )
    with caplog.at_level(logging.INFO, logger="familiar_agent.occupancy_sensor"):
        asyncio.run(_check_and_settle(s))
    judge.assert_awaited_once()
    (before, after), _ = judge.await_args
    assert (before, after) == (b"\xff\xd8OLD", b"\xff\xd8NOW")  # 前と今の画像を渡す
    views.save.assert_called_once_with("出入り口", _FAR, b"\xff\xd8NOW")
    assert any(
        "見えが変わった" in r.getMessage() and r.levelno == logging.INFO for r in caplog.records
    )


def test_only_light_also_replaces_the_earlier_view_so_it_is_not_asked_again_and_again(tmp_path):
    """明るさの違う前の見えのままだと、6 時間ごとに見比べを呼び続ける。読めた判定なら種類によらず置き換える。"""
    s, views, judge = _sensor_with_views(earlier=_OLD, verdict=("明るさ", ""), tmp_path=tmp_path)
    asyncio.run(_check_and_settle(s))
    judge.assert_awaited_once()
    views.save.assert_called_once_with("出入り口", _FAR, b"\xff\xd8NOW")
    views.mark_checked.assert_not_called()


def test_the_patrol_does_not_wait_for_the_comparison(tmp_path):
    """見比べは別の仕事。返らない見比べのあいだも、見回りは読みを残して戻る。2 つめの見比べは始めない。"""

    async def go():
        s, views, judge = _sensor_with_views(earlier=_OLD, verdict=None, tmp_path=tmp_path)
        gate = asyncio.Event()

        async def slow(before, after):
            await gate.wait()
            return ("物", "x")

        s._view_judge = slow
        await asyncio.wait_for(s.check_once(), 1.0)
        assert s.last_reading() is not None
        await asyncio.wait_for(s.check_once(), 1.0)
        assert views.load.call_count == 1  # 走っている見比べがあるので、2 回目は前の見えも読まない
        gate.set()
        await s.settle_view()
        views.save.assert_called_once()

    asyncio.run(go())


def test_no_verdict_also_records_the_check_so_it_does_not_ask_every_patrol(tmp_path):
    s, views, judge = _sensor_with_views(earlier=_OLD, verdict=None, tmp_path=tmp_path)
    asyncio.run(_check_and_settle(s))
    views.save.assert_not_called()
    views.mark_checked.assert_called_once_with("出入り口")


def test_a_view_with_someone_in_it_is_neither_kept_nor_compared(tmp_path):
    s, views, judge = _sensor_with_views(
        earlier=_OLD, verdict=("物", "x"), people=1, tmp_path=tmp_path
    )
    asyncio.run(_check_and_settle(s))
    judge.assert_not_awaited()
    views.save.assert_not_called()
    views.mark_checked.assert_not_called()


def test_a_moved_thing_is_told_to_memory_and_light_is_not(tmp_path):
    """知-i 段 2b（2026-12-19 本人「記憶に入れて、思い出したらにして」）：「物」だけを記憶に書く口へ渡す。
    **反証の側**：明るさ・読めない判定は渡さない。"""
    s, _views, _judge = _sensor_with_views(
        earlier=_OLD, verdict=("物", "棚に箱が増えた"), tmp_path=tmp_path
    )
    asyncio.run(_check_and_settle(s))
    s._test_changed.assert_awaited_once_with("出入り口", "棚に箱が増えた")
    for verdict in (("明るさ", ""), None):
        s, _views, _judge = _sensor_with_views(earlier=_OLD, verdict=verdict, tmp_path=tmp_path)
        asyncio.run(_check_and_settle(s))
        s._test_changed.assert_not_awaited()


def test_a_slow_memory_write_does_not_stop_later_comparisons(tmp_path, monkeypatch):
    """記憶に書く口が止まっても、見比べの仕事は上限で終わる（終わらないと、以後の見回りが見比べを始めない・見直しの指摘）。
    **反証の側**：上限が無ければ、この試験は settle_view で 1 秒待ち、仕事は書き終えるまで終わらない。"""
    import time as _time

    from familiar_agent import occupancy_sensor as occ

    monkeypatch.setattr(occ, "_VIEW_REMEMBER_SEC", 0.05)
    s, _views, _judge = _sensor_with_views(
        earlier=_OLD, verdict=("物", "棚に箱が増えた"), tmp_path=tmp_path
    )

    async def slow(pose, what):
        await asyncio.sleep(1.0)

    s._view_on_change = slow
    began = _time.monotonic()
    asyncio.run(_check_and_settle(s))
    assert _time.monotonic() - began < 0.8
    assert s._view_task is not None and s._view_task.done()


def test_the_view_records_are_read_and_written_off_the_loop(tmp_path):
    """見えの普通と前の見えの DB の読み書きは、ループのスレッドでしない（環-be・2026-12-22）。

    12/21 朝、DB が遅いあいだ、ここの書き込みがループごと止めていた（4〜23 秒が 6 回）。
    """
    import threading

    for earlier, verdict, expected in (
        (None, None, {"norms.load", "norms.save", "views.load", "views.save"}),
        (_OLD, None, {"norms.load", "norms.save", "views.load", "views.mark_checked"}),
        (_OLD, ("明るさ", ""), {"norms.load", "norms.save", "views.load", "views.save"}),
    ):
        s, views, _judge = _sensor_with_views(earlier=earlier, verdict=verdict, tmp_path=tmp_path)
        on_loop: dict[str, bool] = {}

        def watch(store, label, names, seen=on_loop):
            for name in names:
                mock = getattr(store, name)
                mock.side_effect = lambda *a, _k=f"{label}.{name}", _r=mock.return_value, **kw: (
                    seen.__setitem__(_k, threading.current_thread() is threading.main_thread())
                    or _r
                )

        watch(s._norm_store, "norms", ("load", "save"))
        watch(views, "views", ("load", "save", "mark_checked"))
        asyncio.run(_check_and_settle(s))
        assert on_loop == dict.fromkeys(expected, False)


def _sensor_with_slow_db(monkeypatch, *, people):
    """見えの普通を読む DB が、離すまで返らない見張り。"""
    import threading

    from familiar_agent import occupancy_sensor as occ

    monkeypatch.setattr(occ, "_SCENE_WAIT_SEC", 0.05, raising=False)
    s, _encoder, store = _sensor_with_norm(people=people)
    release = threading.Event()
    store.load.side_effect = lambda _pose: release.wait(1.0) and (None, 0) or (None, 0)
    return s, store, release


def test_a_person_is_marked_before_the_view_records_are_touched(monkeypatch):
    """DB が遅いあいだも、映っている人は「居る」（待つあいだに在席が切れて、退室と入室が残らない・見直しの指摘）。"""
    s, store, release = _sensor_with_slow_db(monkeypatch, people=1)

    async def go():
        check = asyncio.create_task(s.check_once())
        while not store.load.called:
            await asyncio.sleep(0.005)
        seen = s.room_occupied()
        release.set()
        await check
        assert seen is True

    asyncio.run(go())


def test_a_stuck_db_does_not_stop_the_patrol_and_is_told_once(monkeypatch, caplog):
    """DB が返らなくても見回りは続き、WARNING が 1 回残る。待っている読み書きの後ろに、次を積まない。
    **反証の側**：DB が返れば、次の見回りからまた見えの普通を育てる。"""
    import logging

    s, store, release = _sensor_with_slow_db(monkeypatch, people=0)

    async def go():
        for _ in range(3):
            assert await asyncio.wait_for(s.check_once(), 0.6) == "出入り口"
        assert store.load.call_count == 1
        release.set()
        await s._scene_task
        await s.check_once()
        assert store.load.call_count == 2

    with caplog.at_level(logging.WARNING, logger="familiar_agent.occupancy_sensor"):
        asyncio.run(go())
    assert sum("見えの記録" in r.getMessage() for r in caplog.records) == 1


def test_motion_during_a_check_starts_another_one():
    """確かめているあいだの動体を捨てない。終わりしだい、間隔を待たずにもう 1 回見る（見直しの指摘）。"""
    s, camera, _ = _sensor(people=0)
    s._min_gap = 0.0

    async def capture(**_kw):
        if camera.capture.await_count == 1:
            s._wake.set()  # 撮っている最中に動体が来た
        return ("BASE64", "/tmp/f.jpg")

    camera.capture = AsyncMock(side_effect=capture)

    async def go():
        await s.start()
        for _ in range(100):
            await asyncio.sleep(0.005)
            if camera.capture.await_count >= 2:
                break
        await s.stop()
        assert camera.capture.await_count == 2  # 動体は 1 回ぶんだけ（回り続けない）

    asyncio.run(go())
