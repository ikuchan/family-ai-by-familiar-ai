"""T（自律機構 Tonic）の常駐タスク：時計を持つ唯一の側。

正本＝`設計図_Mermaid` ③・課題5 A節。役割分担は次のとおり。

- **T（ここ）**：時計を見る。$P_T$ ごとに drive を蓄積し、閾値で発火させ、**AIF 経由で QA へ積む**。
- **I（駆動体）**：時計を見ない。3キューを待ち、来たどれでも起きる。

drive の蓄積と発火判定は `core.drive_dynamics` の純関数が持ち、ここは時間で回して永続化し、
発火を QA へ渡すだけにする。同じ処理は GUI の描画ループにも埋まっていた（`gui.py:_tick_drives`）
一方で CUI には無く、自律が動く条件が入口ごとに違っていた。T を1本立てて揃える。
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from dataclasses import replace
from datetime import datetime

from ..config import DriveConfig, MemoryConfig
from ..core import drive_dynamics as dd
from ..io.dif import DIF
from ..io.aif import AIF, Firing
from ..core.drive_autonomy import inner_voice_for, select_fired_axis
from ..core.solitude import AXES, next_interval_minutes
from ..drive_register import AiDrivers, load_drives, load_solitude, save_drives, save_solitude
from ..mood_register import load_current_esteem, load_current_mood
from ..poses import nearest_pose
from . import (
    alarm_watch,
    music_watch,
    notes_watch,
    prefetch,
    schedule_watch,
    stopwatch_watch,
    timer_watch,
)
from .asker_notice import AskerNotices
from .rest import run_rest_pass
from ..core.music_state import playing as music_playing
from ..core import credit
from ..core import football_watch
from ..core import cl_requests, device_owed
from ..core.redact import tag
from ..store import clock
from ..voice_guard import get_shared_voice_guard

logger = logging.getLogger(__name__)


# 課題5 A節の確定値。蓄積式 drive_i ← clip(drive_i + rate·mult·learn·g_D·P_T) にも入るので、
# 周期を変えると蓄積そのものが変わる。勝手に動かさない。
TONIC_PERIOD_SEC = 0.5

# 顔も声も照合できていない顔ぶれの呼び名。居ることは分かるが誰かは分からない状態で、
# 「誰も居ない」とは区別する（用語一覧の二層：在/不在＝T、誰か＝I）。
UNIDENTIFIED = "誰か"


async def step_drives(
    dt: float,
    *,
    last_human_at: float | None = None,
    occupied: bool = True,
    hold_bond: bool = False,
) -> tuple[dd.DriveFiring, AiDrivers]:
    """1 tick 分の dynamics を回して永続化し、(発火, 蓄積後・放電前の drives) を返す。

    重い呼び出しではないが DB を触るのでスレッドへ逃がす。`load_current_mood` は内部で
    `db.lock` を取り再入できないため、ロックを取る前に読む（既存 GUI 実装と同じ順序）。

    `last_human_at`（人が最後に話しかけた epoch 秒・情-d）：ひとりの回数の `reset_at` より
    新しければ全軸 0 へ戻す（会話で基準の間隔へ戻る）。発火した軸は数える。

    `hold_bond`（家族が話している・出-ff）：BOND は線を越えても発火させず、溜めたまま次の tick へ持ち越す。
    """

    def _work() -> tuple[dd.DriveFiring, AiDrivers]:
        from ..db import get_db

        cfg = effective_drive_cfg(DriveConfig())  # 深夜は蓄積が遅くなる（#13）
        mood = load_current_mood()  # 自己接続でロックを取り、抜ける
        esteem = load_current_esteem()  # 同じく。低いほど BOND が速く溜まる（記-al 決定 159）
        database = get_db()
        with database.lock:
            conn = database.conn()
            drives = load_drives(conn)
            lonely = load_solitude(conn)
            if last_human_at is not None and (
                lonely.reset_at is None or last_human_at > lonely.reset_at
            ):
                lonely = lonely.reset(at=last_human_at)
            accumulated = dd.accumulate(
                drives,
                mood,
                dt=dt,
                cfg=cfg,
                solitude=lonely,
                occupied=occupied,
                esteem=esteem,
            )
            firing = dd.fired(accumulated, cfg)
            if hold_bond:
                firing = replace(firing, bond=False)
            persisted = dd.discharge(accumulated, firing, cfg) if firing.any else accumulated
            save_drives(conn, persisted)
            for axis in AXES:
                if getattr(firing, axis):
                    lonely = lonely.fired(axis)
            save_solitude(conn, lonely)
            # **ここで確定する。** 共有接続は autocommit ではなく、`save_drives` も
            # `save_solitude` も commit しない。以前は次に誰かが commit するまで drive5 が
            # 宙に浮いていた（別の接続からは見えない・落ちれば消える）。
            conn.commit()
        return firing, accumulated

    return await asyncio.to_thread(_work)


def effective_drive_cfg(cfg: DriveConfig, now: datetime | None = None) -> DriveConfig:
    """いまの時刻に応じた設定を返す。静穏時間なら軸ごとの倍率へ差し替える（#13）。

    時計を見るのは T の役なので判定をここに置く（`core.drive_dynamics` は時計を持たない
    純関数として定義されている）。窓は静穏時間（`QUIET_HOURS_START`／`END`・既定 23〜7）を
    そのまま使う。「自分から話しかけない時間」と「欲求が募る速さ」は別の事柄だが、窓を
    二つ持つと、どちらが効いているかを二箇所で確かめることになる。

    **REST だけは抑えず、逆に募らせる。** 設計（`設計詳細：発火・mood 機構` §82）が
    「REST の募りは別途バイアス＋時間帯倍率（夜高い）」と定めるためで、一律に掛けると
    正反対になる。値の根拠は `DriveConfig.mult_quiet_rest` のコメントにある。
    """
    from ..routines import quiet_hours_rule

    if not quiet_hours_rule().is_quiet(now):
        return cfg
    return replace(cfg, mult=cfg.mult_quiet, mult_rest=cfg.mult_quiet_rest)


def _names(names: set[str]) -> str:
    """顔ぶれの集合をログ用の1行にする。名前は出さず、短い印にする（出-dm・`core/redact.tag`）。"""
    return "・".join(sorted(tag(n) for n in names)) or "（なし）"


#: 首の向きを見る間隔（秒）。輪は毎秒ほど回るので、毎回はカメラに聞かない。
_HOME_CHECK_SEC = 10.0


class Tonic:
    """自律機構の常駐タスク。$P_T$ ごとに drive を進め、発火を QA へ積む。"""

    def __init__(
        self,
        information_processing,
        *,
        agent=None,
        period: float = TONIC_PERIOD_SEC,
        drive_cfg: DriveConfig | None = None,
        occupancy=None,
    ) -> None:
        self._ip = information_processing
        # T は I の中身を直接呼ばない。行き来は AIF（自律機構接続）へ集める
        # （`設計図` ③-2 の4つの口）。
        self._aif = AIF(information_processing)
        # 人の出入りはカメラが出す機器の出来事なので、QD＝DIF を通す（環-e-は）。
        self._dif = DIF(ip=information_processing)
        self._agent = agent
        # 在/不在の情報源（`OccupancySensor`）。渡さなければ身元の情報源だけで判断する。
        # agent から取りに行くと、テストの MagicMock が「常に誰か居る」を返してしまう。
        self._occupancy_sensor = occupancy
        self._period = period
        # ストップウォッチの寿命を見た時刻と、その背景タスク（知-u）。
        self._stopwatch_checked = float("-inf")
        #: 音楽の寿命をいつ見たか（知-aa・30 秒ごと）。
        self._music_checked = float("-inf")
        self._background: set = set()
        # 前回の顔ぶれ。差分を取って人の出入りを QD へ積む。None＝まだ一度も見ていない
        # （起動直後に既に居る人を「たった今来た」と扱わないため、空集合と区別する）。
        self._present_names: set[str] | None = None
        # 自発の可否は `DRIVE5_AUTONOMOUS`（4 欲求）で決める（旧 15 欲求の系は環-d で撤去）。
        self._cfg = drive_cfg or DriveConfig()
        self._task: asyncio.Task | None = None
        self._cl_task: asyncio.Task | None = None  # cl の返事を引く回（環-bj）
        self._home_task: asyncio.Task | None = None  # 首を正面へ戻す回（知-m）
        self._home_checked = float("-inf")

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run())

    async def close(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
            self._task = None
        if self._cl_task is not None:
            self._cl_task.cancel()
            await asyncio.gather(self._cl_task, return_exceptions=True)
            self._cl_task = None
        if self._home_task is not None:
            self._home_task.cancel()
            await asyncio.gather(self._home_task, return_exceptions=True)
            self._home_task = None

    def scan_presence(self) -> None:
        """顔ぶれの集合を見て、前回との差分を人の出入りとして QD へ積む。

        情報源は二層に分かれている（用語一覧）。**在/不在は `OccupancySensor`**（YOLO・登録が
        要らない）、**誰かは PMM**（顔の照合・`/speaker` の自己申告）。照合が済んでいなければ
        `UNIDENTIFIED` として扱い、居ることだけ伝える。

        読むのはメモリ上の値で、DB も I/O も触らない（センサは別の常駐タスクが更新する）。
        """
        agent = self._agent
        if agent is None:
            return
        self._expire_presence()
        self._expire_speaker()
        try:
            rows = agent._pmm.presence_status()
        except Exception:  # noqa: BLE001
            rows = []
        current = {str(r.get("name") or r.get("person_id") or "") for r in rows}
        current.discard("")
        # 在/不在は YOLO（登録が要らない）、名前は照合が済んだときだけ。名前が分からない
        # ことと、誰も居ないことは別である。前者は「誰か」として、居ることだけ伝える。
        sensor = self._occupancy_sensor
        if sensor is not None:
            try:
                if sensor.room_occupied() and not current:
                    current = {UNIDENTIFIED}
            except Exception:  # noqa: BLE001
                logger.debug("在席センサを読めなかったので身元の情報源だけで判断する")
        previous_had_only_unidentified = self._present_names == {UNIDENTIFIED}
        if previous_had_only_unidentified and current and UNIDENTIFIED not in current:
            # 「誰か」で入室したあとに顔が照合できた。同じ人がそこに居続けているだけなので、
            # 退室は起きていない。素朴に差分を取ると、退室と入室が1件ずつ飛ぶ。
            logger.info("tonic 顔ぶれが付いた：誰か → %s", _names(current))
            self._present_names = current
            return
        previous, self._present_names = self._present_names, current
        if previous is None:
            # 起動直後の1回目は差分を取らない。ただし「いま誰が見えているか」は残す。
            # これが無いと、イベントが出ないときに「T が回っていない」のか「誰も居ない」
            # のかを区別できない（在席イベントを確かめる手立てが無かった）。
            logger.debug("tonic 顔ぶれの初回走査：%s", "・".join(sorted(current)) or "誰も居ない")
            return
        # **人の出入りでは話しかけない**（出-as §2.7・2026-09-26）。求めは立てず、記憶に記録だけする。
        # 居なくなったことは情動の側（bond が減る）で受ける。
        if current != previous:
            logger.info("tonic 顔ぶれの変化：%s → %s", _names(previous), _names(current))
        for name in sorted(current - previous):
            self._dif.record("入室", f"{name} が来た")
        for name in sorted(previous - current):
            self._dif.record("退室", f"{name} が居なくなった")

    def _expire_presence(self) -> None:
        """顔ぶれの持ち時間の失効（知-ai・2026-10-05・`設計方針_在席と顔ぶれ` v0.1）。

        顔ぶれ（特定の誰がいるか）は人ごとの持ち時間（`presence_hold_sec`・10 秒・知-bg）で切れる。**在席（カメラ）は
        見ない**——首を回して写らなくなっただけかもしれない。以前（2026-09-17）は、センサが「誰も居ない」を
        60 秒見続けたら顔ぶれ表を全員消していた（在席を顔ぶれの寿命に使う、上下が逆の形だった）。
        話者の指定は別の寿命（知-t）。
        """
        agent = self._agent
        if agent is None:
            return
        raw = getattr(getattr(agent, "config", None), "presence_hold_sec", None)
        hold = float(raw) if isinstance(raw, (int, float)) and raw > 0 else 60.0
        try:
            agent._pmm.expire_presence(hold)
        except Exception:  # noqa: BLE001
            logger.debug("顔ぶれの持ち時間を見られなかった")

    def _expire_speaker(self) -> None:
        """話者の指定の寿命（知-t・2026-09-18）。分からなくなっていたら「不明」に戻す。

        判定は `agent.home_speaker_known()` の 1 箇所（`/speaker` から 60 秒・返事から 60 秒・顔照合）。
        戻すのは名前（`PersonRegistry`）と id（`PersonMemoryManager._speaker_id`）の両方。
        """
        agent = self._agent
        if agent is None:
            return
        try:
            sid = agent._pmm.current_speaker_id
            if not sid or agent.home_speaker_known():
                return  # 家の話者の寿命は家の印だけで決める（端末の求めの話者は見ない・端-b 段 1-ろ-3）
            name = getattr(agent._persons, "active_name", "")
            agent._persons.reset_to_default()
            agent._pmm.clear_speaker()
            logger.info(
                "tonic 話者の指定が切れた：%s（60 秒返事が無く、顔も見ていない）", tag(name)
            )
        except Exception:  # noqa: BLE001
            logger.debug("話者の指定の寿命を見られなかった")

    def _solitude_note(self, axis: str) -> str:
        """ログ用：ひとり何回目で、次はおよそ何分後か（情-d）。読めなければ空。"""
        if axis not in AXES:
            return ""
        try:
            from ..db import get_db

            database = get_db()
            with database.lock:
                lonely = load_solitude(database.conn())
        except Exception:  # noqa: BLE001
            return ""
        cfg = effective_drive_cfg(self._cfg)
        return (
            f"（ひとり {getattr(lonely, axis)} 回目・次は約"
            f" {next_interval_minutes(axis, lonely, cfg):.0f} 分後）"
        )

    def _has_presence(self) -> bool:
        """顔ぶれの持ち時間が残っている人がいるか（知-ai）。agent が無い・読めなければ偽。"""
        agent = self._agent
        if agent is None:
            return False
        try:
            keys = agent._pmm.present_keys()
        except Exception:  # noqa: BLE001
            return False
        return isinstance(keys, list) and bool(keys)

    def _someone_here(self) -> bool:
        """**居る**か（知-ai・2026-10-05）：顔ぶれが先、在席（カメラ）が 2 番目。BOND の溜まり方が見る。

        カメラの無い機体・読めないときは、顔ぶれが無ければ居ない扱い（出-as §2.1 のまま）。
        """
        if self._has_presence():
            return True
        sensor = self._occupancy_sensor
        if sensor is None:
            return False
        try:
            return bool(sensor.room_occupied())
        except Exception:  # noqa: BLE001
            return False

    async def _maybe_tell_credit(self) -> None:
        """残高切れの「知らせたい」を、人が来たら録音済みの声で伝える（環-z・`設計方針_クレジット切れの知らせ`）。

        **専用の情動**：立つのは担い手の呼び出しが残高切れで失敗したとき（`core/credit`）、消えるのは通ったとき。
        居ない → 居る に変わるたびに伝え（立った時点で居ればすぐ）、居続けているあいだは繰り返さない。門は情動と
        同じで、「黙っていて」のあいだは控えて明けたら伝え、夜も鳴らす。LLM も TTS も通さない。黙っているかは dif が鳴らす
        ときに見て、止めたら None を返す（環-aw 第 5 段）。
        """
        told: set[str] = getattr(self, "_credit_told", set())
        self._credit_told = told
        if not self._someone_here():
            told.clear()  # 出て行った。次に来た人にまた伝える
            return
        try:
            alerts = credit.pending()
        except Exception:  # noqa: BLE001
            return
        told.intersection_update(alerts)  # 戻ったものは忘れる（また切れたら伝え直す）
        if not alerts:
            return
        gain = getattr(getattr(self._agent, "config", None), "tts_gain", 1.0)
        gain = float(gain) if isinstance(gain, (int, float)) else 1.0
        for name in sorted(alerts):
            if name in told:
                continue
            said: "bool | None" = False
            with contextlib.suppress(Exception):
                said = await self._dif.say_credit(name, gain=gain)
            if said is not None:
                told.add(name)  # 黙っていて dif が止めた（None）ときは、明けたら伝える

    def _may_notify(self) -> bool:
        """自分から知らせを話してよいか（音楽が鳴っていず、黙っていず、寝ていない）。確かめられなければ控える。"""
        sm = getattr(self._agent, "paju_state", None)
        try:
            if music_playing(self._agent):
                return False
            return sm is None or not (sm.silenced_outside() or sm.is_sleeping())
        except Exception:  # noqa: BLE001
            logger.warning(
                "知らせ：黙っているか寝ているかを確かめられないので控える", exc_info=True
            )
            return False

    async def _maybe_tell_prefetched(self) -> None:
        """先回りして調べておいたことを、そばに人が居れば知らせる（記-ag 段 3・`設計方針_先回りして調べておく`）。

        `DriveConfig.prefetch_check_sec` に 1 回、居て、寝ていず、音楽が鳴っていず、「黙っていて」のあいだでなければ、知らせ待ちのうち古くなっていないものを取り出し、`機器` の求めを積む。
        話すかと言い方は主LLM が決め、在席の門はいつものまま（`passes_gate` なし）。居ないあいだは知らせ待ちに残す。
        """
        now = time.monotonic()
        last = getattr(self, "_prefetch_checked_at", None)
        if last is not None and now - last < self._cfg.prefetch_check_sec:
            return  # DB を毎周は読まない
        if not self._someone_here():
            return
        self._prefetch_checked_at = now
        if not self._may_notify():
            return
        try:
            told_at = clock.now_utc()  # 古さの判定と言い方の書き換えで、同じ時計を読む
            whats = await asyncio.to_thread(prefetch.take_due, now=told_at)
        except Exception:  # noqa: BLE001
            logger.warning("先回りの知らせ待ちを読めなかった", exc_info=True)
            return
        if whats:
            logger.info("先回りして調べておいたこと %d 件を知らせる求めを積む", len(whats))
            self._dif.device(
                prefetch.KIND,
                prefetch.content(
                    whats,
                    now=told_at.astimezone(clock.local_tz()),
                    # W と同じ上限（`workspace.recall` と同じく既定の値を読む）。
                    max_days=MemoryConfig().relative_date_max_days,
                ),
            )

    async def _maybe_poll_football(self, now: float) -> None:
        """覚えている試合が終わったかを引き、終わったら先回りの知らせ待ちに載せる（知-by 段 2・`設計方針_サッカーの試合`）。

        `football_watch.POLL_SEC` に 1 回。始まった試合だけを、試合の番号で ESPN に聞く。知らせるのは先回りの知らせ（記-ag）の
        配り方のまま（居れば知らせ、居なければ来たときに、古くなれば捨てる）。読めなければ次の回にまた引く。
        """
        last = getattr(self, "_football_polled_at", None)
        if last is not None and now - last < football_watch.POLL_SEC:
            return
        self._football_polled_at = now
        tool = getattr(self._agent, "_football_tool", None)
        if tool is None:
            return
        at = clock.now_utc()
        try:
            ids = await asyncio.to_thread(football_watch.watched, at)
            if not ids:
                return
            got = await tool.events_by_id(ids)
            notices = await asyncio.to_thread(football_watch.settle, got, at)
        except Exception:  # noqa: BLE001
            logger.warning("サッカー：覚えている試合の終わりを確かめられなかった", exc_info=True)
            return
        told: list[str] = []
        for n in notices:
            item = {
                "what": n["what"],
                "at": at.isoformat(),
                "until": (at + football_watch.TELL_WITHIN).isoformat(),
            }
            # 載せられたものだけ見守りから外す（載せられなければ次の回にまた知らせる・約束を黙って落とさない）。
            if await asyncio.to_thread(prefetch.put, item, at):
                told.append(n["id"])
            else:
                logger.warning(
                    "サッカー：終わった試合を知らせ待ちに載せられなかった（次の回にまた）"
                )
        if told:
            if not await asyncio.to_thread(football_watch.forget, told, at):
                # 次の回にまた知らせ待ちに載せようとするが、同じ文は 2 度載らない（`prefetch.put`）。
                logger.warning(
                    "サッカー：知らせ待ちに載せた試合を見守りから外せなかった（次の回にまた）"
                )
            logger.info("サッカー：終わった %d 試合を知らせ待ちに載せた", len(told))

    def _start_face_home(self, now: float) -> None:
        """首を正面へ戻す回を、輪を待たせずに走らせる（着くまで数秒かかり、同じ輪のタイマーが遅れる）。前の回が続いていれば走らせない。"""
        if now - self._home_checked < _HOME_CHECK_SEC:
            return
        if self._home_task is None or self._home_task.done():
            self._home_checked = now
            self._home_task = asyncio.create_task(self._face_home_quietly(now))

    async def _face_home_quietly(self, now: float) -> None:
        try:
            await self._face_home(now)
        except Exception:  # noqa: BLE001
            logger.exception("首を正面へ戻せなかった（次の回にまた）")

    async def _face_home(self, now: float) -> None:
        """ふだんは正面を向く。正面を離れて `home_return_sec` たったら、黙って戻る（知-m・2027-01-02・本人）。

        頼まれて向いたときも、見回りで向いたときも同じ。数えるのは最後に首を動かした時から。考えているあいだと、窓が開いて
        いるあいだは待つ。起動してからまだ動かしていなければ、待たずに正面を向く。断られたら、同じ秒数だけ待ってまた試す。
        """
        agent = self._agent
        cfg, camera = agent.config.camera, getattr(agent, "_camera", None)
        home = next((p for p in agent._poses if p.name == cfg.home_pose), None)
        if camera is None or home is None:
            return
        at = await camera.position()
        if at is None:
            return
        if nearest_pose([home], at[0], at[1], cfg.pose_tolerance) is not None:
            return
        turned = camera.last_turned_at
        if turned is not None and now - turned < cfg.home_return_sec:
            return
        sm = agent.paju_state
        if not sm.is_head_idle() or sm.window_open_at(time.monotonic()):
            return
        logger.info("首を%sへ戻す：%s", home.name, await camera.move_to(home.pan, home.tilt))

    def _start_cl_poll(self, now: float) -> None:
        """cl の返事を引く回を、輪を待たせずに走らせる（口が遅いと、同じ輪のタイマーが遅れる）。前の回が続いていれば走らせない。

        端末に返せていないことを確かめるのも同じ回で順に行う（別々に走らせると、答えと「答えますか？」が続けて届く・環-br）。
        """
        if self._cl_task is None or self._cl_task.done():
            self._cl_task = asyncio.create_task(self._poll_cl_quietly(now))

    async def _poll_cl_quietly(self, now: float) -> None:
        try:
            tool = getattr(getattr(self, "_agent", None), "_cl_tool", None)
            if tool is not None:
                await tool.refresh_people(now)
            await self._maybe_poll_cl(now)
            await self._maybe_ask_owed(now)
        except Exception:  # noqa: BLE001
            logger.exception("cl：頼みの返事を引く回に失敗した（次の回にまた）")

    async def _maybe_poll_cl(self, now: float) -> None:
        """cl に頼んで答えの来ていない頼みの返事を引き、頼んだ人へ伝える（環-bj・環-bw・`設計方針_clに頼む`）。

        `cl_requests.POLL_SEC` に 1 回。家で頼んだことは、頼んだ人だと分かったときに伝える（`loop/asker_notice`）。頼んだ人の
        id が無い行（作り変える前の行）は、先回りの知らせ待ちに載せる。端末からの頼みは、その端末へ返す。cl が居なければ次の回にまた引く。
        """
        last = getattr(self, "_cl_polled_at", None)
        if last is not None and now - last < cl_requests.POLL_SEC:
            return
        self._cl_polled_at = now
        at = clock.now_utc()
        try:
            notices = await cl_requests.settle(at)
        except Exception:  # noqa: BLE001
            logger.warning("cl：頼み中の返事を確かめられなかった", exc_info=True)
            self._cl_polled_at = now + cl_requests.RETRY_SEC
            return
        sent: set[str] = self.__dict__.setdefault("_cl_sent", set())  # 端末へ送った頼み
        gone: list[str] = []
        told: list[str] = []
        asker: "AskerNotices | None" = getattr(self, "_asker", None)
        # 端末あては別の器にする。家で声にできずに待っているあいだも、端末への答えを止めない（環-bz）
        phones: "AskerNotices | None" = getattr(self, "_phones", None)
        if getattr(self, "_agent", None) is not None:  # 殻だけの器（試験）でも落ちない
            if asker is None:
                parts = (self._agent, self._ip, self._dif, self._may_notify)
                asker, phones = AskerNotices(*parts), AskerNotices(*parts)
                self._asker, self._phones = asker, phones
            # 知らせが無くても、だれが居たかを見ておく
            await asker.round(notices, now, at)
        for n in notices:
            if n["person"] and not n["device"]:
                continue
            if n["kind"] == "progress":
                # 端末へは答えだけを送る（受け取る側は、遅れて届いた最初の 1 通を答えとして扱う）。頼んだ人の分からない
                # 古い行でも、答えだけを伝える（載せると行が外れ、答えが来ない）。
                continue
            if n["device"]:
                # 端末からの頼みは、その端末へ返す。つながるまで頼み中のまま残し、家では言わない（2026-12-28 本人）。
                # 送るのは 1 度だけ（頼み中から外せないと、同じ答えを毎回読み上げる）。
                if n["id"] in sent or (phones is not None and phones.delivered(n)):
                    gone.append(n["id"])
                elif not await asyncio.to_thread(
                    device_owed.waiting, n["device"], at
                ) and self._ip.device_ready(n["device"], n["person"]):
                    # 「答えますか？」の答えを待つあいだは重ねない（「はい」がどちらへの答えか分からなくなる・環-br）。
                    # 端末は送る直前に見る（待つあいだに切れると、答えが消える）
                    if phones is not None and phones.to_device(n, now):
                        continue  # 主LLM が考えて伝える。送れたら、次の回に行を外す（環-bz）
                    sent.add(n["id"])
                    gone.append(n["id"])
                    await self._ip.tell_device_later(
                        n["device"],
                        n["what"],
                        n["person"],
                        request=n.get("request", ""),
                        name=n.get("name", ""),
                    )
                    logger.info("cl：頼みの答えを、頼んだ端末へ送った")
                continue
            item = {
                "what": n["what"],
                "at": at.isoformat(),
                "until": (at + cl_requests.TELL_WITHIN).isoformat(),
            }
            # 載せられたものだけ頼み中から外す（載せられなければ次の回にまた・約束を黙って落とさない）。
            if await asyncio.to_thread(prefetch.put, item, at):
                told.append(n["id"])
            else:
                logger.warning("cl：答えを知らせ待ちに載せられなかった（次の回にまた）")
                self._cl_polled_at = now + cl_requests.RETRY_SEC
        if told or gone:
            if not await asyncio.to_thread(cl_requests.forget, told + gone, at):
                logger.warning("cl：知らせた頼みを頼み中から外せなかった（次の回にまた）")
                self._cl_polled_at = now + cl_requests.RETRY_SEC
        if told:
            logger.info("cl：頼みの答え %d 件を知らせ待ちに載せた", len(told))

    async def _maybe_ask_owed(self, now: float) -> None:
        """端末に返せていないことがあり、そのあと端末がつながり直していたら、答えるかを 1 回だけ確かめる（環-br・`core/device_owed`）。"""
        last = getattr(self, "_owed_checked_at", None)
        if last is not None and now - last < device_owed.POLL_SEC:
            return
        self._owed_checked_at = now
        at = clock.now_utc()
        try:
            for item in await asyncio.to_thread(device_owed.due, at):
                device, person = str(item.get("device")), str(item.get("person") or "")
                since = self._ip.device_since(device)
                # つながったままなら聞かない（黙ったその場では聞き返さない・本人「イ」）。
                if since is None or since.isoformat() <= str(item.get("back") or item.get("at")):
                    continue
                if not self._ip.device_ready(device, person) or self._ip.device_heard_more(device):
                    continue
                if await asyncio.to_thread(device_owed.mark_asked, item, at):
                    if not self._ip.device_ready(device, person):  # 書くあいだに切れた・話し始めた
                        await asyncio.to_thread(device_owed.reopen, str(item.get("id")), at)
                        return
                    await self._ip.tell_device_later(device, device_owed.question(item, at), person)
                    logger.info("端末に返せていないこと（%s）を確かめた", item.get("kind"))
                return  # 1 回に 1 つ。残りは次の回に
        except Exception:  # noqa: BLE001
            logger.warning("端末に返せていないことを確かめられなかった", exc_info=True)

    def _notes_due(self, *, now: float) -> bool:
        """パジュ宛てのメモを読む頃合いか（`notes_watch.INTERVAL_SEC` に 1 回・知-g-ろ）。"""
        last = getattr(self, "_notes_checked_at", None)
        return (
            last is None or now - last >= notes_watch.INTERVAL_SEC
        )  # 起動直後に 1 回（前回値を持つため）

    async def _maybe_check_notes(self, now: float) -> None:
        if not self._notes_due(now=now):
            return
        self._notes_checked_at = now
        try:
            await notes_watch.check_notes(self._ip)
        except Exception as e:  # noqa: BLE001
            logger.warning("パジュへのメモの確認に失敗: %s", e)

    def _schedule_due(self, *, now: float) -> bool:
        """家族の予定を先読みする頃合いか（`schedule_watch.INTERVAL_SEC` に 1 回・起動直後にも 1 回・情-q）。"""
        last = getattr(self, "_schedule_checked_at", None)
        return last is None or now - last >= schedule_watch.INTERVAL_SEC

    async def _maybe_check_schedule(self, now: float) -> None:
        if not self._schedule_due(now=now):
            return
        self._schedule_checked_at = now
        try:
            await schedule_watch.check_schedule(self._ip)
        except Exception:  # noqa: BLE001
            logger.warning("家族の予定の先読みに失敗した", exc_info=True)

    def _fire_timers(self) -> None:
        """due を過ぎたタイマーを鳴らす（知-n）。器が無ければ何もしない。"""
        tool = getattr(self._agent, "_timer_tool", None)
        if tool is None:
            return
        try:
            cfg = getattr(self._agent, "config", None)
            ring = getattr(cfg, "timer_ring_sec", 0.0)
            gain = getattr(cfg, "timer_voice_gain", 1.0)
            quiet = False
            with contextlib.suppress(Exception):
                quiet = bool(self._agent._in_quiet_hours())
            with contextlib.suppress(Exception):  # 山谷の形（8 秒で小さく・25 秒で戻す）
                self._ip._dif.configure_ring(
                    soft_after=getattr(cfg, "ring_soft_after_sec", 8.0),
                    soft_until=getattr(cfg, "ring_soft_until_sec", 25.0),
                    soft_gain=getattr(cfg, "ring_soft_gain", 0.1),
                )
            timer_watch.fire_due(
                tool.store(),
                self._ip._dif,
                ring_sec=float(ring) if isinstance(ring, (int, float)) else 0.0,
                quiet=quiet,
                gain=float(gain) if isinstance(gain, (int, float)) else 1.0,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("タイマーの確認に失敗: %s", e)
        # アラーム（知-q・別物・別の器）。同じ tick から。
        alarm_tool = getattr(self._agent, "_alarm_tool", None)
        if alarm_tool is not None:
            try:
                cfg = getattr(self._agent, "config", None)
                ring = getattr(cfg, "alarm_ring_sec", 0.0)
                gain = getattr(cfg, "timer_voice_gain", 1.0)
                quiet = False
                with contextlib.suppress(Exception):
                    quiet = bool(self._agent._in_quiet_hours())
                alarm_watch.fire_due(
                    alarm_tool.store(),
                    self._ip._dif,
                    ring_sec=float(ring) if isinstance(ring, (int, float)) else 0.0,
                    quiet=quiet,
                    gain=float(gain) if isinstance(gain, (int, float)) else 1.0,
                )
            except Exception as e:  # noqa: BLE001
                logger.warning("アラームの確認に失敗: %s", e)
        # ストップウォッチの寿命（知-u・別物・別の器）。同じ tick からだが、表を見るのは 60 秒に 1 度で足りる。
        sw_tool = getattr(self._agent, "_stopwatch_tool", None)
        if sw_tool is not None and time.monotonic() - self._stopwatch_checked >= 60.0:
            self._stopwatch_checked = time.monotonic()
            cfg = getattr(self._agent, "config", None)
            max_sec = getattr(cfg, "stopwatch_max_sec", 6 * 3600.0)
            task = asyncio.ensure_future(
                stopwatch_watch.expire(
                    sw_tool.store(),
                    self._agent._oif,
                    max_sec=float(max_sec) if isinstance(max_sec, (int, float)) else 6 * 3600.0,
                )
            )
            self._background.add(task)
            task.add_done_callback(self._background.discard)
        # 音楽の寿命（知-aa・30 分）。同じ tick から。止めたら一言言う（本人の決定）。
        music_tool = getattr(self._agent, "_music_tool", None)
        if music_tool is not None and time.monotonic() - self._music_checked >= 30.0:
            self._music_checked = time.monotonic()
            music_task = asyncio.ensure_future(self._check_music())
            self._background.add(music_task)
            music_task.add_done_callback(self._background.discard)

    async def _check_music(self) -> None:
        """鳴っているあいだの様子を読んで記録し（知-aa 段 2）、30 分たっていたら止めて一言言う。

        先に様子を読む。鳴り終わっていれば印が下りるので、30 分の一言は言わない（もう鳴っていない）。
        記録は求めを立てない口（`DIF.record`）——曲が変わるたびに考え始めないように。
        """
        tool = getattr(self._agent, "_music_tool", None)
        state = getattr(self._agent, "_music_state", None)
        if tool is None or state is None:
            return
        with contextlib.suppress(Exception):
            await music_watch.observe(
                io=tool._io,
                bus=tool._bus(),
                state=state,
                record=lambda text: self._dif.record("音楽", text),
            )
        with contextlib.suppress(Exception):
            await music_watch.check_music_expired(
                io=tool._io,
                bus=tool._bus(),
                state=state,
                now=time.time(),
                say=lambda text: self._dif.device("音楽", text, passes_gate=True),
            )

    async def _copy_gate(self) -> None:
        """耳の入口の持ち主（`agent.mic_gate_reason`）を読み、状態図の入口へ写す（決定ギ）。輪が回るたび（0.5 秒ごと）。
        同じなら状態図は何もしない。読めない・状態図が無いなら写さない（輪は止めない）。"""
        agent = self._agent
        sm = getattr(agent, "paju_state", None)
        gate = getattr(agent, "mic_gate_reason", None)
        if sm is None or not callable(gate):
            return
        try:
            reason = gate()
            await sm.copy_gate(reason if isinstance(reason, str) else "")
        except Exception:  # noqa: BLE001
            logger.warning("耳の入口を写せなかった", exc_info=True)

    async def _copy_ring(self) -> None:
        """知らせの音の持ち主（`agent.timer_ringing`、dif の鳴らしている仕事）を状態図へ写す（環-aw 第 6 段）。写すのは
        ここだけで、輪が回るたび（0.5 秒ごと）。読めない・状態図が無いなら写さない（輪は止めない）。"""
        agent = self._agent
        sm = getattr(agent, "paju_state", None)
        ringing = getattr(agent, "timer_ringing", None)
        if sm is None or not callable(ringing) or not hasattr(sm, "copy_ring"):
            return
        try:
            await sm.copy_ring(lambda: bool(ringing()))
        except Exception:  # noqa: BLE001
            logger.warning("知らせの音を写せなかった", exc_info=True)

    async def _copy_song(self) -> None:
        """歌の持ち主（`agent._music_state`、パジュがかけた音楽の鳴っている印と絞りの基準）を状態図へ写す（環-aw 第 6 段
        項目 3）。写すのはここだけで、輪が回るたび（0.5 秒ごと）。状態図が無いなら写さない（輪は止めない）。"""
        from .paju_state import song_of

        agent = self._agent
        sm = getattr(agent, "paju_state", None)
        if sm is None or not hasattr(sm, "copy_song"):
            return
        try:
            await sm.copy_song(lambda: song_of(getattr(agent, "_music_state", None)))
        except Exception:  # noqa: BLE001
            logger.warning("歌を写せなかった", exc_info=True)

    async def _maybe_sleep(self) -> None:
        """眠くて頭が何もしていなければ、寝ているへ移って内省を回し、終えたら（落ちても）起きる（決定ダ、ナ、ク）。
        状態図が無ければ何もしない（rest の発火の口が、すぐ内省する）。"""
        sm = getattr(self._agent, "paju_state", None)
        if sm is None:
            return
        if music_playing(self._agent):
            # 鳴っているあいだは眠らず、眠いを持ち越す（どの軸も何もしない・環-ba。2026-11-18 本人の決定）
            return
        try:
            asleep = await sm.fall_asleep()
        except Exception:  # noqa: BLE001
            logger.warning("眠れなかった（内省は次の輪で見直す）", exc_info=True)
            return
        if not asleep:
            return
        logger.info("Drive fired: rest → 内省パスへ（寝ている）")
        try:
            await run_rest_pass(self._agent)
        finally:
            try:
                await sm.wake_up()
            except Exception:  # noqa: BLE001
                logger.warning("起きたことを状態図へ送れなかった", exc_info=True)

    async def _run(self) -> None:
        last = time.monotonic()
        waited = False
        while True:
            try:
                await asyncio.sleep(self._period)
                now = time.monotonic()
                dt, last = now - last, now
                self.scan_presence()
                await self._maybe_tell_credit()
                # 試合の終わりを先回りの知らせより先に見る（載せた知らせを、知らせる頃合いならこの周のうちに知らせる）。
                await self._maybe_poll_football(now)
                self._start_cl_poll(now)
                self._start_face_home(now)
                await self._maybe_tell_prefetched()
                await self._maybe_check_notes(now)
                await self._maybe_check_schedule(now)
                self._fire_timers()
                # 鳴らしたあとに写す（鳴ったタイマーは入口を閉じない・決定ギ）
                await self._copy_gate()
                await self._copy_ring()
                await self._copy_song()
                # 眠くて頭が何もしていなければ、ここで眠って内省する（決定ダ、ナ）。内省のあいだは、いままでどおり輪が止まる
                await self._maybe_sleep()
                talking = get_shared_voice_guard().others_talking(self._cfg.talk_pause_sec)
                firing, accumulated = await step_drives(
                    dt,
                    last_human_at=getattr(self._agent, "_last_human_at", None),
                    occupied=self._someone_here(),  # BOND は映っているときだけ（出-as）
                    hold_bond=talking,  # 家族の話に割り込まない（出-ff）
                )
                waiting = talking and accumulated.bond >= self._cfg.theta_fire
                if waiting and not waited:
                    logger.info("tonic 家族が話しているので、bond は話の切れ目を待つ")
                waited = waiting
                if not firing.any:
                    continue
                if not self._cfg.autonomous:
                    logger.debug(
                        "Drive fired: %s（DRIVE5_AUTONOMOUS が off なので積まない）",
                        select_fired_axis(firing, accumulated),
                    )
                    continue
                axis = select_fired_axis(firing, accumulated)
                if axis is None:
                    continue
                if music_playing(self._agent):
                    # 鳴っているあいだは名前の無い声を聞かないので、話しかけても返事を受けられない。どの軸も何もせずに
                    # 終える（環-ba・2026-11-15 本人の決定）。溜まった情動は `step_drives` でもう戻っている。rest は
                    # イベントループを通らずここから内省へ回るので、止めるのはこの口。
                    logger.info("Drive fired: %s → 音楽が鳴っているので何もせずに終える", axis)
                    continue
                if axis == "rest":
                    # REST は人が居ても内省へ回す（出-ay 段 5a・2026-10-10 本人の決定ウ）。以前は誰も居ないときだけで、
                    # 人が居ると調停へ積み、表に無い軸として古い問いに落ちていた。人が居るときに回すと、その日の要約が
                    # 途中で切れうることと、約 2 分半ほかの情動が発火しないことを受け入れた。
                    sm = getattr(self._agent, "paju_state", None)
                    if sm is None:
                        # 状態図の無い構成（試験の装置など）は、いままでどおりすぐ内省する
                        logger.info("Drive fired: rest → 内省パスへ")
                        await run_rest_pass(self._agent)
                        continue
                    # 眠いを置くだけ。眠るのは、頭が何もしていないになった輪で（求めを閉じるまで持ち越す・決定ナ）。
                    # 待つあいだも輪は止めない（タイマーの見張りを遅らせない・決定ダ）
                    logger.info("Drive fired: rest → 眠い（頭が何もしていなければ内省パスへ）")
                    sm.feel_sleepy()
                    continue
                prompt = inner_voice_for(axis, self._cfg)
                logger.info("Drive fired: %s → QA へ積む%s", axis, self._solitude_note(axis))
                self._aif.fire(Firing(axis=axis, inner_voice=prompt))
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                # 自律は落とさない（アイドルが止まると何も起きなくなる）。
                logger.exception("tonic tick に失敗: %s", e)
