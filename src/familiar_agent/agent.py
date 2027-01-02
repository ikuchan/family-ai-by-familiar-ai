"""Core agent loop - ReAct pattern with real-world tools."""

from __future__ import annotations
import asyncio
import contextlib
import logging
import math
import os
import re
import time
from collections.abc import Callable, Coroutine
from pathlib import Path

from .core import family_now, parsing  # noqa: E402  ME.md/FAMILY.md/話者接頭辞の純粋パーサ
from .core.music_state import MusicState, playing  # noqa: E402  音楽の状態（知-aa）
from .core.helpers import (  # noqa: F401,E402  切り出した純関数。内部利用＋既存の import 経路を保つ再輸出
    _call_optional_async,
    _noop_list,
    _noop_str,
    format_present_ctx,
)
from typing import TYPE_CHECKING, Any, AsyncGenerator

from .backends import create_backend, create_scene_backend, create_utility_backend
from .core.context_parts import Stance as _Stance
from .config import AgentConfig, DriveConfig
from .relationship import PersonRegistry
from .routines import quiet_hours_rule
from .io.aif import AIF, Nudge
from .io.oif import MI, OIF, Recalled
from .drive_register import AiDrivers, load_current_drives
from .mood_register import MoodPAD, load_current_esteem
from .core.turn_emotion import TurnContext, w_mean
from .poses import Pose, build_pose_registry, parse_poses
from .occupancy_sensor import OccupancySensor
from .memory_worker import MemoryJobWorker
from .tools.camera import CameraTool
from .tools.deferred_fetch import DeferredFetchTool
from .tools.deferred_search import DeferredSearchTool
from .tools.memory import MemoryTool, ObservationMemory
from .person_memory_manager import AGENT_SELF_ID, DEFAULT_PERSON_ID, PersonMemoryManager
from .recognition.motion_events import MotionEventWatcher
from .recognition.person_detector import PersonDetector
from .recognition.visual_encoder import VisualEncoder
from .store.pose_norms import PoseNormStore
from .tools.stt import STTTool
from .core.confirm_state import PendingConfirm
from .core.device_place import Where
from .tools.alarm import AlarmTool
from .tools.print_tool import PrintTool
from .tools.football import FootballTool
from .tools.news import NewsTool
from .tools.ask_cl import AskClTool
from .tools.weather import WeatherTool
from .core.measure import default_base_dir
from .core import confirm_state
from .tools.stopwatch import StopwatchTool
from .tools.timer import TimerTool
from .tools.tts import TTSTool
from .loop.evaluator import Evaluator
from .mcp_client import CallResult, MCPClientManager, _resolve_config_path
from .capability_state import load_summary
from .core.redact import tag
from .store import clock

if TYPE_CHECKING:
    from .core.search_relevance import Checked

logger = logging.getLogger(__name__)


_MORNING_CONTEXT_MAX_CHARS = 2600
#: 音楽が鳴っているときの `mic_gate_reason`。状態図の写す口（`PajuState.copy_gate`）だけが、これと同じかで入口の写しを
#: 決める（タイマーの名前に「音楽」が入っても取り違えない・環-aw 第 3 段）。
MUSIC_GATE_REASON = "音楽が鳴っている"
_CACHE_HEARTBEAT_INTERVAL = 240  # 4 min; Anthropic cache TTL is 5 min
_DEFAULT_TOOL_TIMEOUT = 20.0
_TOOL_TIMEOUTS: dict[str, float] = {
    "see": 12.0,
    "look": 8.0,
    "say": 60.0,
    "recall": 20.0,
    "read_file": 30.0,
    "edit_file": 30.0,
    "glob": 20.0,
    "grep": 20.0,
    "bash": 45.0,
}

# ── Thinking-mode switching ──────────────────────────────────────────────────
# Accepts:  /think [on|off|adaptive|disabled|status]
#           Natural-language standalone instructions (exact match)
_THINK_COMMAND_RE = re.compile(
    r"^/think(?:\s+(on|off|adaptive|disabled|status))?$",
    re.IGNORECASE,
)
# Exact natural-language phrases that toggle thinking (only when the ENTIRE
# message matches — avoids false positives mid-sentence)
_THINK_ON_EXACT = frozenset(
    {
        "深く考えて",
        "深く考えてください",
        "よく考えて",
        "じっくり考えて",
        "thinking on",
        "enable thinking",
    }
)
_THINK_OFF_EXACT = frozenset(
    {
        "考えなくていい",
        "考えなくていいです",
        "すぐに答えて",
        "シンプルに答えて",
        "thinking off",
        "disable thinking",
        "no thinking",
    }
)
# Patterns that hint a query benefits from deeper reasoning.
# Matched against user_input to auto-enable adaptive thinking for that turn.
_COMPLEX_QUERY_RE = re.compile(
    r"なぜ|どうして|どのように|仕組み|原因|理由|分析|設計|アーキテクチャ|"
    r"アルゴリズム|最適化|証明|数学的|数式|デバッグ|実装|比較|評価|検討|"
    r"問題を|解決策|トレードオフ|メリット|デメリット|"
    r"why\b|how does|explain|analyze|design|debug|implement|compare|"
    r"calculate|algorithm|architect|optimize|trade.?off",
    re.IGNORECASE,
)

# ── Speaker identification ───────────────────────────────────────────────────
# Message prefix formats:
#   [太郎] こんにちは    →  speaker=太郎, text="こんにちは"
#   @Yuki: どうした？   →  speaker=Yuki,  text="どうした？"
# /speaker [name]  — set session-default speaker
# 区切りは半角空白のほか、全角空白と中黒（・）も通す。日本語入力のままスペースを押すと「・」に
# なり、`/speaker・` が普通の発話として記憶に残った（2026-09-15 実機）。
_SPEAKER_COMMAND_RE = re.compile(r"^/speaker(?:[\s　・]+(.*))?$", re.IGNORECASE)
_RELOAD_COMMAND_RE = re.compile(r"^/reload$", re.IGNORECASE)
# /voice 名前——その人の声を登録する受付を開く（知-ai・最初の登録）。
_VOICE_COMMAND_RE = re.compile(r"^/voice(?:[\s　・]+(.*))?$", re.IGNORECASE)
# /mic on——タイマー中でも聞く（知-o 段 5・LLM を通さない）。声では開けない（聞いていない）。
_MIC_COMMAND_RE = re.compile(r"^/mic[\s　・]+on$", re.IGNORECASE)
#: `/season clear`——いまの季節とまわりを消す（知-ac・人が直す道は消すことだけ）。
_SEASON_COMMAND_RE = re.compile(r"^/season[\s　・]+clear$", re.IGNORECASE)
# /alarm stop [id]——LLM を通さずアラームを止める（知-q）。
_ALARM_COMMAND_RE = re.compile(r"^/alarm[\s　・]+stop(?:[\s　・]+(.+))?$", re.IGNORECASE)
# /stopwatch stop [id]——LLM を通さずストップウォッチを止める（知-u・タイマーとは別物）。
_STOPWATCH_COMMAND_RE = re.compile(r"^/stopwatch[\s　・]+stop(?:[\s　・]+(.+))?$", re.IGNORECASE)
_TIMER_COMMAND_RE = re.compile(
    r"^/timer[\s　・]+(stop|pause|resume)(?:[\s　・]+(.+))?$", re.IGNORECASE
)  # pause／resume は 2026-09-18（知-o 段 4）
_COMMAND_TAIL = " \t　・。、．"


def _command_text(user_input: str) -> str:
    """命令の文字列を整える：前後の空白と、**末尾の区切り文字**（・。、．）を落とす（環-o・2026-09-18）。

    Mac の Chrome（リモートデスクトップ）→ ibus-mozc → Qt の経路で、Enter の確定時に末尾へ「・」が
    付く（`/timer resume・`・09-15 の `/speaker・` と同じ）。原因は未特定で、命令として読めず会話入力へ
    落ちるとタイマーの沈黙に飲まれる。`/` で始まるものだけ整え、会話の文には触らない。
    """
    s = user_input.strip()
    return s.rstrip(_COMMAND_TAIL) if s.startswith("/") else s


def _loop_dif(agent):
    """タイマーの音を鳴らす DIF。ループ（`_info_processing`）が持つ（`agent` には `_dif` が無い）。無ければ None。"""
    return getattr(getattr(agent, "_info_processing", None), "_dif", None)


# Day summary prompt — condense a day's observations into a diary-like entry


def _device_speaker(agent) -> "tuple[str | None, str] | None":
    """端末の求めの話者（人物 id と呼び名）。家の求めや、ループが無ければ None（端-b 段 1-ろ-3）。

    判定は `InformationProcessing._device_speaker` の 1 か所。ループは器の `__dict__` から引く（試験の偽の器は
    ループを持たないので、家の求めとして読む）。
    """
    ip = agent.__dict__.get("_info_processing")
    return ip._device_speaker() if ip is not None else None


class EmbodiedAgent:
    """Real-world exploration agent using a pluggable LLM backend."""

    def __init__(self, config: AgentConfig):
        self.config = config
        # 端末の口の設定（端-b 段 1-ろ-4）。口そのものは起動（`start_autonomy`）で立てる。ここは別スレッドで組まれるので。
        link = getattr(config, "device_link", None)
        self._device_link_config = link if getattr(link, "enabled", False) else None
        self.backend = create_backend(config)
        self._utility_backend = create_utility_backend(config) or self.backend
        # 判定の口（出-au 段 5・環-bi）。`judge_model` が "gemini" なら Gemini Decision 2 に聞き、聞けなければ Jev。
        # 名前は `_jev` のまま（判定の側は `available` と `ask` だけを使う）。鍵が無ければ呼ばず、判定ごとの倒し先へ倒す。
        from .backends.judge import make_judge

        self._jev = make_judge(config)
        self._scene_backend = create_scene_backend(config) or self._utility_backend
        self._background_tasks: set[asyncio.Task[None]] = set()
        #: パジュの状態図（`loop/paju_state.PajuState`）。黙っている依頼の持ち主で、ループが作るときに置く（環-aw 第 2 段
        #: 項目 4）。ループの無いとき（試験）は None で、タイマーの沈黙は何もしない。
        self.paju_state: Any = None
        self.messages: list = []
        self._session_input_tokens: int = 0
        self._session_output_tokens: int = 0

        self._camera: CameraTool | None = None
        self._tts: TTSTool | None = None
        self._stt: STTTool | None = None
        self._me_md: str = self._load_me_md()  # loaded once; restart to pick up changes
        self._family_md: str = self._load_family_md()  # loaded once; restart to pick up changes
        # 家族以外で知っている人（知-ab・`PEOPLE.md`）。人物表には入れない（その人専用の記憶は溜めない・本人の決定ア）。
        self._people_md: str = self._load_person_md("PEOPLE.md")

        # Auto-populate names from MD files when env vars are not explicitly set
        # 名前の正本は `ME.md`（「名前： …」）。env や設定画面からは与えない。
        me_names = parsing.parse_me_names(self._me_md)
        if me_names:
            config.agent_names = me_names
            config.agent_name = me_names[0]
        self._memory = ObservationMemory()
        self._memory_worker = MemoryJobWorker(self._memory)
        self._pmm = PersonMemoryManager(self._memory)
        self._pmm.set_family_md(self._family_md)  # 人を指す言葉を名前に直す材料（知-af）
        # **記憶ストア O との唯一の出入り口**（`設計図` ③-2・環-e-い）。書き込み・関係・
        # 埋め込みはここを通る（想起はまだ——器が違う）。**どの面へ書くかは `writer_id` が
        # 決める**ので、載せる記憶は基底でよい。読むときの面は `View.viewpoint` が言い、
        # **人ごとの実体は `pmm` が持つ**（1人につき1つ。口が作り直すと実体が増える）。
        self._oif = OIF(
            self._memory,
            for_person=self._pmm.get_memory_for,
            names=lambda: self.config.agent_names,
        )
        self._memory_tool = MemoryTool(self._pmm)
        self._occupancy_sensor: OccupancySensor | None = None
        # `/voice 名前` の受付（呼びかけ名, 人物 id, 開いた時刻, 締め切り）。知-ai・最初の声の登録。時刻は話し始めと
        # 同じ `time.monotonic()`（知-au）。
        self._voice_enroll: "tuple[str, str, float, float] | None" = None
        # 人検出（YOLO）。在席と `see` の即席の意味づけで共有（カメラが無ければ None）。
        self._person_detector: PersonDetector | None = None
        # 見えのエンコーダ（DINOv2）。起動時に温めるため参照を持つ。
        self._visual_encoder: VisualEncoder | None = None
        self._motion_events: MotionEventWatcher | None = None

        self._mcp: MCPClientManager | None = None
        self._persons = PersonRegistry(default_name=config.companion_name)
        # T との行き来はこの口へ集める（`設計図` ③-2 の4つの口）。I はループが
        # 立ち上がる前のターンでも Nudge を返すので、ここで持たせる。
        self._aif = AIF(None)
        self._schedule_rule = quiet_hours_rule()
        # タイマー（知-n）。器は表 `timers`、記録は O の `予定`。静穏時間・沈黙の依頼に掛かるものは
        # 確かめてから掛ける。止める口は道具 `cancel_timer` と命令 `/timer stop`。
        self._timer_tool = TimerTool(
            store=self._timer_store,
            oif=self._oif,
            speaker=self._speaker_name_if_known,
            quiet=lambda: self._schedule_rule,
            silence_active=self._silence_active_now,
            hush=self._hush_for_timer,
            unhush=self._unhush_timer,
            on_cancel=self._stop_timer_ring,
            ask=self.ask_confirm,
        )
        # アラーム（知-q・2026-09-18）。タイマーとは別物：表 `alarms`・黙らない・聞かない状態にしない・
        # 確認は静穏時間だけ。止める口は道具 `cancel_alarm` と命令 `/alarm stop`。
        self._alarm_tool = AlarmTool(
            store=self._alarm_store,
            oif=self._oif,
            speaker=self._speaker_name_if_known,
            quiet=lambda: self._schedule_rule,
            on_cancel=self._stop_timer_ring,
            ask=self.ask_confirm,
        )
        # 印刷（知-bo 段 2・2026-11-22）。主LLM だけが呼ぶ。刷る前に題を言って 1 回確かめる（タイマーと同じ預かり）。
        self._print_tool = PrintTool(
            oif=self._oif,
            speaker=self._speaker_name_if_known,
            printer=str(getattr(config, "printer_name", "") or ""),
            folder=default_base_dir() / "print",
            ask=self.ask_confirm,
        )
        # 天気（知-bx・2026-12-07）。気象庁とウェザーニュースを読む。地点は `ME.md` の「天気のページ」（読み直しにも付いていく）。
        self._weather_tool = WeatherTool(me_md=lambda: self._me_md)
        # サッカーの試合（知-by・2026-12-10）。結果・日程・順位を ESPN から読む。対象は `ME.md` の「見ているサッカー」。
        self._football_tool = FootballTool(me_md=lambda: self._me_md)
        # ニュースの見出し（知-ca 段 2・2026-12-18）。Google ニュースのトピックのページを読む（検索 RSS は robots.txt が禁じる）。
        self._news_tool = NewsTool()
        # cl に頼む（環-bj・2026-12-18）。頼んだ人は、分かっているときだけの話し手（分からなければ送らない・決定 6）。
        self._cl_tool = AskClTool(
            speaker=self._speaker_name_if_known,
            judge=self._jev,
            device=self._asking_device,
            said=lambda: self._info_processing.said_so_far(),
        )
        # ストップウォッチ（知-u・2026-09-18）。タイマーとは別物：表 `stopwatches`・鳴らない・確認しない・
        # 黙らない・同時 1 本・寿命 6 時間で T が止める。止める口は道具 `stop_stopwatch` と命令 `/stopwatch stop`。
        self._stopwatch_tool = StopwatchTool(
            store=self._stopwatch_store,
            oif=self._oif,
            speaker=self._speaker_name_if_known,
            max_sec=float(getattr(config, "stopwatch_max_sec", 6 * 3600.0)),
        )
        # 音楽（知-aa 段 1・2026-09-21）。`spotifyd` を MPRIS で操る。`MUSIC.md` が無ければ器を作らない
        # （道具も渡らない）。鳴っているあいだの状態（いつ始めたか）はここが持ち、寿命と門が見る。
        self._music_state = MusicState()
        self._music_tool = self._build_music_tool()

        # Mood persistence (Phase 2 companion-likeness)
        self._mood: str = "neutral"
        self._mood_intensity: float = 0.0
        self._mood_set_at: float = time.time()

        # Deferred pre-response caches (computed in post-response, used next turn)

        # 定点。設定の定点から始め、カメラの ONVIF が繋がったときにプリセットを足す（`_on_camera_connected`・知-bw）。
        self._poses: list[Pose] = parse_poses(self.config.camera.poses)

        self._init_tools()

    async def poses(self) -> list[Pose]:
        """定点の一覧。在席マップ・norm・見回りが同じものを使う。

        覚えたものを返すだけで、カメラには聞かない（反復も、在席センサの 3 秒ごとの確かめも、ここで ONVIF を待たない）。
        読むのは `_on_camera_connected`。
        """
        return self._poses

    def _on_neck(self, event: str) -> None:
        """カメラが首を動かし始めた・終えた（`neck_began`・`neck_ended`）を、状態図の体へ送る（環-aw 第 7 段）。

        カメラは待たない（`look` を状態図の順番で遅らせない）。送る仕事は 1 本ずつ順に回す（始めと終わりを入れ替えない）。
        首の事象どうしの順番だけを守り、求めの事象（開く・閉じる）との前後は保たない（状態図の順番がふさがっていると、首の
        始めが求めの閉じより後に届くことがある。受け入れる）。止めるときに残った送りは待たない。状態図が無ければ何もしない。
        """
        sm = getattr(self, "paju_state", None)
        if sm is None:
            return
        before = getattr(self, "_neck_tail", None)

        async def _send() -> None:
            if before is not None and not before.done():
                await asyncio.wait({before})
            try:
                await sm.fire(event)
            except Exception:  # noqa: BLE001
                logger.warning("状態図へ首の %s を送れなかった", event, exc_info=True)

        with contextlib.suppress(RuntimeError):  # 走っている loop が無ければ送らない
            self._neck_tail = asyncio.get_running_loop().create_task(_send())

    async def _on_camera_connected(self) -> None:
        """カメラの ONVIF が繋がった（事象）。プリセットを読み、設定の定点と合わせて覚え、`look` の行き先として配る。

        起動のときにカメラがまだ繋がらないと、プリセットが読めず、定点 0 件のまま覚えて在席センサが黙って止まり、あとで
        ONVIF が繋がっても誰も読み直さなかった（11/23 の 22:12・23:04・23:56 の起動・知-bw）。いまは、繋がったときに
        読む。繋がるのは、起動のとき（`start_autonomy`）、動体イベントの見張りの取り直し（`_connected_onvif`）、首を動かす
        求めと向きを読む求め（`CameraTool` の `move_to`、`position`）のどれかで、どの道でも `CameraTool.on_connected`
        （`start_autonomy` で渡す）を 1 回通る。繋がった回に限り、繋いだ道でプリセットの読み 1 回を待つ。定点を使う側
        （在席センサと反復の向きの読み、`look`）はどれも ONVIF が要るので、繋がる前の定点は使われない。

        プリセットを読めなかったときは、覚えた定点を上書きしない。読むのは繋がった回の 1 回だけで、読めなければ次に
        繋がるまで読み直さない。在席センサは定点を毎回聞くので、足したものは次の確かめから地図に入る。2 回走っても
        同じ結果になる。
        """
        cam = self.config.camera
        poses, read = await build_pose_registry(cam.poses, self._camera, cam.pose_tolerance)
        if read:
            self._poses = poses
        if self._camera is not None:
            # `look` はこの一覧から選んで絶対移動する（道具の定義の enum にもなる）。
            self._camera.set_poses(self._poses)

    def _spawn_background_task(self, coro: Coroutine[Any, Any, None], *, name: str) -> None:
        """Run non-critical post-turn work off the response critical path."""
        tasks = getattr(self, "_background_tasks", None)
        if tasks is None:
            tasks = set()
            self._background_tasks = tasks
        task = asyncio.create_task(coro, name=name)
        tasks.add(task)

        def _done(done_task: asyncio.Task[None]) -> None:
            tasks.discard(done_task)
            try:
                exc = done_task.exception()
            except asyncio.CancelledError:
                return
            if exc is not None:
                logger.warning("Background task %s failed: %s", name, exc, exc_info=exc)

        task.add_done_callback(_done)

    async def _drain_background_tasks(self, timeout: float = 6.0) -> None:
        """Wait briefly for background work to finish during shutdown."""
        tasks = getattr(self, "_background_tasks", None)
        if not tasks:
            return
        pending = {task for task in tasks if not task.done()}
        if not pending:
            return
        done, still_pending = await asyncio.wait(pending, timeout=timeout)
        for task in done:
            try:
                task.result()
            except asyncio.CancelledError:
                pass
            except Exception as exc:  # noqa: BLE001
                logger.warning("Background task failed during drain: %s", exc)
        if still_pending:
            for task in still_pending:
                task.cancel()
            await asyncio.gather(*still_pending, return_exceptions=True)

    def _drive_config(self) -> DriveConfig:
        cfg = getattr(self, "_drive_cfg_cache", None)
        if cfg is None:
            cfg = self._drive_cfg_cache = DriveConfig()
        return cfg

    async def _maybe_discharge_satisfied_drives(
        self,
        *,
        user_input: str,
        final_text: str,
        emotion_pad: "MoodPAD | None",  # 未測定でありうる（050）
        memories: "list[Recalled] | None",
        camera_used: bool,
    ) -> None:
        """ターン完了時、満たされた drive を軽量LLMで判定し発火時と同じ全放電で沈静化する。

        ゲートは drive 値でなく W/MI（memories）・E（PAD 距離）・行動から作る（鎮静対象を
        その値でゲートする循環を避ける）。既定 off。応答クリティカルパス外（本 pipeline 内）。
        """
        cfg = self._drive_config()
        if not cfg.satisfy_llm:
            return
        from .core.drive_satisfaction import (
            SATISFIABLE_AXES,
            apply_satisfaction,
            pad_distance,
            satisfaction_gate,
        )
        from .core.structured_ask import ask_subset

        # 中立からのズレ＝affect の大きさ（上下両方向）。**未測定なら 0**（050）——
        # 測れていないものを「中立だった」と読んで沈静化の判断に使わない。
        pad_move = 0.0 if emotion_pad is None else pad_distance(emotion_pad, MoodPAD())
        if not satisfaction_gate(
            memories_nonempty=bool(memories),
            pad_move=pad_move,
            action_used=camera_used,
            cfg=cfg,
        ):
            return

        prompt = (
            "次の対話ターンで、エージェント自身のどの欲求が『満たされた』かを判定してください。\n"
            "欲求は3つ：seeking（探索・好奇心）／bond（つながり・絆・認めてもらうこと）／"
            "safety（安全・安心）。\n"
            "満たされたものだけを小文字の名前で列挙し、無ければ none とだけ答えてください。\n"
            f"[ユーザー] {user_input[:400]}\n[エージェント] {final_text[:400]}"
        )
        # rest を除く 3 軸のうち当てはまるものを列挙させる（出-d）。「無ければ none」と聞いているので、
        # **空集合は取れた答えであって失敗ではない**。読めなかったときは `None` が返る。
        # **パジュとして立つ。** 自分の欲求が満たされたかは、自分にしか分からない。
        axes = await ask_subset(
            self._utility_backend,
            prompt,
            choices=frozenset(SATISFIABLE_AXES),  # rest は会話で満たされない（2026-10-07）
            max_tokens=32,
            system=self._stance_context(_Stance.PAJU),
        )
        if not axes:
            return

        from .db import get_db
        from .drive_register import load_drives, save_drives

        try:
            db = get_db()
            with db.lock:
                conn = db.conn()
                drives = load_drives(conn)
                drives = apply_satisfaction(drives, axes)
                save_drives(conn, drives)
                conn.commit()
            logger.info("Drive satisfied → discharged: %s", sorted(axes))
        except Exception as e:  # noqa: BLE001
            logger.warning("satisfaction discharge persist failed: %s", e)

    async def _run_post_response_pipeline(
        self,
        *,
        user_input: str,
        final_text: str,
        camera_used: bool,
        arousal: float = 0.0,
        memories: "list[Recalled] | None" = None,
        exchange_id: "int | None" = None,
        perspective: "dict | None" = None,
        heard: str = "",
        person_id: "str | None" = None,
    ) -> None:
        """Persist and adapt after a reply without blocking that reply.

        person_id: いまの話し手の人物 id（分からなければ None）。家族が話した回だけ、その人の記憶から言葉を見る（情-t）。

        heard: 家族が話した回のその言葉（自分から話した回は空）。感情の見立てに返事と一緒に渡す（情-t・2026-12-19）。
            `user_input` は自分から話した回は cue（機械の合図）なので、見立てには使わない。

        perspective: 会話要約の面の材料（書き手と顔ぶれ）。呼び手が求めを閉じる前に決めて渡す（裏で要約を作るあいだに次の
        求めが始まっても、書き手を取り違えない・端-b 段 1-ろ-3）。無ければいまの `_conversation_perspective()`。

        exchange_id: 反復を閉じるときに同期で書いたやりとりの関係の id。会話要約を
            その末尾へ足す（無ければ足さない）。
        """
        if not final_text or final_text == "(no response)":
            return

        # 感情を PAD で1回評価し、ラベルは PAD から派生（W2b-2）。ターンの観測（生観測・
        # 会話 summary）にこの PAD を書き、派生ラベルは既存消費者へ渡す。
        # PAD は測れないことがある（050）。`emotion_pad` が None なら未測定で、
        # 気分では埋めない。A（高ぶり）は機械値なので常に返る。
        emotion_pad, emotion_a, emotion = await self._emotion_for_turn(
            final_text,
            arousal,
            heard=heard or None,
            context=await self._turn_context(heard, person_id, memories),
        )
        self._update_mood(emotion)

        # mood を W トーンで nudge（mood-c）。材料は想起記憶（PAD, 根づき）と、その回の感情 E_cur（`current`・
        # 快と不快では寄せる先の取り分 `turn_emotion_share` を占める・情-t）と、自己認識 MI（compute_n_pad が内包）。
        # E_cur を使うので評価器の後に呼ぶ。会話ターンのみ（memories が入力）。
        # W は口から `Recalled` で来る（環-e-い）。
        _nudge_items = [
            (r.mi.pad, r.groundedness)
            for r in (memories or [])
            # PAD が未測定の記憶は nudge の材料にしない（050）。測っていない中立で
            # 気分を引っ張ると、静かなターンほど気分が中立へ寄る。
            if r.mi.pad is not None
        ]
        # いまのターンの感情は記憶の並びに混ぜず、別に渡す（寄せる先の取り分 `turn_emotion_share`・情-t）。
        # **測れていなければ**渡さない（050）。
        # T のレジスタは直接動かさない。行き来は AIF（自律機構接続）へ集める
        # （`設計図` ③-2 の4つの口）。
        self._aif.nudge(Nudge(items=_nudge_items, current=emotion_pad))

        # 観察 O をここで書くのはやめた（上記）。None のまま残すのは、下の
        # supersede の宛先が `_obs_id or _conv_id` で会話へ落ちるためである。
        _obs_id: str | None = None

        # 案Y：満たされた drive を軽量LLMで判定し発火時と同じ全放電で沈静化（既定 off）。
        await self._maybe_discharge_satisfied_drives(
            user_input=user_input,
            final_text=final_text,
            emotion_pad=emotion_pad,
            memories=memories,
            camera_used=camera_used,
        )

        try:
            # 見た印は `InformationProcessing._write_seen_mark` が書く（定点名つき）。ここで場面を追ったり
            # 新しさを測ったりしていた分岐は、呼び手がいつも `camera_used=False` を渡すので一度も到達せず、
            # 環-ab で外した。
            summary = await self._summarize_exchange(user_input, final_text)
            _conv_id = await self._oif.write(
                MI(
                    id="",
                    content=summary,
                    timestamp=None,
                    direction="会話",
                    emotion=emotion,
                    # **測っていなければ既定のまま**（050・中立で埋めると測ったのか
                    # 埋めたのかが見分けられなくなる）。
                    pad=emotion_pad if emotion_pad is not None else MoodPAD(),
                ),
                now=False,
                arousal=emotion_a,
                **(perspective or self._conversation_perspective()),
            )

            # **答えの逐語は畳まない**（段 3）。畳むと想起の母集合から消え、残るのは
            # 軽量LLM の一文だけになる。細部のベクトルが無ければ、細部での近接は起きない。
            # 逐語と会話要約は、粒度の違う別々の記憶として並ぶ。

            # やりとりの関係は反復を閉じるときに同期で書かれている（`_finish`）。要約は
            # その末尾へ足す。関係を要約待ちにすると、閉じた直後の反復から直近のやりとりが
            # 見えない（2026-09-13 実機・入室の反復が `exchanges → 0件` を引いた）。
            if exchange_id and _conv_id:
                with contextlib.suppress(Exception):
                    self._oif.extend(exchange_id, [(_conv_id, "要約", None)])

            # 共起はここでは書かない。申告を当てる所（`workspace.apply_memory_verdicts`）が、起点と答えに
            # 使った記憶だけで書く（記-s・2026-10-14）。

            # 人の印（`_last_human_at`）は入口（`push_utterance`）が付ける。ここでは書かない
            # （情-g・2026-09-15：自発ターンの cue も `user_input` に入るので、ここで書くと
            # ひとりの回数が毎ターン 0 へ戻る）。関係の追跡（旧表）は環-d で撤去。

        except Exception as exc:  # noqa: BLE001
            logger.warning("Post-response pipeline failed: %s", exc)

    def _init_tools(self) -> None:
        cam = self.config.camera
        # Allow camera if host is present, even without password (e.g. local RTSP)
        if cam.host:
            self._camera = CameraTool(
                cam.host,
                cam.username,
                cam.password,
                cam.port,
                preview=cam.preview,
                ptz_host=cam.ptz_host,
                ptz_username=cam.ptz_username,
                ptz_password=cam.ptz_password,
                ptz_port=cam.ptz_port,
                capture_keep_days=cam.capture_keep_days,
                capture_prune_interval_sec=cam.capture_prune_interval_sec,
                turn_degrees=cam.turn_degrees,
            )

        tts = self.config.tts
        self._tts = TTSTool(
            tts.elevenlabs_api_key,
            tts.voice_id,
            tts.go2rtc_url,
            tts.go2rtc_stream,
            output=tts.output,
            engine=tts.engine,
            elevenlabs_model=tts.elevenlabs_model,
            # じっくり読む声と読み上げの速さ（環-u・2026-09-21）。
            careful_model=getattr(tts, "careful_model", "eleven_v3"),
            speed=float(getattr(tts, "speed", 0.9)),
            sbv2_url=tts.sbv2_url,
            sbv2_style=tts.sbv2_style,
            sbv2_weight=tts.sbv2_weight,
            # 主は Gemini（環-v・2026-09-24）。控えは既定では置かない（2026-11-10 本人の決定ア）。
            gemini_model=tts.gemini_model,
            gemini_voice=tts.gemini_voice,
            gemini_api_key=tts.gemini_api_key,
            fallback_engine=tts.fallback_engine,
        )
        # 何で話しているかを起動時に残す（知-ak-に）。
        from .tools.tts import describe_voice

        logger.info("%s", describe_voice(tts))

        cfg_path = _resolve_config_path()
        if cfg_path.exists():
            self._mcp = MCPClientManager(cfg_path)
        elif os.environ.get("MCP_CONFIG"):
            logger.warning("MCP_CONFIG points to non-existent file: %s", cfg_path)

        self._deferred_search = DeferredSearchTool(
            self._mcp_search,
            self._utility_backend,
            context=self._stance_context,
            judge=self._judge_search,
            default_days=self.config.search_default_days,
            margin_days=self.config.search_page_margin_days,
        )
        self._deferred_fetch = DeferredFetchTool(self._mcp_search)

        stt_cfg = self.config.stt
        if stt_cfg.elevenlabs_api_key:
            cam = self.config.camera
            rtsp_url = str(cam.stream_url("stream1")) if cam.is_rtsp() else ""
            self._stt = STTTool(
                stt_cfg.elevenlabs_api_key,
                stt_cfg.language,
                rtsp_url,
                engine=stt_cfg.engine,
                stt_config=stt_cfg,
            )

        if self._camera:
            # 在/不在は YOLO で測る（登録が要らない）。誰かは PMM が必要時に解く。
            cam_cfg = self.config.camera
            # 1つを在席とループ（`see` の即席の意味づけ）で共有する。重みの読込は 1 回。
            self._person_detector = PersonDetector()
            self._occupancy_sensor = OccupancySensor(
                camera=self._camera,
                poses_getter=self.poses,
                detector=self._person_detector,
                tolerance=cam_cfg.pose_tolerance,
                window_sec=cam_cfg.occupancy_dwell_sec,
                interval_sec=cam_cfg.occupancy_interval_sec,
                min_gap_sec=cam_cfg.occupancy_min_gap_sec,
                static_sec=cam_cfg.occupancy_static_sec,
                static_iou=cam_cfg.occupancy_static_iou,
                static_grace_sec=cam_cfg.occupancy_static_grace_sec,
            )
            # 見えの「普通」（`知覚在席` §3-4）。読めない環境でも在席（YOLO）は動き続ける。
            from .db import get_db as _get_db

            try:
                self._visual_encoder = VisualEncoder()
                self._occupancy_sensor.attach_visual_norm(
                    self._visual_encoder, PoseNormStore(_get_db().conn())
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("見えの普通を用意できなかった（景色の驚きは出ない）: %s", exc)
            # 前の見えと見比べ（知-i 段 2）。見比べは見えの説明と同じ軽い視覚のモデル。画像を受けないモデルなら付けない。
            from . import view_change as _vc

            scene = self._scene_backend
            if _vc.can_judge(scene):
                try:
                    from .store.pose_views import PoseViewStore

                    async def _judge_view(before: bytes, after: bytes):
                        return await _vc.compare(scene, before, after)

                    self._occupancy_sensor.attach_view_change(
                        PoseViewStore(_get_db().conn()),
                        _judge_view,
                        threshold=cam_cfg.view_change_threshold,
                        settled=cam_cfg.view_change_settled,
                        cooldown_sec=cam_cfg.view_change_cooldown_sec,
                        on_change=self._remember_view_change,
                    )
                except Exception:  # noqa: BLE001
                    logger.warning(
                        "前の見えの見比べを用意できなかった（見えの普通は動く）", exc_info=True
                    )
            # カメラが「動いた」と言ってきたら、間隔を待たずに確かめる。静止している人は
            # 動体を出さないので、イベントだけでは足りず、間隔の確認と併せて使う。
            self._motion_events = MotionEventWatcher(
                self._connected_onvif,
                on_motion=self._occupancy_sensor.on_motion,
            )

        # Register family members from FAMILY.md into persons DB
        self._register_family_from_md()

    async def _mcp_search(self, tool_name: str, tool_input: dict) -> "CallResult":
        """Route a search call through MCP, waiting for MCP init if needed.

        返りは `CallResult`（本文・画像・**ok**）。deferred の検索・取得が、道具の失敗を
        印で受け取って代わりの道具へ回すため（出-o）。
        """
        mcp_task = getattr(self, "_mcp_start_task", None)
        if mcp_task and not mcp_task.done():
            await mcp_task
        if self._mcp:
            return await self._mcp.call_result(tool_name, tool_input)
        return CallResult("MCP が利用できません。", None, False)

    def _stance_context(self, stance: "_Stance") -> "str | None":
        """立ち位置と文脈を組む（出-e）。**部品は正本から取り、控えを持たない。**

        人格とできることは `capability_state.load_summary()`、家族は `FAMILY.md`、
        ここへ写しを置くと、正本が変わったときにここだけ古くなる。規則は渡さない（主LLM は静的核で受け、
        発話前の検査は Jev が機械で読む・出-au 段 5-3）。

        材料が欠けたら `None` を返す。`FAMILY.md` が無い機体や、自己認識をまだ生成して
        いない初回起動で**ターンごと落とさない**。そのときは立ち位置を渡さずに続く
        （いままでと同じ挙動）。
        """
        from .core.context_parts import build_context

        first_person = stance is _Stance.PAJU
        try:
            return build_context(
                stance=stance,
                self_understanding=(load_summary() or self._me_md) if first_person else "",
                family=self._family_md if first_person else "",
                people=getattr(self, "_people_md", "") if first_person else "",
                family_now=family_now.current_text() if first_person else "",
            ).stable
        except ValueError as e:
            logger.warning("立ち位置を組めなかったので渡さずに続ける: %s", e)
            return None

    @property
    def _evaluator(self) -> Evaluator:
        """評価器（loop/evaluator.py）を現在の backend から導出して返す。

        `self.backend` は内部欲求ターンで utility へ一時スワップされるため、評価器は
        スナップショットせず、`_utility_backend` と現在の `self.backend` から都度導く。
        参照が変わらなければキャッシュを返す（内部ターン中の「utility is backend」判定も
        自然に追随する）。
        """
        ev = self.__dict__.get("_evaluator_obj")
        if (
            ev is None
            or ev._utility_backend is not self._utility_backend
            or ev.backend is not self.backend
            or ev._jev is not getattr(self, "_jev", None)
        ):
            ev = Evaluator(
                self._utility_backend,
                self.backend,
                context=self._stance_context,
                jev=getattr(self, "_jev", None),
                me=self._me_name,  # Jev の問いで自分を書く名前（W と同じ・記-z）
            )
            self.__dict__["_evaluator_obj"] = ev
        return ev

    def _me_name(self) -> str:
        """パジュ自身を書く名前（`me_name(config.agent_names)`・W と同じ読み元・記-z）。Jev の判定へ渡す。"""
        from .core.parsing import me_name

        return me_name(getattr(self.config, "agent_names", None))

    def speaker_known(self) -> bool:
        """いま話している相手が**分かっている**か（知-t・2026-09-18・1 箇所で決める）。

        真になるのは 3 つ：`/speaker` から `speaker_hold_sec`（60 秒）以内、その人に自分が
        返事してから 60 秒以内（会話中は切れない・`_speaker_confirmed_at`）、顔ぶれ表（顔照合）に
        その人が居る。どれも無ければ「誰か分からない」——想起は共通の面、system 文に名前を
        出さない、面の材料に立てない、話者ゲートも通さない。
        実機 2026-09-18 12:34：`/speaker` から 2 分 22 秒・顔ぶれ表は空なのに、想起をパパの面で
        引き「パパ」と呼びかけ、版に「パパに聞かれ」と書いた。09-17 の「話者の指定は残す」は撤回。
        """
        device = _device_speaker(self)
        if device is not None:
            # 端末の求めは、端末で押した話者で決まる（寿命で切れない・端-b 段 1-ろ-3）
            return device[0] is not None
        return self.home_speaker_known()

    def home_speaker_known(self) -> bool:
        """家の話者が分かっているか（`speaker_known` の家の側）。家の話者の寿命を切る見回り（`Tonic._expire_speaker`）が読む。

        端末の求めのあいだも、家の話者の寿命は家の印だけで決める（端末の話者で延ばしも切りもしない・端-b 段 1-ろ-3）。
        """
        pmm = getattr(self, "_pmm", None)
        if pmm is None:
            return False
        sid = getattr(pmm, "current_speaker_id", None)
        if not sid:
            return False
        raw = getattr(getattr(self, "config", None), "speaker_hold_sec", None)
        window = float(raw) if isinstance(raw, (int, float)) and raw > 0 else 60.0
        now = time.time()
        for attr in ("_speaker_set_at", "_speaker_confirmed_at"):
            at = getattr(self, attr, None)
            if isinstance(at, (int, float)) and (now - at) < window:
                return True
        with contextlib.suppress(Exception):
            if sid in (pmm.get_present_ids() or []):
                return True
        return False

    def is_here(self, person_id: str) -> bool:
        """その人だと、顔か声で分かっているか（環-bw）。声で話した人は、話者の持ち時間（60 秒）のあいだは居るとみる。
        写真の見立ては人違いがあるので数えない。"""
        if person_id in self._pmm.recognized_ids():
            return True
        return self._pmm.current_speaker_id == person_id and self.home_speaker_known()

    def someone_known(self) -> bool:
        """居る人のうち、だれか 1 人でも名前が分かっているか（環-bw）。"""
        return bool(self._pmm.recognized_ids()) or self.home_speaker_known()

    def _speaker_name_if_known(self) -> str:
        """分かっているときだけ話者の名前（`/speaker` の明示・端末の求めは端末で押した話者）。話者ゲート・タイマーの `speaker`。"""
        device = _device_speaker(self)
        if device is not None:
            return device[1]
        if not self.speaker_known():
            return ""
        return self._persons.active_name if self._persons.active_is_explicit else ""

    def _active_memory(self) -> "ObservationMemory":
        """想起・書き込みの面。相手が分かっていればその人の面、分からなければ共通（自分）の面。"""
        device = _device_speaker(self)
        if device is not None:
            return (
                self._pmm.get_memory_for(device[0]) if device[0] else self._pmm.get_agent_memory()
            )
        if not self.speaker_known():
            return self._pmm.get_agent_memory()
        return self._pmm.get_speaker_memory() or self._pmm.get_agent_memory()

    async def _remember_view_change(self, pose: str, what: str) -> None:
        """見回りで気づいた物の変化を、観察の記録として記憶に書く（知-i 段 2b・2026-12-19 本人「記憶に入れて、思い出したらにして」）。

        話題にするかは、ふつうの想起でこの記録が浮かんだときに任せる（底上げも W への下限も付けない）。求めの外で書くので親は無い。
        書けなくても見回りは続ける。
        """
        from . import view_change as _vc

        try:
            obs_id = await self._oif.write(
                MI(
                    id="",
                    content=_vc.memory_text(pose, what)[: self.config.completion_content_max],
                    timestamp=None,
                    direction="観察",
                    parent_id=None,
                ),
                **self._observation_perspective(),
            )
        except Exception:  # noqa: BLE001
            logger.warning("見えの変化を記憶に書けなかった：%s", pose, exc_info=True)
            return
        if obs_id:  # 番号を残す（家で、W の記録の番号の行と突き合わせて、想起で浮かんだかを見る）
            logger.info("見えの変化を記憶に書いた：%s（記録 %s）", pose, obs_id)
        else:
            logger.warning("見えの変化を記憶に書けなかった：%s", pose)

    def _asking_device(self) -> "tuple[str, str]":
        """いまの求めの端末（家は空）と、頼んだ人の id（分からなければ空）。cl の遅れた答えを返す先（環-bj・環-bw）。"""
        speaker = _device_speaker(self)
        if speaker is None:
            return "", (self._pmm.current_speaker_id or "") if self.home_speaker_known() else ""
        return self._info_processing._req_device(), speaker[0] or ""

    def _observation_perspective(self) -> dict:
        """知覚観察の面の材料（P1）。書き手＝エージェント自身、顔ぶれは知覚から。

        列は 056 で落ちた。ここが渡すのは**面を立てる材料**で、書いた直後に `actor` と
        `present` の面になる。
        """
        return dict(
            writer_id=AGENT_SELF_ID,
            participants=self._pmm.get_present_ids(),
        )

    def _conversation_perspective(self, *, home: bool = False) -> dict:
        """会話 summary の面の材料（P1）。書き手＝話者 floor DEFAULT・顔ぶれ。

        `scope` は 039 で列ごと落とした。誰との遣り取りかは `actor` と `present` の面が
        持っており、`scope` は同じことを別の語で重ねていた。`subject_id` は 056 で列ごと
        落とし、引数の受け渡しも撤去した（実在の人を指す 397 件は全件がその人の面を既に
        持っていた）。
        """
        device = (
            None if home else _device_speaker(self)
        )  # `home`：家で聞いた言葉（黙っていたあいだ）を残すとき
        if device is not None:
            # 端末の会話は、家のそばに居る人は聞いていない（顔ぶれを添えない・端-b 段 1-ろ-3・仮）。
            return dict(writer_id=device[0] or DEFAULT_PERSON_ID, participants=[])
        # 分からない相手の面は立てない（知-t）。
        speaker = (
            self._pmm.current_speaker_id if self.home_speaker_known() else None
        ) or DEFAULT_PERSON_ID
        return dict(
            writer_id=speaker,
            participants=self._pmm.get_present_ids(),
        )

    def _occupancy(self) -> float:
        """**誰かがいれば** 1.0、部屋が空なら 0.0。社会的発話と deferred 配信の共通ゲート。

        「居るか」と「誰か」は別（知-h・2026-09-13）。**マイクは在席の証拠にしない**
        （2026-09-17：テレビ・物音・聞き違いを声として拾い、カメラが誰も見ていないのに
        「こんにちは」の書き起こしへ返事した）。**居るかは在/不在の層が人を見ているか**
        （`OccupancySensor.room_occupied()`・YOLO・滞留窓）で決める。

        以前は「自分が話してから」「`/speaker` を打ってから」60 秒も居るとみなしていた。会話は
        ウェイクワードの窓で受けるようになったので外した（出-as §3・2026-09-26）。

        顔ぶれ表（PMM・`/speaker`・顔照合）は「誰か」を言うもので、センサがある構成では
        居るかを決めない（`/speaker パパ` が永久に残り、カメラが 2 分「誰も居ない」でも自発が
        出た・同日 15:44）。センサが無い構成では顔ぶれ表も数える（従来どおり）。
        """
        sensor = getattr(self, "_occupancy_sensor", None)
        if sensor is not None:
            with contextlib.suppress(Exception):
                if sensor.room_occupied() is True:
                    return 1.0
            return 0.0
        pmm = getattr(self, "_pmm", None)
        return 1.0 if pmm is not None and pmm.get_present_ids() else 0.0

    def _someone_here(self) -> bool:
        """**居る**か（知-ai・2026-10-05・`設計方針_在席と顔ぶれ` v0.1）。顔ぶれが先、在席が 2 番目。

        誰かの顔ぶれの持ち時間が残っていれば居る（特定の誰か・名前の分からない札も含む）。全員切れていれば
        在席（`_occupancy`・カメラが人を見ているか）で決める。首を回して写らなくなっても、顔ぶれの持ち時間の
        あいだは居る。出口の門・窓の外の声で見に行く理由がこれを見る（T の側は `Tonic._someone_here`）。
        """
        with contextlib.suppress(Exception):
            if list(self._pmm.present_keys()):
                return True
        return self._occupancy() > 0.0

    async def _nudge_drive(self, axis: str, amount: float, why: str) -> None:
        """出来事で欲求の 1 軸を押し上げる（窓の外の声・情-p・`event_loop._nudge_by_voice`）。

        `step_drives` と同じ順（`db.lock` の中で読み・書き・commit）でスレッドへ逃がす。発火は T の tick に任せる。
        """
        from .config import DriveConfig
        from .core import drive_dynamics as dd
        from .drive_register import load_drives, save_drives

        def _work() -> float:
            from .db import get_db

            cfg = DriveConfig()
            database = get_db()
            with database.lock:
                conn = database.conn()
                nudged = dd.nudge(load_drives(conn), axis, amount, cfg)
                save_drives(conn, nudged)
                conn.commit()
            return float(getattr(nudged, axis))

        now_value = await asyncio.to_thread(_work)
        logger.info("drive %sので %s を +%.2f（いま %.2f）", why, axis, amount, now_value)

    def _music_table(self) -> tuple:
        """`MUSIC.md` の表。読めなければ空（`ME.md` と同じ探し方）。"""
        from .core.music_rules import parse_music_md

        for c in ("MUSIC.md", "~/.familiar_ai/MUSIC.md"):
            path = Path(c).expanduser()
            if path.exists():
                with contextlib.suppress(Exception):
                    return parse_music_md(path.read_text(encoding="utf-8"))
        return ()

    def _music_default(self) -> "str | None":
        """`MUSIC.md` で `既定` と書いた行の名前（知-bd）。読めなければ None。"""
        from .core.music_rules import default_name

        for c in ("MUSIC.md", "~/.familiar_ai/MUSIC.md"):
            path = Path(c).expanduser()
            if path.exists():
                with contextlib.suppress(Exception):
                    return default_name(path.read_text(encoding="utf-8"))
        return None

    def _build_music_tool(self):
        """音楽の器。表が空なら作らない（鳴らす先が無い機体では道具を渡さない）。"""
        if not self._music_table():
            return None
        from .io.music import SessionBus
        from .io.spotify_web import Spotify
        from .tools.music import MusicTool

        from . import io as _io

        bus = SessionBus()
        return MusicTool(
            io=_io.music,
            bus=bus.get,
            table=self._music_table,
            state=self._music_state,
            # 鳴らす直前に機器をこちらへ切り替える（知-aa）。MPRIS の口は現役になってから出る。
            web=Spotify(),
            device_name=os.environ.get("SPOTIFY_DEVICE_NAME", "パジュ"),
            spotifyd_conf=self.config.spotifyd_config,
            spotifyd_wait_sec=self.config.spotifyd_wait_sec,
            default_name=self._music_default,
        )

    def mic_gate_reason(self) -> str:
        """耳の入口の持ち主：聞かない状態ならその理由（空＝聞く）。読むのは、状態図の入口へ写す 2 か所（ループの入口
        `event_loop._ear` と、自律機構の輪 `Tonic._copy_gate`・決定ギ）。状態の行は写しを読む。

        2 つある。**タイマー**（`TimerTool.listening_closed`・知-o）と、**音楽**（知-aa・
        2026-09-21・`MUSIC_GATE_REASON`）。重なれば音楽が先。音楽が鳴っているあいだは音楽の話だけを通す（時間の道具は
        通さない・本人の決定）。通す言葉の判定は入口（`event_loop._ear_drops`）が持つ。
        """
        if playing(self):
            return MUSIC_GATE_REASON
        tool = getattr(self, "_timer_tool", None)
        if tool is None:
            return ""
        try:
            return str(tool.listening_closed() or "")
        except Exception:  # noqa: BLE001
            return ""

    # ── 掛ける前の確認の預かり（出-y）──────────────────────────────────────────

    async def ask_confirm(self, pc: "PendingConfirm") -> None:
        """道具が「確かめて」と判定した預かりを、状態図の待っている答えへ置く（決定グ）。新しいものが前のものを
        上書きする（「5 分にして」）。道具はこの口を待ってから返る（決定ズ）。"""
        sm = self.paju_state
        if sm is None:
            logger.warning("確認待ちを置けなかった（状態図が無い） %s", pc.what)
            return
        await sm.ask_confirm(pc)
        logger.info("確認待ち %s asked_at=%.0f", pc.what, pc.asked_at)

    def confirm_alive(self) -> bool:
        """生きている確認があるか。状態図のデータを読む（300 秒で切れたら無い・決定ゼ）。"""
        sm = getattr(self, "paju_state", None)
        return sm is not None and sm.confirm() is not None

    def confirm_frame(self) -> str:
        """W の最上部に載せる `[確認待ち]`。預かりが無い・寿命切れなら空。"""
        from .core.confirm_state import frame

        sm = getattr(self, "paju_state", None)
        pc = sm.confirm() if sm is not None else None
        return frame(pc) if pc is not None else ""

    async def resolve_confirm(self, yes: bool, *, now: Any = None) -> tuple[str, bool]:
        """預かりを解く。「いい」なら預かった入力で道具を呼ぶ（`confirmed=True` は機械だけが立てる）。"""
        sm = self.paju_state
        pc = await sm.take_confirm() if sm is not None else None
        if pc is None:
            return "確認待ちのものは無い（聞いてから時間が経ちすぎたか、もう答えた）", False
        if not yes:
            logger.info("確認待ちを捨てた %s", pc.what)
            return confirm_state.declined_text(pc), True
        if pc.action == "set_alarm":
            return await self._alarm_tool.call(pc.action, pc.tool_input, confirmed=True)
        if pc.action == "print_document":
            return await self._print_tool.call(pc.action, pc.tool_input, confirmed=True)
        return await self._timer_tool.call(pc.action, pc.tool_input, now=now, confirmed=True)

    def timer_ringing(self) -> bool:
        """タイマーかアラームの音が、いま鳴っているか（画面のタイマーの欄が読む）。"""
        return bool(getattr(_loop_dif(self), "ringing", False))

    def _stop_timer_ring(self) -> bool:
        """鳴っているタイマーの音を止める（`cancel_timer`・`/timer stop` から）。止めたら True（出-af）。"""
        dif = _loop_dif(self)
        if dif is None:
            return False
        was = bool(getattr(dif, "ringing", False))
        with contextlib.suppress(Exception):
            dif.stop_ring()
        return was

    def _in_quiet_hours(self) -> bool:
        """Return True when the current time falls inside the scheduled quiet window.

        Safe default: if no schedule rule is configured, treat as NOT quiet.
        """
        rule = getattr(self, "_schedule_rule", None)
        return bool(rule is not None and rule.is_quiet())

    def _load_me_md(self) -> str:
        """Load ME.md personality file if it exists（読む場所は `parsing.read_me_md`）。"""
        return parsing.read_me_md()

    def _load_family_md(self) -> str:
        """Load FAMILY.md family-member descriptions if it exists."""
        return self._load_person_md("FAMILY.md")

    def _load_person_md(self, name: str) -> str:
        """人が書く人物のファイル（`FAMILY.md`・`PEOPLE.md`）を読む。リポジトリ直下 → `~/.familiar_ai/` の順。無ければ空。"""
        from pathlib import Path

        candidates = [
            Path(name),
            Path.home() / ".familiar_ai" / name,
        ]
        for path in candidates:
            if path.exists():
                try:
                    return path.read_text(encoding="utf-8").strip()
                except Exception:
                    pass
        return ""

    def _register_family_from_md(self) -> None:
        """`FAMILY.md` の家族を人物表に合わせる（起動時と `/reload`・知-af・2026-10-02）。

        人物表の鍵は `FAMILY.md` の「名前」。名前の行があれば、呼び方（`display_name`）を `FAMILY.md` に書き直す
        （登録は同じ名前の行があれば呼び方を書き直さないので、最初に登録したときのまま止まっていた）。名前の行が無く、
        呼び方が既存の行の名前か呼び方と重なるなら、**名前を書き換えた**とみて新しい行は作らない——作ると古い行と
        並び、記憶の行き先が分かれる（今回の二重）。統合の手順（`scripts/merge_persons.py`）を促すログを残す。
        2 人の家族に同じ呼び方があれば、それも知らせる（その言葉では誰とも決まらない）。
        """
        from .core.speaker_claim import aliases_of, call_name_of

        members = parsing.parse_family_md(self._family_md)
        if not members:
            return
        owners: dict[str, list[str]] = {}
        for m in members:
            for word in aliases_of(m):
                owners.setdefault(word, []).append(str(m["name"]))
        for word, names in owners.items():
            if len(names) > 1:
                logger.error(
                    "人物：呼び方「%s」が 2 人以上（%s）にある。この言葉では誰とも決まらない",
                    tag(word),
                    "・".join(tag(n) for n in names),
                )
        rows = [
            r
            for r in self._pmm.list_persons()
            if str(r.get("id", "")) not in (AGENT_SELF_ID, DEFAULT_PERSON_ID)
        ]
        for m in members:
            name = str(m["name"])
            display = str(m["display_name"])
            call = call_name_of(m)
            try:
                row = next((r for r in rows if r.get("name") == name), None)
                if row is not None:
                    if str(row.get("display_name") or "") != display:
                        self._pmm.update_display_name(str(row["id"]), display)
                else:
                    words = set(aliases_of(m))
                    clash = next(
                        (
                            r
                            for r in rows
                            if r.get("name") in words
                            or words & set(aliases_of(r))  # 人物表の行も同じ形（名前・呼び方）
                        ),
                        None,
                    )
                    if clash is not None:
                        logger.error(
                            "人物：FAMILY.md の「%s」は人物表に無く、呼び方が既存の「%s」と重なる。名前を書き換えたなら、"
                            "新しい行は作らないので scripts/merge_persons.py で統合する",
                            tag(name),
                            tag(clash.get("name")),
                        )
                        continue
                    self._pmm.register_person(name, display_name=display)
                    logger.info(
                        "Family member registered: %s (display=%s)", tag(name), tag(display)
                    )
                # 帳面には呼びかけ名（呼び方の先頭）で登録する。`set_active` も呼びかけ名なので、帳面の中の
                # 書き方を 1 つにそろえる（以前は呼び方の一覧そのものだった・知-af）。
                self._persons.register(call)
            except Exception as exc:
                logger.warning("Could not register family member %s: %s", tag(name), exc)

    async def _emotion_for_turn(
        self,
        text: str,
        arousal: float,
        heard: "str | None" = None,
        context: "TurnContext | None" = None,
    ) -> "tuple[MoodPAD | None, float, str]":
        """評価器へ委譲（loop/evaluator.py）。テスト差し替え点として残す。"""
        return await self._evaluator.emotion_for_turn(text, arousal, heard=heard, context=context)

    async def _turn_context(
        self, heard: str, person_id: "str | None", memories: "list[Recalled] | None"
    ) -> TurnContext:
        """会話の回の感情の材料（情-t・2026-12-20・`設計方針_感情の見立て`）。

        W の感情の平均（測った記憶だけ・050）、話し手の記憶から見た言葉（家族が話した回で、話し手が分かるときだけ）、
        いまの情動と自尊。情動が読めなければ既定（すべて 0）、自尊は読めなければ上限（`load_current_esteem`）。
        """
        w = w_mean([(r.mi.pad, r.groundedness) for r in (memories or []) if r.mi.pad is not None])
        person = None
        if heard and person_id:
            person = await self._oif.person_view(heard, person_id)
        try:
            drives = await asyncio.to_thread(load_current_drives) or AiDrivers()
        except Exception:  # noqa: BLE001
            logger.warning("感情の材料の情動を読めなかった（すべて 0 で見立てる）", exc_info=True)
            drives = AiDrivers()
        esteem = await asyncio.to_thread(load_current_esteem)
        return TurnContext(w=w, person=person, drives=drives, esteem=esteem, talked=bool(heard))

    async def _turn_arousal(self, user_input: str, final_text: str) -> float:
        """A（評価器 arousal）＝内容の新規性 novelty（課題5 v0.26）。

        外からの驚きを測るので user_input の novelty を使う。自発ターン（DMN・Drive
        発火）でユーザー入力が無いときは、エージェント自身の応答 final_text へフォールバック。
        """
        content = user_input if (user_input and user_input.strip()) else (final_text or "")
        return await self._oif.novelty(content)

    # Emotion intensity by label (higher = stronger felt quality)
    _MOOD_INTENSITY: dict[str, float] = {
        "excited": 0.8,
        "moved": 0.8,
        "happy": 0.6,
        "curious": 0.6,
        "sad": 0.7,
        "surprised": 0.5,
        "nostalgic": 0.5,
        "relieved": 0.5,
        "tender": 0.7,
        "playful": 0.5,
        "proud": 0.6,
    }

    def _update_mood(self, emotion: str) -> None:
        """Update persistent mood state from the latest inferred emotion.

        Neutral emotion is ignored (mood fades on its own via decay).
        Same emotion reinforces intensity; different strong emotion replaces.
        """
        if emotion == "neutral" or emotion not in self._MOOD_INTENSITY:
            return
        new_intensity = self._MOOD_INTENSITY[emotion]
        if emotion == self._mood:
            self._mood_intensity = min(1.0, self._mood_intensity + 0.1)
        else:
            self._mood = emotion
            self._mood_intensity = new_intensity
            self._mood_set_at = time.time()

    def _decayed_mood(self) -> tuple[str, float]:
        """Return (mood, intensity) after applying exponential decay.

        Half-life ≈ 138 seconds (~2.3 min).  Below 0.1 → treated as neutral.
        """
        if self._mood == "neutral" or self._mood_intensity <= 0.0:
            return ("neutral", 0.0)
        elapsed = time.time() - self._mood_set_at
        intensity = self._mood_intensity * math.exp(-0.005 * elapsed)
        if intensity < 0.1:
            return ("neutral", 0.0)
        return (self._mood, intensity)

    async def _summarize_exchange(self, user_input: str, agent_response: str) -> str:
        """評価器へ委譲（loop/evaluator.py）。テスト差し替え点として残す。"""
        return await self._evaluator.summarize_exchange(user_input, agent_response)

    def audio_volume_note(self) -> str:
        """出力機器のミキサーが低ければ知らせる 1 行（環-q・2026-09-19）。値は変えない。

        YVC-300 の `PCM` が 40% で音も声もほぼ無音だった。50% 未満なら起動時の吹き出しと WARNING。
        機器の名前は `tools.audio_devices.device_name()`（config の `audio_device`）。読めなければ黙る。
        """
        from .core import audio_volume

        from .tools.audio_devices import device_name

        name = device_name()
        percent = audio_volume.read_percent(name) if name else None
        if percent is None or percent >= 50:
            return ""
        note = (
            f"🔈 スピーカー（{name}）の音量が {percent}%。本体のボタンか "
            f"`amixer -c <card> sset PCM 80%` で上げて（音も声も同じ出口）"
        )
        logger.warning("出力機器のミキサーが低い：%s %d%%", name, percent)
        return note

    def speaker_basis(self) -> str:
        """「分かっている相手」の根拠を 1 句で（環-p-ろ・パネル用・`speaker_known` と同じ順）。"""
        pmm = getattr(self, "_pmm", None)
        sid = getattr(pmm, "current_speaker_id", None) if pmm is not None else None
        if not sid:
            return "—"
        raw = getattr(getattr(self, "config", None), "speaker_hold_sec", None)
        window = float(raw) if isinstance(raw, (int, float)) and raw > 0 else 60.0
        now = time.time()
        for attr, label in (
            ("_speaker_set_at", "/speaker から"),
            ("_speaker_confirmed_at", "返事から"),
        ):
            at = getattr(self, attr, None)
            if isinstance(at, (int, float)) and (now - at) < window:
                return f"{label} {int(now - at)} 秒（あと {int(window - (now - at))} 秒）"
        with contextlib.suppress(Exception):
            if pmm is not None and sid in (pmm.get_present_ids() or []):
                return "顔ぶれ表（顔照合か /speaker）"
        return "切れている"

    @property
    def is_embedding_ready(self) -> bool:
        """Return True once the embedding model has finished loading.

        **ベクトル埋め込みは OIF の内側にある**（`設計図` ③-2）。記憶の面を直に見ると、
        設計の「埋め込みは口の内側」と食い違う（環-e-い）。
        """
        return self._oif.health().ready

    def embedding_failed(self) -> bool:
        """埋め込みモデルの読込に失敗したか（#10・致命）。記憶が死ぬので fail-fast する。

        使える状態かは口が答える（`OIF.health`・環-e-い）。
        """
        return self._oif.health().failed

    async def _connected_onvif(self):
        """ONVIF を繋いでから返す。動体イベントの購読先。

        `_cam_onvif` は `_ensure_connected()` を呼ぶまで None なので、素の属性を渡すと
        購読が「カメラが無い構成」とみなして静かに終わる（実機で観測）。

        None を返すのは、カメラが無いか、ONVIF を持たない構成（USB など）のときだけ。持つはずなのにいま繋がらないときは
        例外にして、見張りに間をあけて取り直させる（知-bw・2026-11-24）。以前はこれも None で、起動のときにカメラが
        遅れると見張りが黙って終わり、その起動のあいだ動体イベントが止まり、ONVIF を繋ぎに行く者も居なかった（定点も
        読めないまま）。映像が届いていないあいだはカメラごと落ちているので、ONVIF は聞かない。届いているのに繋がらない
        ときは、記録を DEBUG に下げて取り直しを続ける（開発側の決定）。
        """
        camera = self._camera
        if camera is None or not camera.is_pan_tilt_available:
            return None
        if camera._cam_onvif is None and not (
            camera.frame_is_fresh() and await camera._ensure_connected(retrying=True)
        ):
            raise ConnectionError("カメラにまだ繋がらない")
        return camera._cam_onvif

    async def start_autonomy(self) -> None:
        """起動したら自律の側を回し始める（人の発話を待たない）。

        `感情ループ全体像` は「起動源は Drive の時間蓄積と発火」と定めるが、実装では I も T も
        在席センサも動体イベントも `run()` の中、しかも人の入力があるときにしか立たなかった。
        起動しても、話しかけるまで何ひとつ回っていない。同じ根から3つの症状が出ていた。

        - `/speaker` を最初に打つと入室イベントが立たない（T がまだ無い）
        - 在席が「連続」にならない（`知覚在席` §3-2 は G（T 側・連続）と定める）
        - 保留していた発話を配る起点（在席がゼロから立ち上がる瞬間）が来ない

        GUI と CUI の両方の入口から呼ぶ。何度呼んでも二重には立たない。
        """
        # カメラに「ONVIF が繋がったら定点を読む」口を渡してから、先に 1 回繋ぐ（`_on_camera_connected`）。`look` の
        # 道具定義（enum）が定点を要るので、遅れると最初の反復で「見に行く」が選べない。ここで繋がらなければ、動体
        # イベントの見張りが間をあけて取り直す（`_connected_onvif`・知-bw）。
        camera = getattr(self, "_camera", None)
        if camera is not None:
            camera.on_connected = self._on_camera_connected
            camera.on_neck = self._on_neck
            with contextlib.suppress(Exception):
                await camera._ensure_connected()
        self._ensure_event_loop()
        await self._open_device_link()
        for watcher in (
            getattr(self, "_occupancy_sensor", None),
            getattr(self, "_motion_events", None),
        ):
            if watcher is not None:
                await watcher.start()

    async def _voice_for_device(self, text: str) -> AsyncGenerator[bytes, None]:
        """端末へ送る返事の声（端-c c5・案 A）。家の声の部品（`_tts`）と同じ合成で作る。声の部品が無ければ作らない。"""
        tts = getattr(self, "_tts", None)
        if tts is None:
            return
        async with contextlib.aclosing(tts.voice_for_device(text)) as voices:
            async for chunk in voices:
                yield chunk

    async def _open_device_link(self) -> None:
        """端末の口を立て、返事の受け手に登録する（端-b 段 1-ろ-4）。何度呼んでも二重には立たない。開けなくても起動は続ける。"""
        cfg = getattr(self, "_device_link_config", None)
        if cfg is None or getattr(self, "_device_link", None) is not None:
            return
        from .io import reverse_geo
        from .io.device_link import DeviceLink

        from .loop.rest_fold import family_call_names_of

        tts = self.config.tts
        link = DeviceLink(
            self.push_device_utterance,
            {"model": tts.gemini_model, "voice": tts.gemini_voice},  # 鍵は渡さない
            host=cfg.host,
            port=cfg.port,
            keys=cfg.keys,
            max_chars=cfg.max_chars,
            names=lambda: list(self.config.agent_names),
            speakers=lambda: list(family_call_names_of(self)),  # 話者のボタン（端-c c2）
            synth=self._voice_for_device,  # 頼んだ端末への返事の声（端-c c5）
            # 端末の居場所の市区町村を引き、DB に覚える（2026-12-13 本人「キャッシュ持ってください」）
            locate=reverse_geo.Locator(store=self._geo_place_store),
            app_dir=os.path.expanduser(cfg.app_dir),  # 新しいアプリの置き場（課題9 §8.14）
        )
        try:
            opened = await link.start()
        except Exception:  # noqa: BLE001
            logger.warning("端末の口を開けなかった", exc_info=True)  # 在席の見張りは続けて立てる
            opened = False
        if opened:
            self._device_link: "DeviceLink | None" = link
            self._info_processing.set_device_listener(link.send)
            self._info_processing.set_window_listener(
                link.window
            )  # 窓の持ち主の知らせ（端-b 段 1-は）

    async def _close_device_link(self) -> None:
        link = getattr(self, "_device_link", None)
        self._device_link = None
        if link is not None:
            await link.close()

    async def push_device_utterance(
        self, device: str, text: str, speaker: str, place: "Where | None" = None
    ) -> str:
        """端末の言葉を入口へ流す（端-b 段 1-ろ-4）。家の命令（`/speaker`・`[名前]`）は読まない（端末の話者は押した話者・b3）。"""
        self._ensure_event_loop()
        return await self._info_processing.push_utterance(
            text, source="device", device=device, speaker=speaker, place=place
        )

    async def interrupt(self, *, reason: str = "停止ボタン") -> None:
        """いま開いている求めを打ち切る（GUI の停止ボタン・環-j）。ループが無ければ何もしない。"""
        ip = getattr(self, "_info_processing", None)
        if ip is None:
            return
        await ip.abort_current(reason=reason)

    def set_output(self, on_text=None, on_action=None) -> None:
        """発話の表示先を登録する（アプリが起動時に渡す・人の発話を待たない）。

        自発の求め（メモ・タイマー・情動）は人が話しかける前にも起きる。出口を人の発話で
        初めて結ぶと、それまでの発話は画面にも音にも出ない（2026-09-15 実機 21:50）。
        """
        self._ensure_event_loop(on_text, on_action=on_action)

    def set_heard_listener(self, listener) -> None:
        """会話入力を受けた／捨てたの知らせ先を登録する（出-au 段 1-4）。コマンドは `run` が知らせる。"""
        self._heard_listener = listener
        self._ensure_event_loop()
        self._info_processing.set_heard_listener(listener)

    def _command_done(self, text: str, reply: str, on_text) -> str:
        """コマンドが LLM を呼ばずに答えた。**受けた入力として知らせ**、答えを出して返す（出-au 段 1-4）。"""
        listener = getattr(self, "_heard_listener", None)
        if listener is not None:
            with contextlib.suppress(Exception):
                listener(text, True)
        if on_text:
            on_text(reply)
        return reply

    def set_request_state_listener(self, listener) -> None:
        """求めが開いた／閉じたの通知先を登録する（GUI の停止ボタンが従う・環-j）。"""
        self._ensure_event_loop()
        self._info_processing.set_request_state_listener(listener)

    def _ensure_event_loop(self, on_text=None, on_action=None) -> None:
        """I（情報処理機構）と T（自律機構）を用意する。

        T は時計を持つ唯一の側で、drive を進めて発火を QA へ積む。
        """
        from .loop.event_loop import InformationProcessing
        from .loop.tonic import Tonic

        if getattr(self, "_info_processing", None) is None:
            self._info_processing = InformationProcessing(self)
        if on_text is not None or on_action is not None:
            self._info_processing.set_output(on_text, on_action=on_action)
        self._info_processing.start()
        if getattr(self, "_tonic", None) is None:
            self._tonic = Tonic(
                self._info_processing,
                agent=self,
                occupancy=getattr(self, "_occupancy_sensor", None),
            )
        self._tonic.start()
        # RH（資源ハンドラ）の完了を QC へ渡す。
        ip = self._info_processing
        for tool in (self._deferred_search, self._deferred_fetch):
            with contextlib.suppress(Exception):
                tool.set_completion_sink(ip.push_completion)
        # MCP とメモリワーカーの起動は run() の中にあり、イベントループの分岐は run() の
        # 先頭で return するため到達しなかった。結果 MCP のツールが登録されず、検索が
        # 「tool not found」で即失敗していた（実機で観測）。ここでも起こす。
        self._start_background_services()

    def _start_background_services(self) -> None:
        """MCP とメモリワーカーを起こす（未起動なら）。run() とイベントループの両方から呼ぶ。"""
        mcp = getattr(self, "_mcp", None)
        if mcp is not None and not mcp.is_started:
            task = getattr(self, "_mcp_start_task", None)
            if task is None or task.done():
                self._mcp_start_task = asyncio.ensure_future(mcp.start())
        worker = getattr(self, "_memory_worker", None)
        if worker is not None and not worker.is_running:
            asyncio.ensure_future(worker.start())
        # ここから下は**一度でよいもの**（環-k・2026-09-14）。この関数は `_ensure_event_loop`
        # の末尾で呼ばれ、それは起動時と人の発話のたび（`run()`）に走る。MCP とワーカーは
        # 自分の状態で再入を止めるが、温めは止めておらず、発話ごとに YOLO のダミー推論が
        # 走っていた（実機 2026-09-13）。
        if getattr(self, "_services_primed", False):
            return
        self._services_primed = True
        # TTS の合成サーバー（SBV2）を起こす。モデルの読み込みに十数秒かかるので、最初の
        # 発話を待たせないよう起動時に投げておく（待たない・使う構成のときだけ）。
        with contextlib.suppress(Exception):
            from .tools.tts import ensure_sbv2_server

            tts_cfg = self.config.tts
            ensure_sbv2_server(tts_cfg, engine=tts_cfg.engine, output=tts_cfg.output)
        # spotifyd（音楽を鳴らす裏方）も、音楽の器があれば起動時に立ち上げておく（待たない・2026-10-07）。
        # 前のパジュの spotifyd が残っていれば立ち上げ直して自分のものにする（知-bj）。
        if getattr(self, "_music_tool", None) is not None:
            with contextlib.suppress(Exception):
                from .io import spotifyd

                spotifyd.start_for_paju_in_owner(self.config.spotifyd_config)
        # 人検出（YOLO）と見えのエンコーダ（DINOv2）も起動時に温める。最初の see が
        # 読込込みで 5.3 秒かかり、「5 秒超え」のつなぎまで出た（2026-09-13 実機）。
        with contextlib.suppress(Exception):
            from .core.warmup import warm_models

            asyncio.ensure_future(
                warm_models(
                    detector=getattr(self, "_person_detector", None),
                    encoder=getattr(self, "_visual_encoder", None),
                )
            )
        # STT のモデル（faster-whisper）も起動時に読む。最初の書き起こしを待たせない。
        # 読み込みは GPU を触るのでスレッドへ逃がす（起動を塞がない）。
        with contextlib.suppress(Exception):
            from .tools.stt import ensure_whisper_model

            stt_cfg = self.config.stt
            if stt_cfg.engine == "whisper":
                asyncio.ensure_future(asyncio.to_thread(ensure_whisper_model, stt_cfg))
        # 自己認識の要約が `ME.md` より古ければ作り直す（環-x・2026-09-24）。**`ME.md` を
        # 書き換えるのはアプリを止めているとき**なのに、作り直す機会は誰も居ない晩（REST
        # 内省の層 4）にしか無かった。実機 16:01「どの県にいるかまでは分からない」——
        # `ME.md` には〇〇県と書いてあるのに、要約は 9/13 の 749 字のままだった。
        # 何も変わっていなければ DB を 1 回読んで終わる（LLM を呼ばない）。
        with contextlib.suppress(Exception):
            from .loop.rest_capabilities import catch_up_summary

            asyncio.ensure_future(catch_up_summary(self))

    async def _close_backends(self) -> None:
        """バックエンドのキャッシュを後始末する（出-i の呼び手）。

        **呼び手はここ1つだけである。** 心拍（定期的に `warm`）は入れないと決めた——
        温めると書き込みが丸ごと上乗せになり（1.063 ＋ 0.085 ＝ 1.148円 対 1.063円）、
        得られるのは1ターン目の書き込みが起動時へ前倒しになることだけである。

        **同じ実体を二度閉じない。** 軽量LLM や場面用を設定していなければ主LLM と同じ物を
        指す（`create_utility_backend(config) or self.backend`）。

        **閉じられなくても終了は続く。** キャッシュは速さと安さのためのもので、機能では
        ない。`anthropic` の `aclose` は手元の鍵を落とすだけだが、消さないと課金が続く
        バックエンドが将来入っても、閉じ口はここに揃う。
        """
        seen: set[int] = set()
        for backend in (self.backend, self._utility_backend, self._scene_backend):
            if backend is None or id(backend) in seen:
                continue
            seen.add(id(backend))
            aclose = getattr(backend, "aclose", None)
            if aclose is None:
                continue
            try:
                await aclose()
            except Exception as e:  # noqa: BLE001, PERF203
                logger.debug("バックエンドを閉じられなかった（続行する）: %s", e)

    async def close(self) -> None:
        """Clean up resources. Bounded by timeouts to avoid hanging on exit."""
        if self._camera:
            self._camera.close()

        # TTS の合成サーバー（SBV2）を止める。GPU を握り続けさせない。
        with contextlib.suppress(Exception):
            from .tools.tts import stop_sbv2_server

            stop_sbv2_server()
        # spotifyd を止める：自分で立てたものと、同じ設定ファイルで残っていたもの（知-bj）。別の設定には触らない。
        with contextlib.suppress(Exception):
            from .io import spotifyd

            spotifyd.stop_ours(self.config.spotifyd_config)

        await self._close_backends()

        # #11：T（自律機構）と I（情報処理機構）の常駐タスクを止める。
        tonic = getattr(self, "_tonic", None)
        if tonic is not None:
            await tonic.close()
        ip = getattr(self, "_info_processing", None)
        if ip is not None:
            await ip.close()
        # 端末の口は I のあとに閉じる（止まる求めの最後の返事と「閉じた」を端末へ届けてから・端-b 段 1-ろ-4）。
        await self._close_device_link()

        await self._drain_background_tasks()

        # 終了時の日次要約と日記は撤去した（2026-09-14・記-a-ろ-は）。日次の畳み込みは
        # REST 内省の層 1（`loop/rest_fold.py`）が誰も居ない晩に行う。
        memory_worker = getattr(self, "_memory_worker", None)
        if memory_worker:
            try:
                await asyncio.wait_for(memory_worker.stop(), timeout=1.5)
            except (asyncio.TimeoutError, Exception):
                pass
        if self._mcp:
            try:
                await asyncio.wait_for(self._mcp.stop(), timeout=2.0)
            except (asyncio.TimeoutError, Exception):
                pass
        for _watcher in (
            getattr(self, "_occupancy_sensor", None),
            getattr(self, "_motion_events", None),
        ):
            if _watcher is not None:
                try:
                    await asyncio.wait_for(_watcher.stop(), timeout=1.0)
                except (asyncio.TimeoutError, Exception):  # noqa: BLE001, PERF203
                    pass
        try:
            await asyncio.wait_for(asyncio.to_thread(self._memory.close), timeout=1.0)
        except (asyncio.TimeoutError, Exception):
            pass
        self._persons.close()

    async def _sync_pmm_speaker(self, name: str) -> None:
        """Set PersonMemoryManager speaker to match the name from PersonRegistry."""
        pmm = getattr(self, "_pmm", None)
        if pmm is None:
            return
        pid = pmm.find_person_id_by_name(name)
        if pid:
            await pmm.set_speaker(pid, source="text")

    def _now(self) -> float:
        """いまの時刻（差し替え点）。"""
        return time.time()

    async def _judge_search(self, query: str, text: str, tool: str) -> "Checked | None":
        """検索の返りから、問いに合わない結果を Jev が捨てる（知-an・`core/search_relevance`）。

        Brave の返りは 3 択で照らし、答えが無ければ読みに行くページも選ぶ（知-bm）。
        """
        from .core.search_relevance import keep_relevant

        return await keep_relevant(
            getattr(self, "_jev", None),
            query,
            text,
            min_conf=float(getattr(self.config, "jev_confidence_min", 0.6)),
            three_way=tool == "brave_web_search",
        )

    def _voice_store(self):
        """声の特徴の器（共有接続・短く使う・知-ae）。"""
        from .db import get_db
        from .store.recognition_embeddings import RecognitionEmbeddingStore

        return RecognitionEmbeddingStore(get_db().conn())

    def _handle_voice_command(self, user_input: str) -> str | None:
        """`/voice 名前`——その人の声を登録する受付を `voice_enroll_sec`（10 秒）開く（知-ai・2026-10-05）。

        名乗りは本人の声の基準があるときにしか効かないので、基準がまだ無い人の**最初の登録**をここで行う
        （本人の決定）。名前は `FAMILY.md` で呼びかけ名に直し、人物表に無ければ断る。
        """
        from .core.speaker_claim import resolve_claim

        m = _VOICE_COMMAND_RE.match(_command_text(user_input))
        if m is None:
            return None
        arg = (m.group(1) or "").strip(" \t　・")
        if not arg:
            return "[/voice 名前 と打ってから 10 秒以内に話すと、その人の声を覚えます（例：/voice パパ）]"
        call = resolve_claim(arg, str(getattr(self, "_family_md", "") or ""))
        pid = self._pmm.find_person_id_by_name(call) if call else None
        if not call or not pid:
            self._voice_enroll = None
            return f"[家族に「{arg}」がいないので、声を登録できません]"
        sec = float(self.config.recognition.voice_enroll_sec)
        # 受付は話し始めた時刻と同じ時計（`time.monotonic()`・入力に付いた `at`）で持つ（知-au・2026-10-10 実機 11:53）。
        # 書き起こしが届いた時刻で見ると、書き起こしに 6.77 秒かかった声が受付の間に話し始めていても捨てられた。
        from .core.wake_window import arrived_at

        opened = arrived_at(user_input)
        self._voice_enroll = (call, pid, opened, opened + sec)
        logger.info("声の登録を受け付ける：%s（%.0f 秒）", tag(call), sec)
        return f"[声を登録します：{call}。{sec:.0f} 秒以内に話してください]"

    async def _enroll_voice(self, voice, at: "float | None" = None) -> str | None:
        """受付中に届いた声を、その人の登録の声と今日の声に足し、話者にする（知-ai）。登録したら知らせの文を返す。

        声の特徴が無い入力（キーボード・短い断片）は使わず受付を開いたままにする。`at` は話し始めた時刻（知-au）：
        受付を開く前から話していた声は使わず（受付は開いたまま）、締め切りの後に話し始めた声なら閉じて None
        （その声は普段どおり会話へ流れる）。
        """
        kept = getattr(self, "_voice_enroll", None)
        if kept is None or voice is None:
            return None
        call, pid, opened, until = kept
        started = time.monotonic() if at is None else float(at)
        if started < opened:
            logger.info("声の登録：受付を開く前から話していた声なので使わない：%s", tag(call))
            return None
        if started > until:
            self._voice_enroll = None
            logger.info("声の登録の受付が過ぎた：%s", tag(call))
            return None
        self._voice_enroll = None

        cfg = self.config.recognition
        try:
            store = self._voice_store()
            today = clock.today_local()
            store.add(pid, "voice", "registered", voice, cap=cfg.registered_max)
            store.add(pid, "voice", "today", voice, cap=cfg.today_max, day=today)
        except Exception:  # noqa: BLE001
            logger.warning("声を登録できなかった：%s", tag(call), exc_info=True)
            return f"[{call}の声を登録できませんでした]"
        self._persons.set_active(call)
        self._speaker_set_at = time.time()
        await self._sync_pmm_speaker(call)  # 話者にし、顔ぶれにも入れる
        logger.info("声を登録した：%s", tag(call))
        return f"[声を登録しました：{call}]"

    def _handle_speaker_command(self, user_input: str) -> str | None:
        """/speaker [name] — set or show the active speaker for this session."""
        m = _SPEAKER_COMMAND_RE.match(_command_text(user_input))
        if m is None:
            return None
        name_arg = (m.group(1) or "").strip(" \t　・")
        if not name_arg:
            current = self._persons.active_name
            known = ", ".join(self._persons.known_names())
            return f"[現在の話者: {current}  既知: {known}]"
        self._persons.set_active(name_arg)
        self._speaker_set_at = time.time()  # 打った人はそこに居る（話者の寿命・60 秒）
        asyncio.ensure_future(self._sync_pmm_speaker(name_arg))
        return f"[話者を「{name_arg}」に切り替えました]"

    def _timer_store(self):
        """`TimerStore`（共有接続・`db.lock` の外で短く使う）。"""
        from .db import get_db
        from .store.timers import TimerStore

        return TimerStore(get_db().conn())

    def _alarm_store(self):
        """`AlarmStore`（共有接続・`db.lock` の外で短く使う）。"""
        from .db import get_db
        from .store.alarms import AlarmStore

        return AlarmStore(get_db().conn())

    def _silence_active_now(self) -> bool:
        """いま人に黙っているよう頼まれているか（タイマーを掛ける前の確認に使う・知-n）。

        タイマー由来の沈黙（`reason` が `timer:`）は数えない——動いているタイマーがあるだけで
        次のタイマーに「確かめて」が付くのは筋が違う。
        """
        try:
            from .silence_state import is_silenced

            sm = self.paju_state
            req = sm.silence_request() if sm is not None else None
            if req is not None and req.reason.startswith("timer:"):
                return False
            return is_silenced(req, now=time.time())
        except Exception:  # noqa: BLE001
            return False

    async def _hush_for_timer(self, person: str, due, tid: int) -> None:
        """タイマーを掛けたら鳴るまで黙る（`TIMER_SILENCE`・2026-09-16）。状態図へ送り、控えは状態図が書く。"""
        sm = self.paju_state
        if sm is None:
            return
        try:
            from .silence_state import hush_for_timer

            await sm.start()  # 控えを戻してから読む（人の依頼が生きていれば上書きしない）
            current = sm.silence_request()
            nxt = hush_for_timer(current, person=person, until=due.timestamp(), tid=tid)
            if nxt is not current:
                await sm.hush_with(nxt)
                logger.info(
                    "タイマーが鳴るまで黙る id=%d %s まで", tid, due.astimezone().strftime("%H:%M")
                )
        except Exception as e:  # noqa: BLE001
            logger.warning("タイマーの沈黙を掛けられなかった: %s", e)

    async def _unhush_timer(self, tid) -> None:
        """止めたタイマー由来の沈黙を解く。状態図へ送り、控えは状態図が消す。"""
        sm = self.paju_state
        if sm is None:
            return
        try:
            from .silence_state import unhush_timer

            await sm.start()  # 控えを戻してから読む
            current = sm.silence_request()
            if unhush_timer(current, tid=tid) is None and current is not None:
                await sm.unhush()
                logger.info("タイマーを止めたので沈黙を解く（%s）", tid)
        except Exception as e:  # noqa: BLE001
            logger.warning("タイマーの沈黙を解けなかった: %s", e)

    async def _handle_timer_command(self, user_input: str) -> str | None:
        """`/timer stop|pause|resume [id]`——LLM を通さずに止める・一時停止・再開（知-n／知-o・非常口）。"""
        m = _TIMER_COMMAND_RE.match(_command_text(user_input))
        if m is None:
            return None
        verb = m.group(1).lower()
        target = (m.group(2) or "").strip(" \t　・") or "all"
        tool = {"stop": "cancel_timer", "pause": "pause_timer", "resume": "resume_timer"}[verb]
        text, _ok = await self._timer_tool.call(tool, {"id": target})
        return text

    async def _handle_alarm_command(self, user_input: str) -> str | None:
        """`/alarm stop [id]`——LLM を通さずに止める（知-q・タイマーとは別物）。"""
        m = _ALARM_COMMAND_RE.match(_command_text(user_input))
        if m is None:
            return None
        target = (m.group(1) or "").strip(" \t　・") or "all"
        text, _ok = await self._alarm_tool.call("cancel_alarm", {"id": target})
        return text

    async def _handle_stopwatch_command(self, user_input: str) -> str | None:
        """`/stopwatch stop [id]`——LLM を通さずに止める（知-u・タイマーとは別物）。"""
        m = _STOPWATCH_COMMAND_RE.match(_command_text(user_input))
        if m is None:
            return None
        target = (m.group(1) or "").strip(" \t　・") or "all"
        text, _ok = await self._stopwatch_tool.call("stop_stopwatch", {"id": target})
        return text

    def _geo_place_store(self):
        """`GeoPlaceStore`（共有接続・端末の居場所の市区町村を覚える）。"""
        from .db import get_db
        from .store.geo_places import GeoPlaceStore

        return GeoPlaceStore(get_db().conn())

    def _stopwatch_store(self):
        """`StopwatchStore`（共有接続・`db.lock` の外で短く使う）。"""
        from .db import get_db
        from .store.stopwatches import StopwatchStore

        return StopwatchStore(get_db().conn())

    async def _handle_mic_command(self, user_input: str) -> str | None:
        """`/mic on`——タイマー中の「聞かない」を、そのタイマー限り解く（知-o 段 5）。"""
        if not _MIC_COMMAND_RE.match(_command_text(user_input)):
            return None
        text, _ok = await self._timer_tool.call("listen", {})
        return text

    def _handle_season_command(self, user_input: str) -> str | None:
        """`/season clear`——季節の層が書いた中身を消す（知-ac 段 5）。消したあとは暦だけが渡り、
        次に季節の層が回った晩に書き直される。LLM を通さない。"""
        if not _SEASON_COMMAND_RE.match(_command_text(user_input)):
            return None
        from .core import season_env

        if season_env.clear():
            return "季節とまわりを消した。次に内省が回った晩に書き直す（それまでは暦だけ）。"
        return "季節とまわりを消せなかった（記録を読めない）。"

    def _handle_reload_command(self, user_input: str) -> str | None:
        """Reload ME.md and FAMILY.md without restarting. Returns status string or None."""
        if not _RELOAD_COMMAND_RE.match(_command_text(user_input)):
            return None

        old_me = self._me_md
        old_family = self._family_md
        old_people = getattr(self, "_people_md", "")

        self._me_md = self._load_me_md()
        self._family_md = self._load_family_md()
        self._people_md = self._load_person_md("PEOPLE.md")
        self._pmm.set_family_md(self._family_md)

        lines: list[str] = []
        lines.append("[リロード完了]")
        if self._me_md != old_me:
            lines.append("• ME.md を更新しました")
            me_names = parsing.parse_me_names(self._me_md)
            if me_names:
                self.config.agent_names = me_names
                self.config.agent_name = me_names[0]
        else:
            lines.append("• ME.md 変更なし")
        if self._family_md != old_family:
            lines.append("• FAMILY.md を更新しました")
            self._register_family_from_md()
        else:
            lines.append("• FAMILY.md 変更なし")
        # 家族以外（知-ab）は人物表に入れないので、読み直すだけ。
        lines.append(
            "• PEOPLE.md を更新しました"
            if self._people_md != old_people
            else "• PEOPLE.md 変更なし"
        )
        lines.append("次のターンから新しい内容が反映されます。")
        return "\n".join(lines)

    def _handle_thinking_command(self, user_input: str) -> str | None:
        """Return a status string if user_input is a thinking-mode command, else None.

        Handles /think slash commands and a small set of exact natural-language
        phrases. Returns None to indicate the caller should continue normally.
        """
        stripped = user_input.strip()

        # --- slash command: /think [on|off|adaptive|disabled|status] ---
        m = _THINK_COMMAND_RE.match(stripped)
        if m:
            arg = (m.group(1) or "").lower()
            if arg == "status":
                current = getattr(self.backend, "thinking_mode", "不明")
                return f"[思考モード: {current}]"

            if not hasattr(self.backend, "thinking_mode"):
                return "[このバックエンドは思考モードの切替に対応していません]"

            if arg in ("on", "adaptive"):
                new_mode = "adaptive"
            elif arg in ("off", "disabled"):
                new_mode = "disabled"
            else:
                # bare /think → toggle
                current = getattr(self.backend, "thinking_mode", "disabled")
                new_mode = "disabled" if current == "adaptive" else "adaptive"

            self.backend.thinking_mode = new_mode
            # Track that the user has explicitly set thinking mode this session.
            # This prevents the per-turn auto-thinking heuristic from reverting it.
            self._thinking_user_override = new_mode != "disabled"
            label = "有効（adaptive）" if new_mode == "adaptive" else "無効"
            return f"[思考モードを {label} に切り替えました]"

        # --- exact natural-language phrases ---
        if not hasattr(self.backend, "thinking_mode"):
            return None  # backend doesn't support it; ignore silently

        if stripped in _THINK_ON_EXACT:
            self.backend.thinking_mode = "adaptive"
            self._thinking_user_override = True
            return "[思考モードを有効（adaptive）に切り替えました]"

        if stripped in _THINK_OFF_EXACT:
            self.backend.thinking_mode = "disabled"
            self._thinking_user_override = False
            return "[思考モードを無効に切り替えました]"

        return None

    async def run(
        self,
        user_input: str,
        on_action: Callable[[str, dict], None] | None = None,
        on_text: Callable[[str], None] | None = None,
    ) -> str:
        """人の発話で1ターン回す。

        中身はイベント駆動ループ（I と T）が持つ。スラッシュコマンドだけは LLM を
        呼ばずにここで返す。

        旧経路の引数（`on_image`・`on_phase`・`on_tool_result`・`inner_voice`・`interrupt_queue`）は、
        どれも使っていなかったので環-ab で外した。`desires`・`desire_name` は環-d で落とした。
        """
        # 届いた時刻と出どころは**名前の札を外す前に**読む（出-au 段 1-1）。外すと印の無い文字列になる。
        from .core.wake_window import arrived_at, measures_of, source_of, voice_of

        _arrived, _source = arrived_at(user_input), source_of(user_input)
        _voice = voice_of(user_input)  # 声の特徴（知-ae）。`[名前]` を外すと印が落ちるので先に読む
        _no_speech, _logprob = measures_of(user_input)  # 書き起こしの確かさ（名前で起きる基準）
        _original = user_input  # 画面に出す本文（コマンドで返したときの「受けた」の知らせ）
        # ── 寝ているあいだ（内省中）は、声も打った言葉も命令も捨てる（決定ク、ダ）。画面で知らせず（決定ヨ）、預からない。
        # 命令も捨てるのは 2026-11-17 本人の決定。言葉の中身はログに出さない。
        _sm = getattr(self, "paju_state", None)
        if _sm is not None and _sm.is_sleeping():
            logger.info("寝ているので捨てた（%s）", _source)
            return ""
        # ── 声の登録（`/voice 名前`・知-ai）。受付中の声は会話の窓より前で登録だけに使う ─────────
        _voice_reply = self._handle_voice_command(user_input)
        if _voice_reply is not None:
            return self._command_done(_original, _voice_reply, on_text)
        _enrolled = await self._enroll_voice(_voice, _arrived)
        if _enrolled is not None:
            return self._command_done(_original, _enrolled, on_text)
        # ── Speaker identification ────────────────────────────────────────────
        # /speaker command sets the session-default speaker.
        _speaker_reply = self._handle_speaker_command(user_input)
        if _speaker_reply is not None:
            return self._command_done(_original, _speaker_reply, on_text)

        # Parse [name] / @name: prefix; strip it from user_input for the LLM.
        user_input, _speaker_from_prefix = parsing.extract_speaker_prefix(user_input)
        if _speaker_from_prefix:
            self._persons.set_active(_speaker_from_prefix)
            await self._sync_pmm_speaker(_speaker_from_prefix)

        # ── Timer command（/timer stop [id]・知-n・LLM を通さない非常口） ────────
        _timer_reply = await self._handle_timer_command(user_input)
        if _timer_reply is not None:
            return self._command_done(_original, _timer_reply, on_text)

        # ── Alarm command（/alarm stop [id]・知-q・LLM を通さない） ──────────────
        _alarm_reply = await self._handle_alarm_command(user_input)
        if _alarm_reply is not None:
            return self._command_done(_original, _alarm_reply, on_text)

        # ── Stopwatch command（/stopwatch stop [id]・知-u・LLM を通さない） ───────
        _sw_reply = await self._handle_stopwatch_command(user_input)
        if _sw_reply is not None:
            return self._command_done(_original, _sw_reply, on_text)

        # ── Season command（/season clear・知-ac・LLM を通さない） ────────────────
        _season_reply = self._handle_season_command(user_input)
        if _season_reply is not None:
            return self._command_done(_original, _season_reply, on_text)

        # ── Mic command（/mic on・知-o・タイマー中でも聞く） ──────────────────
        _mic_reply = await self._handle_mic_command(user_input)
        if _mic_reply is not None:
            return self._command_done(_original, _mic_reply, on_text)

        # ── File reload command ───────────────────────────────────────────────
        _reload_reply = self._handle_reload_command(user_input)
        if _reload_reply is not None:
            return self._command_done(_original, _reload_reply, on_text)

        # ── Thinking-mode slash-commands & natural-language shortcuts ────────
        # These return immediately without calling the LLM.
        _think_reply = self._handle_thinking_command(user_input)
        if _think_reply is not None:
            return self._command_done(_original, _think_reply, on_text)

        if not user_input:
            return ""
        # I（情報処理機構）と T（自律機構）を用意し、LPM の反復を回す。
        # GUI は「発話は on_action("say") で来る」前提で作られている（素テキストは
        # say の前の途中経過としてしか扱わず、say が出たら捨てる）。渡さないと GUI に
        # 何も表示されない（実機で観測）。
        self._ensure_event_loop(on_text, on_action)
        # 声かキーボードかと、届いた時刻（出-as 段 2・出-au 段 1-1）。積む口が印を付けている。
        return await self._info_processing.push_utterance(
            user_input,
            on_text=on_text,
            source=_source,
            arrived=_arrived,
            voice=_voice,
            no_speech=_no_speech,
            logprob=_logprob,
        )

    @property
    def stt(self) -> STTTool | None:
        """Speech-to-text tool, or None if not configured."""
        return self._stt

    def clear_history(self) -> None:
        """Clear conversation history (start fresh)."""
        self.messages = []
