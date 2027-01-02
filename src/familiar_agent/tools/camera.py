"""Camera tool - the eyes and neck of the embodied agent.

Built-in tools:
- see(): capture a camera frame and describe the scene via vision LLM.
- look(pose): turn the camera head to one of the known places via ONVIF PTZ.
  絶対 pan/tilt で定点へ向く（`ユースケース③`）。相対の首振りだと定点から外れ、振動中
  ゲートに落ちて在席も見えの「普通」も更新されなくなる。定点は `set_poses()` で渡す。
  Supported on pan-tilt cameras (e.g. Tapo C211).
  PTZ availability is auto-detected at startup via is_pan_tilt_available().
Config: CAMERA_HOST, CAMERA_USERNAME, CAMERA_PASSWORD, CAMERA_ONVIF_PORT (default 2020).
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import logging
import os
import re
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Awaitable, Callable
from urllib.parse import urlparse

import cv2
from onvif import ONVIFCamera

from ..core.completion_kind import ALREADY_TURNED, AT_END, NOT_TURNED, TURNED
from ..poses import DIRECTIONS, Pose, pose_toward, turn_sideways
from ..setup import _onvif_wsdl_dir

logger = logging.getLogger(__name__)

CAPTURE_DIR = Path.home() / ".familiar_ai" / "captures"
#: 在席の見回りの画像を書き直す 1 つのファイル（環-bc）。`capture_*.jpg` の形ではないので、古い画像を消す仕事は触らない。
_PATROL_NAME = "patrol.jpg"


#: 同じ秒の 2 枚目からは `_1`・`_2` を足す（`_save_capture`）。
_CAPTURE_NAME = re.compile(r"capture_\d{8}_\d{6}(?:_\d+)?\.jpg")


def _save_capture(folder: Path, data: bytes, now: datetime) -> Path:
    """撮った画像を `capture_YYYYmmdd_HHMMSS.jpg` に書き、その場所を返す。同じ秒の名前があれば `_1`・`_2` を足す。

    名前が秒までなので、同じ秒の 2 枚目が 1 枚目を書き直し、1 枚目の場所を持つ見た印が 2 枚目を指していた（出-es）。
    一時ファイルに書いてから、まだ無い名前にだけ結ぶ（`os.link` はあれば落ちるので、同時に撮っても取り合わない）。
    """
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"capture_{now:%Y%m%d_%H%M%S}"
    tmp = folder / f"{stem}.{os.getpid()}.{threading.get_ident()}.tmp"
    tmp.write_bytes(data)
    try:
        for i in range(1000):
            path = folder / (f"{stem}.jpg" if i == 0 else f"{stem}_{i}.jpg")
            try:
                os.link(tmp, path)
            except FileExistsError:
                continue
            return path
        raise FileExistsError(f"{stem} の名前が空いていない")
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink()


def prune_captures(
    folder: Path,
    *,
    keep_sec: float,
    now: datetime,
    stop: "threading.Event | None" = None,
    pause: Callable[[], None] = lambda: time.sleep(0.01),
) -> int:
    """`folder` の `capture_YYYYmmdd_HHMMSS.jpg` のうち、撮って `keep_sec` 秒より古いものを消す（環-bc）。消した数を返す。

    古さはファイルの名前（撮ったときの生活時間）で比べる。名前は時刻の順に並ぶので、残すファイルの情報は読まない。
    この形の名前でないファイルには触らない。消せなかったファイルは飛ばす（次の回にまた試す）。`stop` が立てば途中でやめる。
    1,000 枚消すごとに `pause` を呼び、パジュの本体（声や聞き取り）に順番を譲る（溜まった分を初めて消すときは 100 万枚ある）。
    """
    cutoff = f"capture_{(now - timedelta(seconds=keep_sec)):%Y%m%d_%H%M%S}.jpg"
    n = 0
    try:
        entries = os.scandir(folder)
    except FileNotFoundError:
        return 0
    with entries:
        for e in entries:
            if stop is not None and stop.is_set():
                break
            if e.name >= cutoff or not _CAPTURE_NAME.fullmatch(e.name):
                continue
            try:
                os.unlink(e.path)
            except OSError:
                continue
            n += 1
            if n % 1000 == 0:
                pause()
    return n


def _mask_source(source) -> str:
    """ログに出す前に、URL の認証情報を伏せる。

    `rtsp://user:pass@host/...` をそのまま出すと、**パスワードがログ file と画面に残る**
    （実機で 2026-09-12 に露見）。ホストと経路は残す——切り分けにはそれで足りる。
    """
    text = str(source)
    if "://" not in text:
        return text
    return re.sub(r"://[^@/]*@", "://***:***@", text)


def _where(at: "tuple[float, float] | None") -> str:
    return "不明" if at is None else f"({at[0]:.3f}, {at[1]:.3f})"


#: 首を動かす頼みをカメラが受け付けなかったとき（`move_to` の返りが Camera move… で始まる）の返り。
_NECK_REFUSED = "首を動かせなかった（カメラが受け付けない）。"
#: いまの向きを読めないときの返り。
_WHERE_UNKNOWN = "いまどこを向いているか分からないので、右や左では動けない。"
#: 動かす前から、もう着いていたときの `move_to` の返りの書き出し。
_ALREADY_THERE = "Already at"


class CameraTool:
    """Controls a camera via OpenCV (RTSP, USB, file) and optionally via ONVIF (PTZ)."""

    #: ONVIF が繋がったときに待つ口（事象・知-bw）。`EmbodiedAgent` がここでプリセットを読み、定点を配る。繋がるのは、
    #: 起動のとき、動体イベントの見張りの取り直し、首を動かす求めと向きを読む求めのどれかで、どの道でもここを 1 回通る。
    on_connected: "Callable[[], Awaitable[None]] | None" = None
    #: 首を動かし始めたとき（`neck_began`）と終えたとき（`neck_ended`）に呼ぶ口（環-aw 第 7 段・体）。待たない（`look` を
    #: 状態図の順番で遅らせない）。`EmbodiedAgent._on_neck` が状態図へ順に送る。
    on_neck: "Callable[[str], None] | None" = None

    def __init__(
        self,
        host: str | int,
        username: str | None = None,
        password: str | None = None,
        port: int = 2020,
        preview: bool = False,
        *,
        ptz_host: str | int | None = None,
        ptz_username: str | None = None,
        ptz_password: str | None = None,
        ptz_port: int | None = None,
        capture_keep_days: float | None = None,
        capture_prune_interval_sec: float | None = None,
        turn_degrees: float | None = None,
    ):
        self.host = host
        self.username = username
        self.password = password
        self.port = port
        self.preview = preview
        self.ptz_host = ptz_host if ptz_host is not None else host
        self.ptz_username = ptz_username
        self.ptz_password = ptz_password
        self.ptz_port = ptz_port if ptz_port is not None else port

        # 見に行ける定点（`知覚在席` §3-3）。`look` はこの中から選んで絶対移動する。
        self._poses: list[Pose] = []
        self._cam_onvif: Any = None
        self._ptz: Any = None
        self._profile_token: str | None = None
        # 諦めたあとも着くまで読み続ける裏の仕事（知-ay）。次の動きで取り消す。
        self._follow: "asyncio.Task[None] | None" = None
        #: 首の動きを 1 本ずつにする鍵（環-aw 第 7 段）。重なると、前の動きの待ちが次の動きのあとで「着かない」を書き、
        #: 体の始めと終わりも入れ替わる（見回りの 1 歩と `look` が重なったとき）。
        self._move_lock = asyncio.Lock()
        #: 最後に首を動かし終えた時刻（monotonic）。もう向いていたときと断られたときも残す。起動してからまだなら None（知-m）。
        self.last_turned_at: float | None = None

        self._cap: cv2.VideoCapture | None = None
        self._last_frame: Any = None
        # 直近に撮って保存した画像の在りか。見た印がこれを持ち、その求めのあいだ主LLM が
        # 画像そのものを見る（`イベント駆動ループ` v0.43）。`call()` の返りは変えない。
        self.last_capture_path: str | None = None
        self._running = False
        self._thread: threading.Thread | None = None
        # 取り込みの仕事を立てた時刻と、最後に映像を受けた時刻（monotonic）。機器の見張りが古さを見る（知-bv）。
        self._started_at: float | None = None
        # 閉じたか（閉じると、立て直しも、古い画像を消す仕事も止まる）。
        self._closed = threading.Event()
        # 古い画像を消す裏の仕事（環-bc）。値の既定は `config.CameraConfig`。
        from ..config import CameraConfig

        days = CameraConfig.capture_keep_days if capture_keep_days is None else capture_keep_days
        self._keep_sec = days * 86_400.0
        self._prune_interval = (
            CameraConfig.capture_prune_interval_sec
            if capture_prune_interval_sec is None
            else capture_prune_interval_sec
        )
        self._turn_degrees = CameraConfig.turn_degrees if turn_degrees is None else turn_degrees
        self._last_frame_at: float | None = None
        self._lock = threading.Lock()

        # Start background capture thread
        self.start()
        self._start_prune()

    @property
    def is_pan_tilt_available(self) -> bool:
        """Check if PTZ controls are supported by the camera."""
        hostname, _username, _password, _port = self._get_ptz_connection_params()
        # ONVIF is only attempted if PTZ host is not a simple integer (USB)
        if hostname is None:
            return False
        if isinstance(hostname, int) or (isinstance(hostname, str) and hostname.isdigit()):
            return False
        # If PTZ service is already connected, it's available.
        # Otherwise, assume it's available if it's an IP camera (will be lazy-connected later).
        return True

    def start(self):
        """Start the background capture thread."""
        if self._running:
            return
        self._running = True
        # 初めて立てた時刻だけを持つ。立て直しで新しくすると、開けないままでも古さが 0 に戻り、直ったと見誤る。
        if self._started_at is None:
            self._started_at = time.monotonic()
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def frame_is_fresh(self, within: float = 10.0) -> bool:
        """`within` 秒のうちに映像を受けたか（カメラが起きているかの目安・知-bw）。まだ 1 枚も受けていなければ False。

        起動のときに繋がらなかった ONVIF を取り直す前に見る（`EmbodiedAgent._connected_onvif`）。`frame_age` は 1 枚も
        受けていないと起動からの秒を返すので、この用には使えない。
        """
        at = self._last_frame_at
        return at is not None and time.monotonic() - at <= within

    def frame_age(self) -> "float | None":
        """最後に映像を受けてからの秒（知-bv）。まだ 1 枚も受けていなければ、初めて仕事を立ててからの秒。立てていなければ None。"""
        at = self._last_frame_at or self._started_at
        return None if at is None else time.monotonic() - at

    def reopen(self) -> bool:
        """取り込みの仕事が終わっていれば立て直し、True を返す（知-bv）。最初に開けないと、仕事は開き直さずに終わる（11/14）。

        生きている仕事は、読めないときに自分で 2 秒おきに開き直しているので、二つ目を立てない（同じ接続を取り合う）。
        閉じたあと（`close`）も立てない。どちらも False。
        """
        if self._closed.is_set():
            return False
        if self._thread is not None and self._thread.is_alive():
            logger.info("カメラの取り込みの仕事は動いているので、立て直さない")
            return False
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._running = False
        self.start()
        return True

    def close(self):
        """Stop capture and release resources."""
        self._closed.set()
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        if self._cap:
            self._cap.release()
        cv2.destroyAllWindows()
        logger.info("Camera resources released.")

    def _capture_loop(self):
        """Background thread to keep camera buffer fresh and optionally show preview."""
        source = self._get_stream_url()

        # Suppress ffmpeg C-level warnings (SEI type 764 spam from Tapo).
        # Cannot redirect stderr (breaks Textual TUI), so use OPENCV env vars instead.
        os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"  # AV_LOG_QUIET
        os.environ["OPENCV_LOG_LEVEL"] = "SILENT"

        def _open_cap() -> cv2.VideoCapture:
            if isinstance(source, str) and source.startswith("rtsp://"):
                # stimeout: socket-level read timeout in microseconds (5 s).
                # Reduces dead-stream recovery from 30–47 s to ~5 s.
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|stimeout;5000000"
            return cv2.VideoCapture(
                source, cv2.CAP_FFMPEG if isinstance(source, str) else cv2.CAP_ANY
            )

        try:
            self._cap = _open_cap()

            if not self._cap.isOpened():
                logger.error("Failed to open camera source: %s", _mask_source(source))
                self._running = False
                return

            logger.info("Camera capture thread started for source: %s", _mask_source(source))

            while self._running:
                ret, frame = self._cap.read()
                if not ret:
                    logger.warning("Failed to read frame, retrying in 2s...")
                    self._cap.release()
                    self._cap = None
                    time.sleep(2.0)
                    self._cap = _open_cap()
                    continue

                with self._lock:
                    self._last_frame = frame.copy()
                    self._last_frame_at = time.monotonic()

                if self.preview:
                    cv2.imshow("Familiar-AI Camera Preview", frame)
                    # waitKey is required for imshow to actually render
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        self.preview = False
                        cv2.destroyAllWindows()

            if self._cap:
                self._cap.release()
                self._cap = None
        finally:
            pass

    async def _ensure_connected(self, *, retrying: bool = False) -> bool:
        """Ensure ONVIF connection is established for PTZ (optional).

        繋がったら `on_connected` を待つ（定点を読む・知-bw）。`retrying` は、起動のときに繋がらなかった接続を間をあけて
        取り直すとき。失敗の記録を DEBUG に下げる（カメラが落ちているあいだ、同じ警告でログを埋めない）。
        """
        if self._cam_onvif is not None:
            return True

        hostname, username, password, port = self._get_ptz_connection_params()
        if hostname is None:
            return False
        if isinstance(hostname, int) or (isinstance(hostname, str) and hostname.isdigit()):
            return False

        wsdl_dir = _onvif_wsdl_dir()

        # Try the configured port first, then common fallback ports (Eufy/generic cameras
        # often use 8080 or 80 instead of Tapo's default 2020).
        ports_to_try = [port]
        for fallback in (8080, 80):
            if fallback != port:
                ports_to_try.append(fallback)

        last_error: Exception | None = None
        for try_port in ports_to_try:
            cam = None
            try:
                cam = ONVIFCamera(hostname, try_port, username, password, wsdl_dir=wsdl_dir)
                await cam.update_xaddrs()
                media = await cam.create_media_service()
                profiles = await media.GetProfiles()
                self._profile_token = profiles[0].token if profiles else "Profile_1"
                self._ptz = await cam.create_ptz_service()
                self._cam_onvif = cam
                logger.info("Camera PTZ connected via ONVIF: %s (port %d)", hostname, try_port)
            except Exception as e:
                logger.debug("ONVIF PTZ port %d failed for %s: %s", try_port, hostname, e)
                last_error = e
                # 失敗した接続のセッションを閉じる（ポート総当りで漏れが積もるのを防ぐ）。
                if cam is not None:
                    with contextlib.suppress(Exception):
                        await cam.close()
                continue
            # 繋がったことを知らせる。知らせた先が落ちても接続は使えるので、首を動かす道の返りは変えない。
            if self.on_connected is not None:
                try:
                    await self.on_connected()
                except Exception:  # noqa: BLE001
                    logger.exception("ONVIF が繋がったあとの定点の読みに失敗した（接続は使える）")
            return True

        (logger.debug if retrying else logger.warning)(
            "ONVIF PTZ unavailable for %s (tried ports %s). "
            "Pan/tilt will be disabled. Last error: %s. "
            "Tip: set CAMERA_PTZ_PORT to the correct ONVIF port for your camera "
            "(Tapo=2020, Eufy=8080).",
            hostname,
            ports_to_try,
            last_error,
        )
        return False

    def _get_stream_url_parts(self):
        if isinstance(self.host, str) and "://" in self.host:
            return urlparse(self.host)
        return None

    def _get_ptz_connection_params(
        self,
    ) -> tuple[str | int | None, str | None, str | None, int]:
        ptz_host = self.ptz_host
        if isinstance(ptz_host, str) and "://" in ptz_host:
            parsed_ptz = urlparse(ptz_host)
            hostname: str | int | None = parsed_ptz.hostname or ptz_host
        else:
            hostname = ptz_host

        stream_parts = self._get_stream_url_parts()
        stream_username = stream_parts.username if stream_parts is not None else None
        stream_password = stream_parts.password if stream_parts is not None else None

        username = self.ptz_username or self.username or stream_username
        password = self.ptz_password or self.password or stream_password
        port = self.ptz_port
        return hostname, username, password, port

    def _get_stream_url(self) -> str | int:
        from ..config import CameraConfig

        return CameraConfig(
            host=str(self.host) if self.host is not None else "",
            username=self.username or "",
            password=self.password or "",
        ).stream_url("stream1")

    async def capture(self, *, patrol: bool = False) -> tuple[str | None, str | None]:
        """Get the latest frame from the background thread. Returns (base64_jpeg, saved_path).

        `patrol=True`（在席の見回り）は、いつも同じ `patrol.jpg` に書き直し、`last_capture_path` を変えない（環-bc）。
        見回りは 3 秒おきに撮り、その画像を使うのは同じ 1 回の確かめの中だけなので、時刻つきの名前で残さない。
        返す場所は次の見回りで書き直されるので、持っておかない（すぐ読むだけにする）。書き直しは一時ファイルから
        入れ替えるので、読んでいる途中で空や書きかけにはならない。
        """
        frame = None
        with self._lock:
            if self._last_frame is not None:
                frame = self._last_frame.copy()

        if frame is None:
            logger.warning("No frame available from capture thread.")
            return None, None

        try:
            # Resize for AI (standardizing input size)
            h, w = frame.shape[:2]
            target_h = 640
            if h > target_h:
                scale = target_h / h
                frame = cv2.resize(frame, (int(w * scale), target_h))

            # Encode
            success, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not success:
                return None, None

            data = buffer.tobytes()
            b64 = base64.b64encode(data).decode()

            # Save to disk
            if patrol:
                CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
                save_path = CAPTURE_DIR / _PATROL_NAME
                tmp = save_path.with_name(save_path.name + ".tmp")
                tmp.write_bytes(data)
                os.replace(tmp, save_path)
            else:
                save_path = _save_capture(CAPTURE_DIR, data, datetime.now())
                self.last_capture_path = str(save_path)

            return b64, str(save_path)
        except Exception as e:
            logger.warning("Error processing frame: %s", e)
            return None, None

    def _start_prune(self) -> None:
        """古い画像を消す裏の仕事を 1 本立てる（環-bc）。間隔だけ待って消す、を閉じるまで繰り返す。

        最初の 1 回も間隔のあとにする（起動のあいだに 100 万枚を消して、モデルの読み込みと取り合わない）。
        間隔が 0 以下なら立てない（消さない）。
        """
        if self._prune_interval <= 0:
            logger.info("古い画像を消す間隔が 0 以下なので、消さない")
            return

        def _run() -> None:
            while not self._closed.wait(self._prune_interval):
                started = time.monotonic()
                try:
                    n = prune_captures(
                        CAPTURE_DIR, keep_sec=self._keep_sec, now=datetime.now(), stop=self._closed
                    )
                    if n:
                        logger.info(
                            "古い画像を消した：%d 枚、%.1f 秒", n, time.monotonic() - started
                        )
                except Exception:  # noqa: BLE001
                    logger.warning("古い画像を消せなかった（次の回にまた試す）", exc_info=True)

        threading.Thread(target=_run, name="capture-prune", daemon=True).start()

    def set_poses(self, poses: list[Pose]) -> None:
        """見に行ける定点を渡す。道具の定義（`enum`）と `look` の行き先になる。"""
        self._poses = list(poses)

    async def move_to(self, pan: float, tilt: float) -> str:
        """定点へ向く（絶対 pan/tilt）。首の動きは 1 本ずつ（`_move_lock`・前の動きが着くか諦めるまで待つ）。"""
        async with self._move_lock:
            return await self._move_to(pan, tilt)

    async def _move_to(self, pan: float, tilt: float) -> str:
        """定点へ向く（絶対 pan/tilt）。

        見回りは「絶対 pan/tilt で1定点へ移動 → 観察」を1ステップとする（`ユースケース③`）。
        相対移動では、誤差が積もって定点からずれていく。範囲外は手前で丸める（カメラに
        拒否させるより、届く範囲まで動かすほうがよい）。
        """
        if not await self._ensure_connected():
            return "Camera movement (PTZ) not supported for this source."
        pan = max(-1.0, min(1.0, float(pan)))
        tilt = max(-1.0, min(1.0, float(tilt)))
        if self._follow is not None and not self._follow.done():
            self._follow.cancel()  # 前の動きの読み続けを次の動きと混ぜない（知-ay）
        self._follow = None
        self._tell_neck("neck_began")
        try:
            start = await self.position()
            try:
                await self._ptz.AbsoluteMove(
                    {
                        "ProfileToken": self._profile_token,
                        "Position": {"PanTilt": {"x": pan, "y": tilt}},
                    }
                )
            except Exception as e:  # noqa: BLE001
                logger.warning("Camera absolute move failed: %s", e)
                return f"Camera move failed: {e}"
            await self._settle(pan, tilt, start)
            if start is not None and self._arrived(start, pan, tilt):
                return f"{_ALREADY_THERE} pan={pan:+.4f} tilt={tilt:+.4f}."
            return f"Turned to pan={pan:+.4f} tilt={tilt:+.4f}."
        finally:
            self.last_turned_at = time.monotonic()
            # 着いても、上限で諦めても、読めなくても、打ち切られても終わりを伝える（体が首を動かしているのまま残らない）
            self._tell_neck("neck_ended")

    def _tell_neck(self, event: str) -> None:
        if self.on_neck is None:
            return
        try:
            self.on_neck(event)
        except Exception:  # noqa: BLE001
            logger.warning("首の %s を伝えられなかった", event, exc_info=True)

    #: 着いたとみなす差（定点の一致判定 `camera.pose_tolerance` の既定と同じ 0.02）。
    SETTLE_TOLERANCE = 0.02
    #: 動き終わるのを待つ上限（秒）と刻み。実機は正面→押入（pan 0.18）に約 1 秒。
    #: 上限は 5 秒〔仮〕（知-ay・2026-11-24）：3 秒で着かなかった 126 回（10/15〜11/24 のログ）は、どれも 3.2〜4.6 秒で
    #: 遅れて着いた（横を動かしてから傾きを動かす）。諦めると動いている最中の写真を撮り、見えの普通や見比べに入る。
    SETTLE_MAX_SEC = 5.0
    SETTLE_STEP_SEC = 0.2
    #: 諦めたあと着くまで読み続ける窓（秒・動き始めから）。待ちの上限ではなく、上限を決め直すための測り（知-ay）。
    SETTLE_FOLLOW_SEC = 15.0

    def _arrived(self, here: "tuple[float, float]", pan: float, tilt: float) -> bool:
        return (
            abs(here[0] - pan) <= self.SETTLE_TOLERANCE
            and abs(here[1] - tilt) <= self.SETTLE_TOLERANCE
        )

    async def _settle(
        self, pan: float, tilt: float, start: "tuple[float, float] | None" = None
    ) -> None:
        """動き終わるまで待つ（2026-09-16 実機）。

        以前は 0.4 秒待つだけで返り、`look` はその直後に撮っていた。位置は目標の途中で、
        写真は動いている最中のもの。この機体の `MoveStatus` は UNKNOWN なので、読んだ位置が
        目標に収まるまで待つ。読めない・着かないときは上限で諦めて先へ進む（警告は残す）。

        着くまでの秒数を残す（知-ay・横を動かしてから傾きを動かすように見え、遠い定点へは 3 秒で着かなかったので上限を 5 秒にした）。
        諦めたときは裏で読み続け、遅れて着いた秒数を残す。
        """
        waited = 0.0
        while True:
            await asyncio.sleep(self.SETTLE_STEP_SEC)
            waited += self.SETTLE_STEP_SEC
            here = await self.position()
            if here is None:
                return
            if self._arrived(here, pan, tilt):
                logger.info(
                    "Camera settled（着いた）: %.1f 秒 from=%s to=(%.3f, %.3f)",
                    waited,
                    _where(start),
                    pan,
                    tilt,
                )
                return
            if waited >= self.SETTLE_MAX_SEC:
                logger.warning(
                    "Camera did not settle（着かない）: target=(%.3f, %.3f) now=(%.3f, %.3f)",
                    pan,
                    tilt,
                    here[0],
                    here[1],
                )
                self._follow = asyncio.ensure_future(self._follow_up(pan, tilt, start, waited))
                return

    async def _follow_up(
        self, pan: float, tilt: float, start: "tuple[float, float] | None", waited: float
    ) -> None:
        """諦めたあとも着くまで読み、遅れて着いた秒数を残す（知-ay）。撮る処理は待たせない。"""
        while waited < self.SETTLE_FOLLOW_SEC:
            await asyncio.sleep(self.SETTLE_STEP_SEC)
            waited += self.SETTLE_STEP_SEC
            here = await self.position()
            if here is None:
                return
            if self._arrived(here, pan, tilt):
                logger.info(
                    "Camera settled late（遅れて着いた）: %.1f 秒 from=%s to=(%.3f, %.3f)",
                    waited,
                    _where(start),
                    pan,
                    tilt,
                )
                return
        logger.warning(
            "Camera did not settle in %.0f 秒でも着かない: from=%s to=(%.3f, %.3f)",
            self.SETTLE_FOLLOW_SEC,
            _where(start),
            pan,
            tilt,
        )

    async def position(self) -> tuple[float, float] | None:
        """いまどこを向いているか。読めなければ `None`。

        分からないときに (0,0) を返すと、向いていない定点を向いていることにしてしまい、
        その定点の「普通」と在席マップが別の場所の映像で汚れる。
        """
        if not await self._ensure_connected():
            return None
        try:
            status = await self._ptz.GetStatus({"ProfileToken": self._profile_token})
            pt = status.Position.PanTilt
            return (float(pt.x), float(pt.y))
        except Exception as e:  # noqa: BLE001
            logger.warning("Camera position read failed: %s", e)
            return None

    async def presets(self) -> "list[Pose] | None":
        """カメラに登録されたプリセットを定点として読む。

        人がカメラのアプリで足したものがそのまま定点になる。読めなければ None を返す（本当に 0 件の [] と分ける・
        呼び手が後で読み直すかを決める・知-bw・2026-11-24）。
        """
        if not await self._ensure_connected():
            return None
        try:
            raw = await self._ptz.GetPresets({"ProfileToken": self._profile_token})
        except Exception as e:  # noqa: BLE001
            logger.warning("Camera preset read failed: %s", e)
            return None
        out: list[Pose] = []
        for item in raw or []:
            pos = getattr(item, "PTZPosition", None)
            pt = getattr(pos, "PanTilt", None) if pos is not None else None
            if pt is None:
                continue
            name = str(getattr(item, "Name", None) or getattr(item, "token", ""))
            out.append(Pose(name, float(pt.x), float(pt.y)))
        return out

    async def move(self, direction: str, degrees: int = 30) -> str:
        if not await self._ensure_connected():
            return "Camera movement (PTZ) not supported for this source."
        try:
            pan_delta = 0.0
            tilt_delta = 0.0
            if direction == "left":
                pan_delta = degrees / 180.0
            elif direction == "right":
                pan_delta = -degrees / 180.0
            elif direction == "up":
                tilt_delta = -degrees / 90.0
            elif direction == "down":
                tilt_delta = degrees / 90.0

            # Relative move via ONVIF PTZ service
            await self._ptz.RelativeMove(
                {
                    "ProfileToken": self._profile_token,
                    "Translation": {"PanTilt": {"x": pan_delta, "y": tilt_delta}},
                }
            )
            await asyncio.sleep(0.4)
            return f"Looked {direction} by ~{degrees} degrees."
        except Exception as e:
            logger.warning("Camera move failed: %s", e)
            # 失敗時はセッションを閉じてから破棄（Unclosed client session の漏れ防止）。
            if self._cam_onvif is not None:
                with contextlib.suppress(Exception):
                    await self._cam_onvif.close()
            self._cam_onvif = None
            self._ptz = None
            return f"Camera move failed: {e}"

    def get_tool_definitions(self) -> list[dict]:
        defs: list[dict] = [
            {
                "name": "see",
                "description": (
                    "Open your eyes and see what's in front of you. Use freely without asking "
                    "permission. The picture arrives in the next iteration; if it is already "
                    "here, do not call see() again — just talk about what you see."
                ),
                "input_schema": {"type": "object", "properties": {}},
            },
        ]
        # 定点が無ければ首を振る先も無い。選べない動作は見せない。
        if self._poses:
            defs.append(
                {
                    "name": "look",
                    "description": (
                        "Turn your neck. Either to one of the places you know (pose), or relative to "
                        "where you are looking now (direction: 右/左 turn sideways by a fixed angle, "
                        "上/下 move to the nearest known place that way). Give exactly one of pose or "
                        "direction."
                    ),
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "pose": {"type": "string", "enum": [p.name for p in self._poses]},
                            "direction": {"type": "string", "enum": list(DIRECTIONS)},
                        },
                    },
                }
            )
        return defs

    async def call(self, tool_name: str, tool_input: dict) -> tuple[str, str | None]:
        if tool_name == "see":
            b64, save_path = await self.capture()
            if b64:
                return f"You see the current view (saved to {save_path}).", b64
            return "Camera capture failed.", None
        elif tool_name == "look":
            direction = str(tool_input.get("direction", "") or "").strip()
            if direction not in DIRECTIONS and any(p.name == direction for p in self._poses):
                # 調停が定点の名前を direction に入れ、首が動かず撮りもしなかった（知-aw・10 月に 37 回）。
                tool_input = {**tool_input, "pose": direction}
                direction = ""
            if direction:
                # 相対の向き（知-m ③）。右・左は、いまの向きから決まった角度だけ横に回る（2027-01-02 本人の決定。
                # 前は最も近い定点へ動き、窓の左を頼むと高い所のテレビへ向いた）。上・下と、`to_place`（見回りと
                # 「テレビの右」）は、その方向で最も近い定点へ動く。名前の無い向きでは在席を数えない。
                if direction in ("右", "左") and not tool_input.get("to_place"):
                    return await self._turn_sideways(direction)
                here = await self.position()
                if here is None:
                    return _WHERE_UNKNOWN, None
                pose = pose_toward(self._poses, here, direction)
                if pose is None:
                    # 場所の名前を並べると、返事が「いま見えるのは窓やテレビ」と言った（2027-01-01 の試し）。
                    return (
                        f"{NOT_TURNED}。これより{direction}に、知っている場所が無い。",
                        None,
                    )
                if (await self.move_to(pose.pan, pose.tilt)).startswith("Camera move"):
                    return _NECK_REFUSED, None
                return await self._turned(f"{direction}の{pose.name}{TURNED}。")
            name = str(tool_input.get("pose", ""))
            pose = next((p for p in self._poses if p.name == name), None)
            if pose is None:
                # 知らない場所へ動かすと、どの定点でもない向きで止まる（振動中ゲートに落ちて
                # 在席も「普通」も更新されなくなる）。動かさずに、知らないことを伝える。
                return f"「{name}」がどこか分からない。", None
            moved = await self.move_to(pose.pan, pose.tilt)
            if moved.startswith("Camera move"):
                return _NECK_REFUSED, None
            already = moved.startswith(_ALREADY_THERE)
            return await self._turned(f"{pose.name}{ALREADY_TURNED if already else TURNED}。")
        return f"Unknown tool: {tool_name}", None

    async def _turn_sideways(self, direction: str) -> tuple[str, str | None]:
        """いまの向きから横へ決まった角度だけ回る。足りなければ端まで回ってそう言い、もう端なら動かない（知-m）。

        向きは、前の動きが終わってから読む（途中の位置から数えると、回る角度も縦もずれる）。
        """
        end = f"これより{direction}には回れない。"
        async with self._move_lock:
            here = await self.position()
            if here is None:
                return _WHERE_UNKNOWN, None
            pan = turn_sideways(here[0], direction, self._turn_degrees)
            if abs(pan - here[0]) <= self.SETTLE_TOLERANCE:
                return f"{NOT_TURNED}。{end}", None
            if (await self._move_to(pan, here[1])).startswith("Camera move"):
                return _NECK_REFUSED, None
        at_end = abs(pan) >= 1.0
        return await self._turned(f"{direction}{TURNED}。" + (f"{AT_END}{end}" if at_end else ""))

    async def _turned(self, text: str) -> tuple[str, str | None]:
        """首を向けたあと、その場で 1 枚撮る（首振りと目は一続きの動作・2026-09-16）。

        向いた先を誰も見ないと、帰りの調停は「右を見る」がまだ済んでいないと読んで `look` を
        選び直した（実機 15:11・18 秒）。撮れなければ向いたことだけ返す。
        """
        try:
            b64, _path = await self.capture()
        except Exception as e:  # noqa: BLE001
            logger.warning("向いた先を撮れなかった: %s", e)
            b64 = None
        if not b64:
            return f"{text}写真は撮れなかった。", None
        return text, b64
