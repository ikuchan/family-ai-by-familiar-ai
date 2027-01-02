"""端末の口（端-b 段 1-ろ-4・課題9 §6.6）：端末の言葉を受け、返事を送り返す待ち受け。

端末（家族の Android のアプリ）は `/device?name=端末の名前` に WebSocket でつなぐ。待ち受けは入っている `aiohttp` の
`web` で立てる（依存は増えない）。番地とポートは `DeviceLinkConfig`（合言葉が無ければ機体の中だけ・受ける相手は機体の中と Tailscale の番地・端-d）。

- つないだら、声の設定（`{"type": "hello", "voice": {"model": …, "voice": …}, "names": …, "speakers": …, "busy": …}`）を送る。
  返事の声は端末が合成に頼む（課題9 §4 の 3 の続き）。鍵は送らない。`names` はパジュの呼び名（端末が名前を呼ぶ合図に使う）、
  `speakers` は話者のボタンに並べる家族の呼び名（端-c c2・アプリに家族の名前を書かない）。
- 窓の持ち主が変わったら（`window`・状態図から I を通って届く）、各端末へ `{"type": "window", "busy": …}` を送る（端-b 段
  1-は）。`busy` は、窓が開いていて持ち主がその端末でないとき真で、端末は話す画面をグレーにする。その端末の値が変わった
  ときだけ送り、誰と話しているかは送らない。
- 端末から `{"type": "say", "text": …, "speaker": …}` が届いたら、入口（`push`）へ端末の言葉として流す。入口は最初の反復が
  終わるまで返らないので、読む輪では待たずにタスクで流す。
- 返事は受け手（`send`・`InformationProcessing.set_device_listener` に登録する）が受け、その端末へ渡った順に送る。種類は
  say（`text` は声にする字、`display` は画面の字）・cue・closed・refused（`event_loop.set_device_listener`）。
- 端末が言葉に `reply_voice`（`raw`・`small`）を添えていれば、返事（say）のあとに、家と同じ合成で作った声を送る（端-c c5・
  案 A・本人の決定 2026-12-12・課題9 §8.12）：`voice`（形式）→ 音（バイナリ）→ `voice_end`（秒）。声を送り終えるまで、その端末への
  ほかの知らせは後ろで待つ。`raw` は届いたそばから流し、`small` は全部そろってから WebM の Opus に縮める（縮められなければ生のまま）。
- 読めない字・知らない種類はログに残して捨て、つながりは切らない。空か長すぎる言葉は断ったと返す（端末が待ち続けない）。同じ名前の 2 本目がつながれば、古いほうを
  閉じる（仮）。入口を待つ言葉は 1 台につき 3 つまでで、それより多ければ断ったと返す（仮）。
- Origin を付けたつなぎ（ブラウザのページ）は断る（仮）。
- 家族の端末かどうかは、端末ごとの合言葉（`DeviceLinkConfig.keys`・ASCII の字だけ・起動のときに読む）で確かめる
  （課題9 §8.10）。名前と合言葉の組が合わなければ断る。落とした端末は組を消して起動し直す。端末は `Authorization: Bearer 合言葉` を
  付けてつなぎ、無いか違えば 401 で断る。使える組が 1 つも無ければ、渡された番地によらず機体の中（127.0.0.1）
  だけで待ち受け、合言葉を確かめない（仮・2026-11-26）。合言葉はログに出さない。
- 受ける相手は、機体の中（127.0.0.0/8）と Tailscale の番地（100.64.0.0/10）だけ（端-d・本人の決定・2026-12-12）。家の Wi-Fi の
  番地からは、合言葉があっても 403 で断る。断る前に頭書きは届いているので、端末には Tailscale の番地を入れる（課題9 §8.11）。

- `/app/version.json` と `/app/paju.apk` で、新しいアプリの版の知らせと APK を渡す（自動更新・本人の決定・2026-12-26・課題9
  §8.14）。受ける相手の確かめは `/device` と同じ。置くのは `scripts/publish_app.sh`。

ログには端末の名前を印（`redact.tag`）で、言葉を字数で出す（家族の言葉と名前を出さない）。
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import ipaddress
import json
import logging
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, AsyncGenerator, Awaitable, Callable, Coroutine

from aiohttp import WSMsgType, web

from ..core import device_place
from . import reverse_geo
from ..core.redact import chars, tag
from ..store import clock

logger = logging.getLogger(__name__)

#: 入口：`push(端末の名前, 言葉, 押した話者)`。
Push = Callable[
    [str, str, str, "device_place.Where | None"], Coroutine[Any, Any, Any]
]  # (端末, 言葉, 話者, 居場所)
#: 緯度経度 → 市区町村。引けなければ None（`io/reverse_geo.Locator`）。
Locate = Callable[[float, float], Awaitable["device_place.Town | None"]]
#: 返事の声の合成：声にする字から、生の音（`PCM_RATE`・16 bit・1 ch）を届いたそばから返す（家と同じ合成・端-c c5）。
Synth = Callable[[str], AsyncGenerator[bytes, None]]
#: 生の音を縮める（WebM に入れた Opus）。
Encode = Callable[[bytes], Awaitable[bytes]]

PCM_RATE = 24000  # 合成から届く生の音の速さ（Gemini の声）
_PCM_BYTES_PER_SEC = PCM_RATE * 2
#: 端末が頼める声の形：`raw` 生のまま届いたそばから流す・`small` 全部そろってから縮めて送る（本人の決定・2026-12-12）。
_REPLY_VOICES = ("raw", "small")


def _voice_end(sent: int) -> dict:
    """声の終わりの知らせ。秒は送った生の音のぶん。"""
    return {"type": "voice_end", "seconds": round(sent / _PCM_BYTES_PER_SEC, 2)}


async def ffmpeg_opus(pcm: bytes) -> bytes:
    """生の音を、WebM に入れた Opus（24 kbps）に縮める。Android 8 から読める入れ物（Ogg は Android 10 から）。"""
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "s16le",
        "-ar",
        str(PCM_RATE),
        "-ac",
        "1",
        "-i",
        "pipe:0",
        "-c:a",
        "libopus",
        "-b:a",
        "24k",
        "-f",
        "webm",
        "pipe:1",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, _ = await asyncio.wait_for(proc.communicate(pcm), 30.0)
    except BaseException:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        raise
    if proc.returncode != 0 or not out:
        raise RuntimeError(f"ffmpeg が縮められなかった（終了 {proc.returncode}）")
    return out


APP_FILES = ("version.json", "paju.apk")  # 端末に渡すのはこの 2 つだけ（自動更新・課題9 §8.14）
_NAME_MAX = 32  # 端末の名前と話者の名前の長さの上限（仮）
_PENDING_MAX = 3  # 1 台が入口を待たせておける言葉の数（仮）。多すぎる言葉で家の列を埋めない
KEY_MIN = 15  # 外で待ち受けるのに要る合言葉の長さ（本人の決定・2026-12-12）。短い合言葉は、Tailscale につながる誰かに当てられうる
_INSIDE = "127.0.0.1"
# 受ける相手の番地：機体の中と、Tailscale が端末に配る番地だけ（端-d・本人の決定・2026-12-12）。家の Wi-Fi は暗号の無い道
# なので、合言葉があっても受けない。待ち受けは IPv4 だけなので、IPv4 の範囲だけを持つ。
_ALLOWED = (ipaddress.ip_network("127.0.0.0/8"), ipaddress.ip_network("100.64.0.0/10"))
_NO_KEY = b"\0" * KEY_MIN  # 組の無い名前と比べる字（名前の有る無しで、比べる長さを変えない）


def wav_pcm(source: "str | BytesIO", name: str) -> bytes:
    """WAV（16 bit）を、端末へ送る生の音（24 kHz・16 bit・1 ch）にする。読めなければ空。`name` はログ用。

    速さが違う音（SBV2 の 44.1 kHz）は線形に補って直す。
    """
    import wave

    import numpy as np

    try:
        with wave.open(source, "rb") as w:
            rate, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
            frames = w.readframes(w.getnframes())
    except (OSError, EOFError, wave.Error):
        logger.warning("device-link 録音を読めなかった：%s", name)
        return b""
    if width != 2 or not frames:
        logger.warning("device-link 録音の形が違う：%s", name)
        return b""
    data = np.frombuffer(frames, dtype="<i2").reshape(-1, channels).mean(axis=1)
    if rate != PCM_RATE:
        n = int(round(len(data) * PCM_RATE / rate))
        data = np.interp(np.linspace(0, len(data) - 1, n), np.arange(len(data)), data)
    return np.clip(np.round(data), -32768, 32767).astype("<i2").tobytes()


def recorded_pcm(name: str) -> bytes:
    """作り置きの録音 `sounds/<name>.wav`（いまの声の版・出-bv）を、端末へ送る生の音にする。無ければ空（字だけ届く）。"""
    from ..core.reaction_cue import voiced

    path = voiced(Path(__file__).resolve().parent.parent / "sounds" / f"{name}.wav")
    return wav_pcm(str(path), path.name)


async def _recorded_chunks(name: str) -> AsyncGenerator[bytes, None]:
    """録音の音を 1 つにまとめて渡す（`_send_voice` の音の出どころ）。読むのはイベントループの外。"""
    pcm = await asyncio.to_thread(recorded_pcm, name)
    if pcm:
        yield pcm


def parse_keys(raw: str) -> "dict[str, bytes]":
    """`端末の名前:合言葉` を `,` で区切った字から、端末の名前 → 合言葉。使えない組は WARNING を残して使わない。

    名前は最初の `:` の前（名前に `:` と `,` は使えない・32 字まで）、合言葉はそのあと（`,` は使えない）。端末は合言葉を
    頭書きに書くので、合言葉は ASCII の字だけ（日本語の合言葉は端末が送れない）で、`KEY_MIN` 字以上。同じ名前の組が
    2 つあれば、どちらが正しいか分からないので両方とも使わない。合言葉はログに出さない。
    """
    keys: dict[str, bytes] = {}
    twice: set[str] = set()
    for part in raw.split(","):
        if not part.strip():
            continue
        if ":" not in part:
            logger.warning("device-link 合言葉の組に「端末の名前:合言葉」の形でないものがある")
            continue
        name, _, key = (s.strip() for s in part.partition(":"))
        if not name or len(name) > _NAME_MAX:
            logger.warning(
                "device-link 合言葉の組に、名前が無いか %d 字を超えるものがある", _NAME_MAX
            )
        elif not (len(key) >= KEY_MIN and key.isascii() and key.isprintable()):
            logger.warning(
                "device-link 端末（%s）の合言葉が %d 字に満たないか ASCII でないので使わない",
                tag(name),
                KEY_MIN,
            )
        elif name in keys or name in twice:
            logger.warning(
                "device-link 端末（%s）の合言葉の組が 2 つあるので、どちらも使わない", tag(name)
            )
            keys.pop(name, None)
            twice.add(name)
        else:
            keys[name] = key.encode()
    if raw.strip() and not keys:
        logger.warning("device-link 使える合言葉の組が無いので、機体の中だけで待ち受ける")
    return keys


def peer_allowed(peer: "str | None") -> bool:
    """つないできた番地が、機体の中か Tailscale の番地なら真。読めない番地は受けない。"""
    try:
        ip = ipaddress.IPv4Address(peer or "")
    except ValueError:
        return False
    return any(ip in net for net in _ALLOWED)


class _Link:
    """つながっている端末 1 台。送りは 1 本の鎖にして、渡った順に届ける。"""

    def __init__(self, ws: web.WebSocketResponse) -> None:
        self.ws = ws
        self.since = (
            clock.now_utc()
        )  # つながった時刻（返せていないことを確かめるのは、そのあとにつながり直したとき）
        self.tasks: set[asyncio.Task] = set()  # 送りの鎖（閉じるときに止める）
        self._last: "asyncio.Task | None" = None
        self.busy = False  # 最後に知らせた「話せない」（変わったときだけ送る）
        self.heard = False  # このつながりで言葉を受けたか（声で返すかは、受けた言葉が決める）
        self.voicing: set[asyncio.Task] = set()  # 作って送っている返事の声（やめるときに止める）

    def send(self, data: dict) -> None:
        self.then(str(data.get("type")), lambda: self.ws.send_json(data))

    def then(self, label: str, job: "Callable[[], Awaitable[Any]]") -> asyncio.Task:
        """前の送りが終わってから `job` を回す（返事の声も同じ鎖に並べ、あとの知らせを声の後ろで待たせる）。"""
        task = asyncio.get_running_loop().create_task(self._after(self._last, label, job))
        self._last = task
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    def hush(self) -> None:
        """作って送っている返事の声をやめる。鎖のあとの知らせ（`closed` など）は、そのまま続けて送る。"""
        for task in list(self.voicing):
            task.cancel()
        self.voicing.clear()  # 終わりの知らせを送っている声を、もう一度やめない

    def stop(self) -> None:
        for task in list(self.tasks):
            task.cancel()

    async def _after(
        self, before: "asyncio.Task | None", label: str, job: "Callable[[], Awaitable[Any]]"
    ) -> None:
        if before is not None:
            await asyncio.wait({before})  # 前の送りの成否は見ない。自分が止められたら止まる
        if self.ws.closed:
            return
        try:
            await job()
        except Exception:  # noqa: BLE001
            logger.warning("device-link 端末へ送れなかった（%s）", label, exc_info=True)


class DeviceLink:
    """端末の口。`start` で待ち受け、`close` で止める。何度呼んでも二重には立たない。"""

    def __init__(
        self,
        push: Push,
        voice: dict,
        *,
        host: str,
        port: int,
        keys: str = "",
        max_chars: int = 2000,
        names: "Callable[[], list[str]]" = list,
        speakers: "Callable[[], list[str]]" = list,
        synth: "Synth | None" = None,
        encode: Encode = ffmpeg_opus,
        locate: "Locate | None" = None,
        app_dir: str = "",
    ) -> None:
        self._push = push
        # 端末が添えた緯度経度から市区町村を引く口（2026-12-13）。試験は偽を渡す（外へつながない）
        self._locate: Locate = locate or reverse_geo.Locator()
        #: 端末の名前ごとの、居場所を引く順番（引くあいだに、あとの言葉が先に入口へ入らないように）
        self._locating: dict[str, asyncio.Lock] = {}
        self._voice = {"model": voice.get("model", ""), "voice": voice.get("voice", "")}
        # つなぐたびに読む（/reload で読み直した ME.md・FAMILY.md も伝わる）
        self._names = names  # パジュの呼び名（端末が名前を呼ぶ合図に使う）
        self._speakers = speakers  # 話者のボタンに並べる家族の呼び名（ログには出さない）
        self._keys = parse_keys(keys)  # 端末の名前 → 合言葉
        self._synth = synth  # 返事の声の合成（家と同じ・無ければ声は送らない）
        #: 端末の名前ごとに、最後に受けた言葉が頼んだ返事の声の形（つなぎ直しても覚えている・無ければ字だけ）
        self._reply_voices: dict[str, str] = {}
        self._encode = encode
        self._app_dir = app_dir  # 新しいアプリの置き場（空なら渡さない）
        #: 待ち受ける番地。使える合言葉が無ければ機体の中だけ（機体の外の誰もが家族の名前で話しかけられないように）。
        self.host = host if self._keys else _INSIDE
        self._port = port
        self._max_chars = max_chars
        self._links: dict[str, _Link] = {}
        self._pending: dict[
            str, int
        ] = {}  # 端末の名前ごとの、入口を待っている言葉の数（つなぎ直しても数え続ける）
        self._closing = False
        self._pushes: set[asyncio.Task] = set()
        self._runner: "web.AppRunner | None" = None
        self.port = 0  # 実際に待ち受けているポート（ポート 0 を渡したとき用）
        #: 最後に知らせた窓の持ち主（家は空・閉じていれば None）。同じ値は送り直さず、つないだ端末には hello に添える。
        self._owner: "str | None" = None

    async def start(self) -> bool:
        """待ち受ける。番地を取れなければ WARNING を残して偽を返す（起動は止めない）。"""
        if self._runner is not None:
            return True
        self._closing = False
        app = web.Application()
        app.router.add_get("/device", self._handle)
        app.router.add_get("/app/{file}", self._handle_app)
        runner = web.AppRunner(app, handle_signals=False)
        await runner.setup()
        site = web.TCPSite(runner, self.host, self._port)
        try:
            await site.start()
        except OSError:
            logger.warning(
                "device-link 端末の口を開けなかった（%s:%s）", self.host, self._port, exc_info=True
            )
            await runner.cleanup()
            return False
        self._runner = runner
        server = getattr(site, "_server", None)
        sockets = getattr(server, "sockets", None) or []
        self.port = sockets[0].getsockname()[1] if sockets else self._port
        logger.info("device-link 端末の口を開けた（%s:%s）", self.host, self.port)
        return True

    async def close(self) -> None:
        runner, self._runner = self._runner, None
        self._closing = True  # 閉じているあいだに来たつなぎと言葉は受けない
        for link in self._links.values():
            link.hush()  # 作っている途中の声はやめ、待っている知らせ（closed など）を送り終える
        queued = [t for link in self._links.values() for t in link.tasks]
        if queued:
            await asyncio.wait(
                queued, timeout=1.0
            )  # 止まる求めの最後の返事と「閉じた」を送り終えてから
        for link in list(self._links.values()):
            link.stop()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(link.ws.close(), 2.0)
        self._links.clear()
        tasks = list(self._pushes)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.wait(tasks, timeout=2.0)
        if runner is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(runner.cleanup(), 3.0)

    def since(self, device: str) -> "datetime | None":
        """その端末がつながった時刻。つながっていなければ None。"""
        link = self._links.get(device)
        return None if link is None or link.ws.closed else link.since

    def ready(self, device: str) -> bool:
        """遅れた答えを送れるか：つながっていて（アプリは画面を開いているあいだだけつなぐ）、入口を待つ言葉も、ほかの所での会話も無い。"""
        link = self._links.get(device)
        if link is None or link.ws.closed or self._pending.get(device):
            return False
        return not self._busy_for(device)

    def send(self, device: str, kind: str, payload: dict) -> None:
        """受け手（同期）：その端末へ送る。つながっていなければ捨てる（家では鳴らさない）。"""
        link = self._links.get(device)
        if link is None:
            logger.info("device-link つながっていない端末（%s）への%sを捨てた", tag(device), kind)
            return
        if kind == "hush":
            # 求めを打ち切った（家の停止など）。作っている返事の声をやめる。端末へは送らない（閉じたことは closed で届く）。
            link.hush()
            return
        payload = dict(payload)
        # 録音で返す知らせ（残高切れ・利用額の上限・環-z・2026-12-21）。録音の名前は端末へ送らない。
        recorded = str(payload.pop("recorded", "") or "") if kind == "say" else ""
        # 遅れた答え（環-bj）。開き直したばかりなら字だけにする（声で返すかの、いまの選びをまだ聞いていない）。
        quiet = bool(payload.pop("late", False)) and not link.heard
        link.send({"type": kind, **payload})
        text = str(payload.get("text") or "").strip() if kind == "say" else ""
        voice = self._reply_voices.get(device)
        if text and voice and not quiet and (recorded or self._synth is not None):
            source = _recorded_chunks(recorded) if recorded else None
            task = link.then(
                "voice",
                lambda: self._send_voice(link, device, text, voice == "small", source=source),
            )
            link.voicing.add(task)
            task.add_done_callback(link.voicing.discard)

    async def _send_voice(
        self,
        link: _Link,
        device: str,
        text: str,
        small: bool,
        *,
        source: "AsyncGenerator[bytes, None] | None" = None,
    ) -> None:
        """返事の声を作って送る：`voice`（形式）→ 音 → `voice_end`（秒）。音が 1 つも無ければ何も送らない。

        生のままは届いたそばから流す（始めに空の音が来たら、縮める頼みでも流す）。縮めるのは全部そろってから 1 つにまとめ、縮められなければ生のまま送る。`voice` を
        送り始めたら、途中で止まっても、やめられても、必ず `voice_end` を送る（端末が待ち続けない）。秒は送った（縮めるなら、
        縮める前の）生の音のぶん。
        """
        # `source`：作り置きの録音の音（環-z の知らせ）。無ければ合成に字を渡して作る。
        if source is None:
            assert self._synth is not None
            source = self._synth(text)
        ws = link.ws
        raw: "dict[str, object]" = {"type": "voice", "format": "pcm_s16le", "rate": PCM_RATE}
        started = False  # voice を送り始めた
        sent = 0
        kept: list[bytes] = []
        try:
            try:
                # どこで抜けても（やめた・送れなかった）合成を閉じる。閉じなければ Gemini は聞かれない音を作り続ける
                async with contextlib.aclosing(source) as voices:
                    async for chunk in voices:
                        if not chunk:
                            # まだ溜めていなければ、ここからは溜めずに流す（控えを起こすあいだの録音・出-fj）
                            small = bool(kept)
                            continue
                        if small:
                            kept.append(chunk)
                            continue
                        if not started:
                            started = True
                            await ws.send_json(raw)
                        sent += len(chunk)
                        await ws.send_bytes(chunk)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                logger.warning(
                    "device-link 端末（%s）への返事の声を作り切れなかった",
                    tag(device),
                    exc_info=True,
                )
            if kept:
                pcm = b"".join(kept)
                head: "dict[str, object]" = {"type": "voice", "format": "webm_opus"}
                try:
                    data = await self._encode(pcm)
                except asyncio.CancelledError:
                    raise
                except Exception:  # noqa: BLE001
                    logger.warning(
                        "device-link 返事の声を縮められなかったので生のまま送る", exc_info=True
                    )
                    data, head = pcm, raw
                started, sent = True, len(pcm)
                await ws.send_json(head)
                await ws.send_bytes(data)
        except asyncio.CancelledError:
            # やめた（新しい言葉・打ち切り・止める）。縮める途中の音は送らない。
            logger.info("device-link 端末（%s）への返事の声をやめた", tag(device))
            if started and not ws.closed:
                # 2 度目にやめられても、終わりの知らせは送り切る
                with contextlib.suppress(Exception, asyncio.CancelledError):
                    await asyncio.shield(ws.send_json(_voice_end(sent)))
            raise
        if not started:
            return
        await ws.send_json(_voice_end(sent))
        logger.info(
            "device-link 端末（%s）へ返事の声を送った（%s・%.1f 秒）",
            tag(device),
            "縮めて" if small else "生のまま",
            sent / _PCM_BYTES_PER_SEC,
        )

    def window(self, owner: "str | None") -> None:
        """受け手（同期）：窓の持ち主が `owner` になった（閉じていれば None）。変わったときだけ、各端末へ話せるかを送る。"""
        if owner == self._owner:
            return
        self._owner = owner
        for name, link in list(self._links.items()):
            busy = self._busy_for(name)
            if busy != link.busy:
                link.busy = busy
                link.send({"type": "window", "busy": busy})

    def _key_matches(self, request: web.Request, name: str) -> bool:
        """頭書きの合言葉が、その端末の名前の組と合えば真。組の無い（消した）端末は、どの合言葉でも合わない。"""
        return hmac.compare_digest(
            # 読めない字の頭書きでも落ちずに断る
            request.headers.get("Authorization", "").encode("utf-8", "surrogateescape"),
            b"Bearer " + self._keys.get(name, _NO_KEY),
        )

    def _busy_for(self, device: str) -> bool:
        return self._owner is not None and self._owner != device

    def _refuse(self, request: web.Request, name: str) -> "web.Response | None":
        """受けない相手なら断りの返事、受けるなら None（話すつなぎと、アプリの置き場で同じ）。"""
        if self._closing:
            return web.Response(status=503, text="closing")
        if not peer_allowed(request.remote):
            # 番地はログに出さない（Tailscale の番地をリポジトリやログの写しに残さない）。
            if self._keys and self._key_matches(request, name):
                # 本物の合言葉が暗号の無い道を流れたあとなので、その端末の合言葉を作り直してもらう（課題9 §8.11）。
                logger.warning(
                    "device-link 端末（%s）の合言葉つきのつなぎを Tailscale のほかの番地から断った。"
                    "その端末の合言葉を作り直し、端末には Tailscale の番地を入れる",
                    tag(name),
                )
            else:
                logger.info("device-link 機体の中と Tailscale のほかの番地からのつなぎを断った")
            return web.Response(status=403, text="forbidden")
        if request.headers.get("Origin"):
            # ブラウザのページは Origin を付けてつなぐ。家族の端末のアプリは付けないので、機体で開いたページから話しかけられない
            # ように断る（仮・2026-11-25）。
            logger.info("device-link Origin のあるつなぎを断った")
            return web.Response(status=403, text="forbidden")
        if not name or len(name) > _NAME_MAX:
            # 空は家の印なので、名前の無い端末はつながせない。
            return web.Response(status=400, text="name required")
        if self._keys and not self._key_matches(request, name):
            logger.info("device-link 端末（%s）の合言葉が合わないので断った", tag(name))
            return web.Response(status=401, text="unauthorized")
        return None

    async def _handle_app(self, request: web.Request) -> web.StreamResponse:
        """新しいアプリの版の知らせか APK を渡す（自動更新・課題9 §8.14）。"""
        name = (request.query.get("name") or "").strip()
        refused = self._refuse(request, name)
        if refused is not None:
            return refused
        file = request.match_info["file"]
        path = Path(self._app_dir) / file
        if not self._app_dir or file not in APP_FILES or not path.is_file():
            return web.Response(status=404, text="not found")
        logger.info("device-link 端末（%s）へアプリの %s を渡す", tag(name), file)
        return web.FileResponse(path, headers={"Cache-Control": "no-store"})

    async def _handle(self, request: web.Request) -> web.StreamResponse:
        name = (request.query.get("name") or "").strip()
        refused = self._refuse(request, name)
        if refused is not None:
            return refused
        ws = web.WebSocketResponse(heartbeat=30.0)
        await ws.prepare(request)
        old = self._links.get(name)
        link = _Link(ws)
        self._links[name] = link
        if old is not None:
            logger.info(
                "device-link 同じ名前の端末（%s）がつながり直したので古いほうを閉じる", tag(name)
            )
            with contextlib.suppress(Exception):
                await old.ws.close()
        logger.info("device-link 端末（%s）がつながった", tag(name))
        link.busy = self._busy_for(name)
        link.send(
            {
                "type": "hello",
                "voice": dict(self._voice),
                "names": list(self._names()),
                "speakers": list(self._speakers()),
                "busy": link.busy,
            }
        )
        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    self._receive(link, name, msg.data)
        finally:
            if self._links.get(name) is link:
                del self._links[name]
            link.stop()
            logger.info("device-link 端末（%s）が切れた", tag(name))
        return ws

    def _receive(self, link: _Link, device: str, raw: str) -> None:
        if self._closing:
            return
        try:
            data = json.loads(raw)
        except ValueError:
            logger.info("device-link 読めない字を捨てた（%s）", chars(raw))
            return
        if not isinstance(data, dict) or data.get("type") != "say":
            logger.info("device-link 知らない種類を捨てた")
            return
        voice = data.get("reply_voice")
        text = data.get("text")
        speaker = data.get("speaker")
        # 居場所（緯度経度と車の中・2026-12-13）。崩れていれば居場所だけ捨てる。ログに出さない
        place = data.get("place")
        text = text.strip() if isinstance(text, str) else ""
        speaker = speaker.strip() if isinstance(speaker, str) else ""
        if not text or len(text) > self._max_chars or len(speaker) > _NAME_MAX:
            # 言葉として捨てたら断ったと返す。返さないと、端末は返事を待ち続ける（端-c c1）。
            logger.info("device-link 空か長すぎる言葉を断った（%s）", chars(text))
            link.send({"type": "refused"})
            return
        if self._pending.get(device, 0) >= _PENDING_MAX:
            logger.info("device-link 端末（%s）の待っている言葉が多いので断った", tag(device))
            link.send({"type": "refused"})
            return
        logger.info("device-link 端末（%s）の言葉を受けた（%s）", tag(device), chars(text))
        # 受けた言葉だけが、返事の声の頼み方を決める（トグルは言葉ごとに届く）。新しい言葉が来たら、古い声はやめる。
        if voice in _REPLY_VOICES:
            self._reply_voices[device] = str(voice)
        else:
            self._reply_voices.pop(device, None)
        link.hush()
        link.heard = True
        self._pending[device] = self._pending.get(device, 0) + 1
        task: asyncio.Task = asyncio.get_running_loop().create_task(
            self._locate_then_push(device, text, speaker, place)
        )
        self._pushes.add(task)
        task.add_done_callback(lambda t: self._done(device, t))

    async def _locate_then_push(self, device: str, text: str, speaker: str, raw: object) -> Any:
        """居場所を引いてから入口へ流す。同じ端末の言葉は受けた順に引く（居場所の無い言葉も順番を待つ）。"""
        lock = self._locating.setdefault(device, asyncio.Lock())
        async with lock:
            car = device_place.in_car(raw)
            at = device_place.coords(raw)
            town = await self._locate(*at) if at is not None else None
            where = device_place.where(in_car=car, town=town)
        return await self._push(device, text, speaker, where)

    def _done(self, device: str, task: asyncio.Task) -> None:
        left = self._pending.get(device, 1) - 1
        if left > 0:
            self._pending[device] = left
        else:
            self._pending.pop(device, None)
        self._pushes.discard(task)
        if not task.cancelled() and task.exception() is not None:
            logger.error("device-link 端末の言葉を入口へ流せなかった", exc_info=task.exception())
