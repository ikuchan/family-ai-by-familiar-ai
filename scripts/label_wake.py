#!/usr/bin/env python3
"""出-eh（呼んでも起きない）：起きなかった声の録音に、本人が「呼んだ／呼んでいない」を付けるページ（`設計方針_話していいかの決まり`
§2.3b・2026-12-19 本人「作る。起きなかった声だけ並べる」）。

`stt_audio/a3` の録音（環-bi A3 で集めたもの）を、ログの書き起こしの行と時刻で結び、パジュが受けた声を除いて新しい順に並べる。
本人は録音を聞き、判定を押す。判定は保存の口（`store/wake_labels`）から試験用データの表に書く。家族の言葉と録音はページにだけ
出し、ログにもファイルにも出さない。Tailscale の住所にだけつなぎ、URL の合言葉が合うときだけ答える。パジュは止めずに使う
（パジュはこの表を読まない）。使い終えたら止める（Ctrl-C）。

    uv run python scripts/label_wake.py
"""

from __future__ import annotations

import glob
import hmac
import html
import json
import logging
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

# このページはマイグレーションを当てない（パジュを起動する側の仕事）。DB をつなぐ部品を読み込む前に置く。
os.environ["HOLD_MIGRATIONS"] = "1"

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import familiar_agent.config as config  # noqa: E402,F401  .env を読む（DATABASE_URL）
from familiar_agent.db import get_db  # noqa: E402
from familiar_agent.store.wake_labels import CALLED, WakeLabelStore  # noqa: E402

AUDIO_DIR = Path("~/.cache/familiar-ai/stt_audio/a3").expanduser()
LOG_DIR = Path("~/.cache/familiar-ai").expanduser()
PORT = 0  # 空いているポートを OS に選ばせる
#: 並べる録音を写しておく置き場。a3 は新しい録音を残すたびに古いものを消すので、付けているあいだに消えないように写す。
COPY_DIR = Path("~/.cache/familiar-ai/stt_audio/eh_labels").expanduser()
#: ログの書き起こしの行と結ぶ幅（秒）。録音の時刻は、書き起こしの行を書いたあとに付く（`local_stt` は書き起こしてから録音を
#: 残す）ので、録音の時刻より前で、いちばん近い行と結ぶ。
MATCH_BEFORE_SEC = 10.0
MATCH_AFTER_SEC = 1.0
UNKNOWN = "扱い不明"
TAKEN = "受けた"
DB_LOCK = threading.Lock()
Server = ThreadingHTTPServer

_STT = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}) .*STT: 書き起こした（(\d+) 字")
#: 聞こえた声を受けなかった門のログの書き出し（`loop/event_loop.py` の、声を捨てる・受けない行）。完了や道具の呼び出しを
#: 捨てる行は声の扱いではないので拾わない。
_DROP = re.compile(
    r"event-loop (窓の外の入力なので|タイマーで耳が閉じているので|考えているあいだの声なので|耳の入口が「[^」]*」なので"
    r"|知らない声なので|名前の繰り返しなので|話しているあいだに始まった家族でない声なので|パジュ宛てでないので"
    r"|家族を呼んだ言葉なので)"
)
_CHARS = re.compile(r"(\d+) 字")
#: 字数を出さない門（その声の番の中の行なので、字数を比べずに拾う）。
_NO_COUNT = ("知らない声なので",)


@dataclass(frozen=True)
class Rec:
    name: str
    at: datetime
    seconds: float
    text: str
    fate: str


def render_text(text: str) -> str:
    """家族の言葉を、HTML として読まれないように逃がす。"""
    return html.escape(text)


def _fate(lines: "list[str]", i: int, chars: int) -> str:
    """書き起こしの行のあと、その声の番の終わり（番の終わりか次の書き起こし）までに、同じ字数の声を受けなかった門の行があれば
    その理由、無ければ受けた。番の終わりも次の書き起こしも無いままログが尽きたら（番がまだ続いている、ログが切れた）`UNKNOWN`。"""
    for line in lines[i + 1 :]:
        m = _DROP.search(line)
        if m:
            c = _CHARS.search(line, m.end())
            if (c and int(c.group(1)) == chars) or (not c and m.group(1) in _NO_COUNT):
                return m.group(1)
        if "GUI turn end" in line or _STT.match(line):
            return TAKEN
    return UNKNOWN


def untaken(folder: Path, log_lines: "list[str]") -> "list[Rec]":
    """録音を書き起こしの行と結び、パジュが受けた声を除いて新しい順に。結べない声（書き起こしが空、字数の合う行が無い）は
    `UNKNOWN`。ログの行は時刻だけで並べ、同じ時刻の行は渡された順のまま。"""
    lines = sorted(log_lines, key=lambda line: line[:23])
    stt = [
        (datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S,%f"), int(m.group(2)), i)
        for i, line in enumerate(lines)
        if (m := _STT.match(line))
    ]
    out: "list[Rec]" = []
    for f in sorted(folder.glob("*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            at = datetime.strptime(d["at"], "%Y%m%d_%H%M%S_%f")
        except (OSError, ValueError, KeyError):
            continue  # 調べているあいだに消えた、書きかけの録音
        seconds = float(d.get("seconds") or 0.0)
        text = str(d.get("text") or "")
        near = [
            (at - t, i)
            for t, chars, i in stt
            if chars == len(text)
            and -MATCH_AFTER_SEC <= (at - t).total_seconds() <= MATCH_BEFORE_SEC
        ]
        # 録音より前の行を先に、そのなかでいちばん近い行（録音は書き起こしのあとに残る）。
        near.sort(key=lambda d: (d[0].total_seconds() < 0, abs(d[0].total_seconds())))
        fate = _fate(lines, near[0][1], len(text)) if text and near else UNKNOWN
        if fate != TAKEN and (folder / f"{f.stem}.wav").exists():
            out.append(Rec(f.stem, at, seconds, text, fate))
    out.sort(key=lambda r: r.at, reverse=True)
    return out


class App:
    def __init__(self, folder: Path, recs: "list[Rec]", token: str) -> None:
        self.folder, self.recs, self.token = folder, recs, token
        self._by_name = {r.name: r for r in recs}

    @staticmethod
    def store() -> WakeLabelStore:
        return WakeLabelStore(get_db().conn())

    def audio(self, name: str) -> "bytes | None":
        """一覧にある名前の録音だけを返す（`../` などで別のファイルを読ませない）。"""
        if name not in self._by_name:
            return None
        try:
            return (self.folder / f"{name}.wav").read_bytes()
        except OSError:
            return None

    def label(self, name: str, called: str) -> None:
        r = self._by_name[name]
        self.store().put(name, at=r.at.astimezone(), called=called, fate=r.fate)

    def page(self) -> bytes:
        done = self.store().labels()
        rows = []
        for r in self.recs:
            got = done.get(r.name)
            buttons = "".join(
                f"<form method='post' action='/label?t={self.token}'>"
                f"<input type='hidden' name='r' value='{html.escape(r.name)}'>"
                f"<input type='hidden' name='c' value='{c}'>"
                f"<button{' disabled' if got == c else ''}>{c}</button></form>"
                for c in CALLED
            )
            rows.append(
                f"<li id='{html.escape(r.name)}'><div class='dim'>{r.at:%m/%d %H:%M:%S}・{r.seconds:.1f} 秒・"
                f"{render_text(r.fate)}{'・付けた：' + got if got else ''}</div>"
                f"<div>{render_text(r.text) or '（書き起こし無し）'}</div>"
                f"<audio controls preload='none' src='/a/{quote(r.name)}?t={self.token}'></audio>"
                f"<div>{buttons}</div></li>"
            )
        body = (
            f"<h3>起きなかった声（{len(self.recs)} 件・付けた {sum(1 for r in self.recs if r.name in done)} 件）</h3>"
            "<p class='dim'>録音を聞いて、パジュを呼んだ声かを押してください。新しい順です。</p>"
            f"<ol>{''.join(rows)}</ol>"
        )
        return (
            "<!DOCTYPE html><html lang='ja'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width, initial-scale=1'><title>出-eh の録音</title>"
            "<style>body{font-family:sans-serif;margin:12px;line-height:1.5}li{margin:14px 0}"
            "form{display:inline}button{margin:4px 6px 0 0}.dim{color:#666;font-size:90%}audio{width:100%}</style>"
            f"</head><body>{body}</body></html>"
        ).encode("utf-8")


def _handler(app: App):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a) -> None:  # 録音の名前と時刻が URL に入るので、ログに出さない
            pass

        def _ok(self, q: dict) -> bool:
            if not hmac.compare_digest(q.get("t", [""])[0].encode(), app.token.encode()):
                self.send_error(404)
                return False
            return True

        def _send(self, body: bytes, kind: str) -> None:
            try:
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except OSError:
                logging.warning("出-eh のページ：送る途中で接続が切れた")
                self.close_connection = True

        def do_GET(self) -> None:  # noqa: N802
            u = urlparse(self.path)
            if not self._ok(parse_qs(u.query)):
                return
            if u.path.startswith("/a/"):
                data = app.audio(u.path[3:])
                if data is None:
                    self.send_error(404)
                else:
                    self._send(data, "audio/wav")
                return
            if u.path != "/":
                self.send_error(404)
                return
            with DB_LOCK:
                try:
                    body = app.page()
                except Exception:  # noqa: BLE001
                    logging.exception("出-eh のページを作れなかった")
                    get_db().conn().rollback()
                    self.send_error(500)
                    return
            self._send(body, "text/html; charset=utf-8")

        def do_POST(self) -> None:  # noqa: N802
            u = urlparse(self.path)
            if not self._ok(parse_qs(u.query)) or u.path != "/label":
                if u.path != "/label":
                    self.send_error(404)
                return
            n = int(self.headers.get("Content-Length") or 0)
            form = parse_qs(self.rfile.read(n).decode("utf-8"))
            name = form.get("r", [""])[0]
            try:
                with DB_LOCK:
                    try:
                        app.label(name, form["c"][0])
                    finally:
                        get_db().conn().rollback()
            except Exception:  # noqa: BLE001
                logging.exception("出-eh の判定を書けなかった")
                self.send_error(400)
                return
            self.send_response(303)
            self.send_header("Location", f"/?t={app.token}#{quote(name)}")
            self.end_headers()

    return H


def _tailscale() -> "tuple[str, str]":
    """Tailscale の住所（つなぐ先）と、名前（URL に出す）。住所は画面に出さない。"""
    ip = subprocess.run(
        ["tailscale", "ip", "-4"], capture_output=True, text=True, check=True
    ).stdout.split()[0]
    st = json.loads(
        subprocess.run(
            ["tailscale", "status", "--json"], capture_output=True, text=True, check=True
        ).stdout
    )
    return ip, str(st.get("Self", {}).get("DNSName", "")).rstrip(".")


def _log_lines() -> "list[str]":
    """録音のある日のログの行（いまのログと退避されたログ）。同じ行が 2 つのファイルにあっても 1 つにし、ファイルの順を保つ。"""
    # 録音の日の前後の日も読む（日をまたぐ声の行が、次の日・前の日の行になる）。
    days: set[str] = set()
    for f in AUDIO_DIR.glob("seg_*.json"):
        d = datetime.strptime(f.name[4:12], "%Y%m%d")
        days |= {(d + timedelta(days=k)).strftime("%Y%m%d") for k in (-1, 0, 1)}
    files = [Path(p) for p in glob.glob(str(LOG_DIR / "logs" / "app.*.log"))] + [
        LOG_DIR / "app.log"
    ]
    keep: "dict[str, None]" = {}
    for f in sorted(files):
        if not f.exists():
            continue
        with f.open(encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line[:10].replace("-", "") in days:
                    keep.setdefault(line, None)
    return list(keep)


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    recs = untaken(AUDIO_DIR, _log_lines())
    # 並べる録音を写す（a3 は新しい録音を残すたびに古いものを消す・見直しの指摘）。写せなかった録音は並べない。
    COPY_DIR.mkdir(parents=True, exist_ok=True)
    kept = []
    for r in recs:
        try:
            shutil.copy2(AUDIO_DIR / f"{r.name}.wav", COPY_DIR / f"{r.name}.wav")
            kept.append(r)
        except OSError:
            continue
    recs = kept
    ip, name = _tailscale()
    token = secrets.token_urlsafe(16)
    server = Server((ip, PORT), _handler(App(COPY_DIR, recs, token)))
    print(
        f"起きなかった声 {len(recs)} 件。スマホで開く：http://{name}:{server.server_port}/?t={token}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
