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
#: 並べる録音の、直前の録音からの間（秒）。集めるときの `STTConfig.save_audio_quiet_sec` と同じ 5 分。
QUIET_SEC = 300.0
TAKEN = "受けた"
DB_LOCK = threading.Lock()
Server = ThreadingHTTPServer

_STT = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}) .*STT: 書き起こした（(\d+) 字")
#: 聞こえた声を受けなかった行（`loop/event_loop.py` の、声を捨てる、受けない、パジュ宛てでないとする行）。門の名前を一つずつ
#: 並べると漏れる（仮の呼びかけの続き、など）ので、言い回しで広く拾い、声の扱いでない行（完了、道具の呼び出し）だけを除く。
_DROP = re.compile(r"event-loop (.*?(?:捨てる|捨てた|受けない|パジュ宛てでない))")
_NOT_VOICE = ("完了", "道具")
#: 字数を出さない、声を受けなかった行（番の中にあれば、その番の声の行と見る）。ほかの字数の無い行（知らせ損ね、出どころの
#: 食い違いなど）は声の扱いでないことがあるので拾わない。
_NO_COUNT = ("知らない声なので",)
#: 番が付かないまま、この秒数よりあとまでログが続いたら、番が始まらなかった声とする。
NO_TURN_AFTER_SEC = 30.0
_CHARS = re.compile(r"(\d+) 字")
#: 番が始まった印（書き起こしが GUI へ積まれ、イベントループが受け取った）。字数で同じ声と見る。
_TURN = re.compile(r"GUI turn start \(user_input=(\d+) chars")
NO_TURN = "番が始まらなかった"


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


def _fates(lines: "list[str]") -> "dict[int, str]":
    """ログを頭から 1 回通し、書き起こしの行（行の番号）ごとに扱いを決める。

    番が始まる（`GUI turn start`）たびに、同じ字数でまだ番の付いていない書き起こしのうち、いちばん古いものにその番を結ぶ（声は
    来た順に番になる。前の番のあいだに待たされた声や、返事に重ねた声を取り違えないため）。番の中に、その声を受けなかった行
    （字数が同じ。字数を出さない行は `_NO_COUNT` だけ）があればその文、無いまま番が終われば `TAKEN`。番が付かないまま
    `NO_TURN_AFTER_SEC` 秒よりあとまでログが続けば `NO_TURN`。それ以外（番の途中でログが尽きた）は持たない（呼び手が
    `UNKNOWN` にする）。"""
    out: "dict[int, str]" = {}
    waiting: "list[tuple[int, int]]" = []  # (行の番号, 字数)、来た順
    cur: "tuple[int, int] | None" = None
    for idx, line in enumerate(lines):
        if m := _STT.match(line):
            waiting.append((idx, int(m.group(2))))
            continue
        if t := _TURN.search(line):
            n = int(t.group(1))
            hit = next((w for w in waiting if w[1] == n), None)
            if hit:
                waiting.remove(hit)
            cur = hit  # 字数の合う声が無ければキーボードの入力などで、どの声の番でもない
            continue
        if cur is None:
            continue
        d = _DROP.search(line)
        if d and cur[0] not in out and not any(w in d.group(1) for w in _NOT_VOICE):
            c = _CHARS.search(line, d.start())
            if (c and int(c.group(1)) == cur[1]) or (
                not c and any(w in d.group(1) for w in _NO_COUNT)
            ):
                out[cur[0]] = d.group(1)
        if "GUI turn end" in line:
            out.setdefault(cur[0], TAKEN)
            cur = None
    if lines:
        last = datetime.strptime(lines[-1][:23], "%Y-%m-%d %H:%M:%S,%f")
        for idx, _ in waiting:
            at = datetime.strptime(lines[idx][:23], "%Y-%m-%d %H:%M:%S,%f")
            if (last - at).total_seconds() > NO_TURN_AFTER_SEC:
                out[idx] = NO_TURN
    return out


def untaken(folder: Path, log_lines: "list[str]") -> "list[Rec]":
    """録音を書き起こしの行と結び、パジュが受けた声を除いて新しい順に。結べない声（書き起こしが空、字数の合う行が無い）は
    `UNKNOWN`。ログの行は時刻だけで並べ、同じ時刻の行は渡された順のまま。"""
    lines = sorted(log_lines, key=lambda line: line[:23])
    stt = [
        (datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S,%f"), int(m.group(2)), i)
        for i, line in enumerate(lines)
        if (m := _STT.match(line))
    ]
    fates = _fates(lines)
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
        fate = fates.get(near[0][1], UNKNOWN) if text and near else UNKNOWN
        if fate != TAKEN and (folder / f"{f.stem}.wav").exists():
            out.append(Rec(f.stem, at, seconds, text, fate))
    out.sort(key=lambda r: r.at, reverse=True)
    return out


def quiet(
    folder_times: "list[tuple[str, datetime]]", sec: float, starts: "list[datetime] | None" = None
) -> "set[str]":
    """直前の録音から `sec` 秒以上あいた録音の名前（出-eh・2026-12-19 本人「直近五分以内に録音してたら、記録取らない」を、
    いまある録音にも当てる）。集める側（`local_stt._write`）の決まりに合わせて、次の録音は入れない。

    - 最初の録音（前が分からない）。
    - 直前の録音とのあいだにパジュが起動した録音（起動したあとの最初の音は、集める側では残さない）。

    `folder_times` は a3 の録音だけを渡す（a3 は、集めているあいだの区切りの音をすべて残すか、5 分あいた声だけを残すので、間が
    正しく測れる。写しの置き場は受けた声を写さないので、混ぜると間が長く見える・見直しの指摘）。"""
    times = sorted(folder_times, key=lambda x: x[1])
    boots = sorted(starts or [])
    return {
        name
        for (_, prev), (name, at) in zip(times, times[1:])
        if (at - prev).total_seconds() >= sec and not any(prev < b <= at for b in boots)
    }


def named(folder: Path) -> "set[str]":
    """名前に似た声として残した録音の名前（説明の `why` が「名前」・環-bi A3・2026-12-20）。

    集める側（`local_stt._write`）は、名前に似た声を 5 分の静けさを問わずに残す。名前があって起きなかった声は出-eh で
    分けたい声そのものなので、間を問わず並べる。説明が読めない録音は入れない。"""
    out = set()
    for f in folder.glob("seg_*.json"):
        try:
            if json.loads(f.read_text(encoding="utf-8")).get("why") == "名前":
                out.add(f.stem)
        except (OSError, ValueError, AttributeError):
            continue
    return out


def _starts(lines: "list[str]") -> "list[datetime]":
    """パジュが起動した時刻（ログの「familiar-ai v… starting」の行）。"""
    out = []
    for line in lines:
        if "familiar_agent.main: familiar-ai v" in line and line.rstrip().endswith("starting"):
            try:
                out.append(datetime.strptime(line[:23], "%Y-%m-%d %H:%M:%S,%f"))
            except ValueError:
                continue
    return out


def _times(*folders: Path) -> "list[tuple[str, datetime]]":
    out: "dict[str, datetime]" = {}
    for folder in folders:
        for f in folder.glob("seg_*.json"):
            try:
                out[f.stem] = datetime.strptime(f.stem[4:], "%Y%m%d_%H%M%S_%f")
            except ValueError:
                continue
    return list(out.items())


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
            """返す。部分の求め（`Range: bytes=a-b`）には 206 で応える（iPhone の Safari は、録音を部分の求めでしか再生しない）。"""
            status, total, head = 200, len(body), {}
            r = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range") or "")
            if r and total and (r.group(1) or r.group(2)):
                if r.group(1):
                    a = int(r.group(1))
                    b = min(int(r.group(2)), total - 1) if r.group(2) else total - 1
                else:
                    a, b = max(0, total - int(r.group(2))), total - 1
                if a > b or a >= total:
                    self.send_error(416)
                    return
                status, body = 206, body[a : b + 1]
                head["Content-Range"] = f"bytes {a}-{b}/{total}"
            try:
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Accept-Ranges", "bytes")
                for k, v in head.items():
                    self.send_header(k, v)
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
            if u.path != "/label":
                self.send_error(404)
                return
            if not self._ok(parse_qs(u.query)):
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


def _log_lines(folder: Path) -> "list[str]":
    """録音のある日のログの行（いまのログと退避されたログ）。同じ行が 2 つのファイルにあっても 1 つにし、ファイルの順を保つ。"""
    # 録音の日の前後の日も読む（日をまたぐ声の行が、次の日・前の日の行になる）。
    days: set[str] = set()
    for f in folder.glob("seg_*.json"):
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
    # 並べる録音を写しの置き場へ足し、写しから並べる（a3 は新しい録音を残すたびに古いものを消すので、付けているあいだも、
    # 立ち上げ直したあとも一覧が欠けないように）。受けた声は写さない。写しは使い終えたら a3 と一緒に手で消す（課題8 出-eh）。
    COPY_DIR.mkdir(parents=True, exist_ok=True)
    for r in untaken(AUDIO_DIR, _log_lines(AUDIO_DIR)):
        j, w = AUDIO_DIR / f"{r.name}.json", AUDIO_DIR / f"{r.name}.wav"
        try:
            if not (
                COPY_DIR / j.name
            ).exists():  # 録音を先に、その説明を後に写す（説明があれば録音もある）
                shutil.copy2(w, COPY_DIR / w.name)
                shutil.copy2(j, COPY_DIR / j.name)
        except OSError:
            continue  # 写しているあいだに消えた録音
    recs = untaken(COPY_DIR, _log_lines(COPY_DIR))
    # 並べるのは、直前の録音から 5 分以上あいたか名前に似た声として残した録音で、まだ判定の無いものだけ（2026-12-19 本人「出し直して」）。
    calm = quiet(_times(AUDIO_DIR), QUIET_SEC, _starts(_log_lines(AUDIO_DIR)))
    # 名前に似た声として残した録音は、間を問わず並べる（環-bi A3）。a3 は古い録音を消すので、写しの説明からも読む（見直しの指摘）。
    calm |= named(AUDIO_DIR) | named(COPY_DIR)
    with DB_LOCK:
        try:
            done = App.store().labels()
        finally:
            get_db().conn().rollback()
    recs = [r for r in recs if r.name in calm and r.name not in done]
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
