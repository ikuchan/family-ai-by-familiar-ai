#!/usr/bin/env python3
"""記-an：本人が想起の評価の正解を付けるページ（`設計方針_想起を測る評価` §7・2026-12-18 本人「本人が正解を付ける道を作る」
「スマホのブラウザから（家の中だけ）」）。

家族の言葉のうち、パジュが前のことを覚えていないと指摘している言葉（Jev のはいの確率 `FORGOT_MIN` 以上）を並べ、問いごとに
正解の候補と、言葉で探した記録を出す。本人が「これが正解」を押すと、保存の口（`store/recall_eval`）から出どころ「本人」で
書く。付いた正解は「外す」で外せる。正解が無い言葉には、判定（記録に無い・指摘ではない）を残せる。家族の言葉はページにだけ出し、ログにもファイルにも出さない。Tailscale の住所にだけつなぎ、URL の合言葉が合うときだけ
答える。書くのはパジュが読まない試験用データの表だけなので、パジュを止めずに回してよい（本人の承認・2026-12-18）。
使い終えたら止める（Ctrl-C）。

    uv run python scripts/label_ki_an.py
"""

from __future__ import annotations

import asyncio
import hmac
import html
import json
import logging
import os
import secrets
import subprocess
import sys
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

# このページはマイグレーションを当てない（パジュを起動する側の仕事）。DB をつなぐ部品を読み込む前に置く。
os.environ["HOLD_MIGRATIONS"] = "1"

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import familiar_agent.config as config  # noqa: E402,F401  .env を読む（DATABASE_URL・鍵）。アプリと同じ読み方にする
from familiar_agent.backends.jev import JevClient  # noqa: E402
from familiar_agent.core import jev_judges  # noqa: E402
from familiar_agent.db import get_db  # noqa: E402
from familiar_agent.store import clock  # noqa: E402
from familiar_agent.store.recall_eval import VERDICTS, Record, RecallEvalStore  # noqa: E402

#: 0 は、空いているポートを OS に選ばせる（決まった番号はほかのものが使っていることがある）。
PORT = 0
SINCE = "2026-06-01"
#: 候補の本文を並べる長さ。
ROW_CHARS = 240
CONCURRENCY = 4
#: 頼みごとはスレッドで受け、黙った接続があっても次の頼みを待たせない。DB を触るところは、この鍵で 1 本ずつにする
#: （接続は 1 本を共有し、頼みごとの終わりに巻き戻すので、並べるとぶつかる・見直しの指摘）。
DB_LOCK = threading.Lock()
Server = ThreadingHTTPServer


def render_row(text: str, *, extra: str = "") -> str:
    """家族の言葉や記録の本文を 1 行にする。HTML として読まれないように逃がす。"""
    return f"<li>{html.escape(text[:ROW_CHARS])}{extra}</li>"


def _when(r: Record) -> str:
    return r.at.astimezone(clock.local_tz()).strftime("%Y-%m-%d %H:%M")


async def _hits(store: RecallEvalStore, jev) -> "list[Record]":
    since = datetime.fromisoformat(SINCE).replace(tzinfo=clock.local_tz())
    words = store.family_words(since=since)
    sem = asyncio.Semaphore(CONCURRENCY)
    probs: "dict[str, float | None]" = {}

    async def one(w: Record) -> None:
        async with sem:
            probs[w.id] = await jev_judges.judge_forgot(
                jev, text=w.text[:800], recent=store.recent(w.id)
            )

    await asyncio.gather(*(one(w) for w in words))
    return [w for w in words if (probs.get(w.id) or 0.0) >= jev_judges.FORGOT_MIN]


def _page(title: str, body: str) -> bytes:
    return (
        "<!DOCTYPE html><html lang='ja'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{html.escape(title)}</title><style>body{{font-family:sans-serif;margin:12px;line-height:1.5}}"
        "li{margin:6px 0}form{display:inline}button{margin-left:6px}.dim{color:#666;font-size:90%}</style></head>"
        f"<body>{body}</body></html>"
    ).encode("utf-8")


class App:
    def __init__(self, hits: "list[Record]", token: str) -> None:
        self.hits, self.token = hits, token

    @property
    def store(self) -> RecallEvalStore:
        """頼みごとのたびに接続を取り直す（切れていたら張り直す・見直しの指摘）。"""
        return RecallEvalStore(get_db().conn())

    @staticmethod
    def close() -> None:
        """頼みごとの終わりに、開いたトランザクションを閉じる。開いたままだと表の鍵を持ち続け、パジュの起動のマイグレーション
        （表を変える文）を待たせる（見直しの指摘）。書く口は自分で確定するので、ここは巻き戻してよい。"""
        try:
            get_db().conn().rollback()
        except Exception:  # noqa: BLE001
            logging.warning("記-an のページ：接続を閉じられなかった", exc_info=True)

    def index(self) -> bytes:
        rows = []
        store = self.store
        for i, h in enumerate(self.hits):
            n = len(store.golds_of(h.id))
            v = store.verdict_of(h.id)
            link = f"<a href='/q/{i}?t={self.token}'>{_when(h)}</a>"
            rows.append(
                render_row(h.text, extra=f" <span class='dim'>{link}・{v or f'正解 {n} 件'}</span>")
            )
        body = (
            f"<h3>覚えていないと指摘した言葉（{len(self.hits)} 件）</h3>"
            "<p class='dim'>言葉を選び、パジュに思い出してほしかった記録を正解にしてください。記録に無ければ飛ばします。</p>"
            f"<ol>{''.join(rows)}</ol>"
        )
        return _page("記-an の正解", body)

    def query(self, i: int, words: str) -> bytes:
        h = self.hits[i]
        store = self.store
        vp = store.viewpoint_of(h.id)
        golds = store.golds_of(h.id)
        gold_ids = {g.id for g, _ in golds}
        recent = store.recent(h.id)

        def button(action: str, gold: str, label: str) -> str:
            return (
                f"<form method='post' action='/{action}?t={self.token}'>"
                f"<input type='hidden' name='i' value='{i}'>"
                f"<input type='hidden' name='g' value='{html.escape(gold)}'>"
                f"<input type='hidden' name='w' value='{html.escape(words)}'>"
                f"<button>{label}</button></form>"
            )

        def pick_rows(records: "list[Record]") -> str:
            return "".join(
                render_row(
                    r.text,
                    extra=f" <span class='dim'>{_when(r)}</span>{button('pick', r.id, 'これが正解')}",
                )
                for r in records
                if r.id not in gold_ids
            )

        found = store.search(h.id, viewpoint=vp, words=words) if words else []
        nav = f"<a href='/?t={self.token}'>一覧へ</a>" + (
            f" ・ <a href='/q/{i + 1}?t={self.token}'>次へ</a>" if i + 1 < len(self.hits) else ""
        )
        gold_rows = "".join(
            render_row(
                g.text,
                extra=f" <span class='dim'>{_when(g)}・{src}</span>{button('pick', g.id, 'これで合う') if src != '本人' else ''}{button('remove', g.id, '外す')}",
            )
            for g, src in golds
        )
        verdict = store.verdict_of(h.id)
        verdict_buttons = (
            f"判定「{html.escape(verdict)}」{button('unmark', '', '判定を外す')}"
            if verdict
            else "".join(button("mark", v, v) for v in VERDICTS)
            if not golds
            else "（正解を外すと、判定を付けられます）"
        )
        body = (
            f"<p>{nav}</p><h3>{_when(h)} の言葉</h3><ul>{render_row(h.text)}</ul>"
            f"<p class='dim'>前のやりとり</p><ul>{''.join(render_row(x) for x in recent.splitlines())}</ul>"
            f"<h4>付けた正解（{len(golds)} 件）</h4><ul>{gold_rows}</ul>"
            f"<p>正解が無いとき：{verdict_buttons}</p><h4>言葉で探す</h4>"
            f"<form method='get' action='/q/{i}'><input type='hidden' name='t' value='{self.token}'>"
            f"<input name='w' value='{html.escape(words)}' placeholder='例：合宿 来週'><button>探す</button></form>"
            f"<ul>{pick_rows(found)}</ul>"
            f"<h4>候補（面の近さと語の一致）</h4><ul>{pick_rows(store.candidates(h.id, viewpoint=vp))}</ul>"
            f"<p>{nav}</p>"
        )
        return _page("記-an の正解", body)

    def pick(self, i: int, gold: str) -> None:
        h = self.hits[i]
        store = self.store
        store.add(h.id, gold, viewpoint=store.viewpoint_of(h.id), source="本人")

    def mark(self, i: int, verdict: str) -> None:
        h = self.hits[i]
        store = self.store
        store.mark(h.id, verdict, viewpoint=store.viewpoint_of(h.id))

    def unmark(self, i: int) -> None:
        self.store.unmark(self.hits[i].id)

    def remove(self, i: int, gold: str) -> None:
        self.store.remove(self.hits[i].id, gold)


def _handler(app: App):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a) -> None:  # 家族の言葉が URL に入るので、ログに出さない
            pass

        def _ok(self, q: dict) -> bool:
            # 合言葉は、比べる時間で中身が漏れない形で比べる（見直しの指摘）。
            if not hmac.compare_digest(q.get("t", [""])[0].encode(), app.token.encode()):
                self.send_error(404)
                return False
            return True

        def _send(self, body: bytes) -> None:
            """作ったページを送る。送る途中で切れたら（スマホの回線など）、エラーのページを書き足さずに閉じる。"""
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(body)
            except OSError:
                logging.warning("記-an のページ：送る途中で接続が切れた")
                self.close_connection = True

        def _build(self, u, q) -> "bytes | int":
            """ページを作る（DB を触るので鍵の中で）。作れないときは返す番号。"""
            with DB_LOCK:
                try:
                    if u.path == "/":
                        return app.index()
                    if u.path.startswith("/q/"):
                        i = int(u.path[3:])
                        if not 0 <= i < len(app.hits):
                            return 404
                        return app.query(i, q.get("w", [""])[0])
                    return 404
                except Exception:  # noqa: BLE001
                    logging.exception("記-an のページを作れなかった")
                    return 500
                finally:
                    app.close()

        def do_GET(self) -> None:  # noqa: N802
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if not self._ok(q):
                return
            got = self._build(u, q)
            if isinstance(got, int):
                self.send_error(got)
            else:
                self._send(got)

        def do_POST(self) -> None:  # noqa: N802
            u = urlparse(self.path)
            if not self._ok(parse_qs(u.query)):
                return
            n = int(self.headers.get("Content-Length") or 0)
            form = parse_qs(self.rfile.read(n).decode("utf-8"))
            try:
                i = int(form["i"][0])
                if not 0 <= i < len(app.hits):
                    raise ValueError("問いの番号が範囲の外")
                with DB_LOCK:
                    try:
                        if u.path == "/pick":
                            app.pick(i, form["g"][0])
                        elif u.path == "/mark":
                            app.mark(i, form["g"][0])
                        elif u.path == "/unmark":
                            app.unmark(i)
                        elif u.path == "/remove":
                            app.remove(i, form["g"][0])
                        else:
                            raise ValueError("知らない操作")
                    finally:
                        app.close()
            except Exception:  # noqa: BLE001
                logging.exception("記-an の正解を書けなかった")
                self.send_error(400)
                return
            w = form.get("w", [""])[0]
            self.send_response(303)
            self.send_header("Location", f"/q/{i}?t={app.token}&w={quote(w)}")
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
    name = str(st.get("Self", {}).get("DNSName", "")).rstrip(".")
    return ip, name


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    jev = JevClient.from_env(timeout=20.0)
    if not jev.available:
        print("Jev の鍵が無いので、指摘の言葉を拾えません。")
        return 2
    print("覚えていないと指摘した言葉を拾っています（1〜2 分）…", flush=True)
    hits = asyncio.run(_hits(RecallEvalStore(get_db().conn()), jev))
    App.close()
    ip, name = _tailscale()
    token = secrets.token_urlsafe(16)
    server = Server((ip, PORT), _handler(App(hits, token)))
    print(
        f"指摘の言葉 {len(hits)} 件。スマホで開く：http://{name}:{server.server_port}/?t={token}",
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
