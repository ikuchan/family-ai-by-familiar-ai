---
name: full-test
description: 全体テストを回してコミットし、外の Git へ退避し、止めた本体を元に戻す手順。src/・tests/・migration/ を変えて全体テスト（./scripts/run_tests.sh）を回す前、docs だけをコミットする前、マイグレーションを置く前、パジュを立ち上げ直すときに使う。
---

# 全体テストとコミットと退避

CLAUDE.md の完了条件の、具体的なやり方。順に行う。

## 1. 差分を見直す

`src/`・`tests/`・`migration/` を変えたら、全体テストの前に `/code-review` で差分を見直す。
docs だけの変更は見直さない。

- ふだんは medium。マイグレーション・DB への書き込み・声の道を変えたときは high。
- 指摘は、直すか、直さない理由を本人に伝えて閉じる。注釈を書くだけで閉じない。
- 3 回まで。2 回目からは、前回から変わった差分だけを見る。
- 同じ指摘が 2 回出たら、CLAUDE.md・スキル・lint のどれかへ移す。

見直しで 2 回出た指摘（下に足していく）。`/code-review` に出す前に、差分を自分で確かめる。

- **async の中で、同期の重い処理をそのまま回していないか**（2026-10-31・出-bq）。DB の読み書きや大きな計算を
  `async def` の中で直に回すと、その間イベントループ（声・入力）が止まる。`asyncio.to_thread()` で外へ出す
  （`.claude/rules/コード規約.md`）。
- **回るたびに、増え続けるものを全部読んでいないか**（2026-10-31・出-bq）。日ごとに溜まる関係や記録を毎回
  まるごと読むと、読む量が日に日に増える。窓や上限で絞り、使うものだけを読む。読むなら、なぜ全部が要るかを書く。

## 2. 本体を止める

本体（パジュ）とテストは、メモリ・GPU・DB を取り合う。動いたまま回すと、メモリが足りずにテストの
worker が死に（`worker crashed`）、テストが揺れる。

1. `free -h` で空きを見る。
2. 本体を探す：`ps -eo pid,cmd | grep -E "[.]venv/bin/python3? .*familiar --gui"`
3. 見つかった pid を `kill <pid>` で止める。`kill -9` は使わない（`run-gui.sh` は終了コード 137 を
   「落ちた」と見て起動し直す。ふつうの `kill` の 143 なら止まったままになる）。
4. 2 の結果が 0 件になるまで待つ。`sbv2_server` と、ほかの `psql` は残ってよい。

テストが揺れたら、テストの中身より先に資源を疑う。まず `free -h` を見る。

## 3. 検査してから回す

1. `ruff format` は、変えたファイルにだけかける（全体にかけると、関係のない 150〜240 ファイルが変わる）。
2. `uv run ruff check .`
3. `uv run --group dev mypy src/familiar_agent`
4. 全体テストはバックグラウンドで回す：
   `./scripts/run_tests.sh -m "<開発内容>" 2>&1 | tail -25`
   - 緑なら、スクリプトが `git add -A` してコミットする。回っているあいだは、ほかのファイルを編集しない
     （コミットに巻き込まれる）。
   - 出力を `tail -3` や `grep` で絞らない。失敗の中身も、コミットされたかも見えなくなる。

docs の md だけを変えたときは、本体を止めず、全体テストも回さない。
`uv run pytest -q -p no:cacheprovider tests/test_docs_are_consistent.py` を回してから、
`git add` と `git commit` で直接コミットする。

## 4. 外の Git へ退避する

コミットしたら、すぐ `git push` する。この機械の外にある控えは push 先だけである
（2026-08 に開発機が壊れ、push していなかった 20 日分のコードを失った）。

## 5. 本体を元に戻す

ふだんは `./scripts/ship.sh "<メッセージ>"` が 2〜5 とあわせて、本体をパジュ用の枠（`paju-…scope`）で起動し直し、版と
ERROR を確かめる（2026-12-08 から）。下の手は、ship.sh を使わずに止めたときと、起動を確かめ直すときに使う。

先に知っておくこと：

- **パジュは 1 つしか起動しない**（環-bg・2026-12-08）。`run-gui.sh` は最初に `~/.cache/familiar-ai/paju.lock` を取り、
  ほかが持っていれば最長 120 秒待って、取れなければ起動せずに終わる。前の本体が止まりきる前に起動すると、新しいほうは
  黙って待つか終わる。起動の前に、「2. 本体を止める」の 2 の `ps` が 0 件で、`flock -n ~/.cache/familiar-ai/paju.lock true`
  が通ることを見る。
- **ログインすると自動で起動する**（`~/.config/autostart/familiar-ai.desktop`・枠は `paju-autostart.scope`）。再起動の
  あとは、まず `ps` で動いているかを見て、動いていれば起動しない。

手で起動するとき：

1. デスクトップの画面につなぐ環境変数（`DBUS_SESSION_BUS_ADDRESS`・`DISPLAY`・`XAUTHORITY`・
   `XDG_RUNTIME_DIR`・`XDG_SESSION_TYPE`）を、デスクトップの側から受け取ってから起動する。
   - 受け取り先は Cinnamon（`pgrep -u "$USER" -x cinnamon` の pid の `/proc/<pid>/environ`）。gnome-shell は居ない
     （2026-11-02 に空の `DISPLAY` で起動し、終了コード 134 で落ち続けた）。
   - あわせて、リモートデスクトップの音の設定（`PIPEWIRE_REMOTE`・`PULSE_RUNTIME_PATH`・`PULSE_SINK`・`PULSE_SERVER`）を `unset` する。
     残すと声が YAMAHA に出ない。
   - 開発のセッションの変数（`CLAUDE` で始まるもの）も外す：`for v in $(compgen -e | grep '^CLAUDE'); do unset "$v"; done`。
     このシェルから起動すると、セッションの印やセッションどうしのやりとりのトークンがパジュに入る（2026-12-18 に 13 個入っていた。
     `ship.sh` は外している）。
2. リポジトリの直下で、**このセッションとは別の枠（systemd の scope）で**起動する：
   `setsid nohup systemd-run --user --scope --collect --property=OOMPolicy=continue --unit="paju-$(date +%Y%m%d-%H%M%S)" ./run-gui.sh </dev/null >/dev/null 2>&1 &`
   - `OOMPolicy=continue` は、メモリ不足で本体が OS に止められても `run-gui.sh` を残し、起動し直させるため（既定では枠ごと片付く・環-bq）。
   - `setsid` だけでは、本体は Claude Code の tmux の枠（cgroup）に入ったままになる。メモリの圧が 20 秒続けて
     50% を超えると、systemd-oomd がその枠を丸ごと止め、本体とこのセッションが一緒に消える（2026-11-10 22:19。
     止まったことに、本人に聞かれるまで気づかなかった）。別の枠にすれば、本体がいちばん重いので、たいていは本体の枠だけが
     止まり、このセッションは残る（どの枠を止めるかは oomd が決めるので、必ずではない）。止まると `run-gui.sh` も同じ枠で
     消えるので、起こし直しは起きない。
   - `--debug` は付けない（ログが 1 日 1 GB になる）。
3. 確かめる：
   - 「2. 本体を止める」の 2 の `ps` の結果が 1 件であること。
   - 本体の枠が `paju-…scope` であること（その `ps` で出た pid で `cat /proc/<pid>/cgroup`）。`tmux-spawn-…scope` なら、このセッションと同じ枠に入っている。
   - 本体のログの書き先が `app.log` であること（`ls -l /proc/<pid>/fd | grep app`）。`logs/app.<時刻>.log` なら、2 つ目を起動して退避が起きている。
   - `journalctl --user --since -5min | grep -c oomd` が 0 であること。
   - `run-gui.sh` も 1 つだけであること（古いスクリプトが起こし直しの待ちに入っていたら止める）。本体を探すのは上の `ps` の形で、`pgrep -f "familiar --gui"` は自分のシェルに当たる。
   - `grep -c "\[ERROR\]" ~/.cache/familiar-ai/app.log` が 0 であること。
   - 起動した版が、コミットした版と同じであること。

いまのログは `~/.cache/familiar-ai/app.log` にある。`logs/` の下は、起動のときに退避された過去のぶんである。

## マイグレーションを置くとき

本体は DB へ接続するたびに、`migration/` の未適用のぶんを本番 DB へ当てる（`db.py` の
`apply_or_hold_migrations`）。ファイルを置いた時点で、動いている本体が次に接続したときに当たる。置く前に
本体を止める。止められないときは、`HOLD_MIGRATIONS=1` を渡して起動し直しておく。
