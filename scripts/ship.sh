#!/usr/bin/env bash
# 変更を出す：整形 → 検査 → 会話の途中なら待つ → パジュを止める → 全体テスト（緑ならコミット）→ push → パジュを起動し直す（2026-11-23）。
#
#   ./scripts/ship.sh "fix(知-xx): …"
#
# 手でつないでいたときのつまずき（2026-11-23）を、ここで防ぐ：
#   - 整形の前に試験を回し、pre-commit の ruff format がコミットを止めた → 変えた .py を先に整形し、それでも止まったら
#     同じメッセージでもう一度コミットする。
#   - 緑とコミットを確かめずにパジュを起動し、コミットしていないコードで動かした → HEAD が進み、作業ツリーが空のときだけ
#     push と起動に進む。
#   - 起動の環境：デスクトップのいまの環境（DBUS など）を借り、リモートデスクトップの音の設定（PIPEWIRE_REMOTE・PULSE_*）を
#     外す（外さないと声が YAMAHA に出ない）。
# パジュが止まっていても動く（止めるものが無ければ飛ばす）。テストが赤なら、パジュを元どおり起動し直して 1 で終わる。
set -uo pipefail

msg="${1:-}"
if [[ -z "$msg" ]]; then
  echo "使い方: $0 \"コミットメッセージ\"" >&2
  exit 2
fi
cd "$(dirname "$0")/.."
log="$HOME/.cache/familiar-ai/app.log"

#: run-gui.sh のロック（パジュは 1 つだけ・2026-12-08）。run-gui.sh と同じ場所から作る。
lock="${FAMILIAR_LOG_DIR:-$HOME/.cache/familiar-ai}/paju.lock"
lock_free() { flock -n "$lock" true; }

paju_pid() { ps -eo pid,cmd | grep "[.]venv/bin/python .*familiar --gui" | awk '{print $1}' | head -1; }

#: パジュを、このセッションとは別の枠（systemd の scope `paju-…`）で起動する（2026-12-08 本人「やって」）。setsid だけでは
#: ship.sh を回したシェルの枠（Claude Code の tmux の枠）に入り、メモリの圧で systemd-oomd がその枠を止めると、パジュと
#: セッションが一緒に消える（2026-11-10）。ログインの自動起動は paju-autostart.scope に入る。
#: OOMPolicy=continue：メモリ不足で中の 1 つが OS に止められても、枠ごと片付けない。既定の stop だと run-gui.sh も一緒に止まり、
#: 起動し直せない（2026-12-26 14:42。落ちたパジュが、手で起動するまで戻らなかった）。systemd-oomd が枠ごと止めるときには効かない。
#: ユーザーの systemd に届かない（デスクトップが無く、ssh だけで入っているなど）ときは、枠を作れないので前の形（setsid だけ）で
#: 起動し、その旨と systemd-run の言い分を restart.log に残す（黙って起動しないことを避ける）。
#: 開発のセッションの変数（`CLAUDE*`・セッションの印やセッションどうしのやりとりのトークン）は渡さない。ship.sh を回すのは
#: Claude Code のシェルなので、外さないとパジュのプロセスに入る（2026-12-18 に 13 個入っていた）。
launch_paju() {
  local restart_log="${FAMILIAR_LOG_DIR:-$HOME/.cache/familiar-ai}/restart.log"
  local v
  for v in $(compgen -e | grep '^CLAUDE'); do unset "$v"; done
  if systemctl --user show-environment >/dev/null 2>&1; then
    setsid nohup systemd-run --user --scope --collect --property=OOMPolicy=continue --unit="paju-$(date +%Y%m%d-%H%M%S)-$$" ./run-gui.sh \
      </dev/null >/dev/null 2>>"$restart_log" &
  else
    echo "$(date '+%F %T') ユーザーの systemd に届かないので、パジュ用の枠を作らずに起動する" | tee -a "$restart_log" >&2
    setsid nohup ./run-gui.sh </dev/null >/dev/null 2>&1 &
  fi
}

start_paju() {
  local desk
  desk=$(pgrep -u "$USER" -x cinnamon | head -1)
  if [[ -n "$desk" && -r /proc/$desk/environ ]]; then
    for v in DBUS_SESSION_BUS_ADDRESS DISPLAY XAUTHORITY XDG_RUNTIME_DIR XDG_SESSION_TYPE; do
      val=$(tr '\0' '\n' <"/proc/$desk/environ" | grep "^$v=" | cut -d= -f2-)
      [[ -n "$val" ]] && export "$v=$val"
    done
  fi
  unset PIPEWIRE_REMOTE PULSE_SERVER PULSE_RUNTIME_PATH PULSE_SINK PULSE_SOURCE
  launch_paju
  for _ in $(seq 1 30); do
    [[ -n "$(paju_pid)" ]] && break
    sleep 2
  done
  local want
  want=$(git rev-parse --short=5 HEAD)
  local seen=0
  for _ in $(seq 1 30); do
    grep -q "\[v0\.$want" "$log" 2>/dev/null && seen=1 && break
    sleep 2
  done
  if [[ -z "$(paju_pid)" || "$seen" == 0 ]]; then
    # 前の run-gui.sh がロックを持ったままだと、新しいほうは起動せずに終わり、前の版のパジュが動き続ける。
    echo "パジュが起動しなかった（v0.$want の起動の行が出ない）" >&2
    return 1
  fi
  local errors
  errors=$(awk -v v="[v0.$want" 'index($0, v){on=1} on && /\[ERROR\]/{n++} END{print n+0}' "$log")
  echo "パジュを起動した（v0.$want・起動してからの ERROR $errors 件）"
}

#: 落ちたあとの待ち（run-gui.sh の sleep）に入っている run-gui.sh。パジュは居ないがロックを持ち、待ち終わるとパジュを起こす。
#: 引数に run-gui.sh と書いたコミットメッセージで ship.sh 自身に当たらないよう、コマンドの形で探す。
waiting_launchers() { ps -eo pid=,args= | awk '$2 ~ /(^|\/)bash$/ && $3 ~ /(^|\/)run-gui\.sh$/ {print $1}'; }

stop_paju() {
  local pid
  pid=$(paju_pid)
  if [[ -n "$pid" ]]; then
    kill "$pid"  # kill -9 は使わない（run-gui.sh が「落ちた」と見て起こし直す）
  elif ! lock_free; then
    # パジュは居ないのにロックが取られている＝落ちたあとの待ちの run-gui.sh。テストの途中で起こさないよう止める。
    for p in $(waiting_launchers); do kill "$p"; done
  else
    return 0
  fi
  # パジュが消え、ロックが空くまで待つ（パジュは 1 つだけ・2026-12-08）。空く前に起動すると、新しい run-gui.sh は前のものの
  # 終わりを待つので、起動の確かめが間に合わない。止めるのに 40 秒を超えた回があったので、run-gui.sh がロックを待つのと
  # 同じ 120 秒まで待つ。
  for _ in $(seq 1 120); do
    [[ -z "$(paju_pid)" ]] && lock_free && return 0
    sleep 1
  done
  echo "パジュが止まらなかった" >&2
  return 1
}

#: 会話の途中なら、止めるのを待つ長さの上限（秒・2026-12-07 本人の決定）。越えたら止めずに 1 で終わる（テストもコミットもしない）。
wait_max="${SHIP_WAIT_SEC:-900}"

# 会話の途中（窓が開いている・声が出ている・答えを言っている）なら、空くまで待つ（2026-12-07・環-bf・07:24 に会話の途中で
# パジュを止め、本人には反応しないと見えた）。空いてから 10 秒おいてもう一度見る（窓が閉じた直後の言い直しを受けられるよう）。
# 待つ長さは、見直しを含めて合わせて `wait_max` 秒まで。止まっているパジュは待たない。
wait_until_idle() {
  [[ -z "$(paju_pid)" ]] && return 0
  local waited=0
  ./scripts/paju_busy.sh "$log" || return 0
  echo "パジュが会話の途中なので、空くまで待つ（最長 ${wait_max} 秒）"
  while ((waited < wait_max)); do
    sleep 5
    waited=$((waited + 5))
    ./scripts/paju_busy.sh "$log" && continue
    sleep 10
    waited=$((waited + 10))
    ./scripts/paju_busy.sh "$log" || return 0
  done
  echo "パジュが ${wait_max} 秒たっても空かなかった。止めずに終える（もう一度 ship.sh を回す）" >&2
  return 1
}

# 1. 変えた .py だけを整形する（全体に掛けると関係の無いファイルが巻き添えになる）。
mapfile -t changed < <({ git diff --name-only; git diff --cached --name-only; git ls-files --others --exclude-standard; } | grep '\.py$' | sort -u)
existing=()
for f in "${changed[@]}"; do [[ -f "$f" ]] && existing+=("$f"); done
if ((${#existing[@]})); then
  uv run ruff format -q "${existing[@]}"
fi

# 2. 検査。
uv run ruff check . -q || { echo "ruff が赤" >&2; exit 1; }
uv run --group dev mypy src/familiar_agent >/dev/null || { uv run --group dev mypy src/familiar_agent | tail -5; echo "mypy が赤" >&2; exit 1; }

# 3. パジュを止め、全体テスト（緑なら run_tests.sh がコミットする）。
was_running=$([[ -n "$(paju_pid)" ]] || ! lock_free && echo 1 || echo 0)
wait_until_idle || exit 1
stop_paju || exit 1
before=$(git rev-parse HEAD)
out=$(./scripts/run_tests.sh -m "$msg" 2>&1)
# 全文を残す（末尾だけでは、赤のときにどれが落ちたか分からず、全体を回し直すことになった・2026-11-23）。
printf '%s\n' "$out" >"$HOME/.cache/familiar-ai/last_test.log"
tail -25 <<<"$out"
grep -E "^(FAILED|ERROR) " <<<"$out" | head -20
echo "試験の全文：$HOME/.cache/familiar-ai/last_test.log"

# 4. 緑だったのに pre-commit の整形でコミットが止まったときだけ、同じメッセージでもう一度（赤ならコミットしない）。
if grep -q "All tests passed" <<<"$out" && [[ "$(git rev-parse HEAD)" == "$before" ]]; then
  if [[ -n "$(git status --porcelain)" ]] && git add -A && git commit -q -m "$msg"; then
    echo "pre-commit の整形のあと、もう一度コミットした"
  fi
fi

if [[ "$(git rev-parse HEAD)" == "$before" || -n "$(git status --porcelain)" ]]; then
  echo "コミットされなかった（テストが赤か、作業ツリーが残っている）。push しない" >&2
  [[ "$was_running" == 1 ]] && start_paju
  exit 1
fi

# 5. 外へ退避する。
git push -q && echo "push した：$(git log --oneline -1 | cut -c1-60)"

# 6. パジュを起動し直す（止める前に動いていなくても、いまの版で起こす）。
start_paju
