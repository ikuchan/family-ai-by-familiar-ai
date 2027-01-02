#!/usr/bin/env bash
# Save and restore terminal settings around the Qt process.
# PySide6/Qt can leave the terminal in raw mode on exit, making stdin
# unresponsive. The trap restores settings even if the process crashes.
#
# 落ちたら起動し直す（環-ah・2026-10-10 本人の決定）。終了コードで「止めた」と「落ちた」を見分ける。
#   0（画面を閉じた）・130（Ctrl+C）・143（kill <pid>）は止めたので終わる。それ以外（例外の 1・メモリ不足で OS に
#   止められた 137・segfault など）は落ちたので、待ってから起動し直す。待つ時間は 10 秒から始め、落ちるたびに 1.5 倍
#   （上限なし）。10 分以上動いてから落ちたら 10 秒に戻す。kill -9 は 137 になり起動し直すので、止めるときは kill <pid>。
# 起動し直す前に、落ちたパジュが残した部品を終わらせる（枠の OOMPolicy=continue では systemd が片付けない・2026-12-26）。
# 毎回 PYTHONFAULTHANDLER=1 を付け、パジュのエラー出力を crash.log に追記する（Python の外の部品で落ちたときに全スレッドの
# スタックが残る）。落ちた時刻・終了コード・次に待つ秒数は restart.log に残す。渡した引数（--debug など）は毎回渡す。
# パジュは 1 つだけ動かす（2026-12-08 本人）。どの入口（ログインの自動起動・手・scripts/ship.sh）もここを通るので、最初に
# ログの置き場の paju.lock をロック（flock）する。もう 1 つ動いていれば、それが終わるのを最長 FAMILIAR_LOCK_WAIT_SEC（120 秒・
# 止めた直後の起動し直しで、前の run-gui.sh の終わりを待つ）待ち、取れなければ起動せずに終わる（restart.log に残す）。
# ロックはパジュ本体とその子（MCP）へ渡さない（渡すと run-gui.sh が終わってもロックが残る）。守れるのは run-gui.sh を通した起動
# だけで、`uv run familiar --gui` を直に起動したパジュはロックを取らない（家ではどの入口も run-gui.sh を通る）。
# 試験では FAMILIAR_CMD・FAMILIAR_LOG_DIR・FAMILIAR_RESTART_BASE_SEC・FAMILIAR_STABLE_SEC・FAMILIAR_LOCK_WAIT_SEC で差し替える
# （ふだんは渡さない）。
set -u
cd "$(dirname "$0")"
if [ -t 0 ]; then
    _saved_stty=$(stty -g 2>/dev/null || true)
    trap '[ -n "$_saved_stty" ] && stty "$_saved_stty" 2>/dev/null || stty sane 2>/dev/null || true' EXIT
fi

read -r -a cmd <<< "${FAMILIAR_CMD:-uv run familiar --gui}"
log_dir="${FAMILIAR_LOG_DIR:-$HOME/.cache/familiar-ai}"
base="${FAMILIAR_RESTART_BASE_SEC:-10}"
stable="${FAMILIAR_STABLE_SEC:-600}"
mkdir -p "$log_dir"
crash_log="$log_dir/crash.log"
restart_log="$log_dir/restart.log"

now() { date '+%Y-%m-%d %H:%M:%S'; }

if ! exec 9>"$log_dir/paju.lock"; then
    echo "$(now) paju.lock を開けないので起動しない" | tee -a "$restart_log"
    exit 1
fi
if ! flock -w "${FAMILIAR_LOCK_WAIT_SEC:-120}" 9; then
    echo "$(now) もう 1 つ動いているので起動しない" | tee -a "$restart_log"
    exit 0
fi

# 自分の枠（paju-….scope）の置き場。ほかの枠から起動したときは空。
own_scope="/sys/fs/cgroup$(sed -n 's/^0:://p' /proc/self/cgroup)"
case "$own_scope" in
    */paju-*.scope) ;;
    *) own_scope="" ;;
esac

# ほかの仕事がメモリを使ったとき、ディスクへ追い出してよい量を 3 GiB までにする（環-bv）。上限が無いと、いつも使う分まで
# 追い出され、次の一言で思い出すのに 5〜7 秒かかった。使わない分（2027-01-01 に 3.3 GiB ほど）は、いままでどおり追い出せる。
# 枠のファイルに直に書くと、systemd が設定を当て直したときに消える（2027-01-02 に上限なしで動いていた）。systemd に覚えさせる。
if [ -n "$own_scope" ]; then
    systemctl --user set-property --runtime "${own_scope##*/}" MemorySwapMax=3G 2>/dev/null \
        || echo "$(now) 追い出してよい量の上限を決められなかった" | tee -a "$restart_log"
fi

# 落ちたパジュが残した部品（録音・MCP など）を終わらせる。残すと、マイクやメモリを次のパジュと取り合う（環-bq）。
# 相手は、自分の枠（paju-….scope）の中の、この係のほか全部。ほかの枠（端末から手で起動したとき）には関係の無いものも
# 居るので、触らない。起動し直すまでの長い待ちの前に済ませる（待つあいだに、この係が止められることがある）。
end_leftovers() {
    local procs
    [ -n "$own_scope" ] || return
    procs="$own_scope/cgroup.procs"
    # shellcheck disable=SC2046  # pid を 1 つずつ渡す
    kill $(grep -vx "$$" "$procs") 2>/dev/null
    sleep 2 9>&-
    # shellcheck disable=SC2046
    kill -9 $(grep -vx "$$" "$procs") 2>/dev/null
}

next_wait="$base"
while true; do
    echo "===== $(now) 起動した（引数：$*）=====" >> "$crash_log"
    started=$(date +%s.%N)
    code=0
    PYTHONFAULTHANDLER=1 "${cmd[@]}" "$@" 2>> "$crash_log" 9>&- || code=$?
    case "$code" in
        0 | 130 | 143) exit "$code" ;;
    esac
    elapsed=$(awk -v a="$started" -v b="$(date +%s.%N)" 'BEGIN { print b - a }')
    ran=$(awk -v e="$elapsed" 'BEGIN { printf "%.0f", e }')
    if awk -v e="$elapsed" -v s="$stable" 'BEGIN { exit !(e >= s) }'; then
        wait_sec="$base"
    else
        wait_sec="$next_wait"
    fi
    next_wait=$(awk -v w="$wait_sec" 'BEGIN { printf "%g", w * 1.5 }')
    line="$(now) 落ちた（終了コード ${code}・動いた ${ran} 秒）。${wait_sec} 秒待って起動し直す"
    echo "$line" | tee -a "$restart_log"
    echo "===== $line =====" >> "$crash_log"
    end_leftovers
    sleep "$wait_sec" 9>&-  # 待つあいだに run-gui.sh が止められたら、ロックはすぐ空く（sleep に渡さない）
done
