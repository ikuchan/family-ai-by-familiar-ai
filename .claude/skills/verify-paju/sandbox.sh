#!/usr/bin/env bash
# 本物のパジュを、家から切り離した箱の中で動かす。使い方：sandbox.sh [--real-voice 回数] <台本> <記録の置き場>
#
# 声は無音の写しにする（`quota.py`・環-bx）。家の声は 1 日 100 回までで、試しが使い切ると家のパジュが黙る。家の Gemini の鍵は
# 箱に渡さない。声そのものを確かめるときだけ `--real-voice` を付ける。試験用の鍵で、1 日 5 回まで（ここで数えて断る）。
#
# 箱から見えないもの：音の機器、カメラと家電の鍵、カレンダーと Notion の設定、家族の設定ファイル、本番 DB のパスワード、cl の口。
# DB は試験用（5433）の `familiar_verify` を毎回作り直す。主LLM、軽量LLM、Jev は本物を呼ぶ（料金がかかる。上限は案ごとに本人が決める）。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
REAL=0
if [ "${1:-}" = "--real-voice" ]; then
    REAL="${2:-}"
    [[ "$REAL" =~ ^[1-5]$ ]] || { echo "--real-voice には 1〜5 の回数を書く" >&2; exit 64; }
    shift 2
fi
SCRIPT="$(realpath "$1")"
OUT="$(realpath -m "$2")"
mkdir -p "$OUT"
cd "$ROOT"

VOICE_KEY=silence
if [ "$REAL" -gt 0 ]; then
    # 枠は太平洋時間の 0 時に戻る。使う前に、頼まれた回数をまるごと数える。
    USED_DIR="$HOME/.cache/paju-verify"
    mkdir -p "$USED_DIR"
    USED_FILE="$USED_DIR/real-voice-$(TZ=America/Los_Angeles date +%F)"
    exec 9>>"$USED_FILE.lock"
    flock 9
    USED="$(cat "$USED_FILE" 2>/dev/null || echo 0)"
    if [ $((USED + REAL)) -gt 5 ]; then
        echo "本物の声は 1 日 5 回まで。今日の残り $((5 - USED)) 回なので流さない（要るなら本人に聞く）" >&2
        exit 65
    fi
    VOICE_KEY="$(grep -E '^GEMINI_TTS_TEST_API_KEY=' .env | cut -d= -f2- | tr -d "\"'")"
    [ -n "$VOICE_KEY" ] || { echo "試験用の鍵（GEMINI_TTS_TEST_API_KEY）が無い" >&2; exit 66; }
    echo $((USED + REAL)) >"$USED_FILE"
    exec 9>&-
fi

DBTEST="family-ai-by-familiar-ai-db-test-1"
docker compose --profile test up -d --wait db-test >/dev/null 2>&1
docker exec "$DBTEST" psql -q -U familiar -d familiar_test \
    -c 'DROP DATABASE IF EXISTS familiar_verify WITH (FORCE)' -c 'CREATE DATABASE familiar_verify'

# 頭（LLM と Jev）に要る鍵と設定だけを渡す。値は画面にもファイルにも出さない。
mapfile -t KEYS < <(grep -E '^(PLATFORM|MODEL|API_KEY|BASE_URL|TOOLS_MODE|THINKING_MODE|THINKING_EFFORT|UTILITY_PLATFORM|UTILITY_MODEL|JEV_API_KEY)=' .env | sed -E "s/=[\"'](.*)[\"']\$/=\1/")

# HOME は空にし、要るものだけを読み取り専用で戻す。/dev は最小（音・カメラ・GPU なし）、/run は空（音の口・docker・cl なし）。
exec env -i PATH="$ROOT/.claude/skills/verify-paju/bin:$PATH" HOME="$HOME" LANG=C.UTF-8 PYTHONPATH="$ROOT" PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false EMBEDDING_DEVICE=cpu \
    FAMILIAR_SKIP_DOTENV=1 STT_SAVE_AUDIO_UNTIL= REALTIME_STT=false \
    DATABASE_URL=postgresql://familiar:familiar@localhost:5433/familiar_verify "${KEYS[@]}" GEMINI_TTS_API_KEY="$VOICE_KEY" REAL_VOICE="$REAL" \
    bwrap --die-with-parent --unshare-pid --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp --tmpfs /run \
    --ro-bind-try /run/systemd/resolve /run/systemd/resolve \
    --tmpfs "$HOME" --ro-bind "$ROOT" "$ROOT" --ro-bind /dev/null "$ROOT/.env" \
    --ro-bind "$HOME/.local/share/uv" "$HOME/.local/share/uv" \
    --ro-bind "$HOME/.cache/huggingface" "$HOME/.cache/huggingface" \
    --bind "$OUT" /tmp/out --ro-bind "$SCRIPT" /tmp/script.txt \
    --chdir /tmp "$ROOT/.venv/bin/python" "$ROOT/.claude/skills/verify-paju/drive.py" /tmp/script.txt /tmp/out
