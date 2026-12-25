#!/usr/bin/env bash
# 本物のパジュを、家から切り離した箱の中で動かす。使い方：sandbox.sh <台本> <記録の置き場>
#
# 箱から見えないもの：音の機器、カメラと家電の鍵、カレンダーと Notion の設定、家族の設定ファイル、本番 DB のパスワード、cl の口。
# DB は試験用（5433）の `familiar_verify` を毎回作り直す。主LLM、軽量LLM、Jev は本物を呼ぶ（料金がかかる・本人の許可 2026-12-26）。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
SCRIPT="$(realpath "$1")"
OUT="$(realpath -m "$2")"
mkdir -p "$OUT"
cd "$ROOT"

DBTEST="family-ai-by-familiar-ai-db-test-1"
docker compose --profile test up -d --wait db-test >/dev/null 2>&1
docker exec "$DBTEST" psql -q -U familiar -d familiar_test \
    -c 'DROP DATABASE IF EXISTS familiar_verify WITH (FORCE)' -c 'CREATE DATABASE familiar_verify'

# 頭（LLM と Jev）に要る鍵と設定だけを渡す。値は画面にもファイルにも出さない。
mapfile -t KEYS < <(grep -E '^(PLATFORM|MODEL|API_KEY|BASE_URL|TOOLS_MODE|THINKING_MODE|THINKING_EFFORT|UTILITY_PLATFORM|UTILITY_API_KEY|UTILITY_MODEL|JEV_API_KEY)=' .env | sed -E "s/=[\"'](.*)[\"']\$/=\1/")

# HOME は空にし、要るものだけを読み取り専用で戻す。/dev は最小（音・カメラ・GPU なし）、/run は空（音の口・docker・cl なし）。
exec env -i PATH="$PATH" HOME="$HOME" LANG=C.UTF-8 PYTHONPATH="$ROOT" PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false EMBEDDING_DEVICE=cpu \
    FAMILIAR_SKIP_DOTENV=1 STT_SAVE_AUDIO_UNTIL= REALTIME_STT=false \
    DATABASE_URL=postgresql://familiar:familiar@localhost:5433/familiar_verify "${KEYS[@]}" \
    bwrap --die-with-parent --unshare-pid --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp --tmpfs /run \
    --ro-bind-try /run/systemd/resolve /run/systemd/resolve \
    --tmpfs "$HOME" --ro-bind "$ROOT" "$ROOT" --ro-bind /dev/null "$ROOT/.env" \
    --ro-bind "$HOME/.local/share/uv" "$HOME/.local/share/uv" \
    --ro-bind "$HOME/.cache/huggingface" "$HOME/.cache/huggingface" \
    --bind "$OUT" /tmp/out --ro-bind "$SCRIPT" /tmp/script.txt \
    --chdir /tmp "$ROOT/.venv/bin/python" "$ROOT/.claude/skills/verify-paju/drive.py" /tmp/script.txt /tmp/out
