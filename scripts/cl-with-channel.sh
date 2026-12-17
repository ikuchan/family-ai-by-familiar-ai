#!/usr/bin/env bash
# cl（対話の Claude Code）を、パジュの頼みを受けるチャンネルの口（mcp/cl_channel）つきで起動する（環-bj）。
#
# cl の tmux の窓で、いまの cl を終えてから、cl の作業場所（ObsidianMemo）で実行する。
# --continue で、その作業場所の直前の会話の続きから始まる。新しい会話にしたいときは --new を付ける。
# 起動のときに、開発中のチャンネルを読み込んでよいかの確かめが 1 回出る。
# 口はどの設定ファイルにも登録しない（cl2・cl3 には付かない）。
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
python="$repo/.venv/bin/python"
[ -x "$python" ] || { echo "見つからない: $python" >&2; exit 1; }
[ -n "${XDG_RUNTIME_DIR:-}" ] || { echo "XDG_RUNTIME_DIR が無いと口が待ち受けない" >&2; exit 1; }

config=$(printf '{"mcpServers":{"paju-channel":{"type":"stdio","command":"%s","args":["-m","cl_channel"],"env":{"PYTHONPATH":"%s/mcp","XDG_RUNTIME_DIR":"%s"}}}}' \
  "$python" "$repo" "$XDG_RUNTIME_DIR")

resume=(--continue)
if [ "${1:-}" = "--new" ]; then
  resume=()
  shift
fi

exec claude "${resume[@]}" --mcp-config "$config" \
  --dangerously-load-development-channels server:paju-channel "$@"
