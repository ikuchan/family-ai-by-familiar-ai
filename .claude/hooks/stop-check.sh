#!/usr/bin/env bash
# 環-bm (2)：答えを終えるたびの検査（ruff check と文書の検査だけ・数秒）。落ちたら Claude へ戻す。
input=$(cat)
if printf '%s' "$input" | grep -q '"stop_hook_active"[[:space:]]*:[[:space:]]*true'; then
  exit 0  # 同じ終わりで 2 回目：戻さない
fi
cd "${CLAUDE_PROJECT_DIR:-$HOME/Desktop/family-ai-by-familiar-ai}" || exit 0
out=$(timeout 110 uv run ruff check . -q 2>&1) || {
  printf '環-bm の検査：ruff check が落ちた。直してから終えてください。\n%s\n' "$(printf '%s' "$out" | tail -20)" >&2
  exit 2
}
out=$(timeout 110 uv run pytest -q -p no:cacheprovider tests/test_docs_are_consistent.py 2>&1) || {
  printf '環-bm の検査：文書の検査（tests/test_docs_are_consistent.py）が落ちた。\n%s\n' "$(printf '%s' "$out" | tail -20)" >&2
  exit 2
}
exit 0
