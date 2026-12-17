"""期待の表 `expectation_gaps` に、見込みと満足でない確率の列を足す（`設計方針_自尊と期待` の決定 151〜153・
2026-12-17 本人「足してよい」）。

- `predicted`：家族の言葉への答えが声になったとき、Jev が W と会話の終わりを見て出した「この答えで満足してもらえる見込み」
  の確率（P）。答え以外の声と、見込みが間に合わなかった声は空。
- `unsatisfied`：答えへの返事を見て、Jev が出した「その返事が答えに満足していないことを表す」確率（Y）。返事でない反応と、
  答え以外の声への返事は空。

どちらも空を許し、既存の行は変えない。冪等（`IF NOT EXISTS`）。src を import せず自前完結させる。
"""

from __future__ import annotations


def upgrade(conn) -> None:
    with conn.cursor() as cur:
        cur.execute("ALTER TABLE expectation_gaps ADD COLUMN IF NOT EXISTS predicted real")
        cur.execute("ALTER TABLE expectation_gaps ADD COLUMN IF NOT EXISTS unsatisfied real")
