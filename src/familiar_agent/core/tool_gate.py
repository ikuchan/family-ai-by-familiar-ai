"""話者ゲート——個人ティアの道具は、その人のターン以外では**存在しない**（知-f・2026-09-14）。

`設計方針_家の記録との接続` §3。MCP のサーバーからは誰が話しているか見えないので、ゲートは
こちらが掛ける。規則は名前で決まる：道具名が `_<誰かの英字>` で終わればその人の個人ティア
（`ask_vault_ichiro`）。英字は FAMILY.md の `- **英字**：Ichiro Yamada`（`parse_family_md` の
`latin`）。**description で頼むのではなく、定義の一覧から落とす**——存在しない道具は呼べない。
話者が分からなければ個人ティアは全部落とす（安全側）。持ち主を FAMILY.md から引けない個人の道具（`PERSONAL_PREFIXES` で
始まる名前）も、誰にも出さない（出-eo 第 32 段）。
"""

from __future__ import annotations

import logging

from .speaker_claim import aliases_of

logger = logging.getLogger(__name__)

#: 名前に持ち主の英字が付く道具（個人ティア）の頭と、その動作名。英字は家族の名前なので、ログには動作名を出す（出-es）。
PERSONAL_PREFIXES = {"ask_vault_": "vault", "get_journal_": "journal"}


def personal_action(name: str) -> str:
    """持ち主の英字が付いた道具名なら動作名（`ask_vault_<英字>` → `vault`）。違えば空。"""
    return next((a for p, a in PERSONAL_PREFIXES.items() if name.startswith(p)), "")


def shown_tool(name: str) -> str:
    """ログに出す道具の名前。個人の道具は動作名にし、ほかはそのまま（出-es）。"""
    return personal_action(name) or name


def gate_personal_tools(defs: list[dict], *, speaker: str, members: list[dict]) -> list[dict]:
    """個人ティアの道具を、その人が話しているときだけ残す。家族ティアはそのまま。"""
    # 本人の名は `名前` と `呼び方` のどちらでも通す。顔ぶれ表が返すのは呼び方（パパ）で、
    # 名前（いちろう）と比べると本人のターンでも落ちる（2026-09-15 実機）。
    # 呼び方は「パパ、いっちゃん」のように並べて書けるので、分けて比べる（出-eo 第 32 段）。
    owners = {m["latin"]: set(aliases_of(m)) - {""} for m in members if m.get("latin")}
    out: list[dict] = []
    for d in defs:
        name = str(d.get("name", ""))
        owner = next((who for latin, who in owners.items() if name.endswith(f"_{latin}")), None)
        if speaker in owner if owner is not None else not personal_action(name):
            out.append(d)
        else:
            logger.debug("話者ゲート：%s を落とした（話者=%s）", name, speaker or "不明")
    return out
