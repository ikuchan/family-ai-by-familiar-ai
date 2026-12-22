"""REST が家族のいまの様子を書き直す（知-ad 段 3・2026-10-01・本人の決定）。

材料は日々の蒸留（日次の畳み込み）が書いた**関係のまとめ（向き `人物`）だけ**で、生の記録は使わない。
家族ひとりずつ、まだ読んでいない関係のまとめを**古い順に 10 本ずつ**読み（10 本＝その人と関わった 10 日ぶん）、
そのたびに前の版へ重ねて書き直す。読み終えた位置は最後に読んだ関係のまとめの時刻として控え（`family_now`
の数え始め）、次はその先から読む。1 晩のうちに 10 本そろうかぎり繰り返し、届かない残りは次の晩へ回す。

書き手はフルLLM（日々の蒸留と同じ担い手）。人が書いた `FAMILY.md` のその人の節も渡すが、書き換えるのは DB の
いまの様子だけで、`FAMILY.md` には書かない（開発ルール・本人の決定イ）。300 字を超えたら、字数と前の文を添えて
その場で 1 度だけ頼み直す（記-aj と同じ形）。それでも超えるか、返りが空・読めないなら書かず、位置も進めない
（その人はその晩やめ、次の晩にもう一度試す）。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone

from ..core.structured_ask import read_json_merged
from ..core import family_now, parsing
from ..core.speaker_claim import call_name_of
from .rest_fold import PERSON_MAX_CHARS
from ..core.redact import tag

logger = logging.getLogger(__name__)

#: 一度に読む関係のまとめの本数（その人と関わった日数・本人の決定 2026-10-01）。
CHUNK = 10
#: まだ一度も書いていない人の数え始め（日々の蒸留がいちばん古くに書いたものから読む）。
_BEGINNING = datetime(1970, 1, 1, tzinfo=timezone.utc)

_PROMPT = """\
あなたはパジュ（この家で家族と暮らす伴侶）で、{who}の**いまの様子**を書き直す。
下に、前に書いた{who}の様子と、そのあと{who}と関わった {n} 日ぶんの記録（その日に{who}について分かったこと）を
古い順に並べる。前の様子に、新しい日々の記録を重ねて、いまの{who}を書く——性格・好み・いま夢中なこと・
気がかり・続いていること。古くなったことは書き換え、続いていることは残す。

{limit} 字以内。記録に無いことは書かない。人が書いた紹介（下の [家族が書いた{who}]）と違ってきていれば、
記録のほうに合わせてよい（紹介そのものは書き換えない）。

出力は次の JSON だけ（ほかには何も書かない）：
{{"now": "…"}}

[家族が書いた{who}]
{section}

[前に書いた様子]
{before}

[そのあと {n} 日ぶんの記録]
{notes}
"""

#: 字数を超えた返りを頼み直すときに、同じ依頼の後ろへ足す文。
_RETRY = """
[前の返り（{n} 字。{limit} 字を超えたので使えない）]
{text}

前の返りを {limit} 字以内に縮めて、同じ JSON で返す。古くなったことと細かいことから削る。
"""


@dataclass
class FamilyNowResult:
    rewrites: "dict[str, int]" = field(default_factory=dict)  # 呼び方 → その晩に書き直した回数
    skipped: int = 0  # 返りが使えず、その人をその晩やめた数

    def told(self) -> str:
        """ログと内省の記録に書く要約。人数と回数だけ（呼び方は出さない・出-dm の追補）。"""
        if not self.rewrites:
            return "書き直しなし"
        return f"{len(self.rewrites)} 人・{sum(self.rewrites.values())} 回"


def _members(agent) -> "list[tuple[str, str, str]]":
    """家族ひとりずつ（呼び方の先頭, 人物 id, `FAMILY.md` のその人の節）。人物表に無い人は除く。"""
    text = str(getattr(agent, "_family_md", "") or "")
    sections = re.split(r"\n(?=##\s)", "\n" + text)
    out: list[tuple[str, str, str]] = []
    for m in parsing.parse_family_md(text):
        name = str(m.get("name") or "").strip()
        pid = agent._pmm.find_person_id_by_name(name) if name else None
        if not (pid and isinstance(pid, str)):
            continue
        who = call_name_of(m)
        section = next((s.strip() for s in sections if f"：{name}" in s or f":{name}" in s), "")
        out.append((who, pid, section))
    return out


def _parse(raw: str) -> str:
    """返りの本文。読めないか空なら空文字（字数は見ない）。"""
    data = read_json_merged(raw)  # 2 つに分けた・書き直した返りも読む（記-p）
    return str(data.get("now", "") if data else "").strip()


async def _ask(agent, who: str, prompt: str) -> "str | None":
    """頼んで本文を返す。使えなければ None。字数の超過だけは、その場で 1 度頼み直す。

    空・読めない・LLM が落ちたときは頼み直さない（添える前の文が無く、すぐ頼んでも通りにくい）。
    """
    try:
        text = _parse(str(await agent.backend.complete(prompt, max_tokens=1200) or ""))
        if len(text) > PERSON_MAX_CHARS:
            logger.info(
                "rest いまの様子：%d 字で上限を超えたので頼み直す（%s）", len(text), tag(who)
            )
            retry = _RETRY.format(n=len(text), limit=PERSON_MAX_CHARS, text=text)
            text = _parse(str(await agent.backend.complete(prompt + retry, max_tokens=1200) or ""))
    except Exception as e:  # noqa: BLE001
        logger.warning("rest いまの様子の依頼に失敗（%s・次の晩に持ち越す）: %s", tag(who), e)
        return None
    if text and len(text) <= PERSON_MAX_CHARS:
        return text
    why = f"{len(text)} 字で上限を超えた" if text else "返りが空か読めない"
    logger.warning("rest いまの様子を見送った（%s・%s・位置は進めない）", tag(who), why)
    return None


async def update_family_now(agent) -> FamilyNowResult:
    """家族ひとりずつ、10 本そろうかぎり古い順に読んで、いまの様子を書き直す。"""
    result = FamilyNowResult()
    current = family_now.stored()
    for who, pid, section in _members(agent):
        cur = current.get(who)
        since = cur.counted_from if cur else _BEGINNING
        before = cur.text if cur else ""
        notes = list(agent._oif.person_notes_after(pid, since) or [])
        while len(notes) >= CHUNK:
            chunk, notes = notes[:CHUNK], notes[CHUNK:]
            lines = "\n".join(
                f"- {r['timestamp']:%Y-%m-%d} {r.get('content', '')}"
                if isinstance(r.get("timestamp"), datetime)
                else f"- {r.get('content', '')}"
                for r in chunk
            )
            prompt = _PROMPT.format(
                who=who,
                n=len(chunk),
                limit=PERSON_MAX_CHARS,
                section=section or "（なし）",
                before=before or "（まだ書いていない）",
                notes=lines,
            )
            text = await _ask(agent, who, prompt)
            if text is None:
                result.skipped += 1
                break
            family_now.update(who, text, counted_from=chunk[-1]["timestamp"])
            before = text
            result.rewrites[who] = result.rewrites.get(who, 0) + 1
    logger.info("rest いまの様子：%s（見送り %d）", result.told(), result.skipped)
    return result
