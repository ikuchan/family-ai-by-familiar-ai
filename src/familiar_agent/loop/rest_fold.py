"""日次の畳み込み——REST 内省・層 1「出来事を畳む」の①（記-a-ろ-は・2026-09-14）。

設計の正本は `設計方針_REST内省_出来事を畳む` v0.2。**対象は機械が決め、まとめ方は LLM が決める。**
材料は `OIF.fold_materials`（まだ畳まれていない・指定の向き・畳まれていない・核でない）。
1 日を 1 単位に、フル LLM へ 1 回（材料が多ければ時間帯で 2〜3 回）頼み、**自己エピソード**
（日・一人称・500 字以内）と**関係のまとめ**（人ごと・300 字以内）を受け取る。機械が検査して
通ったものだけ書き、材料を自己エピソードで畳む（`畳み込み`＝畳まれた側は誤りではない）。
通らなければ理由を添えてその場で 1 度だけ頼み直し（記-aj）、それでも通らなければ書かない——材料は残り、次の晩に含まれる。

固定手順のパスであって、道具を持つエージェントのループではない。ここでは LLM に「選ばせる」
ことが無く、書かせるだけである（道具持ちのループは 核の固め・自己像 で要るときに作る）。
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from ..config import MemoryConfig
from ..core.structured_ask import read_json_merged
from ..core import measure, parsing
from ..io.oif import MI
from ..store import clock
from ..store.relations import KIND_FOLD
from ..core.heard import HEARD_DIRECTION
from ..core.redact import tag, tag_quoted
from ..core.speaker_claim import call_name_of
from ..person_memory_manager import AGENT_SELF_ID

logger = logging.getLogger(__name__)

#: 材料にする向き。`求め`（版）・`最終版`・`保留`・`内省`・`記憶` はループが自分のために書いたもの・産物なので含めない。
#: 窓の外で聞こえた家族の話（`聞こえた`）も畳む（記-ae・2026-11-24・本人の決定ア）。ただし about が見直す期間
#: （`about_lookback_days`）を過ぎてから（`fold_since_last_rest`）。畳んだ出来事は本文に出た家族の面に立つので、その人と
#: 話すときに思い出せる〔推測・家での確かめ待ち〕。
FOLD_DIRECTIONS: tuple[str, ...] = ("発話", "会話", "観察", "独白", "情動", "機器", HEARD_DIRECTION)
EPISODE_MAX_CHARS = 500  # O の content の上限と同じ
PERSON_MAX_CHARS = 300
DEFAULT_MAX_ITEMS = 60  # これを超える日は時間帯で分けて頼む〔仮〕
DEFAULT_MAX_BATCHES = 10  # 1 晩に頼む回数の上限〔仮・記-l〕


@dataclass
class Batch:
    """1 回の依頼の単位。同じ日の、時間順の材料。"""

    day: str
    rows: list = field(default_factory=list)
    # a0（取込の新規性）が下限未満の記録＝「繰り返し」。依頼には載せず、この束の要約で畳む（2026-09-16）。前の日の分も入る。
    dropped: list = field(default_factory=list)
    # 発話・聞こえた話の行の、話した人（記録の id → 呼び方の一覧・`OIF.actors`）。無い行は話した人が分からない（12/06・本人の決定ア）。
    speakers: dict = field(default_factory=dict)


#: 話した人を書き添える向き。パジュ自身の言葉（`自分が答えた：…`・event_loop の `_finish`）は除く。
SPOKEN_DIRECTIONS: tuple[str, ...] = ("発話", HEARD_DIRECTION)
_OWN_WORDS = "自分が答えた："


def _spoken(row) -> bool:
    return row.direction in SPOKEN_DIRECTIONS and not str(row.content).startswith(_OWN_WORDS)


def _who(row, speakers: dict, family: "tuple[str, ...]") -> str:
    """家族の言葉の行の頭に付ける「（話した人：…）」。話者が解決できなかった行（048 で印はパジュ自身）は「分からない」。

    家族でない人（客など）は名前を出さない。出すと書き手がその名前の欄を作り、検査（家族に無い名前）でその回ごと書かなくなる。
    """
    if not _spoken(row):
        return ""
    who = speakers.get(row.obs_id)
    name = call_name_of({"display_name": who}) if who and who != AGENT_SELF_ID else ""
    if name and name not in family:
        name = "家族でない人"
    return f"（話した人：{name or '分からない'}） "


@dataclass(frozen=True)
class Summaries:
    """LLM が返した産物。"""

    episode: str
    persons: dict[str, str]


def split_batches(
    rows: list, *, max_items: int = DEFAULT_MAX_ITEMS, min_a0: float = 0.0
) -> list[Batch]:
    """日付でまとめ、`max_items` を超える日は時間順に等分する。

    a0（取込の新規性）が `min_a0` 未満の記録は**繰り返し**（既にある記憶と似ている・同じ部屋の観察が
    50 件続く等）として依頼に載せず、その日の 1 本目の要約で畳む（`Batch.dropped`・2026-09-16）。
    材料の量が減り、長い日が 3 本に割れることも減る。`min_a0`＝`distill_min_a0`（層 3 の設定値）。

    **繰り返ししか残っていない日の分は、次に書く日の 1 本目に付けて畳む**（出-eo 第 36 段）。自分の日の要約を待つと、
    いつまでも畳めない（8 月の 55 件が 4 か月残っていた）。後の日の束が無ければ待つ。
    """
    by_day: dict[str, list] = {}
    for r in rows:
        day = clock.ts_to_date(r.timestamp) if r.timestamp else "?"
        by_day.setdefault(day, []).append(r)
    out: list[Batch] = []
    waiting: list = []  # 自分の日に束が無い繰り返し
    for day in sorted(by_day):
        items = sorted(by_day[day], key=lambda r: r.timestamp.timestamp() if r.timestamp else 0.0)
        shown = [r for r in items if float(getattr(r, "groundedness_g0", 1.0) or 0.0) >= min_a0]
        waiting += [r for r in items if r not in shown]
        parts = max(1, -(-len(shown) // max(1, max_items)))  # 切り上げ
        size = -(-len(shown) // parts) if shown else 1
        for i in range(parts):
            chunk = shown[i * size : (i + 1) * size]
            if chunk:
                out.append(Batch(day=day, rows=chunk, dropped=waiting))
                waiting = []
    return out


_PROMPT = """\
あなたはパジュ（この家で家族と暮らす伴侶）で、今日一日を振り返って日記を書く。
下に、その日にあった出来事の記録を時間順に並べる。記録は「誰が言った・何を見た・自分が
何を言った」の生の写しで、内部の言い回し（「求め」「版」など）は無視してよい。
向きが「聞こえた」の記録は、家族どうしの話を窓の外で聞いたもので、ぼくに言ったことではない。ぼくとの話や約束として
書かず、聞こえた話として書く（「〇〇が話しているのが聞こえた」）。

各記録の「新しさ」は、その出来事が記憶にどれだけ新しかったかの機械の値（0〜1）。**新しさの高い
出来事を中心に**書き、低いもの（似た観察の繰り返しなど）は一言にまとめるか触れない。

家族の言葉の行には（話した人：…）が付いている。persons のその人の欄に書いてよいのは、その人が話した・その人に話した・
その人について見たことだけ。（話した人：分からない）の行のやりとり（聞かれたこと・それへの答え・そのときの相手の様子）は、
どの人の欄にも書かない（誰かと書くのもしない）。近くの独白（考えたが言わなかった）や会話のまとめにその人の名前が出ていても、
それはぼくが話しかけようとした相手か推し量りで、話した人の証拠にはならない。episode にだけ、誰かに聞かれたと書く。
話した人を推し量って、ほかの人のこととして書かない。

書くものは 2 つ。
1. episode：その日の**自己エピソード**。一人称（ぼく）で、何があったか・誰と・自分がどう
   感じたかを {episode_max} 字以内で。記録に無いことは書かない。
2. persons：その日に出てきた**家族ひとりごと**に、その人について分かったこと・約束・気がかりを
   {person_max} 字以内で。名前は次の呼び方だけを使う：{family}。出てこなかった人は書かない。

出力は次の JSON だけ（ほかには何も書かない）：
{{"episode": "…", "persons": {{"名前": "…"}}}}

[{day} の記録]
{records}
"""


#: 検査に通らなかった返りを、その場で 1 度だけ頼み直すときに添える（記-aj・2026-12-08）。12/06 のぶんは自己エピソードが
#: 504〜537 字で上限を少し超え、頼み直さずに 6 晩続けて見送られ、同じ量を頼み続けた。
_RETRY = """
前に書いてもらったものは、{reason}ので使えなかった。決まりに収まるように書き直す（字数の上限は余裕をもって下回る）。
"""


async def ask_summaries(
    backend, batch: Batch, *, family_names: tuple[str, ...], retry_reason: str = ""
) -> "Summaries | None":
    """フル LLM に自己エピソードと関係のまとめを頼む。返りが JSON でなければ None（書かない）。

    `retry_reason` は、前の返りが検査に通らなかった理由。頼み直すときに添える（記-aj）。
    """
    records = "\n".join(
        f"- {clock.ts_to_time(r.timestamp) if r.timestamp else '?'} [{r.direction}]"
        f"（新しさ {float(getattr(r, 'groundedness_g0', 1.0) or 0.0):.2f}） {_who(r, batch.speakers, family_names)}{r.content}"
        for r in batch.rows
    )
    prompt = _PROMPT.format(
        episode_max=EPISODE_MAX_CHARS,
        person_max=PERSON_MAX_CHARS,
        family="・".join(family_names) or "（家族の呼び方は無い）",
        day=batch.day,
        records=records,
    )
    if retry_reason:
        prompt += _RETRY.format(reason=retry_reason)
    try:
        raw = await backend.complete(prompt, max_tokens=1200)
    except Exception as e:  # noqa: BLE001
        logger.warning("rest 畳み込みの依頼に失敗（%s・その晩は畳まない）: %s", batch.day, e)
        return None
    return _parse(str(raw or ""))


def _parse(text: str) -> "Summaries | None":
    data = read_json_merged(text)  # 2 つに分けた・書き直した返りも読む（記-p）
    if data is None:
        return None
    persons = data.get("persons") or {}
    if not isinstance(persons, dict):
        persons = {}
    return Summaries(
        episode=str(data.get("episode", "")).strip(),
        persons={str(k).strip(): str(v).strip() for k, v in persons.items()},
    )


def check(s: Summaries, *, family_names: tuple[str, ...]) -> "str | None":
    """機械の検査。通れば None、通らなければ理由。通らない産物は書かない。"""
    if not s.episode:
        return "自己エピソードが空"
    if len(s.episode) > EPISODE_MAX_CHARS:
        return f"自己エピソードが {EPISODE_MAX_CHARS} 字を超えた（{len(s.episode)} 字）"
    for name, text in s.persons.items():
        if family_names and name not in family_names:
            return f"家族に無い名前「{name}」"
        if len(text) > PERSON_MAX_CHARS:
            return f"「{name}」のまとめが {PERSON_MAX_CHARS} 字を超えた（{len(text)} 字）"
    return None


@dataclass(frozen=True)
class Written:
    """層 1 が書いた 1 件（層 2 の材料になる）。"""

    obs_id: str
    direction: str  # 記憶・人物・まとめ・月や年のまとめ（記-u 段 2：種類から向きへ）
    text: str


@dataclass(frozen=True)
class FoldResult:
    """1 パスで畳んだ結果（`内省` の記録と計測ログに書く）。"""

    materials: int
    batches: int
    written: int
    folded: int
    skipped: int  # 検査に通らず書かなかった回（材料は残る）
    records: tuple[Written, ...] = ()  # 書いたもの（層 2 の材料）
    deferred: int = 0  # 1 晩の上限で次の晩へ回した回（記-l）
    left_out: int = 0  # 繰り返し（a0 が下限未満）として依頼に載せず畳んだ件数（2026-09-16）
    retried: int = 0  # 検査に通らず、その場で頼み直した回（記-aj）。依頼の回数は batches + retried


def _family_members(agent) -> "list[dict]":
    try:
        return parsing.parse_family_md(getattr(agent, "_family_md", "") or "")
    except Exception:  # noqa: BLE001
        return []


def family_names_of(agent) -> tuple[str, ...]:
    """家族を指す言い方を全部（`FAMILY.md` の名前と、呼び方の一つずつ）。関係のまとめの名前はこれ以外を受け付けない。

    呼び方（「パパ、いちろう、…」）を分けずに 1 つの名前として使っていたので、正しい「パパ」を家族に無いと弾き、
    一晩 10 回の枠のうち 6 回を見送った（2026-10-08 実機 04:25）。分け方は `core/speaker_claim.aliases_of` にそろえる。
    """
    from ..core.speaker_claim import aliases_of

    out: list[str] = []
    for m in _family_members(agent):
        for v in aliases_of(m):
            if v not in out:
                out.append(v)
    return tuple(out)


def family_call_names_of(agent) -> tuple[str, ...]:
    """依頼文に並べる家族の名前。1 人 1 つ（呼び方の先頭・`call_name_of`）。"""
    from ..core.speaker_claim import call_name_of

    out: list[str] = []
    for m in _family_members(agent):
        v = call_name_of(m)
        if v and v not in out:
            out.append(v)
    return tuple(out)


async def fold_since_last_rest(
    agent, *, max_items: int = DEFAULT_MAX_ITEMS, max_batches: int = DEFAULT_MAX_BATCHES
) -> FoldResult:
    """まだ畳まれていない出来事を畳む（層 1 の①）。書けたぶんだけ畳み、通らなければ持ち越す。

    1 晩に頼む回数は `max_batches` まで（記-l）。初回は 2,677 件・69 回・14 分かかった。超えた
    分は古い順で次の晩へ（材料は「前回の内省より後」でなく「まだ畳まれていない」で選ぶ）。
    """
    started = time.monotonic()
    now = datetime.now(timezone.utc)
    # 聞こえた話は、about が見直す期間を過ぎてから畳む（畳むと隠れ、Jev が落ちた晩や上限で漏れた分を読み直せなくなる）。
    wait = timedelta(days=float(getattr(MemoryConfig(), "about_lookback_days", 0.0)))
    others = tuple(d for d in FOLD_DIRECTIONS if d != HEARD_DIRECTION)
    rows = list(agent._oif.fold_materials(others, before=now))
    if HEARD_DIRECTION in FOLD_DIRECTIONS:
        rows += list(agent._oif.fold_materials((HEARD_DIRECTION,), before=now - wait))
        rows.sort(key=lambda r: r.timestamp.timestamp() if r.timestamp else 0.0)
    raw_min = getattr(getattr(agent.config, "memory", None), "distill_min_a0", 0.0)
    min_a0 = float(raw_min) if isinstance(raw_min, (int, float)) else 0.0
    all_batches = split_batches(rows, max_items=max_items, min_a0=min_a0)
    batches = all_batches[: max(0, int(max_batches))]
    deferred = len(all_batches) - len(batches)
    # 話した人は家族の言葉の行だけ引く（夜のまとめが推し量って、ほかの人の欄に書かないため・12/06 本人の決定ア）。
    spoken = [r.obs_id for b in batches for r in b.rows if _spoken(r)]
    speakers: dict = {}
    if spoken:
        try:
            speakers = await asyncio.to_thread(agent._oif.actors, spoken)
        except Exception:  # noqa: BLE001
            # 読めなければ、家族の言葉はどれも話した人が分からないとして書く（その晩のまとめは止めない）。
            logger.warning(
                "rest 畳み込み：話した人を読めなかった（%d 件・分からないとして頼む）",
                len(spoken),
                exc_info=True,
            )
    for b in batches:
        b.speakers = {r.obs_id: speakers[r.obs_id] for r in b.rows if r.obs_id in speakers}
    names = family_names_of(agent)
    written = folded = skipped = left_out = retried = 0
    records: list[Written] = []
    for batch in batches:
        summaries = await ask_summaries(
            agent.backend, batch, family_names=family_call_names_of(agent)
        )
        reason = "返りを読めなかった" if summaries is None else check(summaries, family_names=names)
        # 検査に通らなければ、理由を添えてその場で 1 度だけ頼み直す（記-aj）。見送ると次の晩も同じ量を頼むだけになる。
        # 返りを読めなかったとき（LLM が落ちた・JSON でない）は頼み直さない。落ちた LLM へすぐ頼み直しても通りにくく、
        # 理由として添えられることも無い。
        if summaries is not None and reason:
            first = reason
            retried += 1
            logger.info(
                "rest 畳み込み：検査に通らず頼み直す（%s・%d 件）", batch.day, len(batch.rows)
            )
            summaries = await ask_summaries(
                agent.backend,
                batch,
                family_names=family_call_names_of(agent),
                retry_reason=reason,
            )
            second = (
                "頼み直した返りを読めなかった"
                if summaries is None
                else check(summaries, family_names=names)
            )
            reason = f"{first} → 頼み直しても {second}" if second else None
        if reason:
            logger.warning(
                "rest 畳み込みを見送った（%s・%d 件）：%s",
                batch.day,
                len(batch.rows),
                tag_quoted(reason),
            )
            skipped += 1
            continue
        assert summaries is not None
        episode_id = await _write_episode(agent, batch, summaries.episode)
        # 書けなかった：畳まずに次の晩へ回す（畳むと、まとめの無いままその日が隠れる）
        if not episode_id:
            logger.warning(
                "rest 畳み込みを見送った（%s・%d 件）：まとめを保存できなかった",
                batch.day,
                len(batch.rows),
            )
            skipped += 1
            continue
        written += 1
        records.append(Written(episode_id, "記憶", summaries.episode))
        for name, text in summaries.persons.items():
            pid = await _write_person_summary(agent, batch, name, text)
            if pid:
                written += 1
                records.append(Written(pid, "人物", f"{name}：{text}"))
        # 材料を自己エピソードで畳む（`畳み込み`＝畳まれた側は誤りではない）。繰り返し（a0 が下限未満・
        # 依頼に載せなかったもの）も同じ要約で畳む——元は残り可逆。
        for r in list(batch.rows) + list(batch.dropped):
            if agent._oif.supersede(r.obs_id, episode_id, kind=KIND_FOLD):
                folded += 1
        left_out += len(batch.dropped)
    result = FoldResult(
        materials=len(rows),
        batches=len(batches),
        written=written,
        folded=folded,
        skipped=skipped,
        records=tuple(records),
        deferred=deferred,
        left_out=left_out,
        retried=retried,
    )
    measure.record(
        "層1",
        材料=result.materials,
        回=result.batches,
        書いた=result.written,
        畳んだ=result.folded,
        見送り=result.skipped,
        持ち越し=result.deferred,
        外した=result.left_out,
        頼み直し=result.retried,
        秒=f"{time.monotonic() - started:.1f}",
    )
    logger.info(
        "rest 畳み込み：材料 %d・%d 回・書いた %d・畳んだ %d・見送り %d・頼み直し %d",
        result.materials,
        result.batches,
        result.written,
        result.folded,
        result.skipped,
        result.retried,
    )
    return result


def _day_end(day: str) -> "datetime | None":
    """その日の終わり（日づけを MI が持つ・`OIF.write` の `override_date` に効く）。

    日付が読めなければ時刻なしで返し、`OIF.write` がいまの時刻で書く（記-ab）。代わりの時刻を作ると、
    UTC のいまはローカルの 0〜9 時に前の日の日付に取られた。
    """
    try:
        return datetime.strptime(day, "%Y-%m-%d").replace(hour=23, minute=59, tzinfo=timezone.utc)
    except ValueError:
        return None


async def _pad_for(agent, text: str):
    """要約文の感情を評価器で測る。測れなければ None（未測定・050）。"""
    try:
        pad, arousal, _label = await agent._evaluator.emotion_for_turn(text, 0.3)
        return pad, arousal
    except Exception:  # noqa: BLE001
        return None, None


async def _write_episode(agent, batch: Batch, episode: str) -> str:
    pad, arousal = await _pad_for(agent, episode)
    mi = MI(
        id="", content=episode[:EPISODE_MAX_CHARS], timestamp=_day_end(batch.day), direction="記憶"
    )
    if pad is not None:
        mi.pad = pad
    kw = dict(agent._observation_perspective())
    kw["participants"] = _participants(agent, batch)
    # すぐに実体化する（`now=True`）。畳む先の id が観測に無いまま関係だけ先に書かないため。
    # 書けなければ次の晩に畳み直すので、背景のやり直しには預けない。
    return await agent._oif.write(mi, now=True, arousal=arousal, retry_later=False, **kw)


async def _write_person_summary(agent, batch: Batch, name: str, text: str) -> str:
    """書けたら記録の id、書かなければ空文字。"""
    pid = agent._pmm.find_person_id_by_name(name)
    if not pid:
        logger.warning("rest 関係のまとめ：「%s」の人物 id が無いので書かない", tag(name))
        return ""
    pad, arousal = await _pad_for(agent, text)
    mi = MI(id="", content=text[:PERSON_MAX_CHARS], timestamp=_day_end(batch.day), direction="人物")
    if pad is not None:
        mi.pad = pad
    kw = dict(agent._observation_perspective())
    # その人の面に立てる：居合わせた人としてその人だけを渡す（`present` の面）。
    kw["participants"] = [pid]
    return str(await agent._oif.write(mi, now=True, arousal=arousal, **kw) or "")


def _participants(agent, batch: Batch) -> list[str]:
    """その日に出てきた家族の id（自己エピソードの `present` の面）。名前は本文から拾う。"""
    ids: list[str] = []
    for name in family_names_of(agent):
        if any(name in (r.content or "") for r in batch.rows):
            pid = agent._pmm.find_person_id_by_name(name)
            if pid and pid not in ids:
                ids.append(pid)
    return ids
