"""作業記憶 W：反復ごとに組み、反復ごとに捨てる（環-e-に・に-5-に-2）。

`_iterate` と `_act_on_decision` は**殻**である——`_dispatch_main_llm`・`_finish`・`_speak`・
`_write_version` などを **10個と8個**呼び返す（ここへ移す前は 11個と9個）。別 file へ出せば
`InformationProcessing` への逆参照が要り、に-4 で断った「核が殻を呼び返す」形が戻る。
**殻は `event_loop.py` に残す。**

ここに集めたのは、W をめぐる**何も呼び返さない**ぶん（移す前の `event_loop.py` で 174 行）
である（Functional core / Imperative shell）。W の索引（12桁 → 完全な id）を組み、W から引く。

**class を作らずモジュール関数にする**（`loop/generator.py` と同じ形）。W は反復ごとに
作り直すもので、長生きの持ち主に抱えさせると寿命が混ざる（に-2「ニ．反復の寿命は束に
しない。引数と返り値で渡す」）。**求めは引数で受け取り、保持しない。**
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from dataclasses import replace as _replace
from datetime import datetime

from ..core import (
    cl_requests,
    dates_from_now,
    fact_replace,
    final_version,
    measure,
    recall_kind,
    schedule_now,
)
from . import schedule_watch
from ..core.completion_kind import NOT_OPENED, is_spent
from ..io.oif import Cue, Recalled, View
from ..person_memory_manager import AGENT_SELF_ID
from ..store import clock
from ..store.relations import KIND_COOCCURRENCE, cooccurring_members
from .request import Lookup, Request

logger = logging.getLogger(__name__)


#: Jev へ送る版の文で、本文を外した結果の書き方（出-bw）。全文は W の最上部 [いま道具から返った] にある。
_BODY_ELSEWHERE = "の結果が届いた（中身は [いま道具から返った]）"


#: 答えのあとまで待たせた言葉に添える文（環-aw 第 1 段 項目 9・2026-11-10 本人の承認）。`{n}` は届いてからの秒数。
WAITED_NOTE = "この言葉は {n} 秒前、前の求めに答えているあいだに届き、答えのあとまで待たせた。"
#: 届いたときに鳴っていたタイマーかアラームの音が、もう鳴り終わっている（項目 9）。
RING_OVER = "届いたときに鳴っていたタイマーかアラームの音は、もう鳴り終わっている。"
#: 添えた言葉の行に付ける形（項目 9）。
RING_OVER_TAIL = "（届いたときに鳴っていたタイマーかアラームの音は、もう鳴り終わっている）"


def lookup_lines(
    req: Request,
    *,
    omit: "frozenset[int]" = frozenset(),
    aborted: bool = False,
    with_main: bool = True,
    now: "float | None" = None,
    keep: "Callable[[Lookup], bool] | None" = None,
) -> "list[str]":
    """調べものごとの行（版の文と、最終版の経緯が使う・記-t）。結果はここでは切らない。

    `with_main=False` は主LLM の行（「考えて答えた」）を外す。最終版は答えそのものを持つので要らない。

    `now`（`time.time()`）を渡すと、届いた結果の行に「（3 分前に投げた）」を添える（出-ds）。渡すのは LLM に渡す文
    （W のいまの求めの版、Jev の [いま湧いたこと]、発話前の検査）だけで、O に書く版と最終版の経緯には渡さない。
    距離を O に残すと、あとで思い出したとき、いまからの距離に読めてしまう。
    `now` が無いときは、道具の返りが持つ距離（記憶の道具が W の行の形で付けた「（10 分前）」）も `strip_ago` で外す。
    外すのは W の行の頭の形だけなので、ネットの検索などの返りにある同じ言葉（「地震速報（2 時間前）」）は残る。

    `keep` を渡すと、それが真の器だけを並べる（発話前の検査が、答えの根拠になる結果だけを見る・知-bn）。
    """
    parts: list[str] = []
    for lk in sorted(req.lookups, key=lambda x: x.index):
        if lk.action == "主LLM" and not with_main:
            continue
        if keep is not None and not keep(lk):
            continue  # 発話前の検査は、答えの根拠になる結果だけを見る（知-bn）
        if lk.action == "主LLM":
            # 主LLM には探す語が無く、**返りの中身も版には載せない**（`see` と同じで、
            # 中身は `_finish` の「自分が答えた」が持つ）。求めの状態としては
            # 「何番が返ったか」だけあればよい。
            if aborted:
                parts.append(f"{lk.index}番：考えるのを打ち切った")
            elif lk.in_flight:
                parts.append(f"{lk.index}番：考えている")
            else:
                parts.append(f"{lk.index}番：考えて答えた")
            continue
        if lk.in_flight:
            verb = "を打ち切った" if aborted else "を起動中"
            parts.append(f"{lk.index}番：{lk.action}「{lk.query}」{verb}")
        elif lk.failed:
            # 結果ではない。生のエラー文は載せない（対処できる情報ではない・出-o）。
            parts.append(f"{lk.index}番：{lk.action}「{lk.query}」は道具が使えず失敗した")
        elif is_spent(lk.result):
            # 使い切って投げなかった（出-dh）。器は完了の行き先なので残るが、調べていないので「届いた」と書かない
            # （書くと、話す前の検査や主LLM が調べた結果の 1 件として読む）。
            parts.append(f"{lk.index}番：{lk.action}「{lk.query}」は使い切ったので投げなかった")
        elif NOT_OPENED in (lk.result or ""):
            # 話者ゲートで開かなかった（出-eo 第 32 段）。見ていないので「届いた」と書かない。
            parts.append(f"{lk.index}番：{lk.action}「{lk.query}」は{NOT_OPENED}")
        else:
            sent = f"（{clock.ago(now - lk.sent_at)}に投げた）" if now is not None else ""
            if lk.index in omit:
                parts.append(f"{lk.index}番：{lk.action}「{lk.query}」{sent}{_BODY_ELSEWHERE}")
            else:
                body = lk.result if now is not None else strip_ago(str(lk.result))
                parts.append(f"{lk.index}番：{lk.action}「{lk.query}」{sent}の結果が届いた：{body}")
    return parts


def version_text(
    req: Request,
    *,
    omit: "frozenset[int]" = frozenset(),
    aborted: bool = False,
    now: "float | None" = None,
) -> str:
    """いまの求めの状態を、1つの版の文として組み立てる（O に書く版と、Jev へ送る版の写しの両方が使う）。

    求めは1本の版チェーンとして進み、各版が状態を表す。**どの版にも求めそのものを
    入れる**（前の版は畳まれて想起の候補から外れるので、辿る道が残らない）。

    並行する調査は通し番号で列挙し、鎖は分岐させない。状態は「求め」の状態であって
    個々の調査の状態ではないので、3件飛んでいても求めの状態はひとつである。

    結果はここでは切らない。切るなら書き込みの上限で切る。ここで切ると、どこで短く
    なったのかが追えなくなる。

    `omit`：本文を外す返り（index）。Jev へ送る文だけが使う（出-bw）。同じ反復で返った結果は W の最上部に全文で
    載るので、版の文からは「何を調べて届いたか」だけを残す。O に書く版は何も外さない。

    `now`：LLM に渡す文だけが渡す（`lookup_lines`・出-ds）。O に書く版は渡さない。
    """
    parts = lookup_lines(req, omit=omit, aborted=aborted, now=now)
    head = f"「{req.request_text}」と聞かれた"
    if not parts:
        return head + ("（打ち切った）" if aborted else "")
    return f"「{req.request_text}」と聞かれ、" + "／".join(parts)


def open_ids(req: Request) -> list[str]:
    """この求めの open な記録（活性に下限を課して W へ浮かせる対象）。

    発話の記録（求めの親）と、**いま生きている版**である。版チェーンでは生きている版は
    常に1つなので、飛行中の意図を別に数える必要はない。トリガ O を求めが閉じるまで open
    扱いにするのは、完了で起きた反復では手がかりが**届いた結果の本文**に変わり、元の人の
    問いとは語彙が重なるとは限らないためである。完了プロファイルは関連を厳しく要求する
    （w_r=1.5）ので、下限が無いと「何のために調べていたか」が W から落ちる。
    """
    ids = [req.request_id] if req.request_id else []
    if req.live_version_id and req.live_version_id not in ids:
        ids.append(req.live_version_id)
    # **この求めで見たもの**（見た印）も浮かせる（2026-09-12 実機で露見）。`see` の帰りは
    # 版に載せない（同じ出来事が2件になって枠を食う）ので、中身は見た印だけが持つ。
    # 似ている順の採点に任せると「何が見えますか？」に `見えたもの：table…` が載らず、
    # 主LLM は見たらしいが何が見えたか書いていない版を渡されて、もう一度 `see` を出した。
    # 新しい欄は作らない——役割は `turn_records` に控えてある。前のやりとりのぶんは
    # `exchange_start` より前なので入らない。
    for obs_id, role in req.turn_records[req.exchange_start :]:
        if role == "見た" and obs_id and obs_id not in ids:
            ids.append(obs_id)
    return ids


def compose(
    oif,
    memories: "list[Recalled]",
    req: Request,
    *,
    exclude: "set[str] | None" = None,
    basis: str = "",
) -> "tuple[str, dict[str, str]]":
    """W を組み、**(W の文字列, 12桁 → 完全な id の対応表) を返す**。

    正本 [D-想起起動] は「O に乗った後は共通の流れ（O → 根づき → W 構築〔5軸採点〕→
    調停）で1本」と定める。以前は想起で拾った記録だけが採点を通り、ループ自身が O へ
    書いた記録（意図 O・完了 O）は採点を通らず手組みの文字列として連結されていた。
    そのため記録が W に載るかどうかが「畳むか畳まないか」で決まり、優先度の計算が
    どこにも効いていなかった。手組みをやめ、中身は候補集合の一員として入る。

    **1件の途中では切らない。** 枠（`workspace_max_chars`）を超えたら適合度の低い件から
    丸ごと落とす。切ると調べた結果の枕だけが残って中身が消える（実機で
    `「目の前を見る」を see で調べた結果が届いた：` だけが W に載った）。

    **対応表は W から導かれる**ので一緒に返す。別々に取れば片方だけ古くなる。フルLLM の
    申告を突き合わせるのに使い、前方一致で当てずっぽうに引くと、写し間違いが黙って別の
    記憶へ適用されてしまう。

    `basis`＝**この想起の引き方**（出-ah・2026-09-21）。面・件数・時期・直近の広さを 1 行で添える。
    引き方が見えないと、主LLM は「足りない」ことに気づけず、引き直す道具（`recall_as` ほか）を
    使うきっかけを持てない。空なら何も足さない。
    """
    from ..config import MemoryConfig

    memories = _fit_in(memories)
    shown = _shown(memories, req, exclude)

    id_map = {r.mi.obs_id.replace("-", "")[:12]: r.mi.obs_id for r in memories if r.mi.obs_id}
    added = ""
    ring_over = not getattr(req, "ringing_now", False)
    if getattr(req, "added", None):
        # 調べているあいだに言い足されたこと（出-au 段 3）。この求めの答えに含める。届いたときに鳴っていた音が鳴り終わって
        # いれば、その行に添える（環-aw 第 1 段 項目 9）。
        rang: "set[int]" = getattr(req, "added_rang", set())
        added = "調べているあいだに相手が言い足したこと（この答えに含める）：\n" + "\n".join(
            f"- 「{text}」" + (RING_OVER_TAIL if ring_over and i in rang else "")
            for i, (_, text) in enumerate(req.added)
        )
    if getattr(req, "waited", ""):
        # 答えのあとまで待たせた言葉（環-aw 第 1 段 項目 9）。待たせたことと、そのあいだに鳴り終わった音を伝える。
        waited = req.waited + (RING_OVER if ring_over and getattr(req, "rang", False) else "")
        added = waited + ("\n\n" + added if added else "")
    if getattr(req, "draft", ""):
        # 言い足されたことで考え直す（出-au 段 5-1）。下書きは声にしていない。
        added = (added + "\n\n" if added else "") + (
            "考えかけていた返事（まだ声にしていない。言い足されたことを踏まえて書き直す）：\n"
            f"「{req.draft}」"
        )
    if getattr(req, "after_call", ""):
        added = req.after_call + ("\n\n" + added if added else "")
    heard = ""
    if req.heard_while_silent:
        # 黙っていたあいだに届いたもの（情-h）。想起を経ず、この枠で確実に全部（字数上限つき）。
        from ..core.silence_hold import render

        ats = [h.at for h in req.heard_while_silent]
        heard = render(
            list(req.heard_while_silent),
            since=min(ats),
            until=max(ats),
            max_chars=MemoryConfig().silent_heard_max_chars,
        )
    # **誰の記録かを添える。** `actor` の面（`situated_memories`）が「誰がやったか」を
    # 持っており、`direction` も `やりとり` の役割もその代わりにはならない。面が立って
    # いない記録は入らないので、その行は主体を言わない（名前を捏造しない）。
    #
    # **渡された記録を書き換えない。** 主体は印字のためのもので、呼び手が持つ記録
    # （共起・申告が使う）に足す理由がない。写しに載せる。
    names: "dict[str, str]" = {}
    with contextlib.suppress(Exception):
        names = oif.actors([r.mi.obs_id for r in memories])
    # **誰が言ったかは役割が持つ。** 話者が解決できないと `actor` の面は規則 048 で
    # `__self__` に寄り、相手の言葉が「パジュが言った」になる。`起点` と `添え`（出-au 段 3）は相手である。
    # いまの求めの分はまだ関係に無いので `turn_records` から、閉じた分は関係から。
    roles: "dict[str, str]" = {i: r for i, r in req.turn_records if i}
    with contextlib.suppress(Exception):
        roles = {**oif.roles([r.mi.obs_id for r in memories]), **roles}
    for r in memories:
        if (
            roles.get(r.mi.obs_id) in ("起点", "添え")
            and names.get(r.mi.obs_id, AGENT_SELF_ID) == AGENT_SELF_ID
        ):
            names[r.mi.obs_id] = "相手"
    names = named(names, me_of(oif))
    basis_line = f"[この想起：{basis}]" if basis else ""
    # 想起した記憶には見出しを付ける。直近のやりとりの枠（文脈）と分ける（出-ay 段 4-4b：文脈は直前のやりとりで、
    # 思い出したことではない）。
    remembered = _lines(
        shown,
        names,
        about=about_names(oif, shown),
        now=clock.now_utc(),
        replaced=replaced_facts(oif, shown),
    )
    if remembered.strip():
        remembered = "[思い出したこと]\n" + remembered
    text = "\n\n".join(p for p in [added, heard, basis_line, remembered] if p and p.strip())
    return text, id_map


def _fit_in(memories: "list[Recalled]") -> "list[Recalled]":
    """適合度の高い順に、枠（`workspace_max_chars`）へ入るぶんだけ採る。"""
    from ..config import MemoryConfig

    budget = MemoryConfig().workspace_max_chars

    # 適合度の高い順に、枠へ入るぶんだけ採る。落ちたものは薄れた＝忘れたのであって、
    # 抜けを検出する仕組みは置かない（W は速く薄れる・改めて調べるのが自然な振る舞い）。
    ranked = sorted(memories, key=lambda r: r.fit, reverse=True)
    kept: "list[Recalled]" = []
    used = 0
    for r in ranked:
        size = len(r.mi.content)
        if kept and used + size > budget:
            continue
        kept.append(r)
        used += size
    dropped = len(memories) - len(kept)
    if dropped:
        # 何件落ちたかを残す。枠に収まったのか溢れたのかが分からないと、枠の値を
        # 決められない。記憶の内容は出さない。
        logger.info(
            "event-loop W に入らなかった記録＝%d件（枠 %d 字・載せた %d 件）",
            dropped,
            budget,
            len(kept),
        )
    # 想起が返した順（適合度の降順）を保つ。並べ替えた結果をそのまま渡す。
    return kept


def _shown(
    memories: "list[Recalled]", req: Request, exclude: "set[str] | None"
) -> "list[Recalled]":
    """思い出したことの列に載せる記録（適合度の降順）。"""
    # 直近のやりとりの枠に載った記録は、過去の列には出さない（同じ話が二重に載る）。
    # 対応表には残す——申告は直近の行の id でも来る。黙っていたあいだの列挙に載せたものも同じ（情-h）。
    heard_ids = {h.obs_id for h in req.heard_while_silent if getattr(h, "obs_id", "")}
    heard_ids |= {obs_id for obs_id, _ in getattr(req, "added", []) if obs_id}
    return [
        r
        for r in memories
        if not (exclude and r.mi.obs_id in exclude)
        and r.mi.obs_id not in heard_ids
        and not _final_of_recent(r, exclude)
    ]


def _final_of_recent(r: "Recalled", exclude: "set[str] | None") -> bool:
    """直近の枠に起点が載ったやりとりの最終版か（記-t）。載せると、同じ会話が直近の枠と思い出したことの列に 2 回並ぶ。"""
    if not exclude or not r.mi.parent_id:
        return False
    return (
        r.mi.parent_id in exclude and r.mi.direction == final_version.DIRECTION
    )  # 向きで見分ける（記-u 段 1）


#: 帰りの反復で**想起を回さない**道具（出-x・2026-09-18）。掛けた・確かめて・止めた、の返りは
#: 過去の記録を要さず、想起の列（同じ道具の過去の帰り 5〜6 件）が並ぶと調停はそれを「いまの頼み」
#: として読み、確かめてを返した帰りに掛け直した（実機 14:50・15:28・15:42。実験は `根拠台帳` §35）。
#: 検索・見る・思い出すの帰りは従来どおり想起を回す。
RETURN_WITHOUT_RECALL = frozenset(
    {
        "set_timer",
        "start_stopwatch",
        "cancel_timer",
        "pause_timer",
        "resume_timer",
        "set_alarm",
        "cancel_alarm",
        "stop_stopwatch",
        "set_destination",
        "print_document",
        # 天気（知-bx）。前に話した天気（別の日のこともある）を新しい予報の横に並べない。
        "get_weather",
        # サッカーの試合（知-by）。前に話した別の日の結果を、新しい結果の横に並べない。
        "get_football",
        # ニュースの見出し（知-ca）。前に見た古い見出しを、新しい見出しの横に並べない。
        "get_news",
        # cl に頼む（環-bj）。前に頼んだ別の答えを、新しい答えの横に並べない。
        "ask_cl",
        "confirm",
        "decline",
    }
)


def returned_actions(req: Request) -> frozenset[str]:
    """この反復で道具から返った action の集合（`Request.just_returned` の索引を引く）。"""
    idx = set(getattr(req, "just_returned", ()) or ())
    return frozenset(lk.action for lk in req.lookups if lk.index in idx and lk.result is not None)


def returned_lookups(req: Request) -> "tuple[tuple[str, bool, str], ...]":
    """この反復で道具から返ったもの（名前・失敗の印・結果の文・返った順）。完了を機械で分けるのに使う（出-ay 段 4-2）。"""
    idx = set(getattr(req, "just_returned", ()) or ())
    return tuple(
        (lk.action, bool(lk.failed), str(lk.result))
        for lk in sorted(req.lookups, key=lambda lk: lk.index)
        if lk.index in idx and lk.result is not None
    )


def just_returned(req: Request, *, idx: "frozenset[int] | None" = None) -> str:
    """W の最上部：**この反復で道具から返ったもの**（出-x・2026-09-18）。

    道具の返りは版（過去の列の全文）に載るだけで、調停は「記憶」として読み、いま届いた返りとして
    扱わなかった——`set_timer` が「確かめて」を返したのに聞き返さず掛け直した（実機 14:50）。
    実験（`scripts/experiment_arbiter_confirm.py`・出-au 段 5-7d で撤去・履歴にある・8 回ずつ）：最上部に 1 行載せると 8/8 で
    light の確認文、先導文の差し替えだけでは 6/8。載せるのは取込がこの反復で受けた分だけ。
    """
    if idx is None:
        idx = frozenset(getattr(req, "just_returned", ()) or ())
    if not idx:
        return ""
    lines = ["[いま道具から返った]"]
    for lk in sorted(req.lookups, key=lambda x: x.index):
        if lk.index in idx and lk.result is not None:
            note = cl_requests.note_for(str(lk.result)) if lk.action == "ask_cl" else ""
            lines.append(f"- {lk.action}「{lk.query}」→ {str(lk.result)}{note}")
    return "\n".join(lines) if len(lines) > 1 else ""


def recent_chains(oif, n: int, *, before: "datetime | None" = None) -> "list[tuple[str, list]]":
    """直近 n 往復の起点と、各起点から継起をさかのぼった鎖（新しい順）。引くのは 1 度。`before` があれば、その時刻より前に
    始まった往復だけで、読めなければ呼び手へ伝える（窓の前のやりとり・2026-12-19、記-ar）。"""
    quiet = (Exception,) if before is None else ()
    if n <= 0:
        return []
    origins: list[str] = []
    with contextlib.suppress(*quiet):
        cut = (
            {} if before is None else {"before": before}
        )  # 区切りがあるときだけ渡す（口の古い偽物は n だけを取る）
        origins = list(oif.latest_origins(n, **cut))
    out: "list[tuple[str, list]]" = []
    for origin in origins:
        chain: list = []
        with contextlib.suppress(*quiet):
            chain = list(oif.exchanges(origin))
        out.append((origin, chain))
    return out


#: 窓の前のやりとりの見出し（記-ar）。
BEFORE_WINDOW_HEADING = (
    "[窓の前のやりとり（窓の会話が始まる前・人との言葉だけ・古い順。時刻は話したとき）]"
)
#: 窓の前を探す起点の数。見回りなど、言葉の無い起点も並ぶので、往復数より多く見る（本番 7 日で、30 分に最大 17 件）。
_BEFORE_ORIGINS = 20


def before_window(
    oif, opened_at: datetime, n: int, max_age_sec: int, skip: "set[str]"
) -> "tuple[str, frozenset[str]]":
    """窓が開く前の、人の言葉にパジュが答えたやりとり n 往復ぶんの文と、行の id（記-ar）。

    口でも人でも分けない。あいだの、答えなかった言葉とパジュから話しかけた声も載せるが、往復には数えない。`skip` はいまの
    窓の会話の記録。
    """
    chains: "list[tuple[str, list]]" = []
    turns = 0
    for origin, chain in recent_chains(oif, _BEFORE_ORIGINS, before=opened_at):
        if origin in skip:
            continue
        # 前のやりとりへはさかのぼらない。答えは、窓が開いたあとに言い終えたもの（別の口への答え）も載せる
        rows = [r for r in chain if r.depth == 0 and r.obs_id not in skip]
        chains.append((origin, rows))
        roles = {r.role for r in rows if not _happened(r)}
        turns += "起点" in roles and bool(roles & {"答え", "つなぎ"})
        if turns >= n:
            break
    rows, text, _ids = render_recent(
        oif,
        chains,
        len(chains),
        max_age_sec=max_age_sec,
        now=opened_at,
        ago=False,  # 窓のあいだ使い回す文なので、「何分前」は書かない
        heading=BEFORE_WINDOW_HEADING,
        happened=False,
    )
    return text, frozenset(r.obs_id for r in rows if not _happened(r))


def render_recent(
    oif,
    chains: "list[tuple[str, list]]",
    n: int,
    *,
    max_age_sec: int = 0,
    now: "datetime | None" = None,
    talk: bool = True,
    ago: bool = True,
    heading: str = "",
    happened: bool = True,
) -> "tuple[list, str, dict[str, str]]":
    """直近の枠を文にする。窓 n は新しい側から n 往復（鎖ごと）。

    `talk` が偽なら [直近のやりとり] を出さず、[そのあいだに起きたこと] だけを文にする（窓の会話が代わりに載るとき・
    環-ar 段 B）。行と対応表はどちらでも同じ。

    `ago` が偽なら、いまからの距離（「何分前」）を書かない（窓の前のやりとり・記-ar）。`heading` があれば、やりとりの見出しを
    それにする。`happened` が偽なら [そのあいだに起きたこと] を出さない。

    `max_age_sec`（0 で無し）より古い行は、起点でも鎖でさかのぼった行でも載せない（出-ae(2)）。
    往復数だけで切ると再起動をまたいで前の相手の名前が最上部に居続ける。外した行は直近の
    `exclude` から外れるので、点が付けば過去の記憶の列に出る。
    """
    if n <= 0:
        return [], "", {}
    seen: set[str] = set()
    rows: list = []
    for _origin, chain in chains[:n]:
        for r in chain:
            if r.obs_id and r.obs_id not in seen:
                seen.add(r.obs_id)
                rows.append(r)
    now = now or clock.now_utc()
    if max_age_sec > 0 and rows:
        floor = now.timestamp() - max_age_sec
        kept = [r for r in rows if r.when and r.when.timestamp() >= floor]
        if len(kept) < len(rows):
            logger.info("直近: %d 秒より古い %d 行を外した", max_age_sec, len(rows) - len(kept))
        rows = kept
    if not rows:
        return [], "", {}
    rows.sort(key=lambda r: r.when.timestamp() if r.when else 0.0)
    # 主体と、自分の発話の**相手**（出-ak・2026-09-23）。相手が落ちていると、子どもへの
    # 常体が大人との会話の W に並び、口調を引っぱる（実機 17:25・実測 0/12 が 11/12 に）。
    names: "dict[str, str]" = {}
    to: "dict[str, list[str]]" = {}
    with contextlib.suppress(Exception):
        voices = oif.voices([r.obs_id for r in rows])
        names = {k: v[0] for k, v in voices.items()}
        to = {k: v[1] for k, v in voices.items()}
    id_map = {r.obs_id.replace("-", "")[:12]: r.obs_id for r in rows}
    # **やりとりは人との言葉だけ**（出-ar・2026-09-24）。機器（タイマー・メモ・入室）は
    # 起きたこと、情動は湧いたことで、どちらもやりとりではない。起点を数えると
    # 発話 309・情動 175・機器 130 で、人以外が半分を占めていた——実機 15:49 の枠は
    # `[タイマー]` の 1 行だけで、人とのやりとりが 1 行も無いのに「直近のやりとり」だった。
    me = me_of(oif)  # パジュ自身を書く名前（記-x）。行ごとに引かない
    lines: list[str] = []
    happenings: list[str] = []
    for r in rows:
        sid = r.obs_id.replace("-", "")[:12]
        # 時刻のあとに、いまからの距離を添える（出-ds）。窓の会話の行には付けない（環-ar 段 D の写しを保つ）。
        # 時刻は家の時計で書く（W の書き換えが、いまより後の時刻の行を昨日の行と読む・出-ek）。
        local = r.when.astimezone(clock.local_tz()) if getattr(r.when, "tzinfo", None) else r.when
        at = clock.ts_to_time(local) + (clock.since(r.when, now) if ago else "")
        if r.role in ("答え", "つなぎ"):
            heard = to.get(r.obs_id) or []
            who = f"{me}（{'・'.join(heard)}へ）" if heard else me
        elif _happened(r):
            # 札（`[タイマー]`・`[内的な促し:…]`）は本文の先頭にあるので、誰かは書かない。
            happenings.append(f"- {at} id:{sid} {r.content}")
            continue
        else:
            who = names.get(r.obs_id) or "相手"
            who = (
                "相手" if who == AGENT_SELF_ID else who
            )  # 話者が分からない人の言葉（主体は印で見る・記-x）
        lines.append(f"- {at} id:{sid} {who}：{r.content}")
    blocks: list[str] = []
    if lines and talk:
        blocks.append(
            "\n".join(
                [heading or f"[直近のやりとり（人との言葉だけ・古い順・最新 {n} 往復）]", *lines]
            )
        )
    if happenings and happened:
        blocks.append("\n".join(["[そのあいだに起きたこと]", *happenings]))
    return rows, "\n\n".join(blocks), id_map


def me_of(oif) -> str:
    """W でパジュ自身を書く名前（記-x）。口が呼び名を持たない（テストの偽物）ときは「わたし」。"""
    from ..core.parsing import me_name

    with contextlib.suppress(Exception):
        name = oif.me()
        if isinstance(name, str) and name:
            return name
    return me_name(())


def named(names: "dict[str, str]", me: str) -> "dict[str, str]":
    """主体の印 `AGENT_SELF_ID` を、W に書く名前へ直す（記-x）。相手の判定は、この前に印で済ませる。"""
    return {k: (me if v == AGENT_SELF_ID else v) for k, v in names.items()}


def _happened(r) -> bool:
    """直近の行が [そのあいだに起きたこと]（情動・機器）か。人との言葉と、パジュの答え・つなぎは違う。"""
    return r.role not in ("答え", "つなぎ") and getattr(r, "direction", "発話") in ("情動", "機器")


@dataclass
class Workspace:
    """W——調停と主LLM が受け取る作業状態。**組み方は 1 つ、違うのは窓の幅だけ**（記-h）。

    枠は 3 つ：直近のやりとり（時系列 n 往復＋継起の鎖）→ いまの求めの作業状態（開いている
    版は全文）→ 過去の記憶（想起）。後ろ 2 つは `compose()` が組む。直近は窓の最大幅で
    1 度だけ引き、`render(n)` が狭い側を切り出す。
    """

    oif: object
    memories: "list[Recalled]"
    req: Request
    chains: "list[tuple[str, list]]"
    n_arbiter: int
    n_main: int
    #: 直近の窓の時間の上限（秒・0 で無し・`MemoryConfig.recent_exchanges_max_sec`）。
    max_age_sec: int = 0
    #: この想起の引き方（出-ah）。面・件数・時期・直近の広さを 1 行で W に添える。
    basis: str = ""
    id_map: "dict[str, str]" = field(default_factory=dict)
    # 「いま道具から返った」の枠は**組んだ時点の値を固定**する（`render` は遅延評価で、求めの
    # `just_returned` を組んだ後に空にすると枠が消えた——実機 2026-09-18 15:28）。
    just_returned_text: str = ""
    #: この反復で返った道具（`returned_actions`）。調停は返ってきた道具を候補から外し、先導文を
    #: 道具の返りを受けるものに替える。`_iterate` は W を組んだら `just_returned` を空にするので、
    #: ここに固定する。
    returned_actions: frozenset[str] = frozenset()
    #: この反復で返った道具の中身（`returned_lookups`・出-ay 段 4-2）。組んだ時点の値を固定する。
    returned_lookups: "tuple[tuple[str, bool, str], ...]" = ()
    #: この反復で返った道具の index（出-bw）。Jev へ送る版の文から本文を外すのに使う。組んだ時点の値を固定する。
    returned_idx: "frozenset[int]" = frozenset()
    #: 窓の会話の全部（環-ar 段 B・段 C）。窓の会話の中ならループが入れ、Jev へ送る W では [直近のやりとり] の代わりに載る。
    #: 書き手と主LLM の W（`for_arbiter`・`for_main`）は [直近のやりとり] を外すだけで、窓の会話は文の別の場所に置く（段 C・段 D）。
    #: 行がまだ無ければ空文字（前の窓の話を直近として載せない）。窓の外は None で、いまどおり直近。
    window_talk: "str | None" = None
    #: 窓の会話の行になった記録の id。Jev へ送る W では、これと [そのあいだに起きたこと] の行だけを記憶の列から外す。
    #: 窓が開く前のやりとりや、行にならない記録（いまの求めの版・知らせの答え）は、点が付けば記憶の列に出す（本人の決定ア）。
    window_ids: "frozenset[str]" = frozenset()
    #: 窓の会話の見出しと行（主LLM の system へ 1 つずつ置く・環-ar 段 D）。窓の外・行がまだ無ければ空。
    window_blocks: "tuple[str, ...]" = ()
    #: 窓の前のやりとり（記-ar）に載った記録の id。渡した記録の番号をログに残すのに使う。
    before_ids: "frozenset[str]" = frozenset()
    #: 記憶の申告（Jev が答える・記-r）の母数と照合に使う対応表＝**過去の記憶の列だけ**（出-n 4）。
    #: 直近の枠は無条件に載せたもので、大事／不要を申告させて根づきを動かす意味がない。
    verdict_map: "dict[str, str]" = field(default_factory=dict)
    #: 先読みした家族の予定の本文と日数。W を組むたびに、今日から 7 日の枠にして頭に載せる（`schedule_now.schedule_block`・
    #: 出-eg・12/05 本人の決定ア・12/12 本人の決定）。
    #: 予定の道具が無い家では空。
    schedule_body: "str | None" = None
    schedule_days: int = 7
    #: 日付をいまから見た言い方にする、いまからの日の数の上限（`MemoryConfig.relative_date_max_days`・出-ek）。0 なら書き換えない。
    date_max_days: int = 0

    @classmethod
    def build(
        cls,
        oif,
        memories: "list[Recalled]",
        req: Request,
        *,
        n_arbiter: int,
        n_main: int,
        max_age_sec: int = 0,
        basis: str = "",
    ) -> "Workspace":
        chains = recent_chains(oif, max(n_arbiter, n_main))
        ws = cls(
            oif,
            memories,
            req,
            chains,
            n_arbiter,
            n_main,
            max_age_sec,
            basis,
        )
        ws.returned_idx = frozenset(getattr(req, "just_returned", ()) or ())
        # 最上部＝確認待ち（出-y）と、この反復で道具から返ったもの（出-x）。
        ws.just_returned_text = "\n\n".join(
            p for p in (getattr(req, "confirm_frame", ""), just_returned(req)) if p
        )
        # 対応表は最も広い窓で作る（申告・判定はどちらの窓の id でも来る）。
        _rows, _text, recent_ids = ws._recent(max(n_arbiter, n_main))
        _past, past_ids = compose(
            oif, memories, req, exclude=set(recent_ids.values()), basis=ws.basis
        )
        ws.id_map = {**past_ids, **recent_ids}
        ws.verdict_map = {k: v for k, v in past_ids.items() if v not in set(recent_ids.values())}
        return ws

    def set_window(self, talk) -> None:
        """窓の会話（`WindowTalk`・窓の外は None）を入れる（環-ar 段 B〜D）。

        窓の会話の前には、窓が開く前のやりとりを置く（記-ar）。そこに載らないもっと前のやりとりは記憶の列に出る。その id でも
        記憶の申告を受けられるよう、対応表を窓の見え方で組み直す（直近として外していた id が、記憶の列の id になる）。
        """
        # 窓の会話の行にも、今日の予定の関係と、いまから見た日付を添える（W と別に渡るので・出-eg ⑦・出-ek）。
        # 1 つのいまで、行ごとに 1 度だけ書き換え、窓の会話の文は書き換えた行をつないで作る（`WindowTalk.render` と同じ形）。
        now = _local_now()
        blocks: "tuple[str, ...]" = ()
        if talk is not None:
            # 窓が開く前のやりとりを先に置く（記-ar）。どの AI も、この窓の会話を通して同じ文を読む。
            before = (talk.before + "\n",) if talk.before else ()
            blocks = (*before, *talk.blocks())
            # 同じ行を、思い出したことの列に 2 回並べない。最終版は調べた中身を持つので、列に残す。
            self.before_ids = talk.before_ids
            self.memories = [r for r in self.memories if r.mi.obs_id not in self.before_ids]
        self.window_blocks = tuple(_as_of_now(b, self.date_max_days, now) for b in blocks)
        self.window_talk = "\n".join(self.window_blocks) if talk is not None else None
        self.window_ids = frozenset(talk.ids) if talk is not None else frozenset()
        if talk is None:
            return
        rows, _text, _ids = self._recent(max(self.n_arbiter, self.n_main), talk=False)
        shown = set(self.window_ids) | {r.obs_id for r in rows if _happened(r)}
        _past, past_ids = compose(
            self.oif, self.memories, self.req, exclude=shown, basis=self.basis
        )
        self.id_map = {**self.id_map, **past_ids}
        self.verdict_map = {k: v for k, v in past_ids.items() if v not in shown}

    def _recent(self, n: int, *, talk: bool = True) -> "tuple[list, str, dict[str, str]]":
        return render_recent(
            self.oif,
            self.chains,
            n,
            max_age_sec=self.max_age_sec,
            talk=talk,
        )

    def recent_text(self, n: int) -> str:
        return self._recent(n)[1]

    def recent_for_checker(self) -> str:
        """発話前の検査へ渡す直近。窓の会話の中なら窓の会話の全部と [そのあいだに起きたこと]（環-ar 段 D）。"""
        if self.window_talk is None:
            # W と同じく、日付をいまから見た言い方にする（出-ek・窓の会話の行は `set_window` で書き換え済み）。
            return _as_of_now(self.recent_text(self.n_main), self.date_max_days)
        happened = _as_of_now(self._recent(self.n_main, talk=False)[1], self.date_max_days)
        return "\n\n".join(p for p in (self.window_talk, happened) if p)

    def render(
        self,
        n: int,
        *,
        memories: "list[Recalled] | None" = None,
        window: bool = False,
        with_talk: bool = True,
        log_as: str = "",
    ) -> str:
        # 窓の会話はやりとりの代わりで、[そのあいだに起きたこと]（タイマー・入室など）はいまどおり載せる（環-ar 段 B）。
        # 書き手は窓の会話を文の別の場所に置くので、W には載せない（`with_talk=False`・段 C）。
        talk_instead = window and self.window_talk is not None
        rows, recent, recent_ids = self._recent(n, talk=not talk_instead)
        shown = set(recent_ids.values())
        # 今日の予定の行に、いまとの関係を添え（出-eg ⑦）、日付をいまから見た言い方にする（出-ek）。引き算を書き手に任せない。
        # 窓の会話は `set_window` で書き換え済みなので、もう一度は通さない（2 回通すと、書き換えた言葉を読み直す）。
        now = _local_now()
        recent = _as_of_now(recent, self.date_max_days, now)
        if talk_instead:
            recent = "\n\n".join(p for p in (self.window_talk if with_talk else "", recent) if p)
            # 記憶の列から外すのは、窓の会話の行になった記録と [そのあいだに起きたこと] に載った行だけ（本人の決定ア）。
            shown = set(self.window_ids) | {r.obs_id for r in rows if _happened(r)}
        mems = self._memories_once() if memories is None else memories
        past, _ = compose(self.oif, mems, self.req, exclude=shown, basis=self.basis)
        if log_as:
            # 渡した W の記録の番号だけを残す（記-an 決定 (8)・家で思い出せなかったとき、正解が W に載っていたかを分けるため）。
            # 思い出した列と、直近の枠（窓の会話を含む）に分けて書く。言葉は出さない。
            shown |= self.before_ids
            past_ids = [r.mi.obs_id for r in _shown(_fit_in(mems), self.req, shown) if r.mi.obs_id]
            logger.info(
                "W の記録（%s）：思い出した %d 件 %s｜直近 %d 件 %s",
                log_as, len(past_ids), ",".join(past_ids) or "なし",
                len(shown), ",".join(sorted(shown)) or "なし",
            )  # fmt: skip
        head, today, past = (
            _as_of_now(p, self.date_max_days, now)
            for p in (
                self.just_returned_text,
                # 枠は W を組むいまで作る（想起のあとで日をまたいでも、「明日」の行が今日のまま残らない）。
                schedule_now.schedule_block(self.schedule_body, now, self.schedule_days),
                past,
            )
        )
        if log_as == "主LLM":
            # 発話前の検査に、主LLM が読んだ文のまま渡す（知-ci）。書いているあいだに別の反復が W を組んでも、上書きしない。
            self.req.schedule_block = today
        return "\n\n".join(p for p in (head, today, recent, past) if p and p.strip())

    @property
    def for_arbiter(self) -> str:
        """書き手（軽量LLM）へ渡す W。窓の会話の中なら [直近のやりとり] を外す（窓の会話は別に渡す・環-ar 段 C）。"""
        return self.render(self.n_arbiter, window=True, with_talk=False)

    def sent_to_writer(self) -> str:
        """書き手（軽量LLM）に渡す W（`for_arbiter` と同じ）。渡した記録の番号をログに 1 行残す（記-an 決定 (8)・軽い道で答えた回）。"""
        return self.render(self.n_arbiter, window=True, with_talk=False, log_as="書き手")

    # ── Jev へ送る W（出-bw・2026-10-12・本人の決定）────────────────────────────────
    # 送る前に測って、上限を超えたら一度で削る。重なりは 3 つの道（Jev・主LLM・軽量LLM）とも除く（出-br）。

    def _memories_once(self) -> "list[Recalled]":
        """いまの求めの版を、この反復で返った結果の本文を外した文に置き換えた記憶の列（全文は最上部に 1 回）。"""
        live = self.req.live_version_id
        if not live:
            return list(self.memories)
        short = version_text(self.req, omit=self.returned_idx, now=time.time())
        return [
            _replace(r, mi=_replace(r.mi, content=short)) if r.mi.obs_id == live else r
            for r in self.memories
        ]

    def jev_cue(self) -> str:
        """Jev へ送る [いま湧いたこと]（情動の求めの版の文）。この反復で返った結果の本文を外す。"""
        return version_text(self.req, omit=self.returned_idx, now=time.time())

    def for_jev_arbiter(self, max_chars: int) -> "str | None":
        """調停の Jev へ送る W。`max_chars` を超えたら、記憶を適合度の低い順に、収まるところまで一度に外す。

        外す件数は字数の合計から決める（断られてから 1 件ずつ外して聞き直すのはやめた・出-bm を撤去）。判断の中身
        （いま返った結果）・直近・いまの求めの記録（`open_ids`）は外さない。記憶を全部外しても超えるなら None。

        窓が開いていれば、直近の枠の代わりに窓の会話の全部を載せ（`window_talk`・環-ar 段 B）、これも外さない。
        """
        memories = self._memories_once()
        text = self.render(self.n_arbiter, memories=memories, window=True)
        if len(text) <= max_chars:
            return text
        keep = set(open_ids(self.req))
        droppable = sorted((r for r in memories if r.mi.obs_id not in keep), key=lambda r: r.fit)
        over, freed, drop = len(text) - max_chars, 0, set()
        for r in droppable:
            if freed >= over:
                break
            drop.add(r.mi.obs_id)
            freed += len(r.mi.content)
        while True:
            text = self.render(
                self.n_arbiter,
                memories=[r for r in memories if r.mi.obs_id not in drop],
                window=True,
            )
            if len(text) <= max_chars:
                logger.info(
                    "event-loop Jev へ送る W：記憶を %d 件外した（%d 字）", len(drop), len(text)
                )
                return text
            rest = [r for r in droppable if r.mi.obs_id not in drop]
            if not rest:
                return None
            drop.add(rest[0].mi.obs_id)

    @property
    def for_main(self) -> str:
        """主LLM へ渡す W。窓の会話の中なら [直近のやりとり] を外す（窓の会話は system に別に置く・環-ar 段 D）。"""
        return self.render(self.n_main, window=True, with_talk=False)

    def sent_to_main(self) -> str:
        """主LLM を呼ぶときに渡す W（`for_main` と同じ）。渡した記録の番号をログに 1 行残す（記-an 決定 (8)）。"""
        return self.render(self.n_main, window=True, with_talk=False, log_as="主LLM")


#: 確かさがこれを下回ったら印を付ける（`format_for_context` から引き継いだ値）。
_CONF_LOW = 0.55


def _local_now() -> datetime:
    from ..store import clock

    return clock.now_utc().astimezone(clock.local_tz())


def _as_of_now(text: str, max_days: int, now: "datetime | None" = None) -> str:
    """LLM へ渡す文に、いまとの関係を入れる。今日の予定の行の書き添え（出-eg ⑦）と、日付をいまから見た言い方にして
    もとの日付を文末に添えること（出-ek・12/07 本人の決定ア）。1 つの W は同じ `now` で組む（日をまたいで食い違わない）。
    記憶そのものは書き換えない。"""
    now = now or _local_now()
    return dates_from_now.rewrite(schedule_now.annotate(text, now), now, max_days=max_days)


#: 行の頭の時刻（`- 2026-11-15 09:25` か `- 19:40`）の直後で、` id:` の前に、`ago` を括弧で添えた形（「（10 分前）」）。
#: `clock.ago` か、W の行の形（`_lines`、`render_recent`）を変えたら、ここも変える（テストは本物の作り手で組む）。
#: ふつうの `recall` の行（`MemoryTool._recall`）は `[名前] 2026-11-15 09:25（10 時間前） (0.83) …` の形で、直後は半角の空白。
_AGO_AFTER_LINE_TIME = re.compile(
    r"^(- (?:[0-9]{4}-[0-9]{2}-[0-9]{2} )?[0-9]{2}:[0-9]{2})（[0-9]+ (?:秒|分|時間|日)前）(?= id:)"
    r"|^(\[[^\]\n]*\] [0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2})（[0-9]+ (?:秒|分|時間|日)前）(?= )",
    re.MULTILINE,
)


def strip_ago(text: str) -> str:
    """LLM に渡すときに添えた距離「（N 分前）」を、記憶に書く文から外す（出-ds）。

    記憶の道具の返り（ふつうの `recall`、`recall_recent`、思い出し方を変える道具）は LLM に渡すため距離を持つが、
    同じ文が O に書く版にも入る。
    外すのは行の頭の時刻の直後だけで、記憶の中身や家族の言葉にある同じ形（「地震速報（2 時間前）」）は外さない。
    """
    return _AGO_AFTER_LINE_TIME.sub(r"\1\2", text)


def about_names(oif, memories: "list[Recalled]") -> "dict[str, str]":
    """about の面で思い出した**面**の id → 話題にされた人の名前（記-ae）。名前が引けない面は入らない。

    面で引く（1 つの出来事に、話題にされた人ぶんの about の面が立つ）。パジュ自身の面は ME.md の名前（記-x）。
    """
    about = {r.mi.id: r.mi.person_id for r in memories if r.mi.relation_key == "about"}
    if not about:
        return {}
    names: "dict[str, str]" = {}
    try:
        names = dict(oif.person_names(sorted(set(about.values()) - {AGENT_SELF_ID})))
    except Exception:  # noqa: BLE001
        logger.warning("about の面の名前を引けなかった（札のまま書く）", exc_info=True)
    names[AGENT_SELF_ID] = me_of(oif)
    return {fid: names[pid] for fid, pid in about.items() if pid in names}


def replaced_facts(oif, memories: "list[Recalled]") -> dict:
    """思い出した記録の id → その記録の事実のうち置き換えられたもの（記-ah 段 3）。W を組むときに 1 回だけ読む。

    読めなければ何も添えない（W は組む・警告を 1 行残す）。置き換えの無い記録は入らない。
    """
    ids = list(dict.fromkeys(r.mi.obs_id for r in memories if r.mi.obs_id))
    if not ids or not hasattr(oif, "replacements_of"):
        return {}
    try:
        return dict(oif.replacements_of(ids))
    except Exception:  # noqa: BLE001
        logger.warning("事実の置き換えを読めなかった（期間を添えずに W を組む）", exc_info=True)
        return {}


def _lines(
    memories: "list[Recalled]",
    names: "dict[str, str]",
    *,
    about: "dict[str, str] | None" = None,
    now: "datetime | None" = None,
    replaced: "dict | None" = None,
) -> str:
    """W の1行を組む。**核の仕事**である（環-e-い）。

    **1 行は全文で載せる**（2026-09-20）。以前は過去の記憶だけ 120 字で切り、細部は直近の
    やりとりの枠（逐語）が担うとしていた。その直近を 3／6 往復・**5 分**に狭めたので
    （出-ae(2)）、5 分より前の話は 120 字の断片しかどこにも残らなくなった。量は枠
    （`workspace_max_chars`＝40,000 字）が受ける——枠の計算はもともと全文で行っており、
    載る件数は `recall_k`（7 件）で決まるので、切り詰めは枠のためには要らない。
    切ると中身が落ちることは実機でも起きている（『9月14日(月) 30℃/22℃』が 120 字の外に出て、
    調停は検索し直し、主LLM は「読み取れなかった」と答えた・2026-09-13）。

    以前は `ObservationMemory.format_for_context` が組んでいたが、`Recalled` を受ける形に
    すると**記憶が OIF の器を知る**ことになる（依存が逆向き）。W を組むのは核なので、
    ここへ移した。`agent` 側の呼び手は辞書のままなので、記憶の面は残してある。

    `replaced` は記録の id → 置き換えられた事実（記-ah 段 3）。行の末尾に期間を添える（思い出すのは変えない）。

    `now` を渡すと、時刻のあとに、いまからの距離を添える（出-ds）。夜に朝の記憶の「おはよう」を並べると、
    日時だけでは、いつのことかを取り違えて「おはよう」と言い出した（11/15 19:40）。

    **12桁で指す。** 8桁だと記録が10万件規模でほぼ確実に衝突する。照合は呼び出し側が
    対応表で行うので、写し間違いは一致せず件数のずれに出る。
    """
    if not memories:
        return ""
    # **読み込み時に引かない。** `tools.memory` は埋め込みを抱えるので、W を組むときだけ引く。
    from ..tools.memory import name_about, subject_line

    out = ["[過去の記憶（証拠つき）: conf<0.55 は不確か]:"]
    for r in memories:
        mi = r.mi
        low = " low-confidence" if r.confidence < _CONF_LOW else ""
        emo = f" [{mi.emotion}]" if mi.emotion and mi.emotion != "neutral" else ""
        sid = mi.obs_id.replace("-", "")[:12] or "?"
        day = clock.ts_to_date(mi.timestamp) if mi.timestamp else "?"
        at = clock.ts_to_time(mi.timestamp) if mi.timestamp else "?"
        subject = subject_line(mi.direction, names.get(mi.obs_id))
        body = mi.content
        body = name_about(body, (about or {}).get(mi.id))
        note = fact_replace.note((replaced or {}).get(mi.obs_id, []), clock.local_tz())
        out.append(
            f"- {day} {at}{clock.since(mi.timestamp, now)} id:{sid} (適合度:{r.fit:.2f}) conf:{r.confidence:.2f}{low}"
            f" {subject}{emo}: {body}{note}"
        )
    return "\n".join(out)


def describe_basis(
    cfg, *, viewpoint: "str | tuple[str, ...]", time_ref: "float | None", memories: "list"
) -> str:
    """この想起の引き方を 1 行で（出-ah・2026-09-21）。

    W に「7 件・いま基準・直近 5 分・いまの相手の面」と書いておかないと、主LLM は足りないことに
    気づけず、引き直す道具を使うきっかけを持てない。**数と条件だけ**を書き、人の名前は出さない
    （面の名前を出すと、誰か分からないときに名前で呼ぶ材料になる）。

    **採点ぶんと関連ぶんを分けて書く**（出-ai・2026-09-22）。以前は `7 件まで（11 件）` と
    並べており、「上限 7 なのに 11 載っている」と読めた。11 はすべて W に載っている——採点で
    採った 7 件に、関連想起（拡散・`diffuse_max_add`）が足した 4 件が加わった数である。
    分けるのは、引き直す道具が効くのが**採点ぶんのほう**だからである。関連がゼロならその節は
    出さない（無い数を 0 と書いても手がかりにならない）。
    """
    face = "いまの相手の面" if viewpoint and viewpoint != "__self__" else "共通の面"
    if isinstance(viewpoint, tuple):
        face = "話した人たちの面"
    when = "いま基準" if time_ref is None else "時期を移して"
    minutes = int(cfg.recent_exchanges_max_sec // 60)
    associated = sum(1 for m in memories if getattr(m, "by_association", False))
    scored = len(memories) - associated
    counts = f"似ている順に {scored} 件" + (f"・関連で {associated} 件" if associated else "")
    return f"{face}・{counts}・{when}・直近 {minutes} 分／{cfg.recent_exchanges_main} 往復"


async def recall(
    oif,
    cue: str,
    *,
    viewpoint: "str | tuple[str, ...]" = "",
    weights,
    req: Request,
    time_ref: "float | None" = None,
    time_span_days: "float | None" = None,
    kind_of: "Callable[..., Awaitable[str | None]] | None" = None,
    window_fresh: bool = False,
) -> "Workspace":
    """想起して W を組み、**`Workspace`（W に載った記録・窓ごとの文・対応表）を返す**（に-5-ろ）。

    呼び手は2つ——反復の頭（いまが基準）と、調停が時期を指したときの引き直しである。
    同じ呼び出しが2度書かれていて、片方を直してもう片方を忘れれば、基準を移した反復
    だけ床が効かないといった食い違いが黙って入る（床＝`min_score` は実際に、連想想起
    には渡っていてイベントループにだけ渡っていなかった）。

    記録と W を一緒に返すのは、**W が記録から組まれる派生**だからである。別々に取れば
    片方だけ古くなる。

    **重みは呼び手が持つ。** `jitter_weights` は乱数を足すので、ここで作り直すと
    引き直しのたびに別の重みになる。同じ反復のあいだは同じ重みでなければならない。

    床（`min_score`）を渡す。渡さないと既定 0.0 で床が効かず、無関係な記録まで W の枠を
    埋める。床は正本 [D-想起合成] が「無関係排除の主たる足切り」と定めるものである。

    `kind_of` を渡すと、想起の型を聞く（記-ak）。直前のやりとり（軽量LLM と同じ 3 往復・5 分）を添えて、候補を集めるのと
    同時に聞き、採点の段で答えの型の重みと半減期を使う（`recall_kind.Picker`）。`window_fresh` は、窓が開いたばかりで
    窓の会話にまだパジュの行が無いか（会話中の型はそのときだけ）。`weights` はふだんの重みのまま呼び手に残る。
    """
    from ..config import MemoryConfig

    cfg = MemoryConfig()
    # **口を通す**（環-e-い）。`viewpoint` が無いと、口が持つ基底の記憶＝`__self__` の面
    # から引いてしまう（記-f の直しを逆向きに壊す）。
    # 道具（タイマー・アラーム）の帰りは想起なし（`RETURN_WITHOUT_RECALL`）。W＝返り＋直近だけ。
    returned = returned_actions(req)
    memories: "list[Recalled]" = []
    if not returned & RETURN_WITHOUT_RECALL:
        pick = None
        if kind_of is not None:
            n = cfg.recent_exchanges_arbiter
            recent = render_recent(
                oif, recent_chains(oif, n), n, max_age_sec=cfg.recent_exchanges_max_sec
            )[1]
            pick = recall_kind.Picker.of(
                asyncio.ensure_future(kind_of(recent=recent)),
                base=weights,
                kinds=cfg.recall_kinds,
                window_fresh=window_fresh,
                wait_sec=cfg.recall_kind_wait_sec,
            )
        memories = await oif.recall(
            Cue(text=cue, open_ids=tuple(open_ids(req))),
            View(
                viewpoint=viewpoint,
                k=cfg.recall_k,
                floor=cfg.recall_min_score,
                weights=weights,
                time_ref=time_ref,
                time_span_days=time_span_days,
                pick=pick,
            ),
        )
    # W は「思い出している記憶」ではなく、いまの作業状態。ループ自身の行動も MI として
    # O にあるので、合成ラベル（[取込]・[調査中]）は作らず MI をそのまま並べる。
    # W から落ちたものは薄れた＝忘れたのであって、抜けを検出する仕組みは置かない
    # （W は「速く薄れる」・改めて調べるのが自然な振る舞い）。
    # 直近のやりとりは W の枠として一緒に組む（記-h）。窓は軽量LLM／主LLM で別。
    ws = Workspace.build(
        oif,
        memories,
        req,
        n_arbiter=cfg.recent_exchanges_arbiter,
        n_main=cfg.recent_exchanges_main,
        max_age_sec=cfg.recent_exchanges_max_sec,
        basis=describe_basis(cfg, viewpoint=viewpoint, time_ref=time_ref, memories=memories),
    )
    ws.returned_actions = returned
    ws.returned_lookups = returned_lookups(req)
    # 家族の予定は思い出すかどうかに任せず、今日から先読みの日数ぶんを毎回載せる（出-eg・12/05 本人の決定ア・12/12 本人
    # 「予定はいつも渡したい」）。先読みの本文を DB から 1 回読む（同期の読みなので、ループを止めないよう外で回す）。
    ws.schedule_body = await asyncio.to_thread(schedule_watch.fresh)
    ws.schedule_days = schedule_watch.DAYS
    ws.date_max_days = cfg.relative_date_max_days
    req.recalled = list(memories)  # 調べる前に記憶の答えを探す候補（出-dv・引き直さない）
    return ws


def apply_memory_verdicts(
    oif, viewpoint: "str | tuple[str, ...]", raw, w_id_map: "dict[str, str]", *, origin: str = ""
) -> None:
    """申告された「想起した記憶の扱い」を反映する（課題5 E節 段2）。

    **照合できたものだけ適用する**。指示しても、落としたり無い id を足したりする。
    欠けた分を「使わなかった」と決めつけると、申告漏れと本当に使わなかったことを
    混同する。件数をログに残し、指示が守られているかを後から確かめられるようにする。

    **対応表に既定値を置かない**（環-h ②）。主LLM は投げっぱなしで、返るまでに別の完了が
    届けばループのいまの対応表は作り直されている。**主LLM が見た W の対応表**でないと、
    12桁が当たってしまったときに黙って別の記憶へ適用される。渡し忘れたら落ちるほうが、
    黙って別の記憶へ当たるより良い。

    **引いた面と書く面を揃える**（出-h-ろ ③）。`situated_memories` は人ごとで、想起は
    `agent._active_memory()`＝話者の面を通る。基底の記憶（`agent._memory`）へ書くと視点が
    `__self__` へ寄り、話者が同定されている場面では `UPDATE ... WHERE person_id = '__self__'`
    が0行を返して**申告が効かない**。だから**想起に使った面**（`viewpoint`）を受け取り、記憶の口（OIF）の
    `feedback` へその面を渡す（環-ab・記憶は OIF を通る）。申告を背景で当てるとき（軽量LLM の口）も、投げた時点の
    面を写して渡す。
    """
    if not raw or not w_id_map:
        return
    verdicts: dict[str, str] = {}
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        full = w_id_map.get(str(item.get("id", "")).replace("-", "")[:12])
        verdict = str(item.get("verdict", "")).strip().lower()
        if full and verdict in ("important", "useless", "referred", "unused"):
            verdicts[full] = verdict
    logger.info("event-loop 記憶の判定 %d/%d 件", len(verdicts), len(w_id_map))
    # 層 3 の材料（記-a-に）：判定ごとの id 列。
    by_kind = {
        k: ",".join(i for i, v in verdicts.items() if v == k) or "-"
        for k in ("important", "useless", "referred", "unused")
    }
    measure.record("申告", **by_kind)
    if verdicts:
        from ..io.oif import Verdict

        with contextlib.suppress(Exception):
            oif.feedback({i: Verdict(v) for i, v in verdicts.items()}, viewpoint=viewpoint)
    # 共起も、ここで当てた申告から書く（記-s・2026-10-14・本人の決定）。答えに使った記憶だけを、求めの起点
    # （`origin`）と 1 本の網にする。申告の道は主LLM・軽量LLM・背景のどれもここを通るので、書き手は 1 か所。
    members = cooccurring_members(origin, verdicts)
    if members:
        try:
            oif.link(KIND_COOCCURRENCE, [(i, "項", None) for i in members])
            logger.info("event-loop 共起を書いた：起点＋記憶 %d 件", len(members) - 1)
        except Exception:  # noqa: BLE001
            logger.warning("event-loop 共起の記録に失敗", exc_info=True)
