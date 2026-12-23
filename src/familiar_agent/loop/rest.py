"""REST 内省の 1 パス（記-a）。

目的は自己認識の変革で、仕事は 4 層を順に更新すること（`用語一覧` v0.70）——
出来事（畳む）→ 自己像（抽象化する）→ 設定値（調整する）→ 能力（再定義する）。
層 1 と層 2 のあいだで**季節の層**（`rest_season.py`・知-ac）が、いまの季節と家のまわりを書き直す。
起動は T の純粋欠乏発火で、誰も居ないときだけ回る（`loop/tonic.py`）。

**いま動いているのは層 1 の計測と減り（`rest_info.py`）・②核の固め（`rest_core.py`）・①日次の畳み込み（`rest_fold.py`）、層 2（自己像の見直し・
`rest_self_image.py`）、層 3（設定値の調整と計測ログの改名・`rest_settings.py`）、層 4（能力の
再定義と要約の作り直し・`rest_capabilities.py`）**。層 1 は 4 つの段が揃った（2026-09-15）。⑤事実を抜く（`rest_facts.py`・記-ad）を 2026-11-20 に足した。回ったことは `direction='内省'` の記録に残す——
ログだけだと、起動しなかったのか、起動したが何もしなかったのかを区別できない。
"""

from __future__ import annotations

import logging

from ..core.redact import tag_quoted
from ..io.oif import MI
from ..store import clock
from .rest_capabilities import redefine_capabilities
from .rest_core import fold_core
from .rest_about import add_about_tonight
from .rest_facts import extract_facts_tonight
from .rest_replace import judge as judge_replacements
from .rest_calendar import write_calendar
from .rest_fold import fold_since_last_rest
from .rest_gaps import measure_gaps
from .rest_family_now import update_family_now
from .rest_music import prepare_suggestion, refresh_catalog
from .rest_info import measure_and_decay
from .rest_links import link_experiences
from .rest_season import update_season
from .rest_self_image import Material, update_self_image
from .rest_settings import adjust_settings

logger = logging.getLogger(__name__)


async def run_rest_pass(agent) -> str:
    """内省を 1 パス回して、何をしたかを返す（同じ文を `内省` の記録にも書く）。

    層 1 の畳み込みが落ちても例外を外へ出さない——材料は残り、次の晩に持ち越す。
    """
    parts: list[str] = []
    for_log: "dict[str, str]" = {}  # 記録の文 → ログに出す文（家族の呼び方を伏せる・出-dm の追補）
    # 層 1 の前段：使われる情報量 I を測り、超えていれば参照されなかった核の根づきを減らす（記-a-ろ-ろ）。
    try:
        parts.append(await measure_and_decay(agent))
    except Exception as e:  # noqa: BLE001
        logger.exception("rest 層 1 の計測に失敗: %s", e)
        parts.append("使われる情報量を測れなかった")
    # 層 1 の⑥：話題にされた人の面（about）を足す。ある人について話したことを、その人と話すときに思い出す（記-ae）。
    # 核の固めと畳み込みより先に回す（2026-11-24・本人の決定ア）：窓の外で聞こえた話（向き `聞こえた`）も畳むので、
    # 畳まれて隠れる前に読む。
    try:
        ab = await add_about_tonight(agent)
        if ab.skipped:
            parts.append(f"話題にされた人を調べなかった（{ab.skipped}）")
        else:
            parts.append(
                f"発話 {ab.sources} 件で話題にされた人を {ab.asked} 問調べ、{ab.added} 件の面を足した"
                + (f"（答えなし {ab.unanswered}）" if ab.unanswered else "")
            )
    except Exception as e:  # noqa: BLE001
        logger.exception("rest 層 1 の話題にされた人を調べるのに失敗（次の晩に持ち越す）: %s", e)
        parts.append("話題にされた人を調べられなかった")
    # 層 1 の②：同一を 1 件に、核が I* を超えていれば意味の近い束をまとめ知識に固める（記-a-ろ-に）。
    records: tuple = ()
    try:
        c = await fold_core(agent)
        records = c.records
        bits = []
        if c.identical_folded:
            bits.append(f"同じ記録 {c.identical_folded} 件を 1 件に")
        if c.written:
            bits.append(f"核を {c.written} 束に固めて {c.folded} 件を畳んだ（見送り {c.skipped}）")
        elif c.excess_bits > 0:
            bits.append(
                f"核は目標を {int(c.excess_bits)} bit 超えていたが固めなかった（見送り {c.skipped}）"
            )
        parts.append("。".join(bits) if bits else "核は固めるものが無かった")
    except Exception as e:  # noqa: BLE001
        logger.exception("rest 層 1 の核の固めに失敗: %s", e)
        parts.append("核を固められなかった")
    try:
        r = await fold_since_last_rest(agent)
        records = tuple(records) + tuple(r.records)
        if r.materials == 0:
            parts.append("畳むものが無かった")
        else:
            parts.append(
                f"出来事 {r.materials} 件を畳み、自己エピソードと関係のまとめを {r.written} 件書いた。"
                f"見送り {r.skipped} 回"
            )
    except Exception as e:  # noqa: BLE001
        logger.exception("rest 層 1 の畳み込みに失敗（次の晩に持ち越す）: %s", e)
        parts.append("出来事を畳めなかった・次の晩に持ち越す")
    # 層 1 の期待との差：反応ごとに夜の差を測って残す（`設計方針_自尊と期待` の第 1 段・ふるまいは変えない）。畳みとは結ばない。
    try:
        g = await measure_gaps(agent)
        if g.measured or g.failed:
            parts.append(f"期待との差を {g.measured} 件測った（答えなし {g.failed} 件）")
    except Exception as e:  # noqa: BLE001
        logger.exception("rest 層 1 の期待との差の計測に失敗（次の回に測る）: %s", e)
        parts.append("期待との差を測れなかった")
    # 層 1 の③：暦のまとめ。日ごとの要約の上に月と年の要約を重ね、記憶の木をつくる（記-m）。
    try:
        cal = await write_calendar(agent)
        records = tuple(records) + tuple(cal.records)
        parts.append(
            f"暦のまとめを {cal.written} 本書いた（残り {cal.left} 本・見送り {cal.skipped} 本）"
        )
    except Exception as e:  # noqa: BLE001
        logger.exception("rest 層 1 の暦のまとめに失敗（次の晩に持ち越す）: %s", e)
        parts.append("暦のまとめを書けなかった・次の晩に持ち越す")
    # 層 1 の④：経験繋がり。直近 7 日の日ごとの会話の塊から、意味の似ていない飛び 3 件を 1 塊 1 本の関係にする（出-bq）。
    try:
        x = await link_experiences(agent)
        if x.written or x.replaced or x.removed:
            parts.append(
                f"経験繋がりを {x.written} 本書き、{x.replaced} 本入れ替え、{x.removed} 本外した"
            )
        else:
            parts.append("経験繋がりは張るものが無かった")
    except Exception as e:  # noqa: BLE001
        logger.exception("rest 層 1 の経験繋がりに失敗（次の回に調べ直す）: %s", e)
        parts.append("経験繋がりを張れなかった")
    # 層 1 の⑤：事実を抜く。記録の本文から事実を抜いて鍵の文にし、想起の鍵の軸にする（記-ad）。
    facts_since = clock.now_utc()  # この晩に抜いた事実だけを、置き換えの判定にかける（記-ah）
    try:
        f = await extract_facts_tonight(agent)
        if f.skipped:
            parts.append(f"事実を抜かなかった（{f.skipped}）")
        elif f.sources:
            parts.append(
                f"抜き待ち {f.sources} 種のうち {f.done} 種から事実を {f.facts} 個抜いた"
                f"（失敗 {f.failed_batches} 束）"
            )
        else:
            parts.append("事実を抜く本文は無かった")
    except Exception as e:  # noqa: BLE001
        logger.exception("rest 層 1 の事実を抜くのに失敗（次の晩に持ち越す）: %s", e)
        parts.append("事実を抜けなかった")
    # 層 1 の⑤の続き：この晩に抜いた事実が、古い記録の事実を置き換えたかを判定する（記-ah 段 2）。古い記録は隠さない。
    try:
        rp = await judge_replacements(agent, since=facts_since)
        if rp.skipped:
            parts.append(f"事実の置き換えを調べなかった（{rp.skipped}）")
        elif rp.pairs:
            parts.append(
                f"事実の置き換えを {rp.pairs} 組調べ、{rp.replaced} 組を置き換えとした"
                + (f"（失敗 {rp.failed_batches} 束）" if rp.failed_batches else "")
            )
    except Exception as e:  # noqa: BLE001
        logger.exception("rest 層 1 の事実の置き換えの判定に失敗: %s", e)
        parts.append("事実の置き換えを調べられなかった")
    # 家族のいまの様子：日々の蒸留の関係のまとめを 10 本ずつ重ねて書き直す（知-ad）。`FAMILY.md` は書き換えない。
    try:
        fam = await update_family_now(agent)
        if fam.rewrites:
            # 記録（内省）には呼び方を残し、ログには人数と回数だけを出す（出-dm の追補）
            named = (
                "いまの様子を書き直した（"
                + "・".join(f"{who} {n} 回" for who, n in fam.rewrites.items())
                + "）"
            )
            parts.append(named)
            for_log[named] = f"いまの様子を書き直した（{fam.told()}）"
        else:
            parts.append("いまの様子は書き直さなかった")
    except Exception as e:  # noqa: BLE001
        logger.exception("rest いまの様子の書き直しに失敗（次の晩に持ち越す）: %s", e)
        parts.append("いまの様子を書き直せなかった")
    # 音楽の目録：プレイリストの中身を読み直して DB に持つ（知-aa 段 3）。
    try:
        m = await refresh_catalog(agent)
        if m.playlists:
            parts.append(f"音楽の目録を読み直した（プレイリスト {m.playlists}・曲 {m.tracks}）")
    except Exception as e:  # noqa: BLE001
        logger.exception("rest 音楽の目録の読み直しに失敗: %s", e)
        parts.append("音楽の目録を読み直せなかった")
    # 音楽のおすすめ：候補を 1 件用意する（知-aa 段 4・かけるのは聞いてから）。
    try:
        if await prepare_suggestion(agent):
            parts.append("音楽のおすすめを 1 件用意した")
    except Exception as e:  # noqa: BLE001
        logger.exception("rest 音楽のおすすめの用意に失敗: %s", e)
    # 季節の層：層 1 の後・層 2 の前。いまの季節と家のまわりを晩に 1 回書き直す（知-ac）。
    # 層の番号は振り直さず名前で呼ぶ（層 2〜4 の番号・ログ・計測の種別はそのまま）。
    try:
        s = await update_season(agent, list(records))
        season = (
            "季節とまわりを書いた" if s.applied else f"季節とまわりは書かなかった（{s.reason}）"
        )
        parts.append(season)
        for_log[season] = tag_quoted(season)  # 理由の出典には LLM の返した言葉が入りうる
    except Exception as e:  # noqa: BLE001
        logger.exception("rest 季節の層に失敗: %s", e)
        parts.append("季節とまわりを書けなかった")
    # 層 2：層 1 が書いたものを材料に、自己像を見直す（記-a-へ）。
    self_image_changed = False
    try:
        p = await update_self_image(
            agent, [Material(w.obs_id, w.direction, w.text) for w in records]
        )
        self_image_changed = p.applied
        parts.append(
            f"自己像を {p.changed} 行変えた"
            if p.applied
            else f"自己像は変えなかった（{p.reason or '変える必要なし'}）"
        )
    except Exception as e:  # noqa: BLE001
        logger.exception("rest 層 2 の見直しに失敗: %s", e)
        parts.append("自己像を見直せなかった")
    # 層 3：計測ログを集計して設定値を動かし、読み終えた計測ログを改名する（記-a-に）。
    try:
        n = await adjust_settings(agent)
        parts.append(f"設定値を {n} 件動かした" if n else "設定値は動かさなかった")
    except Exception as e:  # noqa: BLE001
        logger.exception("rest 層 3 の調整に失敗: %s", e)
        parts.append("設定値を見直せなかった")
    # 層 4：能力の一覧を 7 日に 1 度書き直し、一覧か自己像が変わった晩は要約を作り直す（記-a-と）。
    try:
        parts.append(await redefine_capabilities(agent, self_image_changed=self_image_changed))
    except Exception as e:  # noqa: BLE001
        logger.exception("rest 層 4 の再定義に失敗: %s", e)
        parts.append("能力を見直せなかった")
    content = "内省を回した（" + "。".join(parts) + "）"
    logger.info(
        "rest 内省パス：%s", "内省を回した（" + "。".join(for_log.get(p, p) for p in parts) + "）"
    )
    # 書く口は OIF（記-u 段 3）。向き「内省」は REST が回った印でもある（`fresh_since_last_rest`）。
    await agent._oif.write(
        MI(id="", content=content[:500], timestamp=None, direction="内省"),
        now=True,
        **agent._observation_perspective(),
    )
    return content
