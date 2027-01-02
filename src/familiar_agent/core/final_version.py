"""最終版——求めを閉じるときに書く「聞かれて答えた」の塊（記-t 段 1・2026-10-14・本人の決定）。純関数。

それまでは「何を聞かれ、何を答えたか」が 1 件の記録になっていなかった。起点は人の言葉だけ、版は聞かれたことと調べた
結果で答えは入らず、答えの記録は言ったことだけだった。想起でどれか 1 件が上がっても、会話として意味をなさない。

最終版は版の鎖の最後に付く（親は起点・前の版は改訂で畳む）。文は機械が組む（判断は要らない）：

    〔最終版 2026-10-14 10:13:40〜10:14:05〕「明日の天気は？」と聞かれ、「明日は晴れだよ」と答えた。経緯：1番：…

**見分けは向きでする。** 向きは「最終版」（`DIRECTION`・記-u 段 1・2026-10-27）。それまでは起点や途中の版と同じ `求め` で、
文の頭の印でしか見分けられなかった。印は時刻の頭として残る。
"""

from __future__ import annotations

from datetime import datetime, tzinfo

#: 最終版の印。文はこれで始まる（想起の頭「[そばに居た] 」などが前に付くことはある）。
MARK = "〔最終版 "
#: 経緯の頭（`course`）。答えのあとに付く。
COURSE_MARK = "。経緯："
#: 最終版の向き（記-u 段 1）。窓の最終版も同じ向き。
DIRECTION = "最終版"
#: 遅れた答えを、頼んだ人の端末へ送って閉じた（環-bz）。言った中身は、頼んだ人だけの面の記録が持つ。
SENT = "端末へ伝えた"


def head(start: datetime, end: datetime, tz: "tzinfo | None" = None) -> str:
    """時刻の頭。開始は起点の時刻、終了は閉じた時刻（生活時間＝ローカル）。"""
    s, e = start.astimezone(tz), end.astimezone(tz)
    return f"{MARK}{s:%Y-%m-%d %H:%M:%S}〜{e:%H:%M:%S}〕"


def _opening(trigger_kind: str, asked: str, added: "list[str]", who: str = "") -> str:
    """何が起きたか。人の言葉なら「聞かれ」、機器なら「起きて」、情動なら「湧いて」。

    人の言葉では、誰に聞かれたか（`who`・呼び名）を問いの後ろに書く（出-ef・2026-12-04）。記憶の答えを使う前に、同じ人の
    確かめ直しか、違う人の同じ問いかを推論するのに要る。問いの前に置くと、想起の語（`keyword_rules`・出てくる順に 20 語）の
    頭を名前が取るので後ろに置く。分からなければ書かない。
    """
    if trigger_kind == "機器":
        return f"〔{asked}〕が起きて、"
    if trigger_kind == "情動":
        return f"〔{asked}〕が湧いて、"
    said = f"「{asked}」と{who}に聞かれ、" if who else f"「{asked}」と聞かれ、"
    return said + "".join(f"「{a}」と言い足され、" for a in added if a)


def _answer(outcome: str, answer: str, block_reason: str, timed_out: bool = False) -> str:
    """どう閉じたか。声にならなかった言葉は、言ったことと取り違えないよう書き分ける。

    考えすぎて時間切れで閉じたときは、頭に「時間切れになり、」を置く（環-aw 第 1 段 項目 8）。
    """
    if timed_out:
        return "時間切れになり、" + _answer(outcome, answer, block_reason)
    if outcome == "打ち切り":
        return "打ち切った"
    if outcome == "発話":
        return f"「{answer}」と答えた"
    if outcome == SENT:
        return "頼んだ人の端末へ伝えた"
    if outcome == "独白":
        reason = f"（{block_reason}）" if block_reason else ""
        return f"「{answer}」と言おうとしたが、言えなかった{reason}"
    return f"声には出さず「{answer}」と思った" if answer else "何も言わなかった"


def body(
    *,
    trigger_kind: str,
    asked: str,
    added: "list[str]",
    outcome: str,
    answer: str,
    block_reason: str,
    timed_out: bool = False,
    who: str = "",
) -> str:
    """聞かれたことと答え（時刻の頭と経緯を除いた部分）。長すぎて切るときも、ここは必ず残す。"""
    return _opening(trigger_kind, asked, added, who) + _answer(
        outcome, answer, block_reason, timed_out
    )


def window_body(lines: "list[str]") -> str:
    """窓の会話の最終版の本文（環-ar 段 E）。窓の会話の行を古い順に全部。"""
    return "窓の会話：\n" + "\n".join(lines)


def cut_window(head: str, body: str, course: str, limit: int) -> str:
    """窓の最終版を `limit` 字に収める。新しい行を残し、古い行から落とす（いま閉じたやりとりは最後にある）。

    経緯は貯まるので、超えたら新しい側の 3 分の 1 までにする（声にならなかった閉じ方は最後に足してある）。
    いちばん新しい行は落とさず、入らなければ短くする。行を落としたときだけ「…」を置く。
    """
    if len(head + body + course) <= limit:
        return head + body + course
    if len(course) > limit // 3:
        course = "。経緯：…" + course[-(limit // 3) :]
    title, *lines = body.split("\n")
    room = limit - len(head + title + course) - len("\n…")
    kept: "list[str]" = []
    for line in reversed(lines):
        if len("\n".join([line, *kept])) + 1 > room:
            break
        kept.insert(0, line)
    if not kept and lines:
        kept = [lines[-1][: max(0, room - 1)]]
    gap = ["…"] if len(kept) < len(lines) else []
    return (head + "\n".join([title, *gap, *kept]) + course)[:limit]


def course(steps: "list[str]") -> str:
    """経緯（調べた結果・見たもの）。無ければ空。"""
    return (COURSE_MARK + "／".join(steps)) if steps else ""


def compose(
    *,
    trigger_kind: str,
    asked: str,
    added: "list[str]",
    outcome: str,
    answer: str,
    block_reason: str,
    steps: "list[str]",
    start: datetime,
    end: datetime,
    tz: "tzinfo | None" = None,
) -> str:
    """最終版の文。順は 時刻の頭 → 聞かれたこと → 答え → 経緯。"""
    return (
        head(start, end, tz)
        + body(
            trigger_kind=trigger_kind,
            asked=asked,
            added=added,
            outcome=outcome,
            answer=answer,
            block_reason=block_reason,
        )
        + course(steps)
    )


def cut(text: str, limit: int) -> str:
    """`limit` 字に収める。並びが 時刻の頭 → 聞かれたこと → 答え → 経緯 なので、切れるのは経緯の末尾。"""
    return text[:limit]


def fit(current: str, candidates: "dict[str, str]", limit: int) -> "tuple[str, dict[str, str]]":
    """続き先の判定（記-t 段 2）へ送る文を、上限 `limit` 字に収める。

    収まっていればそのまま。超えれば、いまの最終版と候補の 1 件ずつを同じ字数まで切る（候補の数は減らさない・
    最終版は時刻の頭と聞かれたことが前にあるので、末尾を切っても何の塊かは残る）。50 字より短くはしない。
    """
    if len(current) + sum(len(v) for v in candidates.values()) <= limit:
        return current, dict(candidates)
    cap = max(50, limit // (len(candidates) + 1))
    return current[:cap], {k: v[:cap] for k, v in candidates.items()}
