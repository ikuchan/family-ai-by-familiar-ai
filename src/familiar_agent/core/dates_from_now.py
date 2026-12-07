"""W の日付を、いまから見た言い方にして、日付は文末に添える（出-ek・2026-12-07 本人の決定ア・「文末に付加的に」）。

12/07 17:36、親愛の気持ちで話しかけた軽い返事が「今夜の試合の結果を先に調べておこうか」と言った。記憶にあったのは
「次の試合は 12 月 10 日（木）午前 5 時」で、「今夜」と書いた記憶は無かった。日付の引き算を書き手に任せず、W を組むたびに
「12月10日（木）午前5時」を「3日後の午前5時」と書き換え、もとの日付は文の終わりに「（12月10日・木）」と添える。
記憶そのものは書き換えない（書き換えるのは LLM へ渡す文だけ）。

- 読む形：「12月10日」（西暦・曜日つきも）、「12/10」、曜日つきの「10日（木）」。和暦や 2 桁の年がついた日付は読まない。
  「12/10」は、曜日つきか、後ろが「に・は・の・から」などのときだけ日付と読む（「1/2くらい」「1/3 の人」は分数）。
- 年の無い日付は、その行の書かれた日（W の行の頭の `2026-12-06 09:00` か `- 19:40`〔今日〕・無ければ今日）に
  いちばん近い年と読む。曜日が書いてあれば、合う日だけを取る（合わなければ書き換えない）。
- 日付のすぐ前の「明日」「昨日」など（「明日は」「明日の」も）は、行の書かれた日から見たその言葉の日が、読んだ日付と
  同じときだけ一緒に置き換える（12/04 に書いた「明日12/5（土）」は 12/07 には「一昨日」。「昨日は12/5の話をした」は残す）。
- いまから `max_days` 日より離れた日付と、無い日付は書き換えない。W の行の頭の時刻と予定表の行（`12-05（土）`）は形が
  違うので触らない（別の仕組みが添える）。
- 日付の無い「明日」「今夜」「今朝」なども、書いた日が今日と違う行（W の記憶の行の頭の日付が今日でない）なら、いまから
  見た言い方にする（12/06 に書いた「今夜」は「昨日の夜」・出-ek の 2・12/07 本人の決定ア）。今日書いた行と、書いた日の
  分からない文の言葉はそのまま。
- 単独で読むのは漢字の言葉だけで、かぎかっこ（「」『』）の中は読まない（曲や番組の名前・引いた言葉）。日付の前の言葉が
  日付と違う日を指すなら、単独の言葉として読む。
- 文の区切りは「。！？」と改行。添えた日付の中は書き換えない。同じ文を 2 回通さない（W は、書き換えた窓の会話を
  もう一度通さずに組む・`Workspace.render`）。
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta

_WEEKDAYS = "月火水木金土日"
_RELATIVE = {
    "今日": 0,
    "明日": 1,
    "あした": 1,
    "明後日": 2,
    "あさって": 2,
    "昨日": -1,
    "きのう": -1,
    "一昨日": -2,
    "おととい": -2,
}

_WD = r"[（(](?P<{0}>[月火水木金土日])(?:曜日?)?[）)]"
#: 「12/10」を日付と読む後ろの形（曜日が無いとき）。分数（「1/2くらい」「1/3 の人」）を外す。
_SLASH_NEXT = (
    r"(?=\s*(?:に|は|から|まで|、|。|！|？|$|（|\(|頃|ごろ|[0-9]{1,2}(?:時|:)|午前|午後|朝|昼|夕|夜|深夜"
    r"|の(?!確率|割合|人|うち)))"
)
_DATE = re.compile(
    r"(?P<rel>(?P<relw>一昨日|明後日|今日|明日|あした|あさって|昨日|きのう|おととい)(?:は|の|、)?\s*)?"
    r"(?:"
    r"(?:(?P<y>20[0-9]{2})年|(?<![年0-9]))(?P<m>[0-9]{1,2})月(?P<d>[0-9]{1,2})日(?:"
    + _WD.format("w")
    + r")?"
    r"|(?<![0-9/:.\-])(?P<m2>[0-9]{1,2})/(?P<d2>[0-9]{1,2})(?![0-9/])(?:"
    + _WD.format("w2")
    + r"|"
    + _SLASH_NEXT
    + r")"
    r"|(?<![0-9月/])(?P<d3>[0-9]{1,2})日" + _WD.format("w3") + r")"
)
#: 日付の無い「明日」「今夜」など（書いた日が今日と違う行だけ・出-ek の 2）。言葉と、書いた日からの日の数と、添える時間帯。
_ALONE_WORDS = {
    **{w: (k, "") for w, k in _RELATIVE.items()},
    "今夜": (0, "の夜"),
    "今晩": (0, "の夜"),
    "今朝": (0, "の朝"),
    "昨夜": (-1, "の夜"),
    "昨晩": (-1, "の夜"),
    "明朝": (1, "の朝"),
    "明晩": (1, "の夜"),
}
#: 日付（前の言葉つき）を先に、無ければ単独の言葉を読む（1 回で読むので、書き換えた言葉を読み直さない）。
#: 名前や草の名前の 2 字目に多い字（「明日香」「明日美」「今日子」「明日葉」）。後ろに続けば、日の言葉と読まない。
_NAME_TAIL = r"[子香葉美菜花海奈佳歌実未希翔斗真]"
#: 単独では漢字の言葉だけを読む（ひらがなの「あさって」は「漁って」、「きのう」は「木の上」でもある）。名前や草の名前
#: （「明日葉」）の頭は読まない。
_ANY = re.compile(
    _DATE.pattern
    + r"|(?P<alone>(?:一昨日|明後日|今日|明日|昨日|今夜|今晩|今朝|昨夜|昨晩|明朝|明晩)(?!"
    + _NAME_TAIL
    + r"))"
)
#: かぎかっこの中（曲や番組の名前・引いた言葉）の単独の言葉は読まない。
_QUOTES = {"「": "」", "『": "』"}
#: 日付のすぐ後ろが時刻なら「の」でつなぐ（「3日後の午前5時」）。得点や数（「0対3」）にはつながない。
_TIME_NEXT = re.compile(r"\s*(?:[0-9]{1,2}(?:時|:[0-9]{2})|午前|午後|朝|昼|夕方|夜|深夜|早朝|正午)")
#: 添えた日付（「（12月10日・木、12月6日・日）」）。2 回目に通ったときは触らない。
_NOTE = re.compile(
    r"（[0-9]{1,2}月[0-9]{1,2}日・[月火水木金土日](?:、[0-9]{1,2}月[0-9]{1,2}日・[月火水木金土日])*）"
)
_SENTENCE = re.compile(r"[^。！？!?\n]*[。！？!?]*\n?")
#: 行の書かれた日：W の記憶の行の頭（`- 2026-12-06 09:00`・`[名前] 2026-11-15 09:25`）と、直近の行（`- 19:40`・今日）。
_HEAD_DAY = re.compile(r"^(?:- |\[[^\]\n]*\] )(20[0-9]{2})-([0-9]{2})-([0-9]{2}) ")
_HEAD_TODAY = re.compile(r"^- [0-9]{2}:[0-9]{2}")


def _day(y: int, m: int, d: int) -> "date | None":
    try:
        return date(y, m, d)
    except ValueError:
        return None


def _resolve(m: "re.Match[str]", today: date, written: date, max_days: int) -> "date | None":
    """読んだ日付（年は `written` にいちばん近い年）。曜日が合わない・いまから離れすぎ・無い日付なら None。"""
    wd = m.group("w") or m.group("w2") or m.group("w3")
    if m.group("d3"):
        span = range(-max_days - 7, max_days + 8)
        cands = [written + timedelta(days=k) for k in span]
        cands = [c for c in cands if c.day == int(m.group("d3"))]
    else:
        month = int(m.group("m") or m.group("m2"))
        day = int(m.group("d") or m.group("d2"))
        years = (
            [int(m.group("y"))]
            if m.group("y")
            else [written.year - 1, written.year, written.year + 1]
        )
        cands = [c for y in years if (c := _day(y, month, day)) is not None]
    if wd:
        cands = [c for c in cands if _WEEKDAYS[c.weekday()] == wd]
    if not cands:
        return None
    best = min(cands, key=lambda c: abs((c - written).days))
    return best if abs((best - today).days) <= max_days else None


def _said(delta: int) -> str:
    named = {0: "今日", 1: "明日", 2: "明後日", -1: "昨日", -2: "一昨日"}
    if delta in named:
        return named[delta]
    return f"{delta}日後" if delta > 0 else f"{-delta}日前"


def _quoted(sentence: str, at: int) -> bool:
    """`at` が「」か『』の中か。"""
    return any(sentence.count(o, 0, at) > sentence.count(c, 0, at) for o, c in _QUOTES.items())


def _rewrite_sentence(
    sentence: str,
    today: date,
    written: date,
    max_days: int,
    *,
    before: str = "",
    stored: "frozenset[str]" = frozenset(),
) -> str:
    """1 つの文を書き換える。`before` は同じ行のこの文より前（かぎかっこが文をまたぐ）、`stored` はその行にもう書いてある
    添え書きの日付。"""
    notes: "list[str]" = []

    def note(at: date) -> None:
        notes.append(f"{at.month}月{at.day}日・{_WEEKDAYS[at.weekday()]}")

    def word(w: str, start: int, end: int) -> str:
        """日付の無い「明日」「今夜」など。今日書いた行（と書いた日の分からない文）とかぎかっこの中はそのまま。"""
        if (
            written == today
            or w not in _ALONE_WORDS
            or _quoted(before + sentence, len(before) + start)
        ):
            return sentence[start:end]
        days, part = _ALONE_WORDS[w]
        at = written + timedelta(days=days)
        if abs((at - today).days) > max_days:
            return sentence[start:end]
        note(at)
        joint = "の" if not part and _TIME_NEXT.match(sentence, end) else ""
        return _said((at - today).days) + part + joint

    def sub(m: "re.Match[str]") -> str:
        if m.group("alone"):
            return word(m.group("alone"), m.start(), m.end())
        rel = m.group("rel") or ""
        at = _resolve(m, today, written, max_days)
        # 前の「明日」などは、書いた日から見てその日付を指すなら一緒に置き換え、違う日なら単独の言葉として読む。
        if rel and (at is None or written + timedelta(days=_RELATIVE[m.group("relw")]) != at):
            w = m.group("relw")
            rel = word(w, m.start(), m.start() + len(w)) + rel[len(w) :]
        elif rel:
            rel = ""
        if at is None:
            return rel + sentence[m.start() + len(m.group("rel") or "") : m.end()]
        note(at)
        joint = "の" if _TIME_NEXT.match(sentence, m.end()) else ""
        return rel + _said((at - today).days) + joint

    out = _ANY.sub(sub, sentence)
    # 同じ日付は 1 度だけ添え、文にもう書いてある日付（前に言った文に写った添え書き）は添えない。
    notes = [n for n in dict.fromkeys(notes) if n not in stored]
    if not notes:
        return out
    body = out.rstrip("\n")
    tail = out[len(body) :]
    stem = body.rstrip("。！？!? ")
    return f"{stem}（{'、'.join(notes)}）{body[len(stem) :]}{tail}"


def rewrite(text: str, now: datetime, *, max_days: int) -> str:
    """`text` の日付を、`now` の日から見た言い方にし、もとの日付は文末に添える。`max_days` が 0 なら書き換えない。"""
    if max_days <= 0 or not text:
        return text
    today = now.date()
    written = today
    out: "list[str]" = []
    for line in text.splitlines(keepends=True):
        if not line.strip():
            written = today  # 塊の切れ目で、行の書かれた日を戻す
        elif head := _HEAD_DAY.match(line):
            written = _day(*(int(g) for g in head.groups())) or today
        elif _HEAD_TODAY.match(line):
            written = today
        parts = re.split(f"({_NOTE.pattern})", line)
        seen = ""
        for k, part in enumerate(parts):
            if k % 2:  # 添えた日付はそのまま
                out.append(part)
                seen += part
                continue
            # この塊のいちばん後ろの文のすぐ後ろに添え書きがあれば（前に言った文に写ったもの）、同じ日付は添えない。
            after = parts[k + 1] if k + 1 < len(parts) else ""
            stored = frozenset(after.strip("（）").split("、")) if after else frozenset()
            sentences = _SENTENCE.findall(part)
            last = max((i for i, x in enumerate(sentences) if x), default=-1)
            for i, x in enumerate(sentences):
                out.append(
                    _rewrite_sentence(
                        x,
                        today,
                        written,
                        max_days,
                        before=seen,
                        stored=stored if i == last else frozenset(),
                    )
                )
                seen += x
    return "".join(out)


#: パジュが W から写して言った「3日後」「6日前」（記録に書くときに日付にする）。「1 日前」（W の行の距離）は空白つきで別。
_NDAYS = re.compile(r"(?<![0-9])([0-9]{1,3})日(後|前)")


def absolutize(text: str, written: date) -> str:
    """記録に書く文の「明日」「今夜」などを、書いた日（`written`）から見た日付にする（出-ek の 3・12/07 本人の決定ア）。

    「明日の試合」は「12月7日（月）の試合」、「今夜」は「12月6日（日）の夜」、パジュが写して言った「3日後」は「12月9日（水）」。
    言葉のすぐ後ろに同じ日の日付があれば、言葉を外して日付だけを残す。W の添え書き「（12月7日・月）」が写っていれば外す
    （言葉が日付になるので重なる）。読む言葉は W の書き換えと同じ（漢字の言葉・名前の頭とかぎかっこの中〔行をまたいでも〕は
    読まない）。「来週」「先週」「今週末」「来月」「去年」と、ひらがなの「あした」「きのう」は読まない（残り）。
    """
    text = _NOTE.sub("", text or "")

    def mark(at: date) -> str:
        return f"{at.month}月{at.day}日（{_WEEKDAYS[at.weekday()]}）"

    def word(w: str, start: int, end: int) -> str:
        if w not in _ALONE_WORDS or _quoted(text, start):
            return text[start:end]
        days, part = _ALONE_WORDS[w]
        return mark(written + timedelta(days=days)) + part

    def sub(m: "re.Match[str]") -> str:
        if m.group("alone"):
            return word(m.group("alone"), m.start(), m.end())
        rel = m.group("rel") or ""
        dated = m.group(0)[len(rel) :]
        if not rel:
            return m.group(0)
        w = m.group("relw")
        at = _resolve(m, written, written, 366)
        if at is not None and written + timedelta(days=_RELATIVE[w]) == at:
            return dated  # 同じ日を言葉と日付で 2 度言っている
        return word(w, m.start(), m.start() + len(w)) + rel[len(w) :] + dated

    out = _ANY.sub(sub, text)

    def ndays(m: "re.Match[str]") -> str:
        if _quoted(out, m.start()):
            return m.group(0)
        n = int(m.group(1)) * (1 if m.group(2) == "後" else -1)
        return mark(written + timedelta(days=n))

    return _NDAYS.sub(ndays, out)
