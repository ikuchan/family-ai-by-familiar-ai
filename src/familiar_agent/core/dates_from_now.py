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
    r"(?P<rel>(?P<relw>一昨日|明後日|今日|明日|あした|あさって|昨日|きのう|おととい)(?:は|の|、)?[^\S\n]*)?"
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
#: あいさつの「今日は！」（「こんにちは」）。「今日は。」「今日は？」「今日は、雨」「今日はー公園に」は日の言葉（「いつ？」への
#: 答えの「今日は。」がある・見直しの指摘）（出-ek の残り・2026-12-08）。
_GREETING = r"は[！!]"
#: 単独では漢字の言葉だけを読む（ひらがなの「あさって」は「漁って」、「きのう」は「木の上」でもある）。名前や草の名前
#: （「明日葉」）の頭は読まない。
_ANY = re.compile(
    _DATE.pattern
    + r"|(?P<alone>(?:一昨日|明後日|今日(?!"
    + _GREETING
    + r")|明日|昨日|今夜|今晩|今朝|昨夜|昨晩|明朝|明晩)(?!"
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
_HEAD_TODAY = re.compile(r"^- ([0-9]{2}):([0-9]{2})")
#: いまより何分後までの時刻の行を今日と読むか（書いた直後の行・時計の読みのずれ）。それより後の時刻は、真夜中の前の行
#: （昨日）と読む（出-ek の残り・2026-12-08）。
_AHEAD_MIN = 5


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
        elif clock_head := _HEAD_TODAY.match(line):
            # 直近と窓の会話の行は時刻だけを持つ。いまより後の時刻なら、真夜中の前（昨日）の行。
            at_min = int(clock_head.group(1)) * 60 + int(clock_head.group(2))
            now_min = now.hour * 60 + now.minute
            written = today - timedelta(days=1) if at_min > now_min + _AHEAD_MIN else today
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
_NDAYS = re.compile(r"(?<![0-9月/])([0-9]{1,3})日(後|前)")


def absolutize(text: str, written: date) -> str:
    """記録に書く文の「明日」「今夜」などを、書いた日（`written`）から見た日付にする（出-ek の 3・12/07 本人の決定ア）。

    「明日の試合」は「12月7日（月）の試合」、「今夜」は「12月6日（日）の夜」、パジュが写して言った「3日後」は「12月9日（水）」。
    言葉のすぐ後ろに同じ日の日付があれば、言葉を外して日付だけを残す。W の添え書き「（12月7日・月）」が写っていれば外す
    （言葉が日付になるので重なる）。読む言葉は W の書き換えと同じ（漢字の言葉・名前の頭とかぎかっこの中〔行をまたいでも〕は
    読まない）。年・月・週の言葉（「去年」「来月」「来週」「今週末」「来週の月曜」）も日付にする（`_period`）。ひらがなの
    「あした」「きのう」は読まない（残り）。
    """
    text = _period(_NOTE.sub("", text or ""), written)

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


#: 年・月・週の言葉（出-ek の残り・2026-12-08）。年度（「来年度」）と「再来週」などは読まない。週は月曜から〔仮〕。
#: 前が漢字（「将来年金」「以来月」「未来年表」「再来週」）なら長い語の中なので読まない（見直しの指摘）。「去年の12月10日」の
#: 「の」は外して年つきの日付にする（W がその年の日付と読めるように）。
_PERIOD = re.compile(
    r"(?<![\u3400-\u9fff々])"
    r"(?P<p>一昨年|去年|昨年|今年|来年|先月|今月|来月|先週末|今週末|来週末|先週|今週|来週)(?!度)"
    r"(?P<whole>中|いっぱい)?"
    r"(?:(?P<yno>(?<=年)の)(?=[0-9]{1,2}月[0-9]{1,2}日)|の?(?P<wd>[月火水木金土日])曜(?:日)?"
    r"|の(?P<dw>今日|明日|昨日)(?!" + _GREETING + r"))?"
)
_YEARS = {"一昨年": -2, "去年": -1, "昨年": -1, "今年": 0, "来年": 1}
_MONTHS = {"先月": -1, "今月": 0, "来月": 1}
_WEEKS = {"先週": -7, "今週": 0, "来週": 7}


def _mark(at: date) -> str:
    return f"{at.month}月{at.day}日（{_WEEKDAYS[at.weekday()]}）"


def _shift(written: date, p: str) -> date:
    """書いた日を、年・月・週の言葉の分だけずらした同じ日（無い日は月の終わり）。"""
    if p in _WEEKS:
        return written + timedelta(days=_WEEKS[p])
    k = written.year * 12 + written.month - 1 + _MONTHS.get(p, 0) + 12 * _YEARS.get(p, 0)
    y, mo = k // 12, k % 12 + 1
    d = written.day
    while (at := _day(y, mo, d)) is None:  # 2/29・31 日の無い月は、その月の終わり
        d -= 1
    return at


def _period(text: str, written: date) -> str:
    """年・月・週の言葉を、書いた日から見た年（「2025年」）・月（「2027年1月」）・週（「12月7日（月）からの週」・週末は
    「12月12日（土）〜13日（日）」・曜日つきは「12月9日（水）」）にする。かぎかっこの中は読まない。"""

    def sub(m: "re.Match[str]") -> str:
        p, wd, dw = m.group("p"), m.group("wd"), m.group("dw")
        if _quoted(text, m.start()):
            return m.group(0)
        if dw and not p.endswith("末"):
            # 「去年の今日」「来週の明日」：その年・月・週の同じ日（見直しの指摘・年や月だけを書くと曜日が合わない）。
            at = _shift(written, p) + timedelta(days=_RELATIVE[dw])
            return (f"{at.year}年" if at.year != written.year else "") + _mark(at)
        if p in _YEARS:
            out = f"{written.year + _YEARS[p]}年"
            if m.group("yno"):
                return out
        elif p in _MONTHS:
            k = written.year * 12 + written.month - 1 + _MONTHS[p]
            out = f"{k // 12}年{k % 12 + 1}月"
        else:
            monday = written - timedelta(days=written.weekday()) + timedelta(days=_WEEKS[p[:2]])
            if wd and (p in _WEEKS or wd in "土日"):  # 週末の後ろは土曜・日曜だけ
                return _mark(monday + timedelta(days=_WEEKDAYS.index(wd)))
            if wd:  # 「今週末の月曜」は読めないので、そのまま
                return m.group(0)
            if m.group("whole") and p in _WEEKS:  # 「今週中」「来週いっぱい」は月曜から日曜まで
                sun = monday + timedelta(days=6)
                tail = f"{sun.day}日（日）" if sun.month == monday.month else _mark(sun)
                return f"{_mark(monday)}〜{tail}"
            if p.endswith("末"):
                sat, sun = monday + timedelta(days=5), monday + timedelta(days=6)
                tail = f"{sun.day}日（日）" if sun.month == sat.month else _mark(sun)
                out = f"{_mark(sat)}〜{tail}"
            else:
                out = f"{_mark(monday)}からの週"
        return out + m.group(0)[len(p) :]  # 週でない言葉の後ろの曜日はそのまま

    return _PERIOD.sub(sub, text)


#: 窓の会話の行の頭の時刻（`- 23:50:12 パパ：…`）。
_LINE_CLOCK = re.compile(r"^- ([0-9]{2}):([0-9]{2})(?::([0-9]{2}))?")
#: 前の行より何秒を超えて時刻が戻ったら次の日と読むか（12 時間・窓は 12 時間も続かない）。
_WRAP_SEC = 12 * 3600


def absolutize_lines(lines: "list[str]", opened: datetime) -> "list[str]":
    """窓の会話の行を、行ごとにその行の日から見た日付にする（出-ek の残り・真夜中をまたぐ窓・2026-12-08）。

    行は古い順で、日は窓の開いた日から始まり、時刻が前の行より戻ったら次の日。要約（`shorten_final`）で行の形が
    消える前に通す。
    """
    day = opened.date()
    prev = opened.hour * 3600 + opened.minute * 60 + opened.second
    out: "list[str]" = []
    for line in lines:
        if head := _LINE_CLOCK.match(line):
            sec = int(head.group(1)) * 3600 + int(head.group(2)) * 60 + int(head.group(3) or 0)
            if (
                not out and sec > prev + _WRAP_SEC
            ):  # 真夜中すぐに開いた窓の、開く前の時刻の 1 行目（前の日）
                day -= timedelta(days=1)
            elif (
                sec < prev - _WRAP_SEC
            ):  # 時刻が大きく戻ったら次の日（数秒の戻りは時計の読みのずれ）
                day += timedelta(days=1)
            prev = sec
        out.append(absolutize(line, day))
    return out
