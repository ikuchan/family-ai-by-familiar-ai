"""発話前の検査へ渡す事実を組む（出-f）。

**判定はここでしない。** 応答が規則に反するかは意味の判断で、軽量LLM の仕事である。
ここがするのは、その判断に要る**推測の要らない事実**を集めることだけである。

軽量LLM は応答と規則しか持たないと、「見ていないのに見たと言っている」かを判断できない。
見たかどうかを知らないからである。規則を渡していなかったときの捕捉が 3/18 で、渡したら
15〜18/18 になったのと同じ性質で（`根拠台帳` §25.3）、足りないのは判断力ではなく材料である。

**応答の文字列は受け取らない。** 語の表で文を落とせば、意味を読めない機械がパジュの
普通の発話を黙って消す。話者ゲートで「`description` でお願いするのではなく構造で落とす」
と決めたのは、機械にできることを機械にやらせるという意味であって、機械に意味を判断させる
という意味ではない。
"""

from __future__ import annotations

from ..core.parsing import parse_family_md
from ..core.speaker_claim import aliases_of, call_name_of

# 規則 `memory-evidence-confidence` が「仮説として扱う」と定める境目。
CONF_UNCERTAIN = 0.55

#: この求めで届いた結果（版・完了 O）を事実として渡すときの 1 件の上限（出-n）。版は調べもの 1 件ずつに分けて
#: 渡すので、1 件は検索の結果とページの本文（出-dg ろ・2026-11-01 本人の決定：10,000 字）。
ARRIVED_CHARS = 10000

#: 上限を超えて届いた結果を縮めるとき、これ以下の件は縮めず、長い件もこれより短くしない（出-dg ろ・2026-11-02 本人の決定）。
KEEP_CHARS = 400

_ARRIVED_HEAD = "この求めで届いた結果（{n}件・これも根拠）："

#: 頼み（会話）ときっかけ（情動など）の見出し。届いた結果の欄から分け、根拠ではないと書く（知-bn・2026-11-03・本人の決定）。
#: 頼みが結果の欄に、頼みの記録と版の頭の行（「『…』と聞かれた」）の 2 つの道から根拠として入っていた。Jev は今の形でも
#: 頼みの言い切りを根拠に使わなかった（jev-1.14.0・3 場面 × 2 形）ので、取り違えを防ぐ保険と、件数と字数を本物の結果に
#: 揃えるために分ける。
#: 機器の知らせ（タイマー・アラームなど）は外から届いた事実で、知らせる返事の根拠なので「これも根拠」と書く（本人の決定ア）。
#: 見出しの言葉を変えても Jev の判定は変わらなかった（jev-1.14.0・人が言った予定の言い返しと、アラームの知らせ・4 回）。
_SCHEDULE_HEAD = "作業状態にいつも載る家族の予定（これも根拠）："
#: 予定表の名前と呼び名の結び付き（出-fq）。無いと、予定どおりの「パパの予定は」を「知らないことを言っている」と差し戻した。
_NAMES_HEAD = "予定表の名前と、家での呼び名（これも根拠）："
_ASKED_HEAD = "この求めの頼み（人が言ったこと・根拠ではない）："
_DEVICE_HEAD = "この求めのきっかけ（機器からの知らせ・これも根拠）："
#: 名前は `me_name`（ME.md の呼び名の先頭・無ければ「わたし」）から差し込む（記-x の続き・2026-11-03・本人の決定）。
#: W と検査を Jev が同じ反復で読むので、同じ名前にする。
_CAUSE_HEAD = "この求めのきっかけ（{me}の中で起きたこと・根拠ではない）："


#: 検査と申告に渡す、W の過去の記憶 1 件の上限（記憶の申告の問いと同じ・記-r）。
PAST_CHARS = 300


def past_rows(
    memories: "list", w_id_map: "dict[str, str]", cap: int = PAST_CHARS
) -> "dict[str, str]":
    """W の過去の記憶の列（12 桁 → 中身・`PAST_CHARS` まで）。対応表（`verdict_map`）に無い記録は載せない。

    対応表は過去の列だけを持つので、直近のやりとりの枠に載った行はここに来ない（記-r）。発話前の検査には、
    これを事実として渡し、同じ呼び出しで記憶ごとの申告を聞く。
    """
    by_id = {r.mi.obs_id: r.mi.content for r in memories if getattr(r, "mi", None)}
    return {
        short: str(by_id[full])[:cap]
        for short, full in (w_id_map or {}).items()
        if full in by_id and by_id[full]
    }


#: だれでも知っていることに答える回の 1 行（知-ch・2027-01-01）。無いと、正しい答えを `no-invented-knowledge` で止めた。作った答え
#: で測ると、正しい 8 つは 40 回中 19 回止まっていたのが 0 回になり、作り話を足した 4 つは 20 回とも止まったまま（`jev-1.16.0`）。
_KNOWN_LINE = (
    "\n聞かれたのは世の中のだれでも知っていて変わらないこと：調べなくても、世の中の知識で正しく答えてよい。"
    "答えがここに書かれていなくても捏造ではない。家族や予定のことは、ここに書かれた事実だけを根拠にする"
)


def call_names_in(calendar: str, family_md: str) -> str:
    """予定に名前が出ている家族の「名前＝呼び名」（出-fq・2027-01-02・本人の決定）。無ければ空。

    渡すのは名前が出ている人の分だけで、`FAMILY.md` の紹介文は渡さない。2 人に当たる言い方は、だれか決まらないので落とす。
    """
    owners: dict[str, set[str]] = {}
    for m in parse_family_md(family_md):
        for v in aliases_of(m):
            owners.setdefault(v, set()).add(call_name_of(m))
    out: list[str] = []
    # 長い言い方から当て、当たった所は消す（「はなこ」の中の「はな」を、別の人の名前と読まない）
    for v in sorted(owners, key=len, reverse=True):
        if v not in calendar:
            continue
        calendar = calendar.replace(v, "\n")
        if len(owners[v]) == 1 and v not in owners[v]:
            out.append(f"{v}＝{next(iter(owners[v]))}")
    return "、".join(out)


def facts_ctx(
    *,
    saw: bool,
    memories: "list",
    picture: bool = False,
    seen: "str | None" = None,
    past: "list[str] | None" = None,
    arrived: "list[str] | None" = None,
    asked: str = "",
    kind: str = "発話",
    me: str | None = None,
    schedule: str = "",
    common: bool = False,
    mood: str = "",
    names: str = "",
) -> str:
    """この反復でループが知っていることを、そのまま並べる。

    `saw` は役割 `見た` が並びに載ったか（`see` の完了で `_note_record` が付ける）。
    `picture` は主LLM が**画像そのもの**を受け取ったか、`seen` は見た印の文（ラベル列）。
    軽量LLM は画像を持たないので、主LLM が画像を見て語ったことを「与えられていない」と
    誤って違反にしないよう、受け取った事実と写っていたものの名前を渡す（2026-09-12 実機で、
    人が2人見えると正しく語った返事を `no-fake-perception` で差し戻した）。
    `memories` は W に実際に載った記録で、落とされたものは含まない——載らなかった記憶は
    主LLM が見ていないので、それを材料と呼べない。
    `past` は作業状態の過去の記憶の**中身**（`past_rows` が 1 件 `PAST_CHARS` までに切ったもの・記-r）。件数と日付だけでは、記憶にある天気で
    答えた返事が「検索も提示も無いのに事実を言った」（`no-invented-knowledge`）に見えた（2026-09-13）。以前は主LLM が
    使ったと申告した記憶だけを渡していたが、申告は Jev が検査と同じ呼び出しで出すので、過去の列をまるごと渡す。

    `arrived` はこの求めで**届いた結果**（open な版・完了 O の content・出-n）。主LLM が申告
    しなくても事実として渡す——届いたことはループが知っている。**切らない**（1 件
    `ARRIVED_CHARS` まで）。申告した記憶を 200 字で切っていたため、検索結果の「雨のち曇 ·
    最高 · 25 ℃」が見えず「事実に無い」と差し戻された（2026-09-13 15:55）。

    `asked` はこの求めの頼み（`request_text`）。届いた結果の欄の前に、根拠ではないと書いた見出しの下に 1 回だけ書く
    （`kind` が「発話」〔空も〕なら頼み、「機器」なら機器の知らせ〔これも根拠〕、それ以外はきっかけ・知-bn）。結果の欄には
    入れない。`me` はパジュ自身の名前（`me_name`・きっかけの見出しに差し込む・記-x の続き）。渡さなければ `me_name` の
    呼び名が無いときの名前（名前を決めるのは `me_name` だけ）。

    `schedule` は W の頭に毎回載る家族の予定の枠（`schedule_now.schedule_block`・出-eg）。渡していなかったので、そこから
    答えた予定を「根拠が無い」と 3 回差し戻した（2027-01-01 13:49・知-ci）。

    `mood` は、気分を聞かれた回の、いまの気分の数字とふだんの幅（出-fn）。

    `names` は、予定に出ている名前と呼び名の結び付き（`call_names_in`・出-fq）。

    `common` は、だれでも知っていて変わらないことに答える回か（`Request.from_knowledge`）。
    """
    seen_line = (
        "はい（この求めで see を呼んだ）" if saw else "いいえ（この求めで see を呼んでいない）"
    )
    pic = "はい（主LLM は写真そのものを見ている）" if picture else "いいえ"
    if seen:
        pic += f"。印：{seen[:160]}"
    if not memories:
        mem = "0件（『昨日より』『前と違う』と言える材料は無い）"
    else:
        # 想起は口を通るので、受け取るのは `Recalled`（環-e-い）。日付は記録の時刻から作る。
        from ..store import clock

        dates = " / ".join(
            clock.ts_to_date(r.mi.timestamp) if r.mi.timestamp else "?" for r in memories
        )
        low = sum(1 for r in memories if r.confidence < CONF_UNCERTAIN)
        mem = f"{len(memories)}件（{dates}。うち conf<{CONF_UNCERTAIN} が{low}件）"
    if past:
        leaned = "\n".join(f"  - {u}" for u in past)
        leaned_line = (
            f"作業状態の過去の記憶の中身（{len(past)}件・返事の根拠になりうる）：\n{leaned}"
        )
    else:
        leaned_line = "作業状態の過去の記憶の中身：なし"
    if asked:
        # 求めの起点は 発話・機器・情動 の 3 つ（`_NEW_REQUEST_KINDS`）。空は会話（`req.trigger_kind or "発話"` と同じ）。
        head = {"発話": _ASKED_HEAD, "機器": _DEVICE_HEAD}.get(kind or "発話")
        if head is None:
            from ..core.parsing import me_name

            head = _CAUSE_HEAD.format(me=me or me_name(None))
        asked_line = f"\n{head}\n  - {asked}"
    else:
        asked_line = ""
    if arrived:
        got = "\n".join(f"  - {a[:ARRIVED_CHARS]}" for a in arrived)
        arrived_line = f"\n{_ARRIVED_HEAD.format(n=len(arrived))}\n{got}"
    else:
        arrived_line = ""
    schedule_line = f"\n{_SCHEDULE_HEAD}\n{schedule}" if schedule else ""
    names_line = f"\n{_NAMES_HEAD}{names}" if names else ""
    mood_line = (
        f"\nあなたのいまの気分（1 が最大。10 のうちいくつかに直して言ってよい。快＝楽しさ、不快＝嫌な感じ、高ぶり＝気持ちの高ぶり、掌握＝自信）：{mood}"
        if mood
        else ""
    )
    return (
        f"[この反復で分かっていること]\n見たか：{seen_line}\n画像を受け取った：{pic}\n"
        f"作業状態に並んだ記憶：{mem}\n{leaned_line}{mood_line}{schedule_line}{names_line}{asked_line}{arrived_line}"
        f"{_KNOWN_LINE if common else ''}"
    )


def fit_arrived(items: "list[str]", room: int) -> "list[str]":
    """届いた結果を、検査と申告の state の残り `room` 字（出-bw）に収める（出-dg ろ）。

    収まっていればそのまま。超えれば `KEEP_CHARS` 以下の件は残し、それより長い件だけを同じ割合で縮める
    （`KEEP_CHARS` より短くはしない。それでも超えれば Jev が断り、倒し先へ倒れる）。記憶の行（`PAST_CHARS`）は
    `KEEP_CHARS` より短いので、ここでは縮めない。
    """
    items = [a[:ARRIVED_CHARS] for a in items]
    # facts_ctx が足す見出しと行頭（前の改行・見出し・各件の「改行＋  - 」）。
    room -= 1 + len(_ARRIVED_HEAD.format(n=len(items))) + len("\n  - ") * len(items)
    total = sum(len(a) for a in items)
    short = sum(len(a) for a in items if len(a) <= KEEP_CHARS)
    if total <= room or total == short:
        return items
    ratio = max(0, room - short) / (total - short)
    return [a if len(a) <= KEEP_CHARS else a[: max(KEEP_CHARS, int(len(a) * ratio))] for a in items]
