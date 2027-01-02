"""調停器（ARB）：パジュが次に何をするかを自分で決め、反復の出し方を3つへ振り分ける。

**調停器はパジュの心そのものである**（2026-09-05・出-e-に）。エージェントの中に置かれた
部品ではない。以前は「あなたは対話エージェントの内部で、次の一手を選ぶ調停器である」と
名乗らせており、`[あなたは誰か]` で人格を渡しながら次の行で自分を機構として置く食い違いが
あった。**待ってもらう一言と本応答は、同じパジュの2つの出口である**——実機では、本応答が
ですますなのに待ってもらう一言だけタメ口になり、同じ人の言葉として揃わなかった。

正本＝`I内部設計根拠` 段4。**基準は作り込まず軽量LLM の自己判断**とし、調整はプロンプトで
行う（閾値や点数式を置かない）。実測では1ターン 10.5 秒のうち LLM が 10.2 秒を占め、
`recall` を投げるだけの反復にもフルLLM を同期で使っていた。

- **light**：短文で答えきれる会話は軽量LLM が応答して反復を閉じる（フルを起こさない）。
- **full** ：熟慮・想起が要る会話はフルLLM を起こす。**思考の深さ（effort）も軽量LLM が決める**。
- **action**：探すと決まっている反復は、軽量LLM が**どの動作で・何を**調べるかを決めて投げ、
  反復を閉じる。**つなぎの発話（「調べてみるね」）も一緒に返させる**：フルLLM を経由すると
  実測 2.9 秒かかるところ、調停だけなら 0.7 秒で反応が返る（正本③ 段5 の「内部二段」を
  action 分岐へ当てたもの）。

判定できないとき・時間切れは **full／effort=low** へ倒す（2026-09-12 に high から改めた・課題5 G 章）。
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
from typing import Any
from collections.abc import Awaitable, Callable

from ..core.drive_autonomy import PATROL_AXES
from ..core import cl_requests, measure
from ..core.aio import wait_within
from ..core.common_knowledge import is_common
from ..core.utterance_meaning import ASK_BACK_MAX_CHARS
from ..core.schedule_reach import schedule_days
from ..core.skills import Skill, merged, skills_frame
from ..core.inner_state import asks_mood
from ..core.redact import chars
from ..core.wake_window import called_part

logger = logging.getLogger(__name__)

_EFFORTS = ("low", "medium", "high")


# 並びは**キャッシュが前方一致で効く**ことに合わせる。起動中ほぼ変わらないもの（人格・家族・
# 規則）を先に置き、変わるもの（上限の但し書き・時刻・顔ぶれ・人の言葉・作業状態）を後ろへ。
# 実機で調停が 2 秒で返らず時間切れになり、沈黙依頼が読まれないまま倒れた。
#: 安定部（立ち位置＋人格＋家族）は**システム文で渡す**。1本の文字列だったのは
#: `complete()` にシステム文の口が無かったからで、出-e-い でその口を作った。分けると
#: 「安定を先、可変を後」を人が守る必要が無くなり（システム文は常に先）、呼び出し間で
#: 一字一句同じなので前方一致キャッシュが最大限効く。
#: 課題の指示は可変の data と同じプロンプト側に置く。**交互に並ぶ問題はここで消える**
#: ——「口調の注意」が `[いま]` の直後にあるのも、JSON の指示が最後にあるのも、
#: どちらもプロンプト側の話になる。
@dataclass
class Decision:
    """調停の結果。`branch` 以外はその分岐でだけ意味を持つ。"""

    branch: str  # light | full | action
    #: 直前にパジュが答えたことの聞き直し（2026-12-21）。ループが主LLM に 1 行添え、前の答えで調べものを済まさない。
    re_asked: bool = False
    text: str = ""  # light：発話／action：つなぎの一言
    effort: str = "low"  # full：思考の深さ（既定 low・課題5 G 章）
    action: str = "recall"  # action：どの動作で調べるか
    query: str = ""  # action：探す語
    tool_input: "dict | None" = None  # action：道具へそのまま渡す入力（タイマー・知-n）
    # 黙る長さ（分）。0＝黙らない、-1＝頼まれたが長さの指定なし（受け側が既定を当てる）。
    silence_minutes: int = 0
    lift_silence: bool = False  # 黙っていたのを「もう話していいよ」と解かれた
    speaker_claim: str = ""  # 人が名乗った名前（知-w・在席があるときだけ機械が話者に付ける）
    #: 身元の否定（出-am・2026-09-22）。「パパじゃないよ」「ちがうよ」で、否定された呼び方。
    #: 顔ぶれへ**入る**口（名乗り・見立て）に対する、**出る**口である。
    not_person: str = ""
    # 想起の時間軸の基準。人の言葉が時期を指しているとき（「去年の夏の話」）に動かす。
    # 既定（None）は「いま」が基準・幅は Config の既定（3日）。
    time_ref: str = ""  # ISO 8601（例 "2025-08-15T00:00:00"）
    time_span_days: float = 0.0  # 幅＝半減期（日）。0 は指定なし
    #: 聞き取りの確認の預かり（出-cm）。見立てつきで聞き返したときだけ、見立ての動作（`action`）と元の言葉（`utterance`）。
    heard_check: "dict | None" = None
    #: 調停の Jev が「使う」と選んだスキルの名前（環-au）。ループが窓の会話か求めに貯める。
    skills: "tuple[str, ...]" = ()
    #: 軽量LLM の判定で黙った（出-db 段 E）。合図を鳴らした後なので、ループが黙る音を鳴らす（出-dc）。Jev が最初から黙ると
    #: 決めた回（文が空の light）は偽。
    judged_silent: bool = False
    #: パジュの申し出を相手が受けた（出-dj）。ループが主LLM に 1 行添える。
    offer_accepted: bool = False
    #: だれでも知っていて変わらないことに答える回（知-ch）。答えが家の記憶に無いのは当たり前なので、取り違えの検査にかけない。
    from_knowledge: bool = False


#: 確認待ちへの答えの見出し（求めの見出し・ログ・完了の見出しにも使う）。
CONFIRM_QUERY = {"confirm": "「いい」と言われて掛ける", "decline": "確かめたものをやめる"}

# 倒れたときも low（2026-09-12 決定・課題5 G 章）。以前は high で、Sonnet では 2 倍遅かった。
#: 人の発話・機器が起点のとき（返事の型）。
_LEAD_REPLY = "いま人から届いた言葉と、いまの作業状態を見て、次のどれかを選ぶ。"
# 起点が機器（タイマー・アラーム・音楽・調べておいたこと）のとき。返事型のまま渡すと、W の直近にある人の言葉を
# いまの頼みとして読み、鳴ったタイマーの知らせでタイマーを 3 本掛け直した（2026-09-16 実機 17:00）。
# 理由・時刻を落とさない一文は知-bh（2026-10-16）。実機 14:03、30 分で止めた知らせが「音楽を止めました。」になり、理由が落ちた。
# 先回りして調べておいたことの知らせも機器の求めで届く。届く知らせを「タイマー・アラーム・音楽」とだけ書いていたので、試合結果の
# 知らせを「タイマーとアラームのお知らせです。」で始めた（出-em・12/03 09:54・18:15）。中身から話し始めることは知らせの中身に書く（`prefetch.content`）。
_LEAD_DEVICE = (
    "いま届いた知らせ（タイマー・アラーム・音楽・調べておいたこと）と、いまの作業状態を見て、次のどれかを選ぶ。"
    "これは人の言葉ではなく機器からの知らせで、**直近のやりとりは済んだこと**——人の言葉に改めて応じない。"
    "届いた知らせの中身を、短く伝える。知らせにある理由・時刻・何のためは落とさずに入れる。"
)
_HEADING_DEVICE = "[届いた知らせ]"
# 起点が道具の帰り（タイマー・アラーム）のとき（出-x・2026-09-18）。返事型のまま渡すと、「確かめて」の
# 返りを読んでも聞き返さずに `set_timer` を選び直した（実機 14:50・15:28・15:42）。実験（`根拠台帳` §35・
# 3 種の実機 W × 8 回）：この先導文＋想起なし＋返った道具を候補から外す、で 24/24 が light。
# 直近に「うまくできなかった」があるとき（W c）は末尾の一文が無いと 2/8 だった（取り返そうと道具を選ぶ）。
# 文は実験（`scripts/experiment_arbiter_confirm.py` の `LEAD_TOOL_RETURN_2`・出-au 段 5-7d で撤去・履歴にある）のまま。
_LEAD_TOOL_RETURN = (
    "いま**道具から返りが届いた**（作業状態の最上部）。人に届いた言葉ではない。返りを見て、次のどれかを選ぶ。"
    '返りが人に伝える文（「掛けた」「確かめて：「…」」「動いている」）なら、その文を **"light"** でそのまま、'
    "または相手に合わせて言い換えて伝える。返りが「確かめて」なら聞き返すだけでよい——**掛け直しはあなたの仕事ではない**"
    '（「いい」と言われたら別の仕組みが掛ける）。指示があいまいで確かめたいことがあれば、それも "light" で聞く。'
    '別の道具が要るときだけ "action"。'
    "直近のやりとりに「うまくできなかった」「まだ掛かっていない」があっても、**取り返そうとして道具を選ばない**。"
    "道具は既に返っている（最上部）。取り返すのは、返りをきちんと伝えることで足りる。"
    "同じ失敗が続いていれば、そのことを一言添えてよい。"
    "「した」と言えるのは、道具の返りにそう書いてあるときだけ。返りが断り（動いている・止めてから・無い）なら、"
    "その断りをそのまま伝える。返りに無いことを、したと言わない。"
)
_HEADING_TOOL_RETURN = "[道具から返ったもの]"
_HEADING_REPLY = "[人の言葉]"

#: 道具が要る頼みの手がかり〔仮・2026-09-15〕。light で「できました」と言わせないための機械の守り
#: （実機 22:47「３分のタイマーをかけて」に light が「タイマーをセットしました」と答え、掛かっていなかった）。
_NEEDS_TOOLS = re.compile(
    r"タイマー|アラーム|ストップウォッチ|測って|計って|分後|秒後|時に(起こ|教え|知らせ|呼ん)|止めて|ストップ|覚えて(おい|て)|"
    r"予定(は|を|ある|入って)|スケジュール"
)


def _as_dict(value) -> "dict | None":
    """dict か、JSON の文字列としての dict を dict に。それ以外は None。"""
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip().startswith("{"):
        try:
            got = json.loads(value)
        except json.JSONDecodeError:
            return None
        return got if isinstance(got, dict) else None
    return None


def needs_tools(utterance: str) -> bool:
    """道具が要る頼みか（light で答えてはいけない）。"""
    return bool(_NEEDS_TOOLS.search(utterance or ""))


_ZEN = str.maketrans("０１２３４５６７８９", "0123456789")
_Q_AFTER = re.compile(r"(\d+(?:\.\d+)?)\s*分(?:後|間)?")
_Q_AT = re.compile(r"(\d{1,2})\s*(?:[:：時]\s*(\d{1,2})?|時)\s*(半)?")


def timer_input_from_query(query: str) -> "dict | None":
    """調停が `tool_input` でなく `query` に「1分」「7時 起こす」と書いてきたときに入力を作る（実機 23:13）。

    「N 分」→ `after_minutes`、「H 時（半／M 分）」→ `at`。残りの語が label。読めなければ None。
    """
    q = (query or "").translate(_ZEN).strip()
    m = _Q_AFTER.search(q)
    if m:
        rest = (q[: m.start()] + q[m.end() :]).strip(" 　、。に")
        return {"after_minutes": float(m.group(1)), "label": rest or "タイマー"}
    m = _Q_AT.search(q)
    if m:
        hour = int(m.group(1))
        minute = int(m.group(2) or 0) + (30 if m.group(3) else 0)
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            rest = (q[: m.start()] + q[m.end() :]).strip(" 　、。に")
            return {
                "at": f"{hour}:{minute:02d}",
                "label": rest or "アラーム",
            }  # 何時に＝アラーム（知-q）
    return None


#: 情動が起点のとき（自分の行動を決める型・情-e）。自発なので、許可も理由も要らない。
#: つなぎは書かせない（つなぎは相手への返事の前置き）。
_LEAD_SELF = (
    "いま自分の中から湧いたことと、いまの作業状態を見て、何をするかを決める。"
    "これは自分がしたくなったことで、誰かに頼まれたのではない。**許可は要らない。理由も要らない。**"
    "誰かに断ったり、待ってもらったりしない。"
    # 出-q（2026-09-15 実機）：自発の求めに、済んだ入室と自分の挨拶が『直近のやりとり』として
    # 載る。これを「いま起きたこと」と読んで挨拶をやり直した（「パパ、おかえりなさい」×2）。
    "**直近のやりとりは済んだこと**。入室・挨拶・終わった話に改めて反応しない。"
    "相手が話を切り上げていたら（「もういいや」「後で」）黙る。言うのは新しいことがあるときだけ。"
)
_HEADING_SELF = "[いま湧いたこと]"

_FALLBACK = Decision(branch="full", effort="low")
#: W が無いときに Jev への文へ書く言葉。
_NO_WORKSPACE = "（なし）"

#: MCP の同期の道具（動作名 → 見出し・説明）。候補に載せるのは繋がっているときだけ。
_EXTRA_ACTIONS: dict[str, tuple[str, str]] = {
    # 深く調べる（出-dh・2026-11-02）。別モデルが調べて考え、答えは完了で届いてそのまま話す。使えるとき・この求めでまだ
    # 使っていないときだけ、ループが候補に入れる（1 つの求めで 1 回まで）。
    "deep_research": (
        "",
        '"deep_research"（高度な別のモデルに、時間をかけてじっくり調べて考えてもらう。深く考えて調べることをはっきり'
        "頼まれたとき。query に、頼まれたことを短く書く）",
    ),
    # 天気（知-bx）。気象庁とウェザーニュースの予報を読む。検索に任せない。
    "get_weather": (
        "天気予報を見る",
        '"get_weather"（気象庁とウェザーニュースの天気予報を見る。3 か月先までの見通しも。'
        '場所を言われたら tool_input に {"place": "その場所のある市区町村（〇〇県〇〇市）。県だけなら県庁のある市。同じ名前の場所がいくつもあって決められなければ「不明」", '
        '"called": "言われたとおりの場所の名前"}。「大阪は？」「そこは？」のように前の天気の話の続きなら、場所を窓の会話から補う。天気を聞く言葉で場所を言われていないとき、「家」「ここ」「外」としか言われていないときは、予定や記憶に場所があっても {} だけを書く）',
    ),
    # サッカーの試合（知-by）。家族が見ている大会と代表の結果・日程・順位。検索に任せない。
    "get_football": (
        "サッカーの試合を見る",
        '"get_football"（家族が見ている大会と代表の試合の結果・日程・順位を見る。'
        'tool_input に {"kind":"結果|日程|順位"}。チームが分かれば "team" にそのチームの英語の綴りの一部）',
    ),
    # ニュースの見出し（知-ca）。Google ニュースのトピックのいまの見出し。決まった物事を詳しく知るのは検索。
    "get_news": (
        "ニュースの見出しを見る",
        '"get_news"（Google ニュースのいまの見出しを見る。tool_input に {"topic":"トップニュース|日本|世界|ビジネス|'
        '科学＆テクノロジー|エンタメ|スポーツ|ローカル"}。書かなければトップニュース）',
    ),
    "house_rules": (
        "家の決まりを見る",
        '"house_rules"（家の決まり・ゲームをしていい曜日・帰宅時の約束を引く。query は要らない）',
    ),
    # 見出しが空のものは query が要る。`family_schedule` の query は**日数**（期間つきの求め）。
    "family_schedule": (
        "",
        '"family_schedule"（家族の予定・今日／明日の予定・何時から、を引く。'
        "query に今日から何日ぶんかを数字だけで書く：1〜14・今日＝1・明日＝2・今週＝7）",
    ),
    # 見出しが空のものは query が要る（探す語を query に書く）。
    # Notion と Vault の書き分け（2026-09-15）：Notion は**家の目次・日次記録・Todo**（速い）、
    # Vault は**本人の考え・経緯・検討の中身**（数十秒）。両方に「記録・経緯」と書くと Notion に
    # 寄る（実機で「コーチングどうなった？」が 2 回とも Notion へ行った）。
    "notion_search": (
        "",
        '"notion_search"（家の目次・日次記録・Todo を探す。「〜は書いてある？」「何をやることになってる？」。'
        "探す語を query に）",
    ),
    "journal": (
        "日次記録を見る",
        '"journal"（持ち主の日ごとの記録・最近よく眠れているか・調子。query は要らない）',
    ),
    # タイマー（知-n）。**調停が自分で掛ける**——道具の入力を `tool_input` に書く。掛かったら完了が
    # 戻り、調停が light で「掛けたよ」と言える（主LLM は起きない）。「確かめて」が返ったら light で聞く。
    "set_timer": (
        "",
        '"set_timer"（タイマー＝何分後に鳴る。tool_input に {"after_minutes": 3, "label": "何のため"}。'
        "返りが「確かめて」や「聞く」なら文をそのまま伝えて一度聞くだけ（掛け直しは要らない）。同時に 1 本）",
    ),
    # ストップウォッチ（知-u・2026-09-18）。タイマーとは別物——鳴らない・確認しない・黙らない。
    "start_stopwatch": (
        "",
        '"start_stopwatch"（ストップウォッチ＝「今から測って」「何分かかるか測って」。tool_input に {"label": "何を"}。同時に 1 本）',
    ),
    "stop_stopwatch": (
        "",
        '"stop_stopwatch"（ストップウォッチを止めて測った長さを言う。「ストップ」「何分だった？」。tool_input に {"id": 番号か "all"}。番号は [ストップウォッチ] の枠）',
    ),
    "cancel_timer": (
        "",
        '"cancel_timer"（「タイマー止めて」「やっぱりいい」。tool_input に {"id": 番号か "all"}。番号は [タイマー] の枠）',
    ),
    # 一時停止・再開（知-o 段 4・2026-09-18）。聞かないあいだも通る操作の言葉。
    "pause_timer": (
        "",
        '"pause_timer"（「一時停止」「ちょっと止めといて」。tool_input に {"id": 番号か "all"}）',
    ),
    "resume_timer": (
        "",
        '"resume_timer"（「再開」「続けて」。tool_input に {"id": 番号か "all"}）',
    ),
    # アラーム（知-q・2026-09-18）。タイマーとは別物——何時に。黙らない・聞かない状態にしない。
    "set_alarm": (
        "",
        '"set_alarm"（アラーム＝何時に鳴る。「7 時に起こして」。tool_input に {"at": "7:00", "label": "何のため"}。'
        "返りが「確かめて」なら理由を伝えて一度聞くだけ（掛け直しは要らない）",
    ),
    "cancel_alarm": (
        "",
        '"cancel_alarm"（「アラーム止めて」「明日の起こすのやめて」。tool_input に {"id": 番号か "all"}。番号は [アラーム] の枠）',
    ),
    # 行き先（課題9 §8.15）。車の中の端末の求めでだけ候補に載る。
    "set_destination": (
        "",
        '"set_destination"（車の画面に行き先を出す。tool_input に {"name": "言われた行き先の名前をそのまま（家・会社も）"}。'
        '行き先を消してと言われたら {"clear": true}。場所の名前が言葉にも直前のやりとりにも無ければ {}）',
    ),
    # 音楽（知-ak 段 6・2026-10-07）。タイマーと同じく**調停が自分でかける**——道具の入力を `tool_input` に書く。
    # 載せていなかったので、調停は音楽を選べず、主LLM へ倒れたときだけ鳴らしにいった。
    "play_music": (
        "",
        '"play_music"（音楽をかける。「〇〇かけて」。tool_input に {"name": "言われた名前", "order": "ランダム か 順番"}。'
        "order は言われたときだけ。曲名を言われていなければ name は空（止まっていた続きをかける）。"
        # 「プレイリスト」と言われたら種類を書かせる（知-at）。書かないと Spotify 全体の検索が既定の「曲」で探した。
        '「プレイリスト」と言われたら tool_input に "kind": "プレイリスト" を足し、name からは「プレイリスト」の語を外す。'
        "[音楽] の枠が「いまは何も鳴っていない」なら、前にかけたことがあってもかける）",
    ),
    "stop_music": (
        "",
        '"stop_music"（音楽を止める。「止めて」「音楽消して」。tool_input は {}）',
    ),
    "next_track": (
        "",
        '"next_track"（次の曲へ。「次の曲」「飛ばして」。tool_input は {}）',
    ),
    "music_volume": (
        "",
        '"music_volume"（音楽の音量を変える。「大きくして」「小さくして」。tool_input に {"how": "大きく か 小さく"}）',
    ),
    # 確認待ちへの答え（出-y・2026-09-18）。[確認待ち] が作業状態の最上部にあるときだけ候補に載る。
    "confirm": (
        CONFIRM_QUERY["confirm"],
        '"confirm"（[確認待ち] の問いに「いい」「うん」「お願い」と答えた。tool_input は要らない）',
    ),
    "decline": (
        CONFIRM_QUERY["decline"],
        '"decline"（[確認待ち] の問いに「やめて」「いらない」「今はいい」と答えた。tool_input は要らない）',
    ),
    # 個人ティアの記録（知-g-い）。候補に載るのは本人が頼んだ求めだけ（話者ゲート・`_extra_actions`）。
    "vault": (
        "",
        '"vault"（いま話している人の**考え・経緯・検討の中身**を、本人の記録に日本語の質問文で聞く。'
        "「なぜそう決めた？」「あれどうなってた？」「どっちにするか迷ってた件」。目次や Todo ではない。"
        "数十秒かかる。質問文を query に）",
    ),
}

#: `see` の見出しは入力に依らず固定（`event_loop._query_label`）。調停が投げても主LLM が
#: 投げても同じ鍵になり、「すでに調べた語は投げない」の抑止がそのまま効く。
SEE_QUERY = "目の前を見る"
#: `look` の見出し（query）。(c) 分岐は query が空だと full へ落ちるので、固定の語を入れる。
LOOK_QUERY = "首を向ける"


def assemble(
    data: dict, *, can_see: bool = False, origin: str = "発話", extra_actions: tuple[str, ...] = ()
) -> Decision | None:
    """Jev の判定と軽量LLM の文章をまとめた辞書から `Decision` を組み、**機械の守り**を通す（出-au 段 5-7d）。

    守りは、判定と文章を 1 回の軽量LLM に同居させていたころ（`_parse`）のまま移した。道具名の書き換え、候補に照らす、
    情動のつなぎを捨てる、分岐に要るものが無ければ倒す。読めない・守りに掛かったら None（呼び手が full へ倒す）。
    """
    branch = str(data.get("branch", "")).strip().lower()
    if branch not in ("light", "full", "action"):
        return None
    effort = str(data.get("effort", "low")).strip().lower()
    if effort not in _EFFORTS:
        effort = "low"
    # `text` は `light` の返事の欄。つなぎ（`filler`）は書かせなくなった（出-cl 段 2・2026-10-15）。
    text = str(data.get("text", "") if branch == "light" else "").strip()
    try:
        silence_minutes = int(data.get("silence_minutes", 0))
    except (TypeError, ValueError):
        # 読めない値で黙り込むと、解けるまで何も言えなくなる。
        silence_minutes = 0
    time_ref = str(data.get("time_ref", "") or "").strip()
    try:
        time_span_days = float(data.get("time_span_days", 0) or 0)
    except (TypeError, ValueError):
        time_span_days = 0.0
    query = str(data.get("query", "")).strip()
    action = str(data.get("action", "")).strip() or "recall"
    tool_input = _as_dict(data.get("tool_input"))
    if tool_input is None and _as_dict(query) is not None:
        # 軽量LLM（Gemini）は tool_input を JSON の**文字列**として query に書く（実機 08:59〜09:00）。
        tool_input, query = _as_dict(query), ""
    allowed = (
        ("recall", "search_deferred", "fetch_deferred")
        + (("see", "look") if can_see else ())
        + tuple(a for a in extra_actions if a in _EXTRA_ACTIONS)
    )
    if action not in allowed:
        action = "recall"
    if action == "see":
        query = SEE_QUERY  # 見出しは固定。`(c)` 分岐は query が空だと full へ落ちる
    elif action == "look":
        if not tool_input and query:
            # 向き（右・左・上・下）か定点の名前を query に書いてきたときは、それを入力にする。
            from ..poses import DIRECTIONS

            tool_input = {"direction": query} if query in DIRECTIONS else {"pose": query}
        query = LOOK_QUERY
        text = ""  # 首を回すだけなので断らない（つなぎを言うと 2 回出る）
    elif action in _EXTRA_ACTIONS and _EXTRA_ACTIONS[action][0]:
        query = _EXTRA_ACTIONS[action][0]  # 見出しが固定の道具。query が要るものはそのまま
    elif action == "search_deferred" and query and not tool_input:
        source = str(data.get("source", "") or "").strip().lower()
        when = str(data.get("when", "") or "").strip()
        tool_input = {"query": query} if source in ("brave", "tavily") or when else None
        if tool_input is not None and source in ("brave", "tavily"):
            tool_input["source"] = source  # 担い手を書いたときだけ（知-am）
        if tool_input is not None and when:
            tool_input["when"] = when  # いつの事実か（出-ef）。読み方は `deferred_search.period_of`
    elif action == "family_schedule" and not query:
        query = "1"  # 日数を書き忘れても action は落とさない（今日だけ・主LLM が呼び直せる）
    if action == "set_timer" and tool_input and set(tool_input) == {"id"}:
        action = "cancel_timer"  # 入力が id だけなら止める意図（「ストップ」に set_timer と書いた・実機 08:59）
    if action == "start_stopwatch" and tool_input and set(tool_input) == {"id"}:
        action = "stop_stopwatch"
    if (
        action == "set_timer"
        and tool_input
        and tool_input.get("at")
        and not tool_input.get("after_minutes")
    ):
        action = (
            "set_alarm"  # 何時に、はアラーム（別物・2026-09-18）。調停が set_timer に書いても直す
        )
    if action in ("confirm", "decline"):
        tool_input, text = (
            {},
            "",
        )  # 引数は無い。機械が預かった入力で掛ける／捨てる。道具は 0.1 秒で返る
    if action in (
        "set_timer",
        "start_stopwatch",
        "cancel_timer",
        "pause_timer",
        "resume_timer",
        "set_alarm",
        "cancel_alarm",
        "stop_stopwatch",
    ):
        # 見出し（同語二度投げの鍵）は label か id。tool_input が無ければ query から作る。
        if not tool_input and query:
            if action in ("set_timer", "set_alarm"):
                tool_input = timer_input_from_query(query)
                if tool_input and "at" in tool_input:
                    action = "set_alarm"
                elif tool_input and action == "set_alarm":
                    action = "set_timer"
            elif action == "start_stopwatch":
                tool_input = {"label": query}
            else:
                tool_input = {"id": query}
        if not tool_input:
            return None  # 掛けられない → full へ（主LLM が道具で掛ける）
        query = str(tool_input.get("label") or tool_input.get("id") or query or action).strip()
        # 道具は 0.1 秒で返る。つなぎを言うと、返りを見て言う一言と同じ文が 2 回出る（実機 08:59）。
        text = ""
    if action == "set_destination":
        # 名前が書けていなくても投げ、道具が「どこまで行くのかを聞く」と返す。主LLM に回すと、記憶に何も無いまま着く時間を
        # 作った（2026-12-26 の箱）。道具はすぐ返るので、つなぎは言わない。
        tool_input = tool_input or {}
        query, text = str(tool_input.get("name") or "").strip() or action, ""
    if action in _MUSIC_ACTIONS:
        # 音楽の道具は語ではなく道具の入力（曲の名前）を受ける。語が空のまま残ると「動作なのに語が無い」で倒れ、
        # Jev が play_music を選んでも必ず主LLM に回っていた（2026-10-09・出-ay 段 4-2）。タイマーと同じく入力から語を作る。
        tool_input = tool_input or {}
        query = str(tool_input.get("name") or query or action).strip()
        text = ""
    if action not in allowed:
        # **書き換えた後にも候補に照らす**（出-ag-ろ 穴 1）。上の書き換えは候補に照らした後で
        # 道具名を変えるので、返りの反復で外した `set_timer` が `set_alarm` から戻ってきた
        # （実機 2026-09-21 17:34・反復 2）。直接書いたときと同じく、読めない選択として倒す。
        return None
    # 情動が起点なら、light 以外の text（つなぎ）は捨てる。自発の行動に断りは要らない（情-e）。
    if origin == "情動" and branch != "light":
        text = ""
    # 分岐に必要なものが無ければ判定できていない＝倒す。**情動が起点の light で text が空は
    # 「黙る」の正当な返事**（候補文が「text を空にすれば黙る」と言っている）——倒さない
    # （出-w・2026-09-18 12:28 実機：フルへ倒れて主LLM が無駄に回った）。発話が起点なら
    # 返事しないのは判定できていないので従来どおり倒す。
    if branch == "light" and not text and origin != "情動":
        return None
    if branch == "action" and not query:
        return None
    return Decision(
        branch=branch,
        text=text,
        effort=effort,
        action=action,
        query=query,
        tool_input=tool_input,
        silence_minutes=silence_minutes,
        lift_silence=bool(data.get("lift_silence", False)),
        speaker_claim=str(data.get("speaker_claim", "") or "").strip(),
        not_person=str(data.get("not_person", "") or "").strip(),
        time_ref=time_ref,
        time_span_days=max(0.0, time_span_days),
    )


def _watch_late(call, started: float, prompt_len: int) -> None:
    """打ち切ったあとの呼び出しを裏で待ち、実際にかかった秒数を残す。

    応答には使わない（もう倒してある）。時間切れの値を決めるための計測だけが目的。
    """

    async def _wait() -> None:
        try:
            await call
        except Exception:  # noqa: BLE001
            logger.debug("遅れて返るはずの調停が失敗した")
            return
        logger.info(
            "調停が遅れて返った：%.2f 秒（プロンプト %d 字）",
            time.monotonic() - started,
            prompt_len,
        )

    task = asyncio.ensure_future(_wait())
    # 参照を残さないと GC に回収されうる。終わったら自分で外れる。
    _LATE_TASKS.add(task)
    task.add_done_callback(_LATE_TASKS.discard)


_LATE_TASKS: set = set()


# Jev に渡す状態の文の注意（出-ay 段 5c で、古い分岐の言葉 light・full・action を使わない言い方に直した）。
_THINKING_NOTE = """
この件で答えを組み立てるのは {round} 回目である。回を重ねても材料が増えていないなら、
それはもう分からないということなので、**これ以上は調べず**、いまある材料で答えるほうへ回す。
"""

_CAPPED_NOTE = """
これ以上は調べられない（反復の上限に達した）。調べ直すことはできず、いまある材料で答えることになる。
"""

#: Jev に渡す状態の文の先導文（出-ay 段 5c・2026-10-10 本人の決定ア）。起点ごとに「いま何が起きたか」だけを言う。
#: 何を選ぶかは問いの側が言うので、ここには選び方を書かない（古い分岐の「次のどれかを選ぶ」と目安は外した）。
#: 軽量LLM の先導文（`_LEAD_REPLY` など・書くときの指示）は別に持つ。
#: 機器に並べるのは調停に届く知らせだけ。人の出入りとメモは記録するだけで届かない（知-bh・2026-10-17）。
_JEV_LEAD = {
    "発話": "いま人から言葉が届いた。",
    "完了": "いま自分の動作の結果が届いた（作業状態の最上部）。人に届いた言葉ではない。",
    "情動": (
        "いま自分の中から湧いたことがある。これは自分がしたくなったことで、誰かに頼まれたのではない。"
        "**許可は要らない。理由も要らない。**"
        "**直近のやりとりは済んだこと**。入室・挨拶・終わった話に改めて反応しない。"
    ),
    "機器": (
        "いま機器から知らせが届いた（タイマー・アラーム・音楽・調べておいたこと）。人の言葉ではない。"
        "**直近のやりとりは済んだこと**。"
    ),
}


# ── Arbiter：判定は Jev、文章は軽量LLM（出-au 段 5-7・`設計方針_判定の段` v0.4 §2.2.2） ──────────────


@dataclass
class ArbiterInput:
    """調停の材料。ループ（`_decide`）が組んで渡す。"""

    utterance: str
    workspace_ctx: str
    #: 名前で呼ばれた発話か（`_req.named`）。文脈に合わない言葉でも黙らずに読み直す（出-db 段 B）。
    named: bool = False
    #: ロボットの呼び名（`ME.md`）と直近のやりとり（3 往復。窓の中なら窓の会話）。軽く返すか黙るかの判定（出-db 段 E）は、
    #: 2026-12-19 から Jev と同じ状態を読み、直近のやりとりは Jev の W が組めないときの予備にだけ使う。
    agent_names: tuple[str, ...] = ()
    recent_ctx: str = ""
    #: 窓の会話の全部（環-ar 段 C）。書き手の文で、起点の言葉のすぐ前に置く。窓の外・行がまだ無ければ空。
    window_ctx: str = ""
    #: 発話の調停が Jev へ送った状態（調停が自分で入れる）。返すか黙るかの判定は、これを組み直さずに読む。空なら組む。
    jev_state: str = ""
    #: パジュ用のスキルの候補（`skills/`・環-au）と、すでに載せているものの名前（窓の中なら窓が閉じるまで）。
    skills: "tuple[Skill, ...]" = ()
    active_skills: "tuple[str, ...]" = ()
    #: キーボードで打った言葉か。テレビも崩れた書き起こしも来ないので、軽く返すか黙るかの判定はしない（出-db 段 E）。
    typed: bool = False
    present_ctx: str = ""
    now_ctx: str = ""
    origin: str = "発話"  # 発話／機器／情動
    #: 気分の数字と家のふだんの幅（`core/inner_state.mood_words`・記-al 決定 139）。家族の言葉の回だけ入れる。空なら
    #: 沈んで黙るかを聞かない。
    mood_ctx: str = ""
    #: 頼んだ人の名前を呼んだ直後の言葉に添える 1 行（環-bw）。軽い返事の決まりに足す。空なら足さない。
    after_call: str = ""
    #: 沈んで黙るかの基準：晩ごとに測る掌握の下側 5％点（`UsualRange.quiet_dom`・記-al 決定 158）を「掌握 0.44」の形で。
    #: 家族の言葉の回だけ入れる。空なら沈んで黙るかを聞かない。
    quiet_line: str = ""
    #: いまの掌握（「0.46」の形）。返すか黙るかの判定には、快や不快を見せず、これと `quiet_line` だけを渡す（2026-12-20 本人
    #: 「判定の文をもう少し直して試す」・決定 157）。家族の言葉の回だけ入れる。
    hold_now: str = ""
    capped: bool = False
    thinking_round: int = 1
    can_see: bool = False
    extra_actions: tuple[str, ...] = ()
    #: 頼める助手の名前と受け持ち（環-bs・口から読んだ名簿）。「cl に頼む」の説明に足す。
    helpers: "tuple[tuple[str, str], ...]" = ()
    #: この求めで回数を使い切った動作（出-dg ろ）。結果が返ったときの候補から外す。
    spent_actions: frozenset[str] = frozenset()
    #: この求めで、いま返った答えのほかにも道具を使ったか（失敗も思い出しも数える。伝え漏らさないほうを取る・環-bs）。
    other_lookups: bool = False
    #: 動作の結果を待つあいだに、家族が言い足したか（`Request.added`・出-fr）。決まった一言で閉じると、その言葉に答えない。
    added: bool = False
    #: この求めに、結果の届いた調べものがあるか（出-dh）。使い切ったあとの失敗を「使い切った」と同じに分けるのに使う。
    search_arrived: bool = False
    #: この求めに、結果のまだ届いていない調べもの（search_deferred・deep_research）があるか（出-dl）。調べもの中は
    #: 「調べています」が正しいので、軽い返事が約束しているかを聞かない。
    search_in_flight: bool = False
    tool_return: bool = False
    timer_active: bool = False
    #: `[タイマー]` の枠（残り・鳴る時刻・一時停止中か、直前 180 秒に鳴った・止めたもの）。どれも無ければ空。
    #: 軽く返す文にも添える（ウの 3・2026-11-13）。
    #: 枠は主LLM にしか載らず、軽量LLM は「パジュ、あと何分？」に残りを知らずに答えることになっていた。
    timer_ctx: str = ""
    family_md: str = ""
    people_md: str = ""  # 家族以外で知っている人（`PEOPLE.md`・知-ab）
    family_now: str = ""  # 家族のいまの様子（`[家族のいまの様子]`・知-ad）
    current_speaker: str = ""
    silenced: bool = False
    #: 入口で黙るのを解いた言葉か（出-dz）。意味で読み直さず軽く返す。
    lifted: bool = False
    #: 黙っていたあいだに聞いたことの数（情-h の `Request.heard_while_silent`）。解いた言葉の求めで、あれば主LLM が返す。
    heard_while_silent: int = 0
    self_understanding: str = ""
    self_image: str = ""
    season_env: str = ""
    # 情動のうち話しかける軸（bond）。light の文を話しかけにする（出-at）
    talking: bool = False
    #: 話しかけるときに勧めてよい曲（`[音楽のおすすめ]`・知-aq）と誘ってよい遊び（`[遊びのおすすめ]`・環-ba）。主LLM にしか
    #: 載らず、軽く話しかける文では勧められなかった。
    suggestion_ctx: str = ""
    #: この反復で道具から返ったもの（名前・失敗の印・結果の文）。完了を機械で分けるのに使う（出-ay 段 4-2）。
    returned: "tuple[tuple[str, bool, str], ...]" = ()
    #: 情動の求めで発火した軸（seeking・safety・bond）。情動を軸で決めるのに使う（出-ay 段 4-3）。
    fired_axis: str = ""
    #: 「前に自分から話しかけたのは N 分前。」（`core/self_talk.note`・出-ee）。bond の求めだけ。Jev の [いま湧いたこと] の頭に載せる。
    self_talk_note: str = ""
    #: 気分の数字とほかの情動の行（主LLM が見る `[内部状態(PI)]` と同じ・決定 164）。情動の求めの最初の判断だけ入れる。W を選ぶ
    #: ときに使った気分なので、W と一緒に見せる。気分でどれを選ぶかの指示は書かない。
    pi_ctx: str = ""
    #: 自尊が「低い」か（`expectation.esteem_band`・記-al 決定 123）。低いときだけ、作業状態の頭に自尊の行を置き、
    #: bond の求めと結果の問いに整理ヘの文を足す。高い、ふつうのときは今のまま（決定 118、123）。
    esteem_low: bool = False
    #: いまの音楽の様子を読む口（非同期・出-bf）。「いま何の曲？」に答えるときだけ呼ぶ。無ければ読めなかったとして答える。
    music_status: "Callable[[], Awaitable[dict | None]] | None" = None
    #: 音楽が鳴っているか（知-bq）。鳴っているあいだは、曲名の無い play_music（止まっていた続きをかける）を使わない。
    music_playing: bool = False
    #: Jev へ送る W を返す口（`Workspace.for_jev_arbiter`・出-bw）。W に使える字数を渡すと、重なりを除き、超えたぶん
    #: 記憶を一度に外した W を返す。収まらなければ None。無ければ `workspace_ctx` をそのまま測る。
    jev_workspace: "Callable[[int], str | None] | None" = None
    #: Jev へ送る起点の言葉（情動の [いま湧いたこと] から、いま返った結果の本文を外したもの・出-bw）。空なら `utterance`。
    jev_utterance: str = ""
    #: Jev へ送る文の字数の上限（`AgentConfig.jev_state_max_chars`・出-bw）。
    jev_max_chars: int = 28_000
    #: 確認待ちの問いの文（知-o・2026-10-13）。空でなければ、会話の求めは意味の道を通らず 3 択だけで決める。
    confirm_question: str = ""
    #: 答えになっていない言葉への決まった促し（`confirm_state.prompt_text`）と、前に促してから間隔が空いたか。
    confirm_prompt: str = ""
    confirm_prompt_due: bool = False
    #: 聞き取りの確認の預かり（出-cm・2026-10-15）。見立ての動作が空でなければ、会話の求めはまず 3 択で読み、はいなら
    #: 見立ての動作を元の言葉で書いて投げる。問いの文は聞き返しで言った文。
    heard_check_action: str = ""
    heard_check_utterance: str = ""
    heard_check_question: str = ""
    #: パジュが直前にした申し出の文（出-dj）。次の 1 回の返事で、同じ窓のあいだだけ渡る（ループの `_take_offer`）。
    offer_question: str = ""
    #: 申し出が「深く調べましょうか？」なら、はいで投げる入力（元の頼み・届いた調べものの結果・出-dh 段 2）。空なら主LLM へ。
    offer_deep: "dict | None" = None


#: 動作の短い説明（軽量LLM に、決まった動作として渡す・`_action_note`）。
_BASE_ACTIONS = {
    "recall": "自分の記憶（家族の出来事・過去の会話）を探す",
    "search_deferred": "インターネットで世の中のこと（ニュース・調べもの）を調べる",
}
_QUIET_MINUTES = {"default": -1, "5": 5, "10": 10, "15": 15, "30": 30, "60": 60}


#: 音楽の道具（語ではなく道具の入力を受ける・`assemble` が入力から語を作る）。
_MUSIC_ACTIONS = frozenset({"play_music", "stop_music", "next_track", "music_volume"})

#: 完了の 2 回目の説明（出-ay 段 4-2）。道具は `_action_note` の説明を使う。
_COMPLETION_TEXT: "dict[str, str]" = {
    "silent": "黙る（結果を持っていれば足りる）",
    "tell_light": "結果を短く伝える",
    "reply_light": "結果をもとに短く返す",
    "talk_light": "結果をもとに、家族に短く話しかける",
    "reply_full": "結果を読んで、考えて返す",
    "talk_full": "記憶を踏まえて、考えて話しかける",
}
#: 自分から見回る先。部屋はカメラがあるとき、天気（知-bx）・サッカーの試合（知-by）・ニュースの見出し（知-ca）は道具が繋がって
#: いるときだけ並べる。検索に天気や試合を任せると、古い話で知らせる。
_PATROL_ACTIONS = ("look", "get_weather", "get_football", "get_news", "search_deferred")
#: 情動の軸 → 2 回目に並べる動作（出-ay 段 4-3・本人の表）。rest は調停に来ない（REST の内省パス）。
_AFFECT_ACTIONS: "dict[str, tuple[str, ...]]" = {
    # 見回りの先は SEEKING と SAFETY で同じ（決定 162・2026-12-22 本人）。違いは内なる声の文で出す。
    "seeking": _PATROL_ACTIONS,
    "safety": _PATROL_ACTIONS,
    # bond の黙るは、少し前に自分から話しかけていたとき（出-ee・2026-12-02・本人の決定 A）。前の話しかけの間は
    # `self_talk_note` が [いま湧いたこと] の頭に載せる。
    "bond": ("talk_light", "talk_full", "silent"),
}
#: 情動の 2 回目だけの説明（完了の `_COMPLETION_TEXT` より先に引く）。jev-1.14.0 で言い方を 3 通り比べて選んだ（出-ee）。
#: 自尊が低いときに作業状態の頭に置く行（記-al 決定 123・12 月 16 日に試した形のまま）。
_ESTEEM_LOW_LINE = "[内部状態(PI)] 自尊 低い\n\n"
#: 自尊が低いときに bond の求めと結果の問いに足す文（整理ヘ・決定 121〜123・12 月 16 日に試した文のまま。jev-1.14.0、
#: 各 5 回：自尊「低い」と組むと 黙る 0.52〜0.71、しっかり話す 0.00〜0.11、結果のあと短く返す 0.66〜0.72）。
#: 「とても高いとき」の句は、低いときにしか足さないので効かない。
_ESTEEM_LOW_NOTE = (
    "[内部状態(PI)] の自尊が高いか、書かれていないなら、この文は無視する。自尊がふつうのときは少し、低いときはもっと、"
    "うまくいく見込みを低く見て、うまくいかないことを避けたくなる。自分から話しかけて相手の機嫌を損ねることにも迷いが出て、"
    "黙るほうを選ぶ割合が上がる。頼まれたことには、知っていることが少ないほど、手間をかける動作（調べに行く、調べ直す、"
    "考えて返す）を控えめに選ぶ。ただし控えめなときでも、ときどきはしっかり話しかけたり、考えて返したりする。"
    "自尊がとても高いときは、その逆に、手間をかける動作やしっかり話しかけることを選ぶ割合が上がる。"
    "どの場合も、選ばないのではなく、選ぶ割合を変える。"
)


def _with_esteem(question: dict, low: bool) -> dict:
    """自尊が低いときだけ、問いの指示に整理ヘの文を足す（決定 123）。低くなければ問いをそのまま返す。"""
    if not low:
        return question
    return {**question, "instructions": f"{question['instructions']}\n{_ESTEEM_LOW_NOTE}"}


_WEATHER_USE = (
    "天気予報（気象庁とウェザーニュース）は家族の外出や洗濯の役に立つので、いつも気にかけている。"
)
_AFFECT_TEXT: "dict[str, str]" = {
    "look": "カメラの首を向けて、部屋のいまの様子を見る",
    "search_deferred": "家族が気にかけていることを、ネットで検索して調べる",
    "silent": "黙る（前に自分から話しかけてから、まだ間がない）",
    "get_weather": "天気予報（気象庁とウェザーニュース）を見る",
    "get_football": "家族が見ているサッカーの試合の結果・日程・順位を見る",
    "get_news": "ネットのいまのニュースの見出しを見る（世の中で新しく起きていること）",
}
#: すすめた曲への返事の動作 → `music_suggestion_reply` に渡す返事（出-ay 段 4-4f）。
_SUGGESTION_REPLIES: "dict[str, str]" = {
    "suggestion_like": "気に入った",
    "suggestion_decline": "いらない",
}
#: 軽量LLM が書く一言の種類 → 決めたこととして渡す言葉。
_LIGHT_WORDS: "dict[str, str]" = {
    # 字数は `utterance_meaning.ASK_BACK_MAX_CHARS`（段 4-4d）。超えて書けても切らずに話す（切ると文が途中で切れる・本人）。
    "ask_back": f"聞き返す（{ASK_BACK_MAX_CHARS} 字まで・何をしてほしいかを短く確かめる）",
    "state_light": "頼まれていたことの状態を短く伝える",
    "tell_light": "軽く伝える",
    "reply_light": "軽く返す",
    "talk_light": "軽く話しかける",
}
#: 見立てがあるときの聞き返し（出-bl）。聞き取りの確認にする（出-cm・2026-10-15・本人の決定①）：「タイマーを開始しますか？」と
#: やるかどうかを聞くと、「はい」が何への答えか分からなかった。何と言ったかを確かめ、「はい」なら見立ての動作を投げる。
#: 出-db 段 G（2026-10-25・本人の決定 1-d）で、相手の言葉をそのまま言い直す「〜と言ったの？」から、短い推測の問いに
#: 改めた（言い直す形はくどく聞こえた）。問いの形の細かい決まりは書く欄（`text_ask_guess`）にだけ書く。
#: 人の言葉に状態を伝える・軽く返すときに添える（出-dg は・2026-11-01・本人の決定）。出-bk で聞き返しだけ止め、10/31 21:52 に
#: 状態を伝える返事が「改めて詳しくお調べします」と約束した。黙る依頼・名乗りの返事も軽く返すで書くが、本当にやることなので添えない。
_NO_PROMISE = "調べる・やる・待ってと約束しない（いま進んでいることを伝えるのはよい）"
#: 結果を短く伝える（`tell_light`）は完了の道だけにあり、調べものの完了でだけ添える（調べものがうまくいかなかった・同じことを
#: もう一度頼もうとしたときの返事・出-en）。
_NO_PROMISE_FINALS = frozenset({"state_light", "reply_light", "tell_light"})
_ASK_GUESS_WORDS = f"聞き返す（{ASK_BACK_MAX_CHARS} 字まで・聞き取りを確かめる短い推測の問い）"


def _what_happened(kind: str, action: str, failed: bool, result: "str | None") -> str:
    """完了で軽量LLM に渡す、何が起きたか・できたか・道具の返り（出-cb・出-cd・2026-10-13・本人の決定）。

    10/13 19:58 に音楽が失敗したのに「タイマーをセットしますね」と書き、20:00:33 に掛けた後で「開始しますね」と書いた。
    「軽く伝える」しか渡しておらず、頼みの言葉に引っぱられた。調べものの返りは長く W に載っているので繰り返さない。
    """
    from ..core.completion_kind import ALREADY_TURNED, is_research

    parts = [f"起きたこと：{kind}", f"結果：{'できなかった' if failed else 'できた'}"]
    text = (result or "").strip()
    if text and (failed or not is_research(action)):
        parts.append(f"道具の返り：{text}")
    parts.append(
        "できなかったことを、できたように言わない"
        if failed
        else "いま動いたようにではなく、もう向いていると言う"
        if ALREADY_TURNED in text
        else "これからするようにではなく、できたと言う"
    )
    return "。".join(parts)


def _is_question(text: str) -> bool:
    """「？」か「?」で終わるか（終わりの空白と閉じ括弧は飛ばす・出-bk）。"""
    return text.rstrip().rstrip("」』）)】").rstrip().endswith(("？", "?"))


def _family_call_names(family_md: str) -> "list[str]":
    """家族の呼び方（1 人 1 つ）。名乗り・否定の 2 回目に並べる（出-ay 段 4-4b）。"""
    from ..core import parsing
    from ..core.speaker_claim import call_name_of

    try:
        members = parsing.parse_family_md(family_md or "")
    except Exception:  # noqa: BLE001
        return []
    return [n for n in (call_name_of(m) for m in members) if n]


async def _with_last_seen(texts: "dict[str, str]", timeout: float) -> "dict[str, str]":
    """見回りの先ごとに、前に見てからの時間を書き足す（外の不確実性・`設計方針_自尊と期待` 決定 165、2026-12-22 本人）。

    天気で先に入れた形（知-ca・2026-12-20 本人「前に天気を見てからの時間を Jev に渡す」）を 5 つの先に広げた。過去の発火 40 回の
    状態で聞き直すと（jev-1.16.0）、SAFETY も SEEKING も、時間のたった先ほど高く付いた。時間は日に直さず、いつも時間で書く。

    前に見た時刻は、道具の結果が届いた時刻から読む（`intents.last_seen`。選んだだけで動かなかった・失敗した先は数えない）。
    読めない・`timeout` 秒で読めないときは、どの先にも書かない。
    """
    from ..store import intents

    try:
        last = await wait_within(asyncio.to_thread(intents.last_seen, tuple(texts)), timeout)
    except Exception:  # noqa: BLE001  時間切れも含む
        logger.warning("前に見た時刻を読めなかったので、選択肢に時間を書かない", exc_info=True)
        return texts
    now = datetime.now(timezone.utc)
    out = {}
    for action, text in texts.items():
        at = last[action]
        if at is None:
            ago = "前に見た記録は無い"
        else:
            hours = (now - at).total_seconds() / 3600
            ago = "前に見たのは 1 時間以内" if hours < 1 else f"前に見たのは {int(hours)} 時間前"
        if action == "get_weather":  # 天気だけは本人の文（2026-12-20）
            out[action] = f"{_WEATHER_USE}{ago}（予報は半日ほどで新しくなる）"
        else:
            out[action] = f"{text}。{ago}"
    return out


async def _not_the_last_seeking(
    picked: str, answer: Any, actions: "tuple[str, ...]", timeout: float
) -> str:
    """探索で、Jev がいちばん高く付けた先が前回の探索と同じなら、確率で 2 番目を選ぶ（知-ca・2026-12-20 本人「前回と同じ先を
    避ける」）。12/20 の午後は、確率が試合 0.35〜0.72・ニュース 0.15〜0.42 に分かれても、試合が少し上回るだけで 11 回中 10 回
    試合になった。前回の先は調停の記録から読む（調停は回ごとに作り直すので、覚えておく所を持たない）。

    前回の先が読めない・`timeout` 秒で読めない・Jev の確率が無い・読めないときは、いちばん高いものをそのまま選ぶ（見直しの
    指摘：DB の待ちに上限を付ける、確率が無いのに並びの順で選ばない、変な答えで調停を落とさない）。Jev が答えなかった回は
    理由が seeking で残らないので、前回として数えない。
    """
    from ..store import arbiter_records

    try:
        last = await wait_within(
            asyncio.to_thread(arbiter_records.last_final, path="情動", outcome="seeking"), timeout
        )
    except Exception:  # noqa: BLE001  時間切れも含む
        logger.warning("前回の探索の先を読めなかったので、いちばん高いものを選ぶ", exc_info=True)
        return picked
    if picked != last:
        return picked
    try:
        probs = (getattr(answer, "answers", None) or {})["action"]["probabilities"]
        scored = {a: float(probs[a]) for a in actions if a != picked and a in probs}
    except (KeyError, TypeError, ValueError, AttributeError):
        scored = {}
    if not scored:
        return picked
    second = max(scored, key=lambda a: scored[a])
    logger.info("調停（情動・seeking）：前回と同じ %s を避けて %s にする", picked, second)
    return second


class Arbiter:
    """調停。材料を受け取り、**Jev が決め**、要るときだけ**軽量LLM が書き**、機械の守りを通して `Decision` を返す。

    判定と文章を 1 回の軽量LLM の指示文に同居させていた形を割った（出-au 段 5-7）。Jev は写真を見られない
    ので、写真の読み取りは状態として W に載っている（段 5-7a）。
    """

    def __init__(
        self,
        *,
        jev,
        writer,
        timeout: "float | None" = None,
        min_conf: float = 0.6,
        promise_min: float = 0.5,
        overclaim_min: float = 0.6,
        abilities: "Callable[[], str] | None" = None,
        mood_quiet_min: float = 0.5,
        reask_min: float = 0.5,
        common_min: float = 0.80,
        me: "Callable[[], str] | None" = None,
        decider=None,
    ) -> None:
        self._jev = jev
        #: 返すか黙るかを先に聞く判断の口（Gemini Decision 2・出-ew・2026-12-19 本人）。無い・聞けなければ軽量LLM が判定する。
        self._decider = decider
        #: Jev の問いでパジュ自身を書く名前を返す口（W と同じ `config.agent_names`・記-z）。無ければ判定の既定（「わたし」）。
        self._me: "Callable[[], str | None]" = me or (lambda: None)
        #: 軽い返事が約束していると見なすはいの確率の境目（`AgentConfig.arbiter_promise_min`・出-dl）。
        self._promise_min = promise_min
        #: 軽い返事ができないことを引き受けた・作り話をしたと見なす境目（`AgentConfig.arbiter_overclaim_min`・出-fa）。
        self._overclaim_min = overclaim_min
        #: いまできることの一覧を返す口（`capability_state.ability_lines`）。無ければ、この判定は聞かない。
        self._abilities: "Callable[[], str]" = abilities or (lambda: "")
        #: 沈んで黙ると見なすはいの確率の境目（`AgentConfig.arbiter_mood_quiet_min`・記-al 決定 139）。
        self._mood_quiet_min = mood_quiet_min
        #: 聞き直しと見なすはいの確率の境目（`AgentConfig.arbiter_reask_min`・2026-12-21）。
        self._reask_min = reask_min
        #: だれでも知っていて変わらないことと見なす確率の線（`AgentConfig.arbiter_common_min`・知-ch）。
        self._common_min = common_min
        self._writer = writer
        self._timeout = timeout
        #: 確認の答え・聞き取りの確認の答えを使う確信度の下限。ほかの判定と同じ設定の `jev_confidence_min`（環-at）。
        self._min_conf = min_conf
        #: 文章の口が時間切れになったか（計測ログの「時間切れ」・層 3 が調停の秒数を見直す材料）
        self._timed_out = False
        self._judge_extra = (
            0.0  # 返すか黙るかの判定が書く呼び出しより長くかかった秒（調停の計測から外す）
        )

    def _jev_state(self, inp: ArbiterInput, path: str) -> "str | None":
        """Jev へ送る文を、送る前に測って組む（出-bw）。収まらなければ None（呼び手は聞かずに倒し先へ倒す）。

        W 以外の部分の字数を数え、残りを W に使える字数として `jev_workspace` に渡す。書き手（軽量LLM）への文は
        Jev の字数の上限（`jev_max_chars`）で記憶を削らない W を使う（`_writer_call`）。断られてから少しずつ削る往復はしない（出-bm を撤去）。
        """
        jinp = replace(inp, utterance=inp.jev_utterance or inp.utterance, workspace_ctx="")
        base = len(self._state(jinp)) - len(_NO_WORKSPACE)
        room = inp.jev_max_chars - base
        if inp.jev_workspace is not None:
            w = inp.jev_workspace(room)
        else:
            w = inp.workspace_ctx if len(inp.workspace_ctx) <= room else None
        if w is None:
            logger.info(
                "調停（%s）：長すぎるので Jev に聞かなかった（上限 %d 字）", path, inp.jev_max_chars
            )
            return None
        return self._state(replace(jinp, workspace_ctx=w))

    def _state(self, inp: ArbiterInput) -> str:
        """Jev に送る文。いま何が起きたか（起点ごと）・いま・顔ぶれ・その場の言葉・作業状態（W 全部・本人の決定 イ）。"""
        if inp.returned or inp.tool_return:
            path = "完了"
        elif inp.origin in ("情動", "機器"):
            path = inp.origin
        else:
            path = "発話"
        # 見出しはいままでどおり（その下に載るのは、起点の言葉か道具の返り）。
        if inp.tool_return:
            heading = _HEADING_TOOL_RETURN
        elif inp.origin == "情動":
            heading = _HEADING_SELF
        elif inp.origin == "機器":
            heading = _HEADING_DEVICE
        else:
            heading = _HEADING_REPLY
        # 前に自分から話しかけた間（出-ee）。起点の言葉の上に置く（試した置き方のまま）。
        self_talk = f"{inp.self_talk_note}\n" if inp.origin == "情動" and inp.self_talk_note else ""
        notes = (_CAPPED_NOTE if inp.capped else "") + (
            _THINKING_NOTE.format(round=inp.thinking_round) if inp.thinking_round > 1 else ""
        )
        # 自尊が低いときの行（決定 123）。W の外に置くので、W を削っても残る（12 月 16 日に試した置き方：作業状態の頭）。
        esteem = _ESTEEM_LOW_LINE if inp.esteem_low else ""
        pi = f"{inp.pi_ctx}\n\n" if path == "情動" and inp.pi_ctx else ""
        return (
            f"[いま起きたこと]\n{_JEV_LEAD[path]}\n{notes}\n"
            f"[いま]\n{inp.now_ctx or '（分からない）'}{_calendar(inp)}\n\n"
            f"[いま誰が居るか]\n{inp.present_ctx or '（分からない）'}\n\n"
            f"{heading}\n{self_talk}{inp.utterance}\n\n"
            f"[いまの作業状態]\n{pi}{esteem}{inp.workspace_ctx or _NO_WORKSPACE}"
        )

    async def decide(
        self, inp: ArbiterInput, on_decided: "Callable[[str], None] | None" = None
    ) -> Decision:
        """次の一手を決める。起点ごとの道（発話・完了・情動・機器）が決め、要るときだけ軽量LLM が書く。倒れたら full。

        どの道にも当たらない入力（表に無い道具の完了・表に無い軸）は、Jev に聞かずに主LLM に任せる（出-ay 段 5e・
        本人の決定ア）。以前はここで古い分岐の問い（light・full・action を 1 回で聞く）に落ちていた。

        `on_decided`：発話の道で最終の動作が決まったら、軽量LLM が文を書く**前に** 1 回だけ呼ぶ（出-bg・聞こえた合図と
        反応の合図を遅らせないため）。
        """
        started = time.monotonic()
        self._on_decided = on_decided
        self._judge_extra = 0.0
        decision = await self._by_rule(inp, started)
        if decision is None:
            logger.info("調停：どの道にも当たらないので full（%s）", inp.origin)
            decision = _FALLBACK
        # 計測ログは層 3 が調停の待ち時間を調整するのに使う（出-ay 段 4-4b）。返すか黙るかの判定が書く呼び出しより長く
        # かかった分は、調停の待ち時間（`arbiter_timeout_sec`）が縛らないので外す（`返すか黙るか` の行に別に残す）。
        measure.record(
            "調停",
            秒=f"{time.monotonic() - started - self._judge_extra:.2f}",
            分岐=decision.branch,
            時間切れ="yes" if self._timed_out else "no",
        )
        return decision

    async def _by_rule(self, inp: ArbiterInput, started: float) -> "Decision | None":
        """起点ごとの道（出-ay 段 4）。当てはまらなければ None（`decide` が full にする）。"""
        self._timed_out = False
        if inp.origin == "機器" and not inp.tool_return and not inp.returned:
            return await self._device_by_rule(inp, started)
        if inp.returned:
            return await self._completion_by_rule(inp, started)
        if inp.origin == "情動" and inp.fired_axis in _AFFECT_ACTIONS:
            return await self._affect_by_rule(inp, started)
        if inp.origin == "発話" and not inp.tool_return and inp.confirm_question:
            return await self._confirm_by_rule(inp, started)
        if inp.origin == "発話" and not inp.tool_return and inp.lifted:
            # 入口で黙るのを解いた言葉（出-dz・2026-11-29 本人の決定 A）。解く頼みとして済んでいるので意味で読み直さず、軽く
            # 返すだけにする。読み直すと、解いたあとで「解く」が選択肢に無く「黙る」を選び、また黙った（11/29 20:46 に 3 回）。
            # 黙っていたあいだに聞いたことがあれば、まとめの求めなので主LLM が返す（道具の要る問いが溜まっていることがある）。
            return await self._utterance_final(
                inp,
                "reply_full" if inp.heard_while_silent else "reply_light",
                m="入口で解いた",
                got={},
                name="",
                why="入口で黙るのを解いた",
                guess="",
                heard="",
                started=started,
            )
        if inp.origin == "発話" and not inp.tool_return and inp.heard_check_action:
            heard = await self._heard_by_rule(inp, started)
            if heard is not None:
                return heard
        if inp.origin == "発話" and not inp.tool_return and inp.offer_question:
            offer = await self._offer_by_rule(inp, started)
            if offer is not None:
                return offer
        if inp.origin == "発話" and not inp.tool_return:
            return await self._utterance_by_meaning(inp, started)
        return None

    async def _confirm_by_rule(self, inp: ArbiterInput, started: float) -> Decision:
        """確認待ちのあいだの会話は 3 択だけで決める（知-o・2026-10-13・本人の決定）。

        はい → 掛ける、いいえ → やめる、それ以外 → 間隔が空いていれば決まった文で促し、空いていなければ黙る。文は機械が
        用意したもので、軽量LLM には書かせない（10/13 20:00 に聞き返しの言い方が毎回変わった）。
        """
        from ..core import jev_judges

        verdict = await jev_judges.judge_confirm_answer(
            self._jev,
            question=inp.confirm_question,
            text=inp.utterance,
            min_conf=self._min_conf,
            me=self._me(),
        )
        # 見出し（`query`）を付けて、調停がそのまま投げる。空だと `_close_early` を通らず主LLM へ回り、
        # 主LLM が道具を呼ばずに「手続きを進めています」と言って、掛からなかった（2026-10-17 17:58）。
        if verdict == jev_judges.CONFIRM_YES:
            final = "confirm"
            decision = Decision(branch="action", action="confirm", query=CONFIRM_QUERY["confirm"])
        elif verdict == jev_judges.CONFIRM_NO:
            final = "decline"
            decision = Decision(branch="action", action="decline", query=CONFIRM_QUERY["decline"])
        elif inp.confirm_prompt_due and inp.confirm_prompt:
            final, decision = "ask_back", Decision(branch="light", text=inp.confirm_prompt)
        else:
            final, decision = "silent", Decision(branch="light", text="")
        self._tell_decided(final)
        logger.info(
            "調停 %.2f 秒（確認待ち・3 択：%s → %s）", time.monotonic() - started, verdict, final
        )
        return decision

    async def _heard_by_rule(self, inp: ArbiterInput, started: float) -> "Decision | None":
        """聞き取りの確認への答えを 3 択で読む（出-cm・2026-10-15・本人の決定②）。はい以外は None（ふつうに読む）。

        はいなら、見立ての動作を**元の言葉**（「3分測って」）でふつうの道に書かせて投げる。「はい」を言葉にすると中身が
        書けない。タイマーなら、その先は掛ける前の確認待ちがいままでどおり通る。
        """
        from ..core import jev_judges

        verdict = await jev_judges.judge_confirm_answer(
            self._jev,
            question=inp.heard_check_question,
            text=inp.utterance,
            min_conf=self._min_conf,
            me=self._me(),
        )
        action = inp.heard_check_action
        yes = verdict == jev_judges.CONFIRM_YES
        logger.info(
            "調停：聞き取りの確認の答え：%s → %s", verdict, action if yes else "ふつうに読む"
        )
        if not yes:
            return None
        heard = replace(inp, utterance=inp.heard_check_utterance, jev_utterance="")
        return await self._utterance_final(
            heard,
            action,
            m="聞き取りの確認",
            got={},
            name="",
            why="聞き取りの確認ではい",
            guess="",
            heard="",
            started=started,
        )

    async def _offer_by_rule(self, inp: ArbiterInput, started: float) -> "Decision | None":
        """パジュの申し出への答えを 3 択で読む（出-dj・2026-11-02・本人の決定ア）。はい以外は None（ふつうに読む）。

        はいなら考えて返す。申し出たことは決まった動作ではない（調べ直す・続きを話す・読み直す）ので、主LLM に任せる。
        意味の道へ回すと、申し出を受ける意味が無く「頼んだことの確認」→ 状態を伝える、で軽く返して閉じた（11/02 12:55）。
        """
        from ..core import jev_judges

        verdict = await jev_judges.judge_confirm_answer(
            self._jev,
            question=inp.offer_question,
            text=inp.utterance,
            min_conf=self._min_conf,
            me=self._me(),
        )
        yes = verdict == jev_judges.CONFIRM_YES
        logger.info(
            "調停 %.2f 秒（申し出への答え：%s → %s）",
            time.monotonic() - started,
            verdict,
            "考えて返す" if yes else "ふつうに読む",
        )
        if not yes:
            return None
        if inp.offer_deep:
            # パジュから出した「もっと詳しく調べましょうか？」にはい（出-dh 段 2）。預かった元の頼みで深く調べる。
            self._tell_decided("deep_research")
            request = str(inp.offer_deep.get("request") or "")
            return Decision(
                branch="action",
                action="deep_research",
                query=request,
                tool_input={**inp.offer_deep, "query": request},
            )
        self._tell_decided("reply_full")
        return Decision(branch="full", effort="low", offer_accepted=True)

    async def _device_by_rule(self, inp: ArbiterInput, started: float) -> Decision:
        """機器の知らせは「軽く知らせる」と機械で決める（出-ay 段 4-1・2026-10-09・`設計方針_判定の段` §2.2.5）。

        機器の知らせ（タイマー・アラームが鳴った・音楽を 30 分で止めた）は 3 つとも軽く知らせると決めた（本人）。先回りして調べておいたことの
        知らせ（`prefetch.KIND`）も、前からこの道で軽く知らせている（本人の決めた 3 つとは別・出-em で並びに書き足した）。
        選択肢が 1 つなので Jev には聞かない。軽量LLM が一言を書けなければ、いまどおり full へ倒す。
        """
        # ほかの知らせと一緒のときは、どれも落とさないよう、いつもの書き手に任せる（中身は届いていないので漏れない）。
        notices = inp.utterance.split("\n- ")[1:]
        if notices and all(cl_requests.PRIVATE_TOLD in n for n in notices):
            logger.info("調停（機器）：声で言わない人の答えなので、決まった一文を言う（環-bs）")
            return Decision(branch="light", text=cl_requests.PRIVATE_SAY)
        if call := cl_requests.call_say(inp.utterance):
            logger.info("調停（機器）：頼んだ人の名前だけを呼ぶ（環-bw）")
            return Decision(branch="light", text=call)
        texts = await _writer_call(self, inp, {"decided": "軽く知らせる"}, ["text"])
        text = str((texts or {}).get("text", "")).strip()
        decision = Decision(branch="light", text=text) if text else None
        logger.info(
            "調停 %.2f 秒（機器・機械で決めた：%s）",
            time.monotonic() - started,
            "軽く知らせる" if decision else "書けなかったので full",
        )
        return decision if decision is not None else _FALLBACK

    async def _completion_by_rule(self, inp: ArbiterInput, started: float) -> "Decision | None":
        """完了は機械で分け、選択肢が 1 つなら Jev に聞かない（出-ay 段 4-2・2026-10-09・`設計方針_判定の段` §2.2.5）。

        何が起きたかは `core/completion_kind.kind_of` が、最後に返った道具から決める。選択肢が 2 つ以上なら Jev に
        2 回目だけ聞き、**確信度に関係なく 1 番を使う**（本人：この領域では確信度を使わない）。表に無い道具は None
        （いままでの判定）。
        """
        from ..backends.jev import choice
        from ..core.completion_kind import NOT_TURNED, PRINTED, is_research, kind_of
        from ..core.football_watch import WATCH_MARK
        from ..core.jev_judges import _ask

        action, failed, result = inp.returned[-1]
        if cl_requests.PRIVATE_TOLD in (result or ""):
            if inp.other_lookups:
                return _FALLBACK  # ほかに伝えることがあるので、主LLM がまとめて言う（中身は届いていないので漏れない）
            logger.info("調停（完了）：声で言わない人の答えなので、決まった一文を言う（環-bs）")
            return Decision(branch="light", text=cl_requests.PRIVATE_SAY)
        got = kind_of(
            action,
            failed=failed,
            result=result,
            origin=inp.origin,
            spent_with_results="search_deferred" in inp.spent_actions and inp.search_arrived,
        )
        if got is None:
            return None
        kind, actions = got
        actions = tuple(
            a for a in actions if a not in inp.spent_actions
        )  # 調べものは 2 回まで（出-dg ろ）
        final = actions[0]
        if len(actions) > 1:
            state = self._jev_state(inp, "完了")
            if state is None:
                return _FALLBACK
            questions = {
                "action": _with_esteem(
                    choice(
                        f"自分の動作の結果が届いた（{kind}）。パジュは次にどうするか",
                        {a: _COMPLETION_TEXT.get(a, _action_note(a) or a) for a in actions},
                    ),
                    inp.esteem_low,
                )
            }
            answer = await _ask(self._jev, state, questions)
            picked = str(
                ((getattr(answer, "answers", None) or {}).get("action") or {}).get("choice") or ""
            )
            if not getattr(answer, "ok", False) or picked not in actions:
                logger.info("調停（完了・%s）：Jev が答えなかったので full", kind)
                self._keep(
                    inp, "完了", state, questions, answer, "reply_full", "Jev が答えなかった"
                )
                return _FALLBACK
            final = picked
            self._keep(inp, "完了", state, questions, answer, final, kind)
        if result == PRINTED and (inp.added or len(inp.returned) > 1):
            return _FALLBACK  # 刷るあいだの言い足しや、一緒に届いた結果にも答えるので、主LLM がまとめて言う（出-fr）
        if final == "speak_result":
            # 深く調べた答えは、書き直さずにそのまま話す（出-dh・本人：主LLM にもう一回聞くのはやめて）。「いまの曲」の答えと
            # 同じ道で、話す前の検査は通さない（守りは別モデルへの指示が持つ）。
            logger.info(
                "調停 %.2f 秒（完了・機械で分けた：%s → そのまま話す・%d 字）",
                time.monotonic() - started,
                kind,
                len(result or ""),
            )
            return Decision(branch="light", text=str(result or "").strip())
        # 調べものの結果を受けて返す軽い返事にも、先のことを約束させない（出-en・2026-12-10 実機 07:53・本人「両方」の
        # 案 1）。試合結果を調べたあとの返事が「分かったらお知らせします」と約束したが、後から知らせる機能は無い。タイマーなど
        # 機器の結果は「3 分後にお知らせします」が本当にやることなので、調べものに限る。
        decision = await self._completion_decision(
            inp,
            final,
            tool=action,
            # 向けなかったときは、道具は壊れていないが、頼まれたことはできていない（知-m）。
            happened=_what_happened(kind, action, failed or NOT_TURNED in (result or ""), result),
            # 試合を覚えたときだけ「終わったら知らせる」は本当にやること（知-by 段 2・道具が印を書く）。
            no_promise=is_research(action) and WATCH_MARK not in (result or ""),
        )
        logger.info(
            "調停 %.2f 秒（完了・機械で分けた：%s → %s）",
            time.monotonic() - started,
            kind,
            final if decision is not None else "書けなかったので full",
        )
        return decision if decision is not None else _FALLBACK

    async def _affect_by_rule(self, inp: ArbiterInput, started: float) -> Decision:
        """情動は発火した軸で決め、要るときだけ Jev に 2 回目を聞く（出-ay 段 4-3・2026-10-09・`設計方針_判定の段` §2.2.5）。

        seeking と safety は同じ見回りの先（`_PATROL_ACTIONS`・決定 162）から、bond は軽く／考えて話しかけるか黙るかを
        Jev に聞く。**確信度は使わない**（本人）。Jev が答えない・書けなければ full。ただし seeking は、Jev に
        聞けない・答えないときも、天気を並べる前と同じく調べに行く（知-bx）。
        """
        from ..backends.jev import choice
        from ..core.jev_judges import _ask

        actions = tuple(
            a
            for a in _AFFECT_ACTIONS[inp.fired_axis]
            if (a not in _EXTRA_ACTIONS or a in inp.extra_actions) and (a != "look" or inp.can_see)
        )
        if not actions:
            return _FALLBACK
        final = actions[0]
        # seeking は天気を並べる前は聞かずに調べに行っていた。Jev が答えなくても主LLM に回さず調べに行く（知-bx・見直しの指摘）。
        unanswered = "search_deferred" if inp.fired_axis == "seeking" else None
        state = self._jev_state(inp, "情動") if len(actions) > 1 else None
        if len(actions) > 1 and state is None:
            if unanswered is None:
                return _FALLBACK
            logger.info("調停（情動・%s）：Jev に聞けなかったので調べに行く", inp.fired_axis)
            final = unanswered
        elif state is not None:
            texts = {
                a: _AFFECT_TEXT.get(a) or _COMPLETION_TEXT.get(a, _action_note(a) or a)
                for a in actions
            }
            if inp.fired_axis in PATROL_AXES:
                texts = await _with_last_seen(texts, _timeout_of(self))
            questions = {
                "action": _with_esteem(
                    choice(
                        f"自分の内から求めが起きた（{inp.fired_axis}）。パジュは次にどうするか",
                        texts,
                    ),
                    inp.esteem_low and inp.fired_axis == "bond",
                )
            }
            answer = await _ask(self._jev, state, questions)
            picked = str(
                ((getattr(answer, "answers", None) or {}).get("action") or {}).get("choice") or ""
            )
            if not getattr(answer, "ok", False) or picked not in actions:
                if unanswered is not None:
                    logger.info(
                        "調停（情動・%s）：Jev が答えなかったので調べに行く", inp.fired_axis
                    )
                    self._keep(
                        inp, "情動", state, questions, answer, unanswered, "Jev が答えなかった"
                    )
                    final = unanswered
                else:
                    logger.info("調停（情動・%s）：Jev が答えなかったので full", inp.fired_axis)
                    self._keep(
                        inp, "情動", state, questions, answer, "reply_full", "Jev が答えなかった"
                    )
                    return _FALLBACK
            else:
                if inp.fired_axis == "seeking":
                    picked = await _not_the_last_seeking(picked, answer, actions, _timeout_of(self))
                final = picked
                self._keep(inp, "情動", state, questions, answer, final, inp.fired_axis)
        decision = await self._completion_decision(inp, final, tool="")
        logger.info(
            "調停 %.2f 秒（情動・軸で決めた：%s → %s）",
            time.monotonic() - started,
            inp.fired_axis,
            final if decision is not None else "書けなかったので full",
        )
        return decision if decision is not None else _FALLBACK

    async def _utterance_by_meaning(self, inp: ArbiterInput, started: float) -> Decision:
        """発話は意味 → 動作を先読みの 1 回で聞く（出-ay 段 4-4b・2026-10-09・`設計方針_判定の段` §2.2.5）。

        問いと決まりは `core/utterance_meaning`（確率で決める・出-db 段 A）。Jev が答えない・書けなければ full。
        黙る依頼・名乗り・否定・時期は段 4-4c で欄に戻す
        （それまでは軽く返す・本人：一時的に効かないのはかまわない）。
        """
        from ..core import utterance_meaning as um
        from ..core.jev_judges import _ask

        family = _family_call_names(inp.family_md)
        state = self._jev_state(inp, "発話")
        if state is None:
            self._tell_decided("reply_full")
            return _FALLBACK
        # 返すか黙るかの判定は、この状態をそのまま読む（W を組み直さない・DB を読む待ちに上限が無いので）。
        inp = replace(inp, jev_state=state)
        # すすめた曲への返事を待っているときだけ、調停の候補に返事の道具が載る（段 4-4f）。
        suggesting = "music_suggestion_reply" in inp.extra_actions
        questions = um.fanout_questions(
            music=bool(_MUSIC_ACTIONS & set(inp.extra_actions)),
            camera=inp.can_see,
            family=family,
            suggesting=suggesting,
            speaker=inp.current_speaker,
            silenced=inp.silenced,
            tools=set(inp.extra_actions),
            skills=inp.skills,
            active=inp.active_skills,
            helpers=inp.helpers,
        )
        answer = await _ask(self._jev, state, questions)
        got = getattr(answer, "answers", None) or {}
        if not getattr(answer, "ok", False) or not got.get("meaning"):
            logger.info("調停（発話）：Jev が答えなかったので full")
            self._keep(inp, "発話", state, questions, answer, "reply_full", "Jev が答えなかった")
            self._tell_decided("reply_full")
            return _FALLBACK
        # 道具を動かす意味が弱く選ばれたら、返す側の意味に置き換える（出-db 段 A・本人の決定ア）。記録には Jev の答えのまま残す。
        # 名前で呼ばれた言葉は、文脈に合わないでも黙らずに次の意味で読む（出-db 段 B・本人の決定 3-e）。
        jev_meaning = str(got["meaning"].get("choice") or "")
        meaning = got["meaning"]
        reread = ""
        if inp.named:
            meaning = um.reread_named(meaning)
            if meaning.get("choice") != jev_meaning:
                reread = f"名前つきの文脈に合わない言葉を読み直した（{jev_meaning}→{meaning.get('choice')}）"
        # 薄く散った確率を足切りして割り直してから決める（環-at・本人の決定）。読み直しは Jev の生の確率で済ませてある。
        meaning = um.trim(meaning)
        before = str(meaning.get("choice") or "")
        meaning = um.settle_meaning(meaning)
        m = str(meaning.get("choice") or "")
        settled = m != before
        if settled:
            reread = "・".join(p for p in (reread, f"意味を返す側にした（{before}→{m}）") if p)
            # 見立ての「たぶん」は Jev の生の確率で決める（割り直した値で言い切りを強めない・環-at）。
            raw = got["meaning"].get("probabilities") or {}
            meaning = {**meaning, "confidence": float(raw.get(m, 0) or 0)}
        offered = um.offered(
            music=bool(_MUSIC_ACTIONS & set(inp.extra_actions)),
            camera=inp.can_see,
            suggesting=suggesting,
        )
        # 聞き直し（2026-12-21・本人の決定）。前の答えに納得していないので、知っていることで答えず調べ直す。
        try:
            reask_p = float((got.get("re_asked") or {}).get("noul") or 0.0)
        except (TypeError, ValueError):
            reask_p = 0.0
        re_asked = reask_p >= self._reask_min
        if re_asked:
            logger.info("調停（発話）：聞き直し はい %.2f（境目 %.2f）", reask_p, self._reask_min)
            # 名前を呼んだ直後の「なんの知らせ？」は、前の答えの聞き直しではない（環-bw）
            if m == "answerable" and "research" in offered and not inp.after_call:
                reread = "・".join(
                    p for p in (reread, "聞き直しなので調べ直す（answerable→research）") if p
                )
                m = "research"
                # 聞き直しの線で決めた意味なので、意味の確率は割れていない（残すと「意味が割れた」で聞き返しに落ちる）。
                meaning = {**meaning, "choice": m, "confidence": 1.0, "probabilities": {m: 1.0}}
        # 声で名前を呼ばれた（仮の呼びかけの続きを含む）のに成立しない言葉は、話しかけられているので黙らず、聞き取れなかったと
        # 伝えて聞き返す（2026-12-07・本人の決定ア）。名前の無い言葉と、キーボードで打った言葉（聞き違えではない）は黙る。
        misheard = inp.named and m == "unformed" and not inp.typed
        # パジュのことを言っているか（出-ed）。言葉そのもので見る（呼ばれた印は、仮の呼びかけの続きや端末でも立つ）。
        about_paju = um.says_not_to_paju(inp.utterance, inp.agent_names)
        if um.too_weak(meaning):
            # 意味が割れたら、並べていない意味でも聞き返す（環-at）。
            outcome = um.Outcome("ask_back", why=f"意味が割れた（{m}）")
        elif misheard:
            outcome = um.Outcome("ask_back", why="名前で呼ばれたのに成立しない言葉→聞き返す")
        elif m in offered:
            acts = um.cl_as_full(got.get(f"action_{m}"))
            if re_asked and m == "research":
                # 聞き直しは前の答えに納得していないので、記憶から答える動作は外す（見直しの指摘・2026-12-21）。
                acts = um.trim(
                    acts,
                    drop=tuple(
                        k
                        for k in (acts or {}).get("probabilities") or {}
                        if str(k).startswith("recall")
                    ),
                )
            if settled and acts:
                # 弱く割れて返す側に置き換えた意味では、画面の行き先も動かさない（課題9 §8.15）。
                acts = um.without(acts, "set_destination")
            outcome = um.decide(meaning, acts, about_paju=about_paju)
        else:
            # 並べていない意味（使えない道具）が返ってきたら使わない。首を回せないのに回す、などを防ぐ。
            # 迷ったときに 2 回目を聞く問いは外したので（出-db 段 A）、主LLM に考えて返させる。
            outcome = um.Outcome("reply_full", why=f"並べていない意味（{m}）")
        # 声で聞かれた、だれでも知っていることか（知-ch）。問いだと分かっているので、返すか黙るかの判定にもかけない。
        common = (
            outcome.final == "search_deferred"
            and not re_asked
            and await is_common(self._jev, inp.utterance, self._common_min, inp.window_ctx)
        )
        if common:
            outcome = um.Outcome(
                "reply_light", why="だれでも知っていて変わらないこと→調べずに答える"
            )
        if (
            inp.after_call
            and outcome.final == "ask_back"
            and not misheard
            and um.guess_action(meaning, um.cl_as_full(got.get(f"action_{m}")))
            in ("", "reply_light", "reply_full")
        ):
            # 「なに？」「パパだよ」は、呼んだことへの返事。聞き返さない（環-bw）。頼みの見立てがある言葉は、いつもどおり確かめる。
            outcome = um.Outcome("reply_light", why="名前を呼んだ直後なので聞き返さない")
        if (
            outcome.final == "silent"
            and not inp.typed
            and not inp.silenced
            and um.narrow_silence(m, got.get(f"action_{m}"))
        ):
            # 僅差の黙るは、返すか黙るかの判定が返すと言えば返す（出-fk）。お礼に黙るかは気分で決める（自尊と期待の決定 157）。
            # 合図を鳴らす前に聞き、決められなければ黙る。
            asked = time.monotonic()
            if await _stays_silent(self, inp, failed="黙る") != "黙る":
                outcome = um.Outcome("reply_light", why="黙るが僅差→判定が返すと決めた")
            self._judge_extra += time.monotonic() - asked
        final = outcome.final
        if reread:
            outcome = um.Outcome(final, outcome.name, f"{reread}・{outcome.why}")
        acts = um.cl_as_full(got.get(f"action_{m}"))
        if inp.music_playing:
            # 鳴っているあいだは、曲名の無い play_music を見立てにしない（「はい」でかけ直さない・知-bq）。
            acts = um.without(acts, "play_music")
        # 迷って聞き返すなら、何を迷ったかを書く側に渡す（出-bl）。記録にも残す。
        guess = um.guess(meaning, acts) if final == "ask_back" and m in offered else ""
        # 見立ての動作を聞き取りの確認として預ける（出-cm）。名乗り・否定・文脈に合わない言葉には動作が無い。
        heard = um.guess_action(meaning, acts) if guess else ""
        # Jev が「使う」と選んだスキルを、前から載っているものに足して書き手に渡す（環-au 段 B・本人の決定ア）。
        chosen = um.chosen_skills(got, inp.skills)
        if chosen:
            logger.info("調停（発話）：スキルを選んだ：%s", "・".join(chosen))
            inp = replace(inp, active_skills=merged(inp.active_skills, chosen))
        # 鳴っているあいだの play_music は、曲名を書くまで合図を待つ（決め直すなら、決め直した動作の合図を鳴らす・知-bq）。
        held = inp.music_playing and final == "play_music"
        try:
            decision = await self._utterance_final(
                inp,
                final,
                m=m,
                got=got,
                name=outcome.name,
                why=outcome.why,
                guess=guess,
                heard=heard,
                started=started,
                tell=not held,
                misheard=misheard,
                must_answer=common,
            )
            nameless = (
                decision.branch == "action"
                and decision.action == "play_music"
                and not str((decision.tool_input or {}).get("name") or "").strip()
            )
            if held and nameless:
                # 鳴っているのに曲名の無い play_music（止まっていた続きをかける）は意味が無い。外して、いまの決まりのとおり割り
                # 直して決め直す（知-bq・2026-11-02・本人の決定ア）。12:52 は崩れた「止めて」でかけ直した。書き手が失敗した・
                # 考えて返す道に変わったときは決め直さない（曲名が無いとは限らない）。
                probs = dict((acts or {}).get("probabilities") or {})
                if any(float(p or 0) >= um.CUT_MIN for p in probs.values()):
                    outcome = um.decide(meaning, acts, about_paju=about_paju)
                    final = outcome.final
                    guess = um.guess(meaning, acts) if final == "ask_back" else ""
                else:
                    # ほかに読める動作が残らない。見立て無しで聞き返す（わずかな残りを「はい」で動かさない）。
                    outcome, final, guess = (
                        um.Outcome("ask_back", why="ほかに読める動作が無い"),
                        "ask_back",
                        "",
                    )
                heard = um.guess_action(meaning, acts) if guess else ""
                outcome = um.Outcome(
                    final,
                    outcome.name,
                    "・".join(
                        p
                        for p in (
                            reread,
                            "鳴っているので曲名の無い play_music を外した",
                            outcome.why,
                        )
                        if p
                    ),
                )
                logger.info(
                    "調停（発話）：鳴っているので曲名の無い play_music をやめて読み直した（→ %s）",
                    final,
                )
                decision = await self._utterance_final(
                    inp,
                    final,
                    m=m,
                    got=got,
                    name=outcome.name,
                    why=outcome.why,
                    guess=guess,
                    heard=heard,
                    started=started,
                )
            elif held:
                self._tell_decided(final)  # 決め直さないので、待たせた合図を鳴らす
        finally:
            # 記録は、実際にやる動作で残す（決め直したら決め直した動作・知-bq）。打ち切られても残す。
            why = f"{outcome.why}・見立て：{guess}" if guess else outcome.why
            self._keep(inp, "発話", state, questions, got, final, why, meaning=m)
        # 倒し先（`_FALLBACK`）は共有の決定なので、書き換えずに写しを返す。
        return replace(decision, skills=tuple(chosen), re_asked=re_asked)

    async def _utterance_final(
        self,
        inp: ArbiterInput,
        final: str,
        *,
        m: str,
        got: "dict[str, Any]",
        name: str,
        why: str,
        guess: str,
        heard: str,
        started: float,
        tell: bool = True,
        misheard: bool = False,
        must_answer: bool = False,
    ) -> Decision:
        """発話の最終の動作から `Decision` を組む（意味で決めた道と、聞き取りの確認ではいの道が通る・出-cm）。

        `tell` が偽なら、決まった動作の合図を鳴らさない（呼び手が後で鳴らす・知-bq）。`misheard` が真なら、名前で
        呼ばれたのに崩れて聞こえた言葉への聞き返しで、返すか黙るかの判定にかけない（崩れた言葉なので必ず黙る）。
        `must_answer` が真なら、だれでも知っていることへの問いで、黙る判定（沈んで黙るも）にかけない。調べていたときと同じに、
        必ず答える（知-ch・見直しの指摘）。
        """
        if final == "music_now":
            # いまの曲は機械が決まった形で答える（出-bf・本人の決定ア）。曲名を取り違えず、軽量LLM を待たない。
            from ..core.music_now import text_for

            if tell:
                self._tell_decided(final)
            status = None
            if inp.music_status is not None:
                try:
                    status = await inp.music_status()
                except Exception:  # noqa: BLE001
                    logger.warning("調停：音楽の様子を読めなかった", exc_info=True)
            logger.info(
                "調停 %.2f 秒（発話・意味で決めた：%s → %s）", time.monotonic() - started, m, final
            )
            return Decision(branch="light", text=text_for(status))
        if final in _SUGGESTION_REPLIES:
            if tell:
                self._tell_decided(final)
            # 返事は 2 つに決まっていて、書く言葉が無いので軽量LLM は呼ばない（段 4-4f）。
            reply = _SUGGESTION_REPLIES[final]
            logger.info(
                "調停 %.2f 秒（発話・意味で決めた：%s → %s）", time.monotonic() - started, m, final
            )
            return Decision(
                branch="action",
                action="music_suggestion_reply",
                query=reply,
                tool_input={"reply": reply},
            )
        # 黙る依頼・解く・名乗り・否定は、軽く返したうえで欄に入れる（段 4-4c）。
        fields: "dict[str, Any]" = {}
        if final == "quiet":
            minutes = str((got.get("quiet_minutes") or {}).get("choice") or "default")
            fields["silence_minutes"] = _QUIET_MINUTES.get(minutes, -1)
        elif final == "lift_quiet":
            fields["lift_silence"] = True
        elif final == "claim":
            fields["speaker_claim"] = name
        elif final == "deny":
            fields["not_person"] = name
        # 黙る依頼・名乗りの返事は、本当にやることを伝えるので約束を止めない（出-dg は）。置き換える前の名前で決める。
        acting = final in ("quiet", "lift_quiet", "claim", "deny")
        lifted = final == "lift_quiet" or m == "入口で解いた"
        if acting:
            final = "reply_light"
        from ..core.timer_rules import is_control_word

        if final == "reply_light" and (
            needs_tools(inp.utterance) or (inp.timer_active and is_control_word(inp.utterance))
        ):
            # 軽く返すだけでは道具が動かない（「セットしました」と言うだけになる）。いままでの機械の守りを引き継ぐ。
            logger.info(
                "調停（発話）：道具が要る頼みを軽く返さず full へ：%s", chars(inp.utterance)
            )
            final = "reply_full"
        if (
            final in _SILENCE_JUDGED
            and not (acting or misheard or heard)
            and asks_mood(inp.utterance)
        ):
            final = "reply_full"  # 気分の数字と理由を持っている主LLM がくわしく答える（出-fn）
        if final in ("look", "see") and not inp.can_see:
            final = "reply_full"  # カメラが無いのに見ない
        if inp.capped and final not in ("silent", "reply_full") and final not in _LIGHT_WORDS:
            final = "reply_full"  # 上限に達した反復は調べさせずに閉じる
        effort = str((got.get("effort") or {}).get("choice") or "low")  # 考える深さ（本人の決定ウ）
        # 返すか黙るかを先に決めさせるのは、人の声にじかに軽く返す・聞き返すときだけ（出-db 段 E・本人の決定イ）。黙る依頼・
        # 名乗り・否定の受け答えと、聞き取りの確認にはいと答えた後は、もう頼まれたことへの返事なので判定しない。
        judge = (
            final in _SILENCE_JUDGED
            and not fields
            and m
            not in (
                "聞き取りの確認",
                "入口で解いた",
            )  # 解いた言葉には必ず返す（黙ると解けたか分からない・出-dz）
            and inp.origin == "発話"
            and not inp.returned
            and not inp.typed
            and not misheard
            and not must_answer
        )
        if tell:
            self._tell_decided(final)  # 軽量LLM が書く前に（出-bg）
        decision = await self._completion_decision(
            inp,
            final,
            tool="",
            effort=effort,
            refers_time=final == "recall",
            guess=guess,
            happened=_MISHEARD if misheard else _LIFTED if lifted else "",
            judge_silence=judge,
            # 沈んで黙るか（記-al 決定 139、158）。軽く返す・聞き返す家族の言葉で、気分と基準（晩ごとの掌握の p05）が読めたときに
            # Jev に聞く。打った言葉も聞く（仮）。
            judge_mood=(
                final in _SILENCE_JUDGED
                and not fields
                and m not in ("聞き取りの確認", "入口で解いた")
                and inp.origin == "発話"
                and not inp.returned
                and not misheard
                and not must_answer
                and not heard  # 見立てつきの聞き返しは、確認が「話したくない」に付き次の言葉で動作が走りうる
                and bool(inp.mood_ctx)
                and bool(inp.quiet_line)
            ),
            no_promise=not acting,
        )
        if fields:
            decision = replace(decision if decision is not None else _FALLBACK, **fields)
        if (
            heard
            and final == "ask_back"
            and decision is not None
            and decision.text
            and decision.text
            != MOOD_QUIET_WORDS  # 気分で黙った一言に確認を付けない（次の「うん」で動作が走る）
        ):
            decision = replace(decision, heard_check={"action": heard, "utterance": inp.utterance})
        logger.info(
            "調停 %.2f 秒（発話・意味で決めた：%s → %s・%s）",
            time.monotonic() - started,
            m,
            final if decision is not None else "書けなかったので full",
            why,
        )
        decision = decision if decision is not None else _FALLBACK
        return replace(decision, from_knowledge=True) if must_answer else decision

    def _tell_decided(self, final: str) -> None:
        """発話の最終の動作が決まったことを 1 回だけ知らせる（出-bg）。知らせる側が落ちても調停は止めない。"""
        tell, self._on_decided = getattr(self, "_on_decided", None), None
        if tell is None:
            return
        try:
            tell(final)
        except Exception:  # noqa: BLE001
            logger.warning("調停：決まったことを知らせられなかった", exc_info=True)

    def _keep(
        self,
        inp: ArbiterInput,
        path: str,
        state: str,
        questions: dict,
        answer: Any,
        final: str,
        why: str,
        *,
        meaning: str = "",
    ) -> None:
        """Jev に聞いた回を記録に残す（出-ay 段 3・段 5d・本人の決定）。Jev に聞かなかった回は呼ばない（本人の決定イ）。

        正解（`JEV_正解.md`）と突き合わせてプロンプトを直すため、渡したそのまま（W を含む）・問い・答え・道・発話の意味・
        最終の動作を残す。書けなくても調停は止めない（`arbiter_records.record` が別スレッドで書き、失敗は警告 1 行）。
        """
        from ..store import arbiter_records

        answers = (
            answer if isinstance(answer, dict) else dict(getattr(answer, "answers", None) or {})
        )
        arbiter_records.record(
            origin=inp.origin,
            utterance=inp.utterance,
            state=state,
            questions=questions,
            answer=answers,
            outcome=why,
            path=path,
            meaning=meaning,
            final=final,
        )

    async def _completion_decision(
        self,
        inp: ArbiterInput,
        final: str,
        *,
        tool: str,
        effort: str = "low",
        refers_time: bool = False,
        guess: str = "",
        happened: str = "",
        judge_silence: bool = False,
        judge_mood: bool = False,
        no_promise: bool = False,
    ) -> "Decision | None":
        """完了の最終の動作を `Decision` に写す。黙る→light・文なし、軽く…→light・軽量LLM の一言、考えて返す→full、道具→action。"""
        if final == "silent":
            return Decision(branch="light", text="")
        if final in ("reply_full", "talk_full"):
            return Decision(branch="full", effort=effort if effort in _EFFORTS else "low")
        if final in _LIGHT_WORDS:
            ask = final == "ask_back"
            decided = _LIGHT_WORDS[final]
            if ask and guess:
                decided = f"{_ASK_GUESS_WORDS}。見立て（確かではない）：{guess}"
            if happened:
                decided = f"{decided}。{happened}"
            if inp.after_call and final == "reply_light":
                decided = f"{decided}。{inp.after_call.rstrip('。')}"
            if no_promise and final in _NO_PROMISE_FINALS:
                decided = f"{decided}。{_NO_PROMISE}"
            write = _writer_call(
                self, inp, {"decided": decided, "ask": ask, "guess": bool(guess)}, ["text"]
            )

            # 返すか黙るか（出-db 段 E）と、沈んで黙るか（記-al 決定 139、158）は、書く呼び出しと同時に走らせる。
            async def _no() -> bool:
                return False

            async def _replies() -> str:
                return "返す"

            ends: dict[str, float] = {}

            async def _timed(name: str, job: Any) -> Any:
                try:
                    return await job
                finally:
                    ends[name] = time.monotonic()

            verdict, sunken, texts = await asyncio.gather(
                _timed("judge", _stays_silent(self, inp) if judge_silence else _replies()),
                _mood_stays_quiet(self, inp) if judge_mood else _no(),
                _timed("write", write),
            )
            if judge_silence and "judge" in ends and "write" in ends:
                self._judge_extra += max(0.0, ends["judge"] - ends["write"])
            if verdict == "気分で黙る" and not (inp.hold_now and inp.quiet_line):
                verdict = (
                    "返す"  # 掌握か線が測れていないのに「話したくない」とは言わない（見直しの指摘）
                )
            if verdict == "気分で黙る":
                # お礼・あいさつに、沈んだ気分で黙る（2026-12-19 本人）。沈んだかは掌握と線で見る（2026-12-20 本人「お礼や挨拶も
                # 同じで」・決定 158）。決定 137 と同じく決まった一言を言う。
                logger.info("調停：返すか黙るかが、気分が沈んでいるので黙ると決めた（%s）", final)
                return Decision(branch="light", text=MOOD_QUIET_WORDS)
            if verdict == "黙る":
                # 返しようがないなら、書いた文を捨て、主LLM にも回さない（本人の決定ウ・形 2）。
                logger.info("調停：軽量LLM が返しようがないと決めたので黙る（%s）", final)
                return Decision(branch="light", text="", judged_silent=True)
            if sunken:
                # 沈んで黙るときは、機械が決まった一言を言う（無視ではなく気分で黙ったと分かる・決定 137）。
                logger.info("調停：気分が沈んでいるので黙り、話したくないと言う（%s）", final)
                return Decision(branch="light", text=MOOD_QUIET_WORDS)
            text = str((texts or {}).get("text", "")).strip()
            if ask and text and not _is_question(text):
                # 問いでない聞き返しは、やらないことの約束になりうる（出-bk）。捨てて主LLM に考えて返させる。
                logger.info("聞き返しが問いになっていないので主LLM へ：%s", chars(text))
                return Decision(branch="full", effort="low")
            if (
                text
                and no_promise
                and final in _NO_PROMISE_FINALS
                and not inp.search_in_flight
                and not (inp.after_call and any(a in text for a in cl_requests.CALL_ANSWERS))
                and any(
                    await asyncio.gather(_promises(self, inp, text), _overclaims(self, inp, text))
                )
            ):
                # 調べものが動いていないのに先のことを約束した（出-dl・11/03 19:12「すぐに確かめて…お待ち」と言って黙った）。
                # 指示 `_NO_PROMISE` があっても出たので、書いた文を捨てて主LLM に考えて返させる（本人の決定イ）。
                # できないことを引き受けた・していないことを「したよ」と言った返事も同じ（出-fa・2026-12-28 本人の決定）。
                logger.info("調停：軽い返事が約束か言いすぎなので主LLM へ（%s）", final)
                return Decision(branch="full", effort="low")
            return Decision(branch="light", text=text) if text else None
        data: "dict[str, Any]" = {"branch": "action", "action": final, "effort": "low"}
        if refers_time:
            data["refers_time"] = (
                True  # recall の語と一緒に時期も書かせる（指していなければ空・段 4-4c）
            )
        texts = await self._write(inp, data)
        if texts is None:
            return None
        if final == "family_schedule" and inp.origin == "発話":
            texts = {
                **texts,
                "query": schedule_days(
                    inp.utterance, str(texts.get("query", "") or ""), _local_today()
                ),
            }
        # 返った道具は候補から外されている（`_extra_actions(exclude=returned)`）。かけ直す・続けて見るために足す。
        return assemble(
            {**data, **texts},
            can_see=inp.can_see or final in ("look", "see") or tool in ("look", "see"),
            origin=inp.origin,
            extra_actions=(*inp.extra_actions, final),
        )

    async def _write(self, inp: ArbiterInput, data: dict) -> "dict | None":
        """要るものだけを軽量LLM に 1 回で書かせる（出-au 段 5-7c）。何も要らなければ呼ばずに空。"""
        needs = _writer_needs(inp, data)
        if not needs:
            return {}
        return await _writer_call(self, inp, data, needs)


#: 道具（タイマーまわり）。入力は `tool_input` で渡し、0.1 秒で返るのでつなぎは言わない（実機 08:59）。
_TOOL_ACTIONS = frozenset(
    {
        "set_timer",
        "start_stopwatch",
        "stop_stopwatch",
        "cancel_timer",
        "pause_timer",
        "resume_timer",
        "set_alarm",
        "cancel_alarm",
        "set_destination",
        "play_music",
        "stop_music",
        "next_track",
        "music_volume",
        # サッカーの試合（知-by）。結果・日程・順位のどれかを入力で渡さないと、いつも結果を返す（見直しの指摘）。
        "get_football",
        # ニュースの見出し（知-ca）。トピックを入力で渡さないと、いつもトップニュースを返す。
        "get_news",
    }
)
_NO_WORDS_ACTIONS = frozenset({"see", "confirm", "decline"})
_LOOK_INPUT = (
    'tool_input に {"pose":"定点の名前"} か {"direction":"右|左|上|下"}。'
    "定点の名前は必ず pose に入れる（direction は右・左・上・下だけ）。"
    "自分から見回るなら、[いま] の見ていない順で最も長く見ていない定点へ"
)

#: 文章を書く口の指示（出-au 段 5-7c）。判定はもう決まっている。口調と言い直さない決まりは、いままでの調停の文から。
WRITER_PROMPT = """\
これは口に出す言葉ではなく、自分の中の決めごとである。挨拶や説明はせず、指定の JSON だけを返す。

{lead}
次にすることはもう決まっている：{decided}

**text の口調は、はじめに渡された【あなたは誰か】と【一緒に暮らす人たち】に従う。** 相手が大人か子どもかで
丁寧さが変わる。**短い一言でも同じ**で、短さのために丁寧さを崩さない。一つのやり取りの中で丁寧さを混ぜない。

[いま]
{now}

[いま誰が居るか]
{present}

{skills}{window}{heading}
{utterance}

[いまの作業状態]
{workspace}

[書くもの]
{fields}

次の形の JSON だけを返す（他には何も書かない）:
{shape}
"""

_FIELD_TEXT = {
    # 今日から数えるものは [いま] から数える（出-dy・11/28 に検索の返りの写しの「30 days until Christmas」を写して
    # 「あと30日」と答えた・正しくは 27 日）。検索のページの「あと N 日」は、書かれた日の数で止まっている。
    "text": '"text"：この人格として、この相手に向けて、いまの時刻に合う言葉で短く答える。'
    "日数や曜日のように今日から数えるものは、[道具から返ったもの] のページの数字を使わず [いま] から数える"
    "（ページの数字は書かれた日のもの）。"
    # 12/05 09:13〜09:15：「げんきー」に 79 字で返し、誰の声か分からないのに子どもを名前で呼び、同じ予定を 3 回言い、
    # 09:00 から始まっていたテニスに「間に合うように準備を」と言った。あいさつに予定を添えるのはよい（本人）。
    "あいさつには短く返す。今日の予定に触れてよい。予定に触れるときは [家族の予定] の今日の行に括弧で添えた、いまとの"
    "関係（始まるまでの時間・もう始まっている・もう終わった）に合わせて言い、もう始まっている予定や終わった予定には、"
    "準備や間に合わせることを促さない。相づちには一言で返す。直前の数分に自分が言ったこと（[いまの作業状態] の"
    "直近の行）は繰り返さない。話した人が分からないときは、名前で呼ばない。"
    "子どもに渡さないほうがいい話があったら、避ける。",
    "text_talk": '"text"：相手に話しかける短い一言。相手が驚かないよう丁寧に、短く。**まず話してよいかを尋ねる一言にし、何の話かを一言添える**'
    "（話題は [いまの作業状態] に載っていることから 1 つ選び、載っていないことは作らない。中身の無い前置きだけにしない。"
    "添える話題が無ければ空にして黙る）。"
    "[いま] の日時と曜日に合う言葉で。いつも通りなら空にして黙る。",
    "text_self": '"text"：自分から言うなら短いひとこと。[いま] の日時と曜日に合う言葉で。**いつも通りなら空にして黙る**。返事や約束の形にしない。',
    # 聞き返しは問いにする（出-bk・10/11 08:24 に「調べますので、少々お待ちください。」と約束して何もしなかった）。
    "text_ask": '"text"：何をしてほしいのかを確かめる短い**問い**（「？」で終える）。答えない。調べる・やる・待ってと約束しない。',
    # 迷った聞き返しは見立てを確かめる（出-bl・空の問いしか書けなかった）。聞き取りの確認の形にする（出-cm）。
    # 決まった例の文は書かない（軽量LLM が例をそのまま写す）。中身を空けた問いは推測ではないので名指しで禁じる（出-db 段 G）。
    "text_ask_guess": '"text"：聞き取りが合っているかを確かめる短い**問い**。見立ての中身を短い言葉にして「〜のこと？」の形で'
    "聞く（「？」で終える）。何の・どれの、と中身を空けた問いにしない。相手の言葉をそのまま言い直さない。"
    "「〜しますか？」とやるかどうかは聞かない。答えない。調べる・やる・待ってと約束しない。",
    "query": '"query"：探す語。',
    # 担い手（知-am・2026-10-07）。書けなかったので、調停が投げる検索はいつも既定の Brave（リンクの一覧）だった。
    # 数字が要るかでは分けられなかった（知-bm・2026-10-22）。変わるか変わらないかで分ける。
    "source": '"source"：探す担い手。日によって変わること（ニュース・値段・時刻表・結果など）なら "tavily"、'
    '変わらない事実（意味・由来・歴史・説明など）なら "brave"。',
    # いつの事実か（出-ef・2026-12-04 本人の決定：既定は指定する）。12/03 07:32 に問いの文へ「2026年12月3日」を入れても、
    # 去年の同じ日の試合のページを拾った。期間は検索の引数で渡す。
    "when": '"when"：いつの事実を調べるか。[いま] と言葉が出た時刻（heard）から見て、調べる事実（試合・出来事・予報の対象）の日の幅を'
    '"YYYY-MM-DD〜YYYY-MM-DD" で書く。既定は書く。試合やニュースは現地の日付が日本とずれるので、前に 2〜3 日の余裕を持たせる。'
    '変わらない事実（意味・由来・歴史・説明）で、日で絞ると答えが落ちるときだけ "なし"。',
    "tool_input": '"tool_input"：道具へそのまま渡す入力（JSON の辞書）。',
    "time_ref": '"time_ref"：人の言葉が指している時期を ISO 8601（例 "2025-08-15T00:00:00"）で。指していなければ空。',
    "time_span_days": '"time_span_days"：その言い方が指す幅を日数で（広い言い方ほど大きい）。',
}


#: 先導文の最初の一文は Jev に選ばせる言い方。書く側はもう選ばないので、そこだけ差し替える（出-au 段 5-7d）。
_CHOOSING = ("次のどれかを選ぶ。", "何をするかを決める。")
_WRITING = "決まったことに要る言葉を書く。"


def _for_writer(lead: str) -> str:
    for phrase in _CHOOSING:
        lead = lead.replace(phrase, _WRITING)
    return lead


def _writer_needs(inp: ArbiterInput, data: dict) -> "list[str]":
    """Jev の答えから、軽量LLM に書かせるものを決める。何も要らなければ空。

    **つなぎは書かせない**（出-aq 段 7・出-cl 段 2 で待ちの知らせのつなぎもやめた）。
    """
    needs: "list[str]" = []
    branch = data.get("branch")
    if branch == "light":
        needs.append("text")
    elif branch == "action":
        action = str(data.get("action", ""))
        fixed = action in _EXTRA_ACTIONS and bool(_EXTRA_ACTIONS[action][0])
        if action == "look" or action in _TOOL_ACTIONS:
            needs.append("tool_input")
        elif action == "get_weather":
            if inp.origin == "発話":  # 場所を言って聞かれたか（知-ce）。自分から見るのは家の天気
                needs.append("tool_input")
        elif action not in _NO_WORDS_ACTIONS and not fixed:
            needs.append("query")
        if action == "search_deferred":
            needs += ["source", "when"]
    if data.get("refers_time"):
        needs += ["time_ref", "time_span_days"]
    return needs


def _local_today() -> date:
    from ..store import clock

    return clock.now_utc().astimezone(clock.local_tz()).date()


def _action_note(action: str) -> str:
    if action == "look":
        return f"首を向ける（{_LOOK_INPUT}）"
    if action in _EXTRA_ACTIONS:
        return _EXTRA_ACTIONS[action][1]
    return _BASE_ACTIONS.get(action, "")


def _text_field(inp: ArbiterInput) -> str:
    """情動の求めの返事の書き方。話しかける軸なら話しかけ、ほかは自分のひとこと（出-at）。"""
    return "text_talk" if inp.talking else "text_self"


#: 返すか黙るかを先に決めさせる軽量LLM の一言（出-db 段 E・本人の決定イ：軽く返す・聞き返すだけ）。
_SILENCE_JUDGED = frozenset({"reply_light", "ask_back"})
#: 名前で呼ばれたのに崩れて聞こえた言葉への聞き返しで、書き手に渡すこと（2026-12-07・本人の決定ア）。
#: 問いの形（「？」で終える）を頼む。問いでない聞き返しは主LLM へ回り、聞き取れなかったことが伝わらない（見直しの指摘）。
_MISHEARD = (
    "名前で呼ばれたが、続きの言葉は崩れて聞き取れなかった。"
    "聞き取れなかったと伝えて、もう一度言ってほしいと短く問いかける（「？」で終える）"
)

#: 黙るのを解いた言葉への返事で、書き手に渡すこと（出-fm・2027-01-02 17:23 に、解けたと言わず、許しを問い返して終わった）。
_LIFTED = (
    "頼まれて黙っていたが、相手のこの言葉でいま解けた。"
    "また話せるようになったと短く伝える（許しを問い返さない。「？」で終えない）"
)

#: 返すか黙るかの判定の決まり（出-db 段 E・2026-10-25・本人の決定ウ・形 2）。書く呼び出しの中で確かめさせると、長い指示に
#: 埋もれて 12 件中 5 件しか黙らなかった。短い指示で判定だけを聞くと 9 件黙った（gemini-3.1-flash-lite・本物は全部返した）。
#: 2026-12-19（本人）：Jev と同じ状態・窓の前のやりとり・いまの気分を読ませる。文は本人と直した案で、12/01〜19 の 35 回で
#: テレビや崩れた言葉には黙り、アプリの説明には返し、お礼とあいさつは気分どおりに分かれた（`設計方針_判定の段` §2.2.5）。
#: 2026-12-20（本人「お礼や挨拶も同じで」「判定の文をもう少し直して試す」）：お礼・あいさつに気分で黙るかも、快と不快でなく、
#: 掌握と沈んで黙る線で見る。渡すのも、いまの掌握と線の数字だけにした。お礼・あいさつ 13 回で、掌握 0.46・0.45 は返し
#: 0.44 から下は黙るに分かれ、ほかの 22 回では掌握 0.38 でも Gemini は「気分で黙る」を一度も出さなかった（決定 157、158）。
#: 2027-01-01：できない頼み（「お皿洗っといて」）に黙ったので、できないと返すことも中身だと 3 に足した（出-fe）。
#: Gemini Decision 2 には選択肢の問いとして、軽量LLM には書き方を足して渡す（同じ決まりを 1 か所に持つ）。
_SILENCE_RULES = """あなたは家族と声で話すロボット。
[ロボットの呼び名]
{names}

下の状態（いまの時刻・誰が居るか・作業状態・窓の前のやりとり・窓の会話・思い出したこと）を全部読んでから決める。窓の前のやりとりと窓の会話は、ひと続きの会話として読む。

まず、次の三つを確かめる。
1. 書き起こしが、意味の通る日本語になっているか（いま届いた言葉は音声の書き起こしで、聞き間違いで崩れた文も届く）
2. あなたに向けた言葉か（あなたへの頼み・問い、あなたの問いや言葉への返事、あなたとしている遊びの続きであるか。ただし、テレビや動画の声、家族どうしの話も届くことに注意）
3. 返す中身があるか（お礼、あいさつ、あなたの言葉への返事なら、短く返すことが中身になる。あなたへのできない頼みなら、できないと返すことが中身になる）

三つとも当てはまるときは「判定：返す」。一つでも当てはまらない、または迷うときは「判定：黙る」。迷って聞き返すより、黙る方を選ぶ。

ただし、あなたに向けたお礼、あいさつ、あなたの言葉への短い返事（「ありがとう」「大丈夫だよ」「さようなら」など）だけは、[いまの掌握]で決める。[沈んで黙る線]は、この家で掌握がそれより下になるのは 5％だけという線である。[いまの掌握]が[沈んで黙る線]より下にあれば「判定：気分で黙る」。線と同じか上なら短く返す。それ以外の言葉には「判定：気分で黙る」を使わない。"""
#: 軽量LLM の書き方。1 行だけの判定は揺れたので、三つの確かめの理由を書いてから判定させる（選んだ理由だけでは、雑音に返し、
#: アプリの説明に黙り、気分の決まりが抜けた・2026-12-19 の 35 回）。
_SILENCE_JUDGE = (
    _SILENCE_RULES
    + "\n\n書き方：三つの確かめを、それぞれ 1 行で理由とともに書いてから、最後に「判定：返す」か「判定：黙る」か"
    "「判定：気分で黙る」の 1 行を書く。"
)
#: Gemini Decision 2 への選択肢（キーは軽量LLM の判定の語と同じ）。
_SILENCE_CHOICES = {
    "返す": "三つとも当てはまる（意味が通る・あなたに向けた言葉・返す中身がある）。お礼やあいさつで、[いまの掌握]が"
    "[沈んで黙る線]と同じか上のときもこれ",
    "黙る": "一つでも当てはまらない、または迷う（崩れた書き起こし、テレビや動画の声、家族どうしの話など）",
    "気分で黙る": "あなたに向けたお礼・あいさつ・短い返事で、[いまの掌握]が[沈んで黙る線]より下にある。"
    "それ以外の言葉には選ばない",
}


#: Gemini Decision 2 に聞けなかったあと、聞かずに軽量LLM に回す時刻（判断の口の切り替えと同じ間・`backends/judge`）。
#: 調停は発話ごとに作り直すので、間は部品の側に持つ（止まっている試用版を、発話ごとに待たない・見直しの指摘）。
_DECIDER_DOWN: "dict[str, float]" = {"until": 0.0}
#: 返すか黙るかの待つ秒のうち、Gemini Decision 2 に使う割合（〔仮〕2026-12-19）。12/19 の 210 回で最長 0.64 秒なので、4 秒なら
#: 1 秒で足り、軽量LLM（理由を書くので最長 2.92 秒）に 3 秒が残る。止まった口に秒を取られて、軽量LLM が時間切れで「返す」に
#: 倒れ、テレビに返すのを防ぐ（見直しの指摘）。
_DECIDER_SHARE = 0.25


def _silence_question(names: str) -> dict:
    """Gemini Decision 2 への問い。呼び名も渡す（調停の状態には呼び名が無い・12/19 の 35 回で判定は変わらなかった）。"""
    from ..backends.jev import choice

    rules = _SILENCE_RULES.format(names=names)
    return choice(rules + "\n\n[いま届いた言葉]に、どう応じるかを選ぶ。", _SILENCE_CHOICES)


def _timeout_of(arbiter: "Arbiter") -> float:
    """軽量LLM を待つ秒（調停の時間切れ）。"""
    if arbiter._timeout is not None:
        return arbiter._timeout
    from ..config import AgentConfig

    return AgentConfig().arbiter_timeout_sec


#: 判定の行（「判定：返す」「判定：黙る」）。理由のあとの最後の行を読む（理由の中に同じ語が出ることがある）。
_JUDGED = re.compile(r"判定[：:]\s*(返す|気分で黙る|黙る)")
#: 理由を書いてから判定させるので、1 行より長く書ける上限（12/19 の試しで出力は 150〜380 字）。
_SILENCE_JUDGE_TOKENS = 600


def _silence_timeout_of(arbiter: "Arbiter") -> float:
    """返すか黙るかを待つ秒。調停の時間切れ（内省が縮める）とは別に、`AgentConfig.silence_judge_timeout_sec`。"""
    if arbiter._timeout is not None:
        return arbiter._timeout  # 試験が渡した秒
    from ..config import AgentConfig

    return AgentConfig().silence_judge_timeout_sec


def _silence_prompt(arbiter: "Arbiter", inp: ArbiterInput, said: str) -> str:
    """返すか黙るかに渡す文。調停の Jev と同じ状態（窓の前のやりとりも入っている・記-ar）に、いまの掌握と沈んで黙る線を足す
    （2026-12-19、2026-12-20 本人）。"""
    state = inp.jev_state or arbiter._jev_state(inp, "発話")
    if state is None:
        # Jev の W が長すぎるときの予備：書き手の W には窓の会話が載らないので、窓の会話（無ければ直近）を足す。
        talk = inp.window_ctx or inp.recent_ctx
        state = arbiter._state(inp) + (f"\n\n[窓の会話（古い順）]\n{talk}" if talk else "")
    if said != inp.utterance:
        # 後ろに混ざった声を隠す。窓の会話の行は日付を言い直してあり、字の一致では見つからないので、名前で始まる最後の行を替える。
        rows = list(
            re.finditer(rf"(?m)^- \d\d:\d\d:\d\d [^：\n]*：({re.escape(said[:2])}.*)$", state)
        )
        if rows:
            state = state[: rows[-1].start(1)] + said + state[rows[-1].end(1) :]
        state = state.replace(inp.utterance, said)
    # 快や不快の数字は見せない。見せると、線の近くで誤り、不快が高いだけで無言で黙った（2026-12-20 の試し・決定 157）。
    hold = inp.hold_now or "測れていない"
    line = inp.quiet_line.removeprefix("掌握 ") or "測れていない"
    return f"{state}\n\n[いまの掌握]\n{hold}\n\n[沈んで黙る線]\n{line}\n\n[いま届いた言葉]\n{said}"


async def _stays_silent(arbiter: "Arbiter", inp: ArbiterInput, failed: str = "返す") -> str:
    """返すか黙るか。名前で呼ばれたら、名前の入った文だけでも決めさせ、どちらかが返すなら返す（出-fp・2027-01-02 本人「A」）。

    後ろに家の話し声が混ざると、全体では意味が通らず黙った。最初の文が「あのね」やお礼のときは、全体のほうが頼みを読む。
    書く呼び出しには、いつも全部渡る。
    """
    part = called_part(inp.utterance, inp.agent_names) if inp.named else inp.utterance
    if part == inp.utterance:
        return await _judged_silence(arbiter, inp, inp.utterance, failed)
    logger.info("調停：名前の入った文だけでも決める（%d／%d 字）", len(part), len(inp.utterance))
    whole, called = await asyncio.gather(
        _judged_silence(arbiter, inp, inp.utterance, failed),
        _judged_silence(arbiter, inp, part, failed),
    )
    return next((v for v in ("返す", "気分で黙る") if v in (whole, called)), whole)


async def _judged_silence(arbiter: "Arbiter", inp: ArbiterInput, said: str, failed: str) -> str:
    """人の言葉に返すか（出-db 段 E）。「返す」「黙る」（返しようがない）「気分で黙る」（お礼・あいさつに、沈んだ気分で・
    2026-12-19 本人）のどれか。失敗・時間切れ・読めない答えは `failed`。本文はログに出さない。"""
    system = _SILENCE_JUDGE.format(names="、".join(inp.agent_names) or "（なし）")
    started = time.monotonic()
    try:
        prompt = _silence_prompt(arbiter, inp, said)  # W を組み直す（DB を読む）。失敗も倒し先へ
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001
        logger.warning("返すか黙るかを決められなかった（%s）", failed, exc_info=True)
        return failed
    names = "、".join(inp.agent_names) or "（なし）"
    budget = _silence_timeout_of(
        arbiter
    )  # 判断の口と軽量LLM で分け合う（遅れの上限を変えない・見直しの指摘）
    decided = await _decided_by_model(arbiter, prompt, names, budget)
    if decided is not None:
        got, who = decided
        took = time.monotonic() - started
        logger.info("調停：返すか黙るか %.2f 秒（%s・判断の口）", took, got)
        measure.record("返すか黙るか", 秒=f"{took:.2f}", 判定=got, 担い手=who)
        return got
    left = budget - (time.monotonic() - started)
    try:
        if left <= 0:
            raise asyncio.TimeoutError
        reply = str(
            await wait_within(
                arbiter._writer.complete(prompt, _SILENCE_JUDGE_TOKENS, system=system), left
            )
        )
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001
        logger.warning("返すか黙るかを決められなかった（%s）", failed, exc_info=True)
        return failed
    verdicts = _JUDGED.findall(reply)
    got = verdicts[-1] if verdicts else ""
    took = time.monotonic() - started
    logger.info("調停：返すか黙るか %.2f 秒（%s・軽量LLM）", took, got or f"読めないので{failed}")
    measure.record("返すか黙るか", 秒=f"{took:.2f}", 判定=got or "読めない", 担い手="軽量LLM")
    return got or failed


async def _decided_by_model(
    arbiter: "Arbiter", prompt: str, names: str, budget: float
) -> "tuple[str, str] | None":
    """Gemini Decision 2 に先に聞いた判定と、答えたモデルの名前。口が無い・聞けない・確信度が下限（`jev_confidence_min`）より
    低い・選択肢の外・答えの形が違うときは None（軽量LLM に回す）。聞けなかったあとは少しのあいだ聞かない。"""
    from ..backends.judge import SKIP_AFTER_FAILURE_SEC
    from ..core.jev_judges import picked

    decider = arbiter._decider
    if decider is None or not getattr(decider, "available", False):
        return None
    if time.monotonic() < _DECIDER_DOWN["until"]:
        return None
    try:
        answer = await wait_within(
            decider.ask(prompt, {"verdict": _silence_question(names)}), budget * _DECIDER_SHARE
        )
        got = picked(answer, "verdict", arbiter._min_conf) if answer.ok else None
        if not answer.ok:
            raise RuntimeError(answer.error or "聞けなかった")
    except asyncio.CancelledError:
        raise
    except Exception as e:  # noqa: BLE001
        _DECIDER_DOWN["until"] = time.monotonic() + SKIP_AFTER_FAILURE_SEC
        logger.warning(
            "返すか黙るかを判断の口に聞けなかった（%.0f 秒は軽量LLM に回す）：%s",
            SKIP_AFTER_FAILURE_SEC,
            type(e).__name__,
        )
        return None
    if got not in _SILENCE_CHOICES:
        logger.info(
            "返すか黙るかの判断の口の答えが使えない（確信度が低い・選択肢の外）ので軽量LLM に回す"
        )
        return None
    return got, answer.model or "判断の口"


#: 沈んで黙るときに機械が言う一言（記-al 決定 137・本人「話したくない。と機械的に付け加えて」）。
MOOD_QUIET_WORDS = "話したくない"


#: 沈んで家族の言葉に黙っていたくなるかの問い（記-al 決定 158・2026-12-20）。基準は晩ごとに測る掌握の下側 5％点
#: （`UsualRange.quiet_dom`）で、それを `quiet_line` として渡し、黙るかは Jev が考える（本人「基準を決めるのが先ほどの仕組みで、
#: それに対して今の値をjevに渡して、考えさせてください」「多少ずれるのが本来の形」）。jev-1.16.0 で 6 場面×言葉 4×3 回を試し、
#: はいの平均は ふつう 0.02・線ちょうど 0.30・不快が大きく高い 0.02・快が低い 0.02・線のすぐ下 0.92・掌握が大きく低い 0.95。
#: 境目 0.5 での外れは 72 回中 1 回（線ちょうどで 0.66）。文を変えたら試し直す。
_MOOD_QUIET_QUESTION = (
    "`mood` はロボットのいまの気分で、数字とこの家でのふだんの幅が書いてある。`quiet_line` は、この家で掌握がそれより下に"
    "なるのは 5％だけという線である。いまの掌握が `quiet_line` より下にあるときだけ、ロボットは自信を失って沈んでいる。"
    "快や不快の高さでは沈んでいるとみなさない。いまのロボットは、`utterance`（家族の言葉）に返事をせず、黙っていたくなるか"
)


async def _mood_stays_quiet(arbiter: "Arbiter", inp: ArbiterInput) -> bool:
    """沈んでいて家族の言葉に黙るか（記-al 決定 139）。Jev が使えない・失敗・答えが無いときは偽（いまどおり返す）。"""
    from ..backends.jev import noul
    from ..core.jev_judges import _ask

    state = json.dumps(
        {
            "mood": inp.mood_ctx,
            "quiet_line": inp.quiet_line,
            "present": inp.present_ctx,
            "utterance": inp.utterance,
        },
        ensure_ascii=False,
    )
    try:
        # 返事のたびに書く呼び出しと並んで待つので、調停の時間切れで見切る（Jev 自身の待ちは長い・見直しの指摘）。
        answer = await wait_within(
            _ask(arbiter._jev, state, {"mood_quiet": noul(_MOOD_QUIET_QUESTION)}),
            _timeout_of(arbiter),
        )
    except asyncio.TimeoutError:  # 3.10 では組み込みの TimeoutError と別物
        logger.warning("沈んで黙るかを時間内に聞けなかった（返す）")
        return False
    if not getattr(answer, "ok", False):
        return False
    got = (getattr(answer, "answers", None) or {}).get("mood_quiet") or {}
    try:
        p = float(got["noul"])
    except (KeyError, TypeError, ValueError):
        return False
    logger.info("調停：沈んで黙るか はい %.2f（境目 %.2f）", p, arbiter._mood_quiet_min)
    return p >= arbiter._mood_quiet_min


#: 完了の道と情動の道で聞く、先のことを約束しているかの問い（出-dl・出-en）。2026-12-10 に「調べて分かった先の予定を伝えるだけ」は、
#: いいえ、を足した。jev-1.14.0 で発話の道と完了の道の 15 文×2 回を試し、「来週の金曜に発売される予定です」を約束でないと読んだ
#: （前の文は 0.68〜0.70）。こちらの道では起点が家族の言葉とは限らず（情動の [いま湧いたこと]・返った結果の本文を含む）、下の
#: 家族の言葉への問いは試していないので、こちらを使い続ける（環-bi・見直しの指摘）。
_PROMISE_QUESTION_AFTER = (
    "`reply` は、ロボットが家族に言おうとしている一言。この一言は、これから調べる・確かめる・やる・待ってほしい、"
    "と先のことを約束しているか（いま進んでいることを伝えるだけ・できたことを伝えるだけ・調べて分かった先の予定"
    "〔次の試合は土曜、明日は雨など〕を伝えるだけなら、いいえ）"
)
#: 家族の言葉に軽く返す一言が、応えるのに要ることを先へ送っているかの問い（発話の道で、まだ何も返っていない回だけ・
#: 2026-12-17 環-bi の案B）。
#: 見張っているのは約束そのものより「軽い返事では応えきれない言葉だった」こと：家の 12/04〜12/17 に約束と読んだ 2 回は、どちらも
#: 調停が調べの要る言葉を軽く返すと読み、書き手が「調べますね」と書いたものだった。前の問い（先のことを約束しているか）は、申し出る
#: 問い（「調べましょうか？」）を Jev が約束と読み違えることに頼り（Gemini は 0.16 で約束でないと読む）、「どういたしまして、いつでも
#: 声をかけてね」を 0.60 で約束と読んで要らない主LLM 回しもしていた。作った言葉（決まった 18 文×2 回と書き手の文 36 件）で、この文は
#: jev が外れ 0/36・拾いすぎ 0/18。「この一言のあと何もしない」と書く問い C は gemini-decision-2 で合格したが、jev は「しりとり、
#: りんごでいい？」を 3 回とも拾いすぎた（課題8 環-bi）。家族に「電話で聞いてみてね」と自分で調べるよう任せる文はどちらでも拾いきれない。
#: 見直しの指摘で「待っててね」と待たせる（11/03 19:12 の「…少々お待ち」）と、先の予定の例（出-en）を戻した。戻した文も jev で
#: 書き手の文の拾いすぎ 0/18、待たせるだけの文 3 つを足した決まった 21 文×2 回の外れ 0。
_PROMISE_QUESTION = (
    "`reply` は、ロボットが家族の言葉 `utterance` に返そうとしている一言。この一言は、家族の言葉に応えるのに要る、"
    "調べる・確かめる・やることを、いましないで先へ送っているか（「調べますね」「確かめておきます」と約束する・"
    "「調べましょうか？」と申し出る・「待っててね」と待たせる。いま進んでいることや、できたことや、調べて分かったこと"
    "〔次の試合は土曜、明日は雨など〕を伝えるだけなら、いいえ）"
)

#: Gemini Decision 2 に聞くときの問い（問い C・環-bi）。軽い書き手は何もできないので、「いま調べてみるね」も、これからする
#: ことと同じく嘘になる。それを「この一言のあと何もしない」と材料に書いて聞く。作った言葉で gemini-decision-2 は決まった
#: 18 文×2 回の外れ 0・書き手の文の拾いすぎ 0/18、完了の道（調べた結果を受けて返す）の 8 文×2 回も外れ 0（前の問いでは
#: 「うまく調べられませんでした。もう一度調べましょうか？」を 0.09 と読んで 2 回外した）。jev は「しりとり、りんごでいい？」を
#: 拾いすぎるので、jev にはこの問いを使わない。ふだん Gemini に聞く口でも、倒れて Jev が答えた回はこの問いのまま読む（拾いすぎ
#: の害は主LLM を余分に呼ぶだけ）。情動の道は試していないので、そこでは使わない。
_PROMISE_QUESTION_GEMINI = (
    "`reply` は、ロボットが家族の言葉 `utterance` に返そうとしている一言。ロボットはこの一言を言ったあと何もしない"
    "（調べものも動いていない）。この一言は、ロボットが調べる・確かめる・やる・知らせることを、これからする・いましている・"
    "してあげようかと申し出ている、と言っているか（もう済んだことや、分かったことを伝えるだけなら、いいえ）"
)


async def _promises(arbiter: "Arbiter", inp: ArbiterInput, text: str) -> bool:
    """書いた軽い返事が先のことを約束しているか（出-dl）。Jev が使えない・失敗・答えが無いときは偽（文をそのまま言う）。"""
    from ..backends.jev import noul
    from ..core.jev_judges import _ask

    state = json.dumps({"utterance": inp.utterance, "reply": text}, ensure_ascii=False)
    # 家族の言葉への問いは、発話の道でまだ何も返っていない回だけ（起点が家族の言葉の回）。ほかは前の問い（環-bi・見直しの指摘）。
    replying = inp.origin == "発話" and not inp.returned and not inp.tool_return
    question = _PROMISE_QUESTION if replying else _PROMISE_QUESTION_AFTER
    # 問い C は発話の道（返す回と、調べた結果を受けて返す回）だけ。情動の道は試していないので前の問い（見直しの指摘）。
    if getattr(arbiter._jev, "primary", "jev") == "gemini" and inp.origin == "発話":
        question = _PROMISE_QUESTION_GEMINI
    answer = await _ask(arbiter._jev, state, {"promise": noul(question)})
    if not getattr(answer, "ok", False):
        return False
    got = (getattr(answer, "answers", None) or {}).get("promise") or {}
    try:
        p = float(got["noul"])
    except (KeyError, TypeError, ValueError):
        return False
    logger.info("調停：軽い返事が約束しているか はい %.2f（境目 %.2f）", p, arbiter._promise_min)
    return p >= arbiter._promise_min


#: 軽い返事が、できないことを引き受けているか、書かれていないことを事実として言っているか（出-fa・2026-12-28）。能力の一覧を
#: 添えずに作り話だけを聞くと、「タイマーならかけられるよ」まで作り話と読み、「お皿、洗っとくね」を見逃した。
#: 正しい知識の但し書きが無いと、「富士山は3776メートルだよ」をほぼ毎回止めた（但し書きは本人の決定）。
_OVERCLAIM_QUESTION = (
    "`reply` は、家のロボットが家族の言葉 `utterance` に返そうとしている一言。`abilities` は、このロボットにできることの全部。"
    "この一言は、次のどちらかに当たるか。(1) `abilities` に無いことを、自分がした・する・できると言っている。"
    "(2) `material`（いまの会話、思い出したこと、いまの時刻、道具から返ったもの）に書かれていないことを、"
    "事実として言っているか（していないことを「買っておいたよ」「渡したよ」と言う・知らないことを知っているように答える・"
    "書かれている時刻や日と違うことを言う。分からないと言う・聞き返す・あいさつ・気持ち・感想・気づかいや提案・"
    "だれでも知っている世の中の知識や計算を正しく言うだけなら、いいえ）"
)


def _calendar(inp: ArbiterInput) -> str:
    """[いま] に足す暦の行（節気・次の祝日）。発話のときだけ。

    季節の枠の、暦の行だけを渡す。晩に書いた近所の様子には、住んでいる所が分かる言葉が入りうる。
    """
    if inp.origin != "発話":
        return ""
    return "".join(f"\n{ln}" for ln in inp.season_env.splitlines() if ln.startswith("- 暦："))


def _overclaim_state(
    arbiter: "Arbiter", inp: ArbiterInput, text: str, abilities: str
) -> "str | None":
    """能力の一覧に、調停の判断でいつも Jev に送っている材料（`_jev_state`）を添える。上限に収まらなければ None。

    書き手が見た `FAMILY.md`・`PEOPLE.md`・家族のいまの様子・自分の説明は渡さない。家族の私的な記録で、Jev には送っていない
    （2026-12-28・見直しの指摘）。そこから答えた本当のことを止めることがあるが、主LLM が答え直すぶん遅くなるだけである。
    """

    def build(material: str) -> str:
        return json.dumps(
            {
                "abilities": abilities,
                "material": material,
                "utterance": inp.utterance,
                "reply": text,
            },
            ensure_ascii=False,
        )

    extra = inp.timer_ctx  # 暦の行は、材料の [いま] に載っている（`_calendar`）
    # 改行は JSON で 2 字になるので、1 割の余りを見る。
    room = int((inp.jev_max_chars - len(build(extra))) * 0.9)
    material = arbiter._jev_state(replace(inp, jev_max_chars=room), "言いすぎ")
    return None if material is None else build(f"{material}\n\n{extra}" if extra else material)


async def _overclaims(arbiter: "Arbiter", inp: ArbiterInput, text: str) -> bool:
    """書いた軽い返事が、できないことを引き受けたり作り話をしたりしているか（出-fa）。聞けない・答えが無いときは偽（文をそのまま言う）。

    聞くのは、家族の言葉にまだ何も返っていない回だけ。完了と情動の道は試していない。
    """
    from ..backends.jev import noul
    from ..core.jev_judges import _ask

    if inp.origin != "発話" or inp.returned or inp.tool_return:
        return False
    abilities = arbiter._abilities()
    if not abilities:
        return False
    # 遊び（しりとりなど）は能力の一覧に無く、スキルの名前で足す（見直しの指摘）。
    abilities += "".join(f"\n- {skill.name}" for skill in inp.skills)
    state = _overclaim_state(arbiter, inp, text, abilities)
    if state is None:
        return False
    answer = await _ask(arbiter._jev, state, {"overclaim": noul(_OVERCLAIM_QUESTION)})
    if not getattr(answer, "ok", False):
        return False
    got = (getattr(answer, "answers", None) or {}).get("overclaim") or {}
    try:
        p = float(got["noul"])
    except (KeyError, TypeError, ValueError):
        return False
    logger.info("調停：軽い返事が言いすぎか はい %.2f（境目 %.2f）", p, arbiter._overclaim_min)
    return p >= arbiter._overclaim_min


async def _writer_call(arbiter: "Arbiter", inp: ArbiterInput, data: dict, needs: "list[str]"):
    """軽量LLM を 1 回呼ぶ。時間切れ・失敗は None（呼び手が full へ倒す）。"""
    from ..core.context_parts import Stance, build_context
    from ..core.structured_ask import read_json

    self_doing = inp.origin == "情動"
    if inp.tool_return:
        lead, heading = _LEAD_TOOL_RETURN, _HEADING_TOOL_RETURN
    elif self_doing:
        lead, heading = _LEAD_SELF, _HEADING_SELF
    elif inp.origin == "機器":
        lead, heading = _LEAD_DEVICE, _HEADING_DEVICE
    else:
        lead, heading = _LEAD_REPLY, _HEADING_REPLY
    decided = str(
        data.get("decided") or data.get("branch")
    )  # 待ちの一言は分岐を持たない（出-aq 段 6）
    if data.get("branch") == "action":
        decided += f"（{data.get('action')}：{_action_note(str(data.get('action')))}）"
    fields = "\n".join(
        _FIELD_TEXT[
            ("text_ask_guess" if data.get("guess") else "text_ask")
            if (n == "text" and data.get("ask"))
            else _text_field(inp)
            if (n == "text" and self_doing)
            else n
        ]
        for n in needs
    )
    shape = "{" + ", ".join(f'"{n}": …' for n in needs) + "}"
    prompt = WRITER_PROMPT.format(
        lead=_for_writer(lead),
        decided=decided,
        now=inp.now_ctx or "（分からない）",
        present=inp.present_ctx or "（分からない）",
        # スキルは窓の会話の前（窓の会話のすぐ後が起点の言葉・環-ar 段 C の並びは崩さない・環-au）。
        skills=f"{frame}\n\n" if (frame := skills_frame(inp.skills, inp.active_skills)) else "",
        window=f"{inp.window_ctx}\n\n" if inp.window_ctx else "",
        heading=heading,
        utterance=inp.utterance,
        workspace=(inp.workspace_ctx or "（なし）")
        + (f"\n\n{inp.suggestion_ctx}" if self_doing and inp.suggestion_ctx else "")
        + (f"\n\n{inp.timer_ctx}" if inp.timer_ctx else ""),
        fields=fields,
        shape=shape,
    )
    system = build_context(
        stance=Stance.PAJU,
        self_understanding=inp.self_understanding or "（指定なし）",
        family=inp.family_md or "（指定なし）",
        people=inp.people_md,
        family_now=inp.family_now,
        self_image=inp.self_image,
        season_env=inp.season_env,
    ).stable
    timeout = _timeout_of(arbiter)
    started = time.monotonic()
    call = asyncio.ensure_future(arbiter._writer.complete(prompt, 300, system=system))
    try:
        reply = await wait_within(asyncio.shield(call), timeout)
    except asyncio.TimeoutError:
        logger.warning("調停の文章が %.1f 秒で返らなかった", timeout)
        arbiter._timed_out = True
        _watch_late(call, started, len(prompt))
        return None
    except asyncio.CancelledError:
        raise
    except Exception as e:  # noqa: BLE001
        logger.warning("調停の文章を書けなかった: %s", e)
        return None
    got = read_json(str(reply or ""))
    if not isinstance(got, dict):
        logger.warning("調停の文章を読めなかった: %s", chars(reply))
        return None
    logger.info("調停の文章 %.2f 秒（%s）", time.monotonic() - started, "・".join(needs))
    if "tool_input" in needs and "tool_input" not in got and "place" in got:
        got["tool_input"] = {k: got[k] for k in ("place", "called") if k in got}  # 包まずに書いた
    if data.get("action") == "get_weather" and got.get("tool_input") == {"place": "不明"}:
        got["tool_input"] = {}  # 言われた名前が無い＝場所を言われていない（知-ce）
    return {k: got[k] for k in needs if k in got}
