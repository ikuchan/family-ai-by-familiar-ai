"""イベント駆動ループ（#11 段階1）：I（情報処理機構）の最小縦切り。

設計正本＝`設計図_Mermaid` ③ I 詳細図。ここでは I の中の **LPM（ループ核）** と
**QC（完了キュー）** だけを実体化する。反復は QC を drain（取込→O 書込）→ REC（想起→W）→
GEN（生成）で進み、say で1出力して終わる／内部ツール（recall）は結果を QC へ積んで次反復へ
連鎖する（[D-単一想起]：相関ID を使わず結果は O→W 経由で再会）。

人の発話はこの経路が処理する。AIF/DIF/QA/QD、ARB/APR/ACT/MNT の
クラス分離は後続段階（ここでは stub しない）。永続化は既存 `_run_post_response_pipeline`
（utility LLM のみ）を流用し、消化した完了 O はターン観察 id で supersede する。
"""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path
import contextlib
import functools
from dataclasses import dataclass, replace
import logging
import re
import time
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

from ..core import cl_requests
from ..core.device_place import DESTINATION_TOOL, Where, destination_order

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..backends.types import TurnResult
    from .asker_notice import Notice, Relay

from ..poses import DIRECTIONS, asked_target, asks_to_turn, beside_a_place, nearest_pose, only_turn
from ..scene import extract_entities, read_photo
from ..store import clock
from .arbiter import _LIFTED, Arbiter, ArbiterInput, Decision as ArbiterDecision
from ..store.relations import KIND_EXCHANGE, KIND_REACTION, KIND_REVISION
from ..io.dif import DIF
from ..voice_guard import get_shared_voice_guard
from ..core import (
    dates_from_now,
    device_owed,
    family_now,
    final_version,
    football_sources,
    jev_judges,
    not_interested,
    parsing,
    reaction,
    recall_kind,
    unsaid,
)
from ..core.aio import spawn_outside, wait_within
from ..core.completion_kind import (
    NOT_OPENED,
    ALREADY_TURNED,
    AT_END,
    NOT_TURNED,
    REPLACED_BY_REACTION,
    TURN_ONLY,
    TURNED,
    not_run,
)
from ..core.drive_autonomy import PATROL_AXES, TALKING_AXES
from ..core.football_watch import WATCH_MARK
from ..core.reaction_cue import TIMEOUT_RECORDING, TIMEOUT_WORDS
from ..core.silence_hold import Heard
from ..core.speaker_claim import aliases_of
from ..core.tool_gate import gate_personal_tools
from ..core.tool_text import tool_calls_from_text
from ..core.heard import HEARD_DIRECTION
from ..core.inner_state import asks_mood
from ..io.oif import MI, Recalled
from ..person_memory_manager import AGENT_SELF_ID, DEFAULT_PERSON_ID
from .speech_check import (
    ARRIVED_CHARS,
    PAST_CHARS,
    call_names_in,
    facts_ctx,
    fit_arrived,
    past_rows,
)
from ..core.wake_window import WakeWindow
from ..core.window_talk import Turn, WindowTalk, result_text as _talk_result
from ..backends.types import system_text
from ..core import skills as skills_mod
from ..core.music_state import playing as music_playing
from ..core.measure import record as measure_record
from ..config import main_llm_cache_on
from .generator import SILENCE_MARK, SILENCE_NOTE, _pi_ctx, _present_ctx
from . import workspace
from ..store import intents as _intents
from .intent_ledger import IntentLedger
from .paju_state import EAR_MUSIC, EAR_OPEN, EAR_TIMER, PajuState
from .request import Lookup, Request
from . import finals, prefetch, rest_about, widen
from .actions import (
    _action_family,
    _ALARM_ACTIONS,
    _alarm_def,
    _alarm_frame,
    _camera_tool_def,
    _CONFIRM_ACTIONS,
    _confirm_defs,
    _DEVICE_MAX,
    _family_and_people,
    _FULL_ACTIONS,
    _has_image,
    _heard_inputs,
    _looks_like_text_tool_call,
    _LOOKUP_ACTIONS,
    _MCP_LOOKUPS,
    _DEVICE_CLOCK_ACTIONS,
    _DEVICE_DESTINATION_ACTIONS,
    _DEVICE_MUSIC_ACTIONS,
    _HOME_ONLY_ACTIONS,
    _MUSIC_ACTIONS,
    _music_def,
    _ORIGIN_MAX,
    _personal_action,
    _PERSONAL_PREFIXES,
    _PRINT_ACTIONS,
    _WEATHER_ACTIONS,
    _FOOTBALL_ACTIONS,
    _NEWS_ACTIONS,
    _CL_ACTIONS,
    _print_def,
    _weather_def,
    _football_def,
    _news_def,
    _cl_def,
    _mood_ctx,
    _quiet_line,
    _hold_now,
    _esteem_low,
    _ask_ctx,
    _query_label,
    _search_arrived,
    _searches,
    _search_in_flight,
    _season_env_text,
    _self_image_text,
    _STOPWATCH_ACTIONS,
    _stopwatch_def,
    _stopwatch_frame,
    _suggestion_reply_def,
    _TIMER_ACTIONS,
    _timer_def,
    _timer_frame,
    _tool_input_of,
    _WIDEN_ACTIONS,
    _widen_def,
    _widen_lines,
)
from .prompt import build_event_system_prompt
from ..core.redact import chars, tag
from ..core.weather_sources import without_long

logger = logging.getLogger(__name__)

#: 調停に見せる気分の行を読む待ちの上限（秒）。ふだんは数ミリ秒で、DB の錠がふさがっているときだけ届く。
_PI_READ_SEC = 1.0

#: 起点の記録を O へ書くときの上限（字）。会話・独白・情動・知らせの起点。
#: 待ちの見張りが起きる間隔（秒）。待たせているあいだ、この間隔で窓を延ばす（窓は 10 秒なので 1 秒で足りる）。
WAIT_WATCH_TICK_SEC = 1.0
#: 聞き取りの確認の預かりの寿命（秒・〔仮〕・出-cm・2026-10-15 本人の決定）。聞き返しへの答えはすぐ返るので短くし、
#: あとの別の話の「はい」で見立ての動作を動かさない。
HEARD_CHECK_TTL_SEC = 30.0
#: 1 つの求めで調べもの（`search_deferred`）を使える回数（出-dg ろ・2026-11-01 本人の決定：合わせて 2 回）。
SEARCH_LIMIT = 2


@dataclass
class Decision:
    """主LLM の返りと、**投げたときに見ていたもの**（環-h・段は）。

    主LLM は投げっぱなしになり、返りは別の反復（出す反復）で実行される。そのあいだに別の
    完了が届けば、W も対応表も次の反復のもので作り直される。だから**返りと一緒に運ぶ**。
    に-5-に-2 で対応表は属性でなくなったので、いまは**ここが唯一の持ち場**である。

    - `memories`：共起は「その反復で一緒に活性した記録」なので、**主LLM が見た W** でなければ
      意味がない
    - `w_id_map`：記憶の申告（Jev が答える・記-r）は W に印字された12桁で返るので、その W を作った
      ときの対応表でないと引けない
    - `verdict_view`：**申告を当てる面**（`OIF.feedback` の viewpoint）。`situated_memories` は人ごとで、
      想起は話者の面を通る。基底の記憶へ書くと視点が `__self__` へ寄り、話者が同定されている場面で
      申告が0行に当たる（出-h-ろ ③）。申告は記憶の口（OIF）を通す（環-ab）
    - `system`・`effort`：発話前の検査の差し戻しで**主LLM をもう一度呼ぶ**のに要る
    - `capped`：上限の反復では調べる動作を渡していないので、返ってきても投げない
    - `retries`：これは何回目の言い直しの返りか（0 は言い直しでない）。言い直しも検査し、`speech_check_max_retries`
      回まで言い直させる（2026-12-21・本人の決定）
    - `send_back`：直前に止めた理由。言い直しも止まったときの説明に使う
    """

    result: "TurnResult"
    memories: "list[Recalled]"
    w_id_map: dict[str, str]
    verdict_view: "str | tuple[str, ...]"  # 申告を当てる面（`OIF.feedback` の viewpoint）
    recent_frame: str  # W の直近の枠（発話前の検査が「さっき何を言ったか」として見る）
    system: object
    effort: "str | None"
    capped: bool
    max_tokens: int = 0  # 返事の予算（出-k-ろ）。言い直しも同じ値で呼ぶ
    retries: int = 0
    send_back: str = ""
    #: say の無い文を、say で言い直すよう差し戻した返りか（出-ck）。真ならもう差し戻さない（1 回だけ）。
    say_asked: bool = False


#: **新しい求めを始めるきっかけ**（ほかは、開いている求めの続きとして取り込む）。
_NEW_REQUEST_KINDS = ("会話入力", "機器", "情動")
#: 考えているが 3 分に届いた知らせのきっかけ（環-aw 第 1 段 項目 8）。`query` に求めの id を持つ。新しい求めは始めず、
#: 完了箱にも入れない。駆動体が時間切れの答えへ渡す。
TIMED_OUT_KIND = "時間切れ"
#: 主LLM の 1 回が時間切れで終わった返りの印（`TurnResult.stop_reason`・項目 8）。例外の空の返り（`end_turn`）と分ける。
MAIN_LLM_TIMED_OUT = "timeout"
#: 時間切れの答えを書く軽量LLM への前置き（`設計方針_パジュの状態` 決定ム）と、頼む文。
TIMEOUT_PREMISE = "考えすぎてよく分からなくなった。"
TIMEOUT_ANSWER_PROMPT = """\
{premise}考えるのに時間を使いすぎたので、いまここで答える。

[聞かれたこと]
{asked}

[ここまでに分かったこと]
{drafts}
{said}
分かったことだけを使って、短く答える。分からないことは分からないと言う。返すのは口に出す言葉だけ。"""
#: 言い直しも発話前の検査に止まったとき、何がうまくいかなかったかを軽量LLM に書かせる文（2026-12-21・本人の決定）。
#: 止められた答えの中身は渡さない（間違った数字を言わせない）。
CHECK_FAILED_PROMPT = """\
家族に聞かれたことに答えようとしたが、答えを確かめられなかった。

[聞かれたこと]
{asked}

[確かめられなかった理由]
{why}

まだ家族には何も答えていない。何がうまくいかなかったかを、話し言葉の 1 文、40 字以内で家族に伝える。
- 答えの中身（数字や名前）は言わない。
- 「さっきの答え」のように、答えを言ったことにしない。
- 「あとで伝える」「調べてから話す」のような約束はしない。
- 問いかけで終えない（もう一度調べるかは、このあとに別に聞く）。
返すのは口に出す言葉だけ。"""
#: 説明に渡す理由。止めた理由の文（決まりの id や道具の名前を含む）は渡さず、家族向けの言い方に置き換える。
CHECK_FAILED_REASON_MIXED = "調べた結果の中で、どれが聞かれたものの答えなのかを見分けられなかった"
CHECK_FAILED_REASON_OTHER = "調べた結果や覚えていることからは、確かな答えが見つからなかった"
#: 軽量LLM が説明を書けなかったときに言う決まった一言（2026-12-21）。
CHECK_FAILED_WORDS = "ごめんね、ちゃんと確かめられなかった。"
#: 説明のあとに機械が付ける問い（2026-12-25・本人の決定）。申し出として預け、「はい」なら主LLM が調べ直す。
LOOK_AGAIN_TEXT = "もう一度調べてみてもいい？"
#: 画面を閉じる（パジュを止める）ときの打ち切りの理由。本人が止めた求めと分ける。
CLOSED_BY_SHUTDOWN = "画面を閉じた"
#: 調べながら話した途中のひとこと（環-bd 段 1）があれば、時間切れの答えの頼みに足す欄。
TIMEOUT_SAID_BLOCK = "\n[もう言ったこと]\n{said}\n\nもう言ったことは繰り返さない。\n"
#: 複数来ていたらこの順に採る。**人の言葉が最優先**である（環-f-い-2）。機器が情動より
#: 先なのは、3本のキューを `asyncio.wait` の union で待っていたころ、取り出したあとの
#: 分岐がこの順だったため（環-f-い-1 でその規則をここへ移した）。
_TRIGGER_PRIORITY = {"会話入力": 3, "機器": 2, "情動": 1}
#: **調査中でも待たせないきっかけ。** 人が言い直したら前の調査は打ち切る側なので、
#: 保留箱へは入れない（`push_utterance` が積む前に打ち切っている）。
_NEVER_HELD_KINDS = ("会話入力",)
#: 目と首。`look` は首を向けたあとその場で 1 枚撮るので、帰りは `see` と同じ扱い
#: （誰が出したかを控え、出した側が判断し、写真と見た印を残す・2026-09-16）。
_CAMERA_ACTIONS = ("see", "look")
#: カメラの返りのうち、道具が働いたと言えるもの（その先に場所が無くて向かなかったときも、道具は壊れていない）。
_CAMERA_DID = ("見えたもの", TURNED, ALREADY_TURNED, NOT_TURNED)
#: 合間の反応へのひとことを軽量LLM に書かせる文（環-bd 段 2）。
GAP_REPLY_PROMPT = """\
家族に聞かれたこと：{asked}
さっき調べながら途中まで答えたこと：{said}
いま家族が言ったこと：{reaction}
すること：{task}
声にするひとことを、話し言葉で 40 字以内で書く。まだ分からないことは言わない。
書くのは次の形だけ：
言う：（ひとこと）
{query_line}"""
#: 自分から話しかけた直後として、パジュ宛てでないと外した声を記録する長さ（秒・出-eh・2026-12-06 本人の決定）。
AFTER_TALK_RECORD_SEC = 15.0
#: 時間切れの道で、中身の無い返りを受けたときの器の文。結果ではない。
RECEIVED_EMPTY = "（返りを受けた）"


def _not_a_lookup_row(lk: "Lookup") -> bool:
    """届いた結果の欄に載せない器か（知-bn・2026-12-09）。主LLM の行（考えている）、カメラ（中身は見た記録が持ち、器には
    W の行への案内しか無い）、言い直されてやめた器と中身の無い返り（どちらも「結果が届いた」と読める文になる）。"""
    return (
        lk.action == "主LLM"
        or _action_family(lk.action) in _CAMERA_ACTIONS
        or lk.result in (REPLACED_BY_REACTION, RECEIVED_EMPTY)
    )


def _has_result(lk: "Lookup") -> bool:
    """調べものの器が、答えの根拠になる結果を持っているか（知-bn・2026-12-09 に判定を 1 か所にまとめた）。
    上の器に加えて、起動中・失敗・投げなかった器（使い切った・開けなかった）も数えない。"""
    return (
        not _not_a_lookup_row(lk) and bool(lk.result) and not lk.failed and not not_run(lk.result)
    )


GAP_TASKS = {
    "軽く返す": "調べものは続けたまま、軽く返す（あいづちか短い返事）。",
    "調べものを止める": "調べるのをやめて、やめたことを短く伝える。",
    "調べ直す": "いまの言葉に合わせて調べ直す。調べ直すことを短く伝え、調べる問い（検索の語）も書く。",
}
#: 外へ調べる動作。結果が届いたあとなら、続けて調べる前に分かったところまでを話す（環-bd 段 1）。
_WEB_LOOKUPS = ("search_deferred", "fetch_deferred", "deep_research")
#: 話しているあいだも聞く調べもの（環-bd 段 3）。深く調べるの待ちのあいだは声を聞かない（本人の決定イ）ので外す。
_HEARD_LOOKUPS = ("search_deferred", "fetch_deferred")
#: 長すぎる最終版の要約を主LLM に頼む文（記-t 段 1・本人の決定：O の最大に入らなければフルLLM が要約する）。
#: 時刻の頭は機械が付けるので、ここでは渡さない。
_FINAL_SUMMARY_PROMPT = (
    "次は、家のロボット（パジュ）の 1 回のやりとりの記録である。{n} 字以内の、一続きの日本語に要約する。"
    "何を聞かれたか（何が起きたか）と、何と答えたか（どう終わったか）は、必ず言葉どおりに残す。"
    "調べた結果と見たものは、要点を残す。要約の文だけを返す。\n\n{text}"
)


#: 窓の最終版の要約（環-ar 段 E）。窓の会話は何往復もあるので、1 回のやりとり向けの指示では大半の往復が落ちる。
_WINDOW_SUMMARY_PROMPT = (
    "次は、家のロボット（パジュ）と家族の、ひと続きの会話の記録である。{n} 字以内の、一続きの日本語に要約する。"
    "何をして遊んだか・何を話したか、その流れと終わり方を残す。最後のやりとりは言葉どおりに残す。"
    "調べた結果と見たものは、要点を残す。要約の文だけを返す。\n\n{text}"
)


@dataclass
class _PendingFinal:
    """背景で書く最終版の材料（`_close_final` → `_spawn_final`）。窓の会話の求めなら `talk` 以下を持つ（環-ar 段 E）。"""

    head: str
    body: str
    course: str
    limit: int
    parent: "str | None"
    live: "str | None"
    end: datetime
    start: datetime
    talk: "WindowTalk | None" = None
    #: 閉じた時点の窓の会話の行（背景で書くあいだに行が足されても、閉じた時点のものを書く）。
    lines: "tuple[str, ...]" = ()
    #: 窓の中で貯めた経緯（調べた結果・見たもの・声にならなかった閉じ方）。
    steps: "tuple[str, ...]" = ()


#: 黙る印のまわりに付きうるもの（かぎ括弧・句読点・空白）。
_MARK_TRIM = "「」『』。．.、,!！ \t\n　"


def heard_note(kind: str, at: "datetime | None") -> str:
    """人の言葉が出た時刻（年〜分）を、[いま] の後ろに添える 1 行（出-ef・2026-12-04 本人の決定）。

    検索で「いつの事実か」を決めるのに使う（調停の書き手と主LLM）。人の言葉の求めでなければ空。
    """
    if kind != "発話" or at is None:
        return ""
    return f'\n(heard :datetime "{clock.now_local_str(at)}")'


#: 遅れた答えを伝える求めで、主LLM へ渡す文の長さ（字）。元の言葉と頼みの文が 400 字ずつ、答えが 1,000 字（環-bz）。
RELAY_MAX = 2500


def _has_more(text: str) -> bool:
    """答えに「続きがあります」があるか（「続きがありません」と「手続きがあります」は数えない）。"""
    return re.search(r"(?<!手)続きがあ(?!りませ)", text) is not None


def _is_silence_mark(text: str) -> bool:
    """主LLM の文が、黙る印（`SILENCE_MARK`）で終わるか（出-db 段 F）。

    かぎ括弧や句点を付けて写す・短い理由を前に添える（「テレビの声なので（黙る）」）こともあるので、括弧の全角・半角、
    まわりのかぎ括弧・句読点・空白は問わず、終わりが印なら黙るとみなす。印を声にも画面にも出さない。
    """
    t = (text or "").replace("(", "（").replace(")", "）").strip(_MARK_TRIM)
    return t.endswith(SILENCE_MARK)


def _caches_window(backend) -> bool:
    """窓の会話の行ごとにキャッシュの印を付ける backend か（環-ar 段 D）。ほかは system を 1 本の文にするので守るものが無い。"""
    from ..backends.anthropic import AnthropicBackend

    return isinstance(backend, AnthropicBackend)


#: 窓の会話の中の say だけの回に、毎回変わる部分の最後へ添える言葉（環-ar 段 D）。道具の一覧は変えないので、言葉で伝える。
SAY_ONLY_NOTE = "[この回] say だけを使う。ほかの道具は呼ばない（呼んでも使われない）。"
#: 発話前の検査に差し戻された言い直しの回に添える言葉（出-dk・2026-11-03・本人の決定ア）。調べものだけは通す。
RETRY_NOTE = (
    "[この回] say か search_deferred だけを使う。調べれば分かることなら search_deferred を呼び、say は呼ばない"
    "（調べているあいだは声にしない）。ほかの道具は呼ばない（呼んでも使われない）。"
)


def _with_round_note(system: Any, note: str = SAY_ONLY_NOTE) -> Any:
    """system の最後（毎回変わる部分）に、道具を絞る回の言葉（`SAY_ONLY_NOTE` か `RETRY_NOTE`）を添える。
    前のまとまりには触らない（キャッシュを外さない）。

    言い直しは前の回の system をそのまま使う。同じ言葉がすでにあれば足さず、**もう一方の言葉は外す**
    （「say で言い直して」の回の system を言い直しに使うと、食い違う 2 つの言葉が並んでいた・出-dk の見直し）。
    """
    if not isinstance(system, tuple) or not system:
        return system
    last = system[-1]
    for other in (SAY_ONLY_NOTE, RETRY_NOTE):
        if other != note:
            last = last.replace(f"\n\n{other}", "").replace(other, "")
    if note in last:
        return (*system[:-1], last)
    return (*system[:-1], f"{last}\n\n{note}" if last else note)


def _without_silence_note(system: Any) -> Any:
    """言い直しに渡す system から、黙ってよいの指示を外す（出-db 段 F：伝えるのは最初の返事だけ）。"""
    if isinstance(system, tuple):
        return tuple(_without_silence_note(part) for part in system)
    if isinstance(system, str):
        return system.replace("\n" + SILENCE_NOTE, "").replace(SILENCE_NOTE, "")
    return system


@dataclass
class Trigger:
    """**きっかけ**：W 構築を起動する出来事。IIF の待ち行列に並ぶ1件（環-f-い-1）。

    用語一覧の「きっかけ（trigger）」そのものである——**会話入力・知覚イベント・情動発火・
    完了の4つ**。`Completion`（資源から返ってきたもの）という名前だったが、情動と機器も同じ
    列に並ぶようになったので、中身に合う語へ改めた（2026-09-11）。

    以前は `(語, 結果, 意図id, 種別, 番号)` の5つ組で、**位置で意味が決まっていた**。種別に
    よって埋まる欄が違うのに、位置で運んでいた。待たせている時間の知らせ（種別 `進捗`）は、つなぎと一緒に
    撤去した（出-cl 段 2・2026-10-15）。

    | 種別 | いつ | 埋まる欄 |
    |---|---|---|
    | `完了` | 調べものが終わった | `query`・`result`・`index` |
    | `決定` | 主LLM が返った | `decision`（`Decision`） |
    | `情動` | drive が発火した（AIF 経由） | `query`（drive の名）・`result`（促しの文） |
    | `機器` | 人が出入りした（DIF 経由） | `query`（種別）・`result`（中身） |
    | `会話入力` | 人が話しかけた | `query`（人の言葉）・`future`（呼び手が待っている） |

    **`会話入力` だけが返事を持って帰る。** 呼び手（GUI・CUI）はその反復の出力を待っている
    ので、`future` に入れて返す。待っているのは呼び手だけで、**反復は駆動体の上で回る**
    （環-f-い-2）。

    **種別に `発話` を使わない。** その語はコードの中で3つの別物を指している——人が話しかけた
    こと・パジュがつないだ一言・パジュが答えたこと（`direction="発話"` として DB にも入って
    いる）。用語一覧が定めるきっかけの語は `会話入力` である。

    **`決定` は投げたときの W を一緒に運ぶ。** 共起は「その反復で一緒に活性した記録」なので
    主LLM が実際に見た W でなければ意味がなく、記憶の申告（Jev）は W に印字された
    12桁で返るので、その W を作ったときの対応表でないと引けない（`設計方針_主LLMを投げっぱなし
    にする` ②）。求めの寿命の状態に頼ると、飛行中に別の完了が届いたとき上書きされる。
    """

    kind: str
    query: str = ""
    result: str = ""
    intent_id: "str | None" = None
    index: int = 0
    #: 調べものが**道具の失敗**で終わった（出-o）。結果ではなく「その道具はいま使えない」。
    failed: bool = False
    decision: "Decision | None" = None
    # 確かめて掛けたタイマーとアラームが鳴ったか、音楽の知らせ（知-n、知-q、知-aa）。配信ゲートを通り抜ける。
    passes_gate: bool = False
    #: 伝わったかを知らせ返す相手（頼んだ人への答え・環-bw）。無ければ言いっぱなし。
    notice: "Notice | None" = None
    # `会話入力` だけが使う。呼び手がここで返事を待っている。
    future: "asyncio.Future[str] | None" = None
    # `会話入力` だけが使う。声（`voice`）かキーボード（`keyboard`）か端末（`device`）か（出-as 段 2・端-b 段 1-ろ）。
    source: str = ""
    #: `会話入力` だけが使う。届いた口（端-b 段 1-ろ）。家は空、端末はその端末の名前。窓の持ち主と比べる。
    device: str = ""
    #: `会話入力` だけが使う。言葉が届いたときの家の話者（分からなければ空・端末の言葉は None・出-eo 第 32 段）。
    asker: "str | None" = None
    #: `会話入力` だけが使う。端末で押した話者の名前（端-b 段 1-ろ-3）。家は空。
    speaker: str = ""
    #: `会話入力` だけが使う。端末が添えた居場所（`core/device_place.Where`・2026-12-13）。家は None。ログに出さない。
    place: "Where | None" = None
    # `会話入力` だけが使う。届いた時刻（`time.monotonic()`・出-au 段 1-1）。窓はこの時刻で判定する。
    arrived: float = 0.0
    # `会話入力` だけが使う。名前で呼ばれたか（出-au 段 1-2）。門が決める。直に作った会話入力（試験）は名前ありとして
    # 扱う。名前があっても打ち切らず、飛行中の調べものがある間は待つ（環-aw 決定ホ・第 1 段 項目 9）。
    named: bool = True
    #: 窓の中で 1 字違いの名前だけが当たった声（出-db 段 D）。名前つきには数えず、聞き違えた名前の直しにだけ使う。
    near_name: bool = False
    #: `会話入力` だけが使う。保留箱で待たせてから取り出した（環-aw 第 1 段 項目 9）。`_take_trigger` が付ける。
    waited: bool = False
    #: `会話入力` だけが使う。届いたときにタイマーかアラームの音が鳴っていたか（項目 9）。
    rang: bool = False
    #: `会話入力` だけが使う。門で受けたときの窓の会話の番号（環-ar 段 B）。窓で受けていなければ 0。番号は門で 1 回だけ
    #: 決め、宛先の判定と求めはこれを使う（後から届いた時刻で引き直すと、門の決め方とずれる）。
    window_session: int = 0
    # `会話入力` だけが使う。その発話の声の特徴（知-ae）。門を通ったら話者を照らし、求めに持たせる。
    voice: Any = None
    # `会話入力` だけが使う。書き起こしの無音らしさと確かさ（名前で起きる基準・2026-10-05）。無ければ None。
    no_speech: "float | None" = None
    logprob: "float | None" = None
    # `会話入力` だけが使う。声で名前だけを聞き、返事をせずに窓を開けた（出-ch 段 3）。画面には「聞いた」と出す。
    quiet_open: bool = False
    # `会話入力` だけが使う。耳の入口（音楽の言葉だけ通す／タイマーの言葉だけ通す）で捨てた（ウの 3 の改め）。画面には
    # 知らせず、捨てた声の点数も測らない（いままでの声の門と同じ・2026-11-14 本人の決定）。
    ear_dropped: bool = False
    #: `会話入力` だけが使う。入口で黙るのを解いた言葉（出-dz）。調停は意味で読み直さず軽く返す（読み直すと、解いたあとなので
    #: 選択肢に「解く」が無く、「黙る」を選んでまた黙った・11/29）。
    lifted: bool = False


#: 深く調べる材料・知らせ待ちの判定で、調べものの見出しの代わりに書く名前（天気・サッカーの試合）。
_LOOKUP_LABEL = {
    "get_weather": "天気予報",
    "get_football": "サッカーの試合",
    "get_news": "ニュースの見出し",
}


#: 家族を呼ぶ続柄の言葉（`_called_family`・出-er）。名前やあだ名は使わない（文の頭の言葉と重なりうる・見直しの指摘）。
#: ひらがなの書き方は家の呼び名と重なりうるので置かない（git のファイルに家族の呼び名を書かない番人）。書き起こしは漢字で書く。
_FAMILY_ROLES = (
    "お母さん お父さん お兄ちゃん お姉ちゃん おじいちゃん おばあちゃん"
    " ママ パパ にいに ねえね じいじ ばあば".split()
)
#: 窓の会話の最後のこの行数に、返事を待つパジュの言葉（問いかけ・頼み）があれば、続柄で呼んだ言葉もパジュへの返事でありうる
#: ので Jev に聞く（`_called_family`）。
_PAJU_SPOKE_LINES = 3
#: 呼びかけの続柄のあとに続く印（`_called_family`）。
_CALL_MARKS = ("、", ",", "，", "！", "!", "？", "?", " ", "　")


def _talk_line_parts(line: str) -> "tuple[str, str]":
    """窓の会話の 1 行（`- 時:分:秒 だれ：中身`）の、だれと中身。読めなければ空の組。"""
    m = re.match(r"^- \S+ ([^：]*)：(.*)$", line)
    return (m.group(1), m.group(2)) if m else ("", "")


def _waits_for_reply(said: str) -> bool:
    """パジュの言葉が返事を待つ形（問いかけ「…？」「…かな」「…の」、頼み「…て」「…ください」）か（`_called_family`）。"""
    end = said.rstrip("。！!　 」』）)…♪〜～ー")
    return end.endswith(
        (
            "？",
            "?",
            "て",
            "てね",
            "てよ",
            "で",
            "でね",
            "でよ",
            "ください",
            "ちょうだい",
            "くれる",
            "か",
            "かな",
            "の",
            "よね",
            "でしょ",
        )
    )


#: 端末の名前の無い言葉を、機体の窓が切れたあとでも前の会話の続きとして受けるのは、切れてから何秒までか（仮・2026-12-12）。
#: 端末は返事の声を鳴らし終えてから会話を数えるので、声の長さと作る間だけ機体より遅れる。
DEVICE_LATE_SEC = 30.0
#: 名前を呼んでから、その返事とみて書き手に 1 行渡す長さ（秒・仮・環-bw）。
AFTER_CALL_SEC = 300.0
#: 窓の会話が静かになってから、反応（返事・返事なし・途切れ）を結ぶまでの秒（仮・記-al 段 1・2026-12-13）。端末の続きを
#: 同じ会話として受ける猶予（`DEVICE_LATE_SEC`）より長くし、猶予の終わり際に届いた続きを返事として結べるようにする。
SETTLE_QUIET_SEC = 60.0


class InformationProcessing:
    """I：情報処理機構（Information-processing）。③ I 詳細図の器。

    この class が持つのは**装置の寿命**（起動から終了まで）のものだけである——3つのキュー、
    駆動体、外との口（`set_output`・`push_*`・`start`・`close`）、背景タスク。
    それ以外の寿命は別の持ち主にある（環-e-に の に-5-に）。

    | 寿命 | 持ち主 |
    |---|---|
    | 装置：起動〜終了 | **ここ** |
    | 求め：始まり〜閉じる | `loop/request.py` の `Request`（`self._req`） |
    | 反復：1反復 | 引数と返り値で渡す（`loop/workspace.py`） |

    **`_iterate` と `_act_on_decision` はここに残る。** どちらも `_dispatch_main_llm`・
    `_finish`・`_speak`・`_write_version` を呼び返す**殻**で、別 file へ出せば逆参照が要る
    （Functional core / Imperative shell）。

    O・C（Config）・RH 相当のツール実行は、既存実体を持つ `agent` を当面参照する。
    """

    def __init__(self, agent):
        self._agent = agent
        # QC：完了キュー（Trigger Queue）。RH（資源ハンドラ）が書き、LPM が drain する。
        # 要素＝(何を探したか, 結果, 起点の open 意図 id)。意図 id は完了が再会して解決するのに使う。
        self._triggers: asyncio.Queue[Trigger] = asyncio.Queue()
        # 外の機械（声・調べもの・目と首）へはこの口だけを通す（環-e-は・環-ac）。要るものだけを渡す。
        self._dif = DIF(
            tts=agent._tts,
            search=agent._deferred_search,
            fetch=agent._deferred_fetch,
            mcp=agent._mcp,
            # 目と首（`see`・`look`・環-ac (1)）。カメラは後から差し替わるので、呼ぶたびに引く。
            camera=lambda: getattr(agent, "_camera", None),
            # 在席センサ（環-ac (2)-a）。カメラと同じく、呼ぶたびに引く。
            sensor=lambda: getattr(agent, "_occupancy_sensor", None),
            # 機器の出来事をこのループへ積む口も持つ（メモの見回り・タイマーが `device()` を呼ぶ・
            # 実機で `'NoneType' object has no attribute 'push_device'`・2026-09-15）。
            ip=self,
        )
        # 声のあいだ音楽を絞る口（知-aa・機械の反射・主LLM は通らない）。器が無ければ挿さない。
        music_tool = getattr(agent, "_music_tool", None)
        if music_tool is not None:
            from .music_watch import duck_while_speaking

            def _busy() -> bool:
                # 戻してよいかは持ち主を読む（環-aw 第 6 段 項目 2・決定ヌの禁止の条件）：知らせの音を鳴らしている仕事と、
                # 状態図の口の声（話している、合図）。
                if self._ringing():
                    return True
                return self._paju().voice_state() in ("speaking", "cue")

            async def _duck(speak, why="話す", _tool=music_tool, _agent=agent):
                return await duck_while_speaking(
                    io=_tool._io,
                    bus=_tool._bus(),
                    state=getattr(_agent, "_music_state", None),
                    speak=speak,
                    busy=_busy,
                    why=why,
                )

            self._dif.set_music_ducker(_duck)

        # 直前に書いた版の id。`recall` ツールが自分自身を拾わないための除外に使う。
        #: この反復で道具から返ったもの（環-u）。W を組むときに写す（`just_returned` は
        #: W を組んだ時点で空になるため）。声の選び方がこれを読む。
        self._returned_now: frozenset[str] = frozenset()
        self._recall_exclude_id: str | None = None
        # 求めの世代。打ち切るたびに1つ進める。**走っている反復と、飛んでいる調査の完了**を
        # 古い世代として捨てるのに使う。打ち切りの時点で外部呼び出しは既に飛んでおり、
        # 反復もフルLLM の返りを待っている最中なので、止めるには番号で見分けるしかない。
        self._request_generation = 0
        self._beep_count = 0  # この求めで鳴らした待ちの電子音の回数（閉じるときに 0 へ戻す）
        # see の帰りで起きた反復か。調停を飛ばして主LLM へ戻す（`_decide`）。
        self._see_returned = False
        # 待っている答え（確認・申し出・聞き返し）の持ち主は状態図（`PajuState.question`・環-aw 第 3 段・決定グ）。
        # 仮の呼びかけ（知-bs）の持ち主は状態図（`PajuState.call_tentatively`・環-aw 第 2 段 項目 3）。
        self._background_tasks: set[asyncio.Task] = set()
        #: 裏で書いている版と、版を書く列の最後（出-bz-ろ）。版は 1 本の鎖なので、頼まれた順に 1 つずつ書く。
        self._version_writes: "set[asyncio.Future]" = set()
        self._version_tail: "asyncio.Future[str | None] | None" = None
        self._version_tail_owner: "tuple[str | None, int] | None" = None
        # 申告（軽量LLM）は**打ち切っても消さない**ので、`_background_tasks` とは別に持つ。
        # 主LLM の返りは言い直されれば古くなるが、申告は「実際にその記憶を使った」という
        # 事実で、あとから古くならない（出-h-ろ）。
        self._verdict_tasks: set[asyncio.Task] = set()
        # **保留箱**：調査中に届いた情動・機器を避けておく場所（環-f-い-1）。
        #
        # 待ち行列が3本だったころは「調査中は完了キューだけを待つ」ことで、情動と機器を
        # **キューに残して**待たせていた。1本の列は先頭からしか取れないので、取り出して
        # から避ける形へ改めた。**意味は同じ**——取りこぼしではなく待たせるだけである。
        #
        # 打ち切り（言い直し）でも捨てない。捨てるのは完了だけで、情動と機器は別の
        # きっかけであり、言い直しで無かったことにはならない。
        self._held: list[Trigger] = []
        # 黙っているあいだに届いたもの（情-h）。明けた瞬間の 1 つの求めへ渡す。
        self._muted: list[Heard] = []
        self._muted_since: "float | None" = None
        self._pending_heard: list[Heard] = []
        # ウェイクワードの窓（出-as）は、状態図が持つ（`_wake_window`・環-aw 第 2 段）。
        # 駆動体（キュー到来で次の反復を起こす）と、そこへ渡す取込待ちの完了。
        self._driver: asyncio.Task | None = None
        self._asyncio_loop: asyncio.AbstractEventLoop | None = None
        self._drained_completions: list[Trigger] = []
        # 開いている意図の台帳（出-cc）。完了は uuid で器を引く。求めをまたぐので装置の寿命で持つ（`_ledger`）。
        self._ledger_obj: IntentLedger = IntentLedger()
        # 求めの寿命の状態は `Request` が持つ（に-5-に）。**`None` にしない**——求めが無い
        # ことは `request_id is None` が表す約束を、そのまま器の中へ持ち込む。
        self._req = Request()
        self._on_text = None
        # 発話の通知先（GUI は「発話は on_action("say") で来る」前提で作られており、
        # 素テキストは say の前の途中経過としてしか扱わない）。CUI は持たない。
        self._on_action = None
        # 求めが開いているかの通知先（GUI の停止ボタンが従う・環-j）。
        self._on_request_state = None
        # 端末の求めの返事の送り先（端-b 段 1-ろ-2）。受け手は（端末の名前, 種類, 中身）を受ける。待ち受けの口は 1-ろ-4。
        self._on_device = None
        # 状態図は、ループを作った時点で作って `agent.paju_state` に置く。`/timer stop` は門より前に agent が直に
        # 処理するので、最初の入力を待つと状態図が無く、止めたタイマーの沈黙の控えが残った（2026-11-12 本人の決定ア）。
        # 作れなくても会話は止めない。そのときは、初めて使うときに作り直す。
        try:
            self._paju()
        except Exception:  # noqa: BLE001
            logger.warning("event-loop 状態図を作れなかった", exc_info=True)

    def _note_origin(self, obs_id: str | None) -> None:
        """このターンの起点を控える。

        **何に続くかはここで決めない。** 継起は、求めを閉じて最終版を書いた後に、最終版どうしで結ぶ
        （記-t 段 3・`finals.link_succession`）。
        """
        if not obs_id:
            return
        self._note_record(obs_id, "起点")

    def _close_exchange(self) -> "list[tuple[str, str]] | None":
        """いまのやりとりの区間を切り出し、次の始まりを進める。

        母集合への持ち越し（`self._req.turn_records`）はそのまま残す。打ち切った調査と、言い直した
        問いの共起は、たどる価値があるためである。
        """
        members = self._req.turn_records[self._req.exchange_start :]
        self._req.exchange_start = len(self._req.turn_records)
        return members or None

    def _note_record(self, obs_id: str | None, role: str) -> None:
        """このターンが作った記録を、役割つきで控える。

        **一つの並びが二つの用を賄う。** 拡散想起の母集合（共起の関係）へ渡す id と、
        やりとりの関係の項が、どちらもここから出る。別々に持つと、片方へ足し忘れたときに
        気づけない。

        役割は 起点・版・見た・答え。会話要約は背景で遅れて作られるので、ここには来ない
        （`_run_post_response_pipeline` が末尾に足す）。
        """
        if obs_id and all(obs_id != i for i, _ in self._req.turn_records):
            self._req.turn_records.append((obs_id, role))

    async def _write_version(self, *, aborted: bool = False) -> str | None:
        """求めの新しい版を書き、直前の版を畳む。

        求めは1本の版チェーンとして進む。畳むのは版が進んだからで、種類は `改訂` である
        （`設計方針_MI間の関係`）。親子のファンアウトではないので親子をまとめて畳む操作は
        要らない（撤去済み）。

        人の発話の記録と、自分が答えた記録は**鎖の外**にある。畳まない。
        """
        return await self._queue_version(self._version_content(aborted=aborted))

    def _queue_version(self, content: str) -> "asyncio.Future[str | None]":
        """版を書く列に並べる（出-bz-ろ）。版は 1 本の鎖なので、頼まれた順に、前の書き込みが済んでから書く。

        鍵で順に通す形では、裏の仕事が走り出す前に、あとから来た待つ書き込みが先に鍵を取り、順番が崩れた。
        """
        before = self.__dict__.get("_version_tail")  # `__new__` で組んだ装置（試験）でも落ちない
        # 並べた時点の求めに付ける（出-es）。打ち切りは版の書き込みを止めず、求めの器は次の求めで使い回すので、
        # 書く時点の `self._req` は次の求めのものでありうる。
        # `__new__` で組んだ装置（試験）は世代を持たない
        request_id, gen = self._req.request_id, self.__dict__.get("_request_generation", 0)

        async def _write() -> "str | None":
            if before is not None:
                await asyncio.gather(before, return_exceptions=True)
            if request_id != self._req.request_id or gen != self.__dict__.get(
                "_request_generation", 0
            ):
                # 並べた求めはもう閉じたか打ち切られた。書くと、どの版にも畳まれずに生きている版のように残る（出-es）。
                logger.info("event-loop 求めが変わったので、並べてあった版を書かない")
                return None
            if not request_id:
                # 求めの番号が無い（起点を書けなかった）。書くと親の無い版が畳まれずに残り、番号の無い求めどうしが等しく
                # 見えて、次の求めの版がそれを畳んだ（出-es・見直しの指摘）。版は書かず、手がかりだけ進める。
                logger.info("event-loop 求めの番号が無いので、版を書かない（手がかりだけ進める）")
                self._req.cue = content
                return None
            return await self._write_version_body(content)

        task = asyncio.ensure_future(_write())
        self._version_tail = task
        self._version_tail_owner = (
            request_id,
            gen,
        )  # どの求めのために並べたか（想起で除くときに見る）
        return task

    async def _write_version_body(self, content: str) -> str | None:
        """版を 1 つ書いて、直前の版を畳む（`_write_version` の中身・列の順に呼ぶ）。"""
        agent = self._agent
        request_id, gen = self._req.request_id, self.__dict__.get("_request_generation", 0)
        started = time.monotonic()  # 版を書く（埋め込み・新しさ）にかかった時間を残す（出-bz）
        version_id = await agent._oif.write(
            MI(
                id="",
                content=content[: agent.config.completion_content_max],
                timestamp=None,
                direction="求め",
                parent_id=request_id,
            ),
            **agent._observation_perspective(),
        )
        logger.info(
            "event-loop 版を書いた %.2f 秒（%d 字）",
            time.monotonic() - started,
            min(len(content), agent.config.completion_content_max),
        )
        # 書いているあいだに求めが変わるか打ち切られたら、生きている版にしない（出-es）。その版は親の求めの子として
        # 残り、どの版にも畳まれない（打ち切りで書き終わりを待つと、待つあいだに始まった次の求めを後片付けが消しうる）。
        if (
            version_id
            and self._req.request_id == request_id
            and gen == self.__dict__.get("_request_generation", 0)
        ):
            self._note_record(version_id, "版")
            if self._req.live_version_id and self._req.live_version_id != version_id:
                agent._oif.supersede(self._req.live_version_id, version_id, kind=KIND_REVISION)
            self._req.live_version_id = version_id
            # 手がかり（次の反復の想起クエリ）は、いまの版そのものにする。
            self._req.cue = content
        return version_id

    # ── 最終版（記-t 段 1・2026-10-14・本人の決定）──────────────────────────────────────

    async def _close_final(
        self, outcome: str, text: str, *, aborted: bool = False, timed_out: bool = False
    ):
        """閉じるときに最終版を組み、収まればその場で書く。超えれば背景に回す材料を返す（`_spawn_final`）。

        最終版は「何を聞かれ、何を答えたか」の塊で、版の鎖の最後（親は起点・前の版は改訂で畳む・やりとりの「版」の項）。
        閉じた時刻を残すため、収まるものは閉じたその場で書く。

        窓の会話の中の、人との会話の求め（窓の会話の行を足すのと同じ条件）は、いつも背景の列に回す（環-ar 段 E）。
        窓の最終版は前の窓の最終版を畳んで書き直すので、前が書き終わってから順に書く（前が背景で要約中でも
        同じものを二度畳まない）。行にならない求め（タイマーの知らせなど）は窓の最終版に触らない（記録が消える）。
        """
        req, agent = self._req, self._agent
        end = clock.now_utc()
        start = req.began_at or end
        head = final_version.head(start, end)
        body = final_version.body(
            trigger_kind=req.trigger_kind or "発話",
            asked=cl_requests.noted(req.request_text)
            if outcome != "発話" and req.trigger_kind == "機器"
            # 主LLM への指示（「いまは頼み直せない」など）を記憶に残さない（環-bz）
            else cl_requests.relayed(req.relay.who, req.relay.request, req.relay.name)
            if req.relay is not None
            else req.request_text,
            added=[t for _, t in req.added],
            outcome="打ち切り" if aborted else outcome,
            answer=text,
            block_reason=req.block_reason,
            timed_out=timed_out,
            # 誰に聞かれたか（出-ef・聞き直しが同じ人か違う人かを、記憶の答えの前に推論する）。
            who=req.asker,
        )
        # 時間切れでは、止めた調べものを「打ち切った」と書く（項目 8）。
        steps = workspace.lookup_lines(req, aborted=aborted or timed_out, with_main=False)
        steps += [f"見た：{t}" for t in req.seen_texts.values()]
        course = final_version.course(steps)
        limit = int(agent.config.completion_content_max)
        parent, live = req.request_id, req.live_version_id
        talk = self._talk_of(req.window_session)
        if talk is not None and (req.trigger_kind == "発話" or self._talking()):
            # 窓の中の経緯は貯めて、窓の最終版に全部載せる。声にならなかった閉じ方（打ち切った・言えなかった）は
            # 行にならないので、これも経緯に貯める（次の書き直しで消えないように）。
            talk.steps.extend(steps)
            if aborted or outcome != "発話":
                talk.steps.append(body)
            return _PendingFinal(
                head, body, course, limit, parent, live, end, start,
                talk=talk, lines=tuple(talk.lines), steps=tuple(talk.steps),
            )  # fmt: skip
        if len(head + body + course) > limit:
            return _PendingFinal(head, body, course, limit, parent, live, end, start)
        final_id = None
        with contextlib.suppress(Exception):
            final_id = await finals.write_final(
                self._agent, head + body + course, parent=parent, live=live
            )
        if final_id:
            self._note_record(final_id, "版")
            req.live_version_id = final_id
            content = head + body + course
            writes = self.__dict__.setdefault("_final_writes", set())
            writes.add(
                task := asyncio.create_task(
                    finals.link_succession(self._agent, final_id, content, start)
                )
            )
            task.add_done_callback(writes.discard)
            self._spawn_about(final_id)
        return None

    def _spawn_about(self, obs_id: str, *, carry_from: str = "") -> None:
        """書いたばかりの記録が誰についての話かを、裏で Jev に聞き、about の面を足す（記-ae・2026-11-24 本人の決定）。

        昼に話した「パパについての話」を、その日のうちにパパと話すときに思い出せるように。落ちても夜の REST が拾い直す。
        仕事は最終版の列（`_final_writes`）に置く：窓の次の最終版を Jev で待たせず、求めの取り消し（`_background_tasks`）にも
        巻き込まれない。**1 本ずつ順に聞く**（前の仕事を待ってから）。窓の書き直しで前の最終版の面を引き継ぐとき、前の最終版の
        判定が済んでいるように。同時に投げる Jev も 1 つに抑える。止めるときは待たない（夜の REST が拾い直す）。
        """
        before = self.__dict__.get("_about_tail")

        async def _run() -> None:
            if before is not None and not before.done():
                await asyncio.wait({before})
            try:
                await rest_about.add_about_now(self._agent, obs_id, carry_from=carry_from)
            except Exception:  # noqa: BLE001
                logger.warning(
                    "書いた場で about を聞けなかった（夜の REST が拾い直す）", exc_info=True
                )

        with contextlib.suppress(RuntimeError):  # 走っている loop が無ければ夜に任せる
            writes = self.__dict__.setdefault("_final_writes", set())
            writes.add(task := asyncio.get_running_loop().create_task(_run()))
            task.add_done_callback(writes.discard)
            self._about_tail = task

    def _spawn_final(self, pending: "_PendingFinal", exchange_id: "int | None") -> None:
        """最終版を背景で書く。長すぎれば主LLM に要約させる。時刻の頭は機械が付け、閉じた時刻で書く。

        要約が空・長すぎ・失敗なら、聞かれたことと答えを残して経緯の末尾を切った文で書く（書かないことはしない）。
        窓の最終版は新しい行を残して古い行から落とす。書いたらやりとりの関係の末尾に「版」として足す（閉じたときの
        関係には、まだ入っていない）。

        窓の会話の求め（`pending.talk`）は、窓ごとの列に並べて順に書く（環-ar 段 E）。前の窓の最終版があれば、窓が
        開いた時刻から始まる窓の会話の全部で書き直して前を畳み、続きの辺は聞かずに、窓の 1 つ目の最終版が持っていた
        「前」を付け直す。無ければ（窓の 1 つ目）、いまどおりその求めの文で書き、続きの辺を聞いて「前」を控える。
        """
        p, agent = pending, self._agent
        talk = p.talk
        before = talk.final_tail if talk is not None else None

        async def _run() -> None:
            if before is not None and not before.done():
                # 前を待つだけで、こちらが取り消されても前は取り消さない（`gather` は前まで取り消す）。
                await asyncio.wait({before})
            fold = talk.final_id if talk is not None else ""
            if fold:
                head = final_version.head(talk.opened_at, p.end)  # type: ignore[union-attr]
                # 真夜中をまたぐ窓でも、行ごとにその行の日から見た日付にする（要約で行の形が消える前に・出-ek）。
                body = final_version.window_body(
                    dates_from_now.absolutize_lines(list(p.lines), talk.opened_at)  # type: ignore[union-attr]
                )
                course, prompt = final_version.course(list(p.steps)), _WINDOW_SUMMARY_PROMPT
            else:
                head, body, course, prompt = p.head, p.body, p.course, _FINAL_SUMMARY_PROMPT
            content = head + body + course
            if len(content) > p.limit:
                content = await finals.shorten_final(
                    agent, head, body, course, p.limit, prompt, bool(fold)
                )
            final_id = None
            with contextlib.suppress(Exception):
                final_id = await finals.write_final(
                    agent, content, parent=p.parent, live=p.live, at=p.end, fold=fold
                )
            if final_id and exchange_id:
                with contextlib.suppress(Exception):
                    agent._oif.extend(exchange_id, [(final_id, "版", None)])
            if not final_id:
                return
            self._spawn_about(final_id, carry_from=fold)
            if talk is None:
                await finals.link_succession(agent, final_id, content, p.start)
                return
            talk.final_id = final_id  # 窓の次の求めが畳む
            if not fold:
                talk.before_id = (
                    await finals.link_succession(agent, final_id, content, p.start) or ""
                )
            elif talk.before_id:
                # 畳んだ窓の 1 つ目の最終版が持っていた「前」を、書き直した最終版にも付ける（窓の前とつなぐ）。
                await finals.link_succession(agent, final_id, content, p.start, prev=talk.before_id)

        writes = self.__dict__.setdefault("_final_writes", set())
        writes.add(task := asyncio.create_task(_run()))
        task.add_done_callback(writes.discard)
        if talk is not None:
            talk.final_tail = task
            logger.info(
                "event-loop 窓の最終版を列に並べた（前を待つ=%s）",
                "はい" if before is not None and not before.done() else "いいえ",
            )

    async def settle_finals(self) -> None:
        """背景で書いている最終版（と、その場で聞く about）が書き終わるのを待つ（試験と終了時）。"""
        # 書き終わった最終版が、その場で聞く about の仕事を足すので、空になるまで待つ。
        while writes := self.__dict__.get("_final_writes") or set():
            await asyncio.gather(*list(writes), return_exceptions=True)

    def _write_version_later(self) -> None:
        """版を裏で書く（出-bz-ろ・2026-10-13・本人の決定）。書き終わりを待つものが無いときだけ使う。

        主LLM を投げたあとと、主LLM の答えが届いたときの版は、書き終わりを待っているものが無い。10/13 00:35 には
        それぞれ 0.8 秒、駆動体と答えの声を待たせた。調べものの結果が届いたときの版は、直後の想起で使うので待つ。
        """
        # 版の文は頼んだ時点で組む。書く時点で組むと、そのあいだに増えた調べものが前の版に入る。
        task = self._queue_version(self._version_content())
        writes = self.__dict__.setdefault("_version_writes", set())
        writes.add(task)
        task.add_done_callback(writes.discard)

    async def _settle_versions(self, *, gen: "int | None" = None) -> None:
        """裏で書いている版が書き終わるのを待つ（求めを閉じる前・出-bz-ろ）。失敗は書いた側が残す。

        `gen` は閉じる求めの世代（`_finish` が渡す）。打ち切られた求めなら待たない。打ち切る前に並べた版は書かずに
        捨てるので待つものは無く、列に残っているのは次の求めの版である（出-es）。

        列の末尾も待つ。調べ始めの版（`_start_lookup`）は `_version_writes` に入らないので、待たないと閉じたあとに
        書けて、最終版に畳まれずに生きている版のように残る（出-es）。
        """
        if gen is not None and gen != self.__dict__.get("_request_generation", 0):
            return
        # 待つあいだに並んだ版も待つ（列の末尾が動かなくなるまで）。ただし求めが変わったら（打ち切られた求めの後片付け
        # のあいだに次の求めが始まった）、次の求めの版は待たない（列は求めをまたいで 1 本）。
        request_id, gen = self._req.request_id, self.__dict__.get("_request_generation", 0)
        waited: "set[object]" = set()
        while True:
            writes = set(self.__dict__.get("_version_writes") or set())
            if (tail := self.__dict__.get("_version_tail")) is not None:
                writes.add(tail)
            if not writes - waited:
                return
            waited |= writes
            await asyncio.gather(*list(writes), return_exceptions=True)
            if request_id != self._req.request_id or gen != self.__dict__.get(
                "_request_generation", 0
            ):
                return

    async def _write_seen_mark(self, content: str, *, image_path: str | None = None) -> str | None:
        """見たことを O へ書く（`direction="観察"`・鎖の外・畳まない）。

        `image_path` は撮った画像の在りか。**この求めのあいだ主LLM が画像そのものを見る**
        ための手がかりで（`_seen_image`）、印の文（ラベル列）は想起・埋め込みの材料として
        別に残る——「見て語る」と「覚えて探す」は役目が違う（`イベント駆動ループ` v0.43）。

        旧 `run()` がカメラを使ったターンで書いていた記録の続きである（本番に 256 件
        あり、2026-07-24 で途絶えている）。新しいループへ移るとき `camera_used` が
        渡らなくなって書き込みが到達しなくなり、見た印が失われていた。同じ意味の
        記録なので `direction` は分けない。

        旧との違いは、`see` の完了が**どの定点を見たか**を頭に付けることである
        （`_run_camera`）。定点名が入って初めて、W が「次はここを見る番だ」を選べる。

        **この求めのあいだ、W へ浮かせる。** `see` の帰りは版に載せない（同じ出来事が
        2件になって枠を食う）ので、見えたものを持つのはこの記録だけである。役割 `見た` で
        控えると、`workspace.open_ids` が求めのあいだ活性に下限を課して W へ載せる。
        似ている順の採点に任せていたときは載らず、主LLM が `see` を5回出した
        （2026-09-12 実機）。
        """
        agent = self._agent
        obs_id = await agent._oif.write(
            MI(
                id="",
                content=content[: agent.config.completion_content_max],
                timestamp=None,
                direction="観察",
                parent_id=self._req.request_id,
                image_path=image_path,
            ),
            **agent._observation_perspective(),
        )
        # 役割 `見た` で控える。やりとりの関係と共起の材料になり、**`open_ids` が W へ
        # 浮かせる**（docstring）。
        self._note_record(obs_id, "見た")
        if obs_id:
            self._req.seen_texts[obs_id] = content  # 最終版の経緯（記-t）
        if image_path:
            self._req.seen_image_path = image_path
        return obs_id

    def _build_system(
        self,
        *,
        present_ctx: str,
        workspace_ctx: str,
        iter_ctx: str,
        music: str = "",
        window: "tuple[str, ...]" = (),
        skills: str = "",
    ) -> "tuple[str, ...]":
        """主LLM の system 文（安定部・可変部）を組む。材料の出所はここに集める。

        窓の会話の中なら、あいだに見出しと行（`window`）が 1 つずつ入る（環-ar 段 D）。
        """
        from ..capability_state import load_summary

        agent = self._agent
        # `[タイマー]` の枠は反復の枠の後ろに添える（動いているものが無ければ何も足さない・知-n）。
        timers = _timer_frame(agent)
        if timers:
            iter_ctx = (iter_ctx + "\n\n" + timers) if iter_ctx else timers
        alarms = _alarm_frame(agent)  # `[アラーム]` も同じ場所（別物だが置き方は同じ）
        if alarms:
            iter_ctx = (iter_ctx + "\n\n" + alarms) if iter_ctx else alarms
        watches = _stopwatch_frame(agent)  # `[ストップウォッチ]` も（知-u）
        if watches:
            iter_ctx = (iter_ctx + "\n\n" + watches) if iter_ctx else watches
        # `[音楽]` も（知-aa 段 2）。読むのは非同期なので、呼び手が `_music_now` で読んで渡す。
        if music:
            iter_ctx = (iter_ctx + "\n\n" + music) if iter_ctx else music
        suggestion = self._suggestion_frame()  # `[音楽のおすすめ]`（知-aa 段 4）
        if suggestion:
            iter_ctx = (iter_ctx + "\n\n" + suggestion) if iter_ctx else suggestion
        if self._req.accepted_offer and len(self._req.lookups) > self._req.accepted_offer_lookups:
            self._req.accepted_offer = (
                ""  # もう調べものを投げた。やったあとの反復で「いまやる」を繰り返させない
            )
        if not self._req.accepted_offer and (note := self._re_asked_note()):
            iter_ctx = (iter_ctx + "\n\n" + note) if iter_ctx else note
        if self._req.lifted and all(lk.action == "主LLM" for lk in self._req.lookups):
            iter_ctx = (iter_ctx + "\n\n" + _LIFTED) if iter_ctx else _LIFTED  # 出-fm
        if self._req.accepted_offer:
            # 申し出を受けた返事（出-dj・本人の決定 b）。添えないと「しましょうか？」と聞き直しうる。差し戻しの書き直しにも載せる。
            accepted = (
                f"パジュの申し出（「{self._req.accepted_offer}」）に、相手は受けると答えた。"
                "申し出たことを、いまやる"
            )
            if self._req.look_again:  # もう一度調べてよいかの問いを受けた（2026-12-25）
                accepted += (
                    f"。聞かれていたのは「{self._req.request_text}」。"
                    "前の結果を根拠にせず、調べ直して答える"
                )
            if self._req.owed_text:
                accepted += f"。答えるのは「{self._req.request_text}」"
            iter_ctx = (iter_ctx + "\n\n" + accepted) if iter_ctx else accepted
        return build_event_system_prompt(
            self_understanding=load_summary() or getattr(agent, "_me_md", ""),
            family_md=getattr(agent, "_family_md", ""),
            people_md=str(getattr(agent, "_people_md", "") or ""),
            family_now=family_now.current_text(),
            self_image=_self_image_text(),
            season_env=_season_env_text(),
            present_ctx=present_ctx,
            pi_ctx=_pi_ctx(self._req),
            mood_asked=self._mood_asked(),
            iter_ctx=iter_ctx,
            workspace_ctx=workspace_ctx,
            # 角括弧タグを許すかは合成の担い手が決める（`根拠台帳` §9）。
            allow_tts_tags=self._dif.understands_tags,
            origin=self._req.trigger_kind,
            # 見回りの行き先の材料（知-c）。自発の求めだけ。
            now_note=(self._patrol_note() if self._req.trigger_kind == "情動" else "")
            + heard_note(self._req.trigger_kind, self._req.began_at),
            window=window,
            skills=skills,
            # 返事の回だけ、いまの話し手と時間帯の問いかけへの返事の割合（記-al 決定 145〜148）。
            ask_ctx=(
                _ask_ctx(*self._speaker_id_and_name(), datetime.now(clock.local_tz()))
                if self._req.trigger_kind == "発話"
                else ""
            ),
        )

    def _researched(self) -> bool:
        """この求めでネット調査（`search_deferred`／`fetch_deferred`）を投げたか（返事の予算用）。

        試合の結果に得点の経過があるときも同じ長さにする（経過まで話す・2026-12-26 本人の「B」）。
        """
        return any(
            lk.action in ("search_deferred", "fetch_deferred")
            or (lk.action == "get_football" and football_sources.GOALS_MARK in (lk.result or ""))
            for lk in self._req.lookups
        )

    def _seen_image(self, memories: "list | None" = None) -> "tuple[str, str] | None":
        """この求めで**最後に見た**画像を (base64, 在りか) で返す。無ければ None。

        在りかは求めが持つ（`Request.seen_image_path`・`_write_seen_mark` が置く）。**W に
        載っているかは見ない**——W で探すと、VLM の差し替え（新しい記録）が検索に載る前の
        瞬間に「写真なし」になり、調停が see を出し直した（2026-09-13 実機）。**この求めの
        最新1枚だけ**である（1枚 ≈ 970 トークン。求めが閉じれば要らないし、見直したなら
        新しいほうが正しい）。過去の記憶の画像は添えない。ファイルが消えていれば文字だけで
        進む（落とさない）。
        """
        path = self._req.seen_image_path
        if not path:
            return None
        try:
            data = Path(path).read_bytes()
        except OSError as e:
            logger.warning("event-loop 見た画像を読めないので文字だけで進む: %s", e)
            return None
        return base64.b64encode(data).decode(), path

    def _user_content(self, text: str, memories: "list | None") -> "str | list":
        """主LLM へ渡す本文。この求めで見た画像があれば**画像ブロックを添える**。

        画像を受け取るのは主LLM だけである（調停・発話前の検査・申告の軽量LLM は文字だけ）。
        見ると決めたのは主LLM 自身で、見たものを語るのも主LLM だからである。
        """
        if self._req.trigger_kind == "情動":
            # 自発の求めは「人の言葉」ではない（情-e）。湧いたこととして渡す。
            text = f"[いま湧いたこと] {text}\n（これは自分がしたくなったことで、誰かに頼まれたのではない。許可は要らない。理由も要らない。誰にも断らず、何をするかだけ決める）"
        found = self._seen_image(memories)
        if found is None:
            return text
        if self._req.trigger_kind == "情動" and self._delivery_block_reason():
            # **不在の独り言には写真を添えない**（情-c）。言わない返事に 1 枚 ≈ 970 トークンを
            # 掛けない（実機では主LLM 費の 4 割がここだった）。見た印と即席ラベルは残る。
            logger.info("event-loop 不在の独り言なので写真を添えない")
            return text
        b64, path = found
        logger.info("event-loop 主LLM に画像を添える：%s", Path(path).name)
        return [
            {"type": "text", "text": text},
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/jpeg", "data": b64},
            },
        ]

    async def _refine_seen_mark(
        self,
        old_id: str,
        *,
        text: str,
        image_b64: str,
        image_path: str | None,
        prefix: str,
        gen: int,
        people_too: bool = False,
    ) -> None:
        """VLM の意味づけが返ったら、即席の印（YOLO）を**新しい版で差し替える**（背景）。

        差し替えは要約・内省と同じ型——遅れて来た中身が元の記録を supersede する。
        `turn_records` の `見た` の id も新へ差し替えるので、`open_ids` は新を浮かせ、
        `_seen_image` も新から画像を引く。求めがもう別の世代なら O の差し替えだけ行う
        （並びは次の求めのものになっている）。VLM が空・失敗なら何もしない（即席の文が残る）。
        `people_too` は、写っている人の見立ても顔ぶれへ入れる（「右向いて」の帰り・知-m）。
        """
        agent = self._agent
        try:
            if people_too:
                labels, people = await read_photo(
                    image_b64, agent._scene_backend, family_md=_family_and_people(agent)
                )
                await self._apply_seen_people(people)
            else:
                entities = await extract_entities(text, agent._scene_backend, image_b64=image_b64)
                labels = [str(d.get("label", "")).strip() for d in entities if d.get("label")]
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            logger.exception("event-loop 見たものの意味づけに失敗: %s", e)
            return
        if not labels:
            logger.info("event-loop 見たが、意味づけは何も返さなかった（即席の印を残す）")
            return
        logger.info("event-loop 意味づけが返った %d 件：%.60s", len(labels), "、".join(labels))
        new_id = await agent._oif.write(
            MI(
                id="",
                content=f"{prefix}見えたもの：{'、'.join(labels)}"[
                    : agent.config.completion_content_max
                ],
                timestamp=None,
                direction="観察",
                parent_id=self._req.request_id if gen == self._request_generation else None,
                image_path=image_path,
            ),
            **agent._observation_perspective(),
        )
        if not new_id:
            return
        self._revise(old_id, new_id)
        if gen != self._request_generation:
            return
        if (
            self._req.seen_texts.pop(old_id, None) is not None
        ):  # 最終版の経緯も書き直した中身に（記-t）
            self._req.seen_texts[new_id] = f"{prefix}見えたもの：{'、'.join(labels)}"
        self._req.turn_records = [
            (new_id if (i == old_id and r == "見た") else i, r) for i, r in self._req.turn_records
        ]

    def _revise(self, old_id: str, new_id: str) -> None:
        """記録を改めた記録で置き換える（`改訂`）。見えたものの意味づけと、言いたかったことを畳むのが使う。"""
        self._agent._oif.supersede(old_id, new_id, kind=KIND_REVISION)

    async def _fold_told(self, items: "list[tuple[str, str]]") -> None:
        """伝えた言いたかったことを畳み、根づきを普通（0）に戻す（出-as 段 7・本人の決定）。

        「伝えた：…」の記録を書いて元の記録を置き換える。同じことが何度も上がってこないように。
        """

        for obs_id, content in items:
            body = re.sub(r"^\[[^\]]*\]\s*", "", str(content))  # 想起の頭「[そばに居た] 」を外す
            with contextlib.suppress(Exception):
                new_id = await self._write_origin("独白", f"{unsaid.TOLD}{body}")
                if new_id:
                    self._revise(obs_id, new_id)
                self._agent._oif.set_groundedness(obs_id, 0, lower=True)
                logger.info("event-loop 言いたかったことを伝えたので畳んだ：%s", chars(body))

    def _addressee(self) -> "tuple[str | None, str]":
        """言いたかった相手（面を立てる id と、呼び名）。分からなければ (None, "")。"""
        agent = self._agent
        device = self._device_speaker()
        if device is not None:
            return device
        with contextlib.suppress(Exception):
            if agent.speaker_known() and agent._pmm.current_speaker_id:
                return str(agent._pmm.current_speaker_id), self._current_speaker_name()
        return None, ""

    def _version_content(self, *, aborted: bool = False) -> str:
        """いまの求めの状態を、1つの版の content として組み立てる（組み方は `workspace.version_text`・出-bw）。"""
        text = workspace.version_text(self._req, aborted=aborted)
        # 遅れた答えの中身は、伝える前に記録へ書かない（環-bz・ほかの人との会話で思い出されないように）
        return text if self._req.relay is None else cl_requests.noted(text)

    @property
    def _in_flight_count(self) -> int:
        """まだ結果が届いていない調べものの数。**手で数えず、器の列から導く。**"""
        return sum(1 for lk in self._req.lookups if lk.in_flight)

    @property
    def _thinking_capped(self) -> bool:
        """**考えた回数が上限に達したか**（暴走の歯止め・2026-09-12 実機で露見）。

        反復の上限（`event_max_iterations`）は、主LLM の返りで反復が 0 へ戻るので、輪が
        閉じたときには効かない。実機ではカメラが映像を返さず `see` が空で完了し、主LLM が
        「目の前を見る」を57回出し続けた——同じ語は二度と投げず**完了として積む**ので、その
        完了が次の反復を起こし、主LLM が同じ要求を出す。止めたのは人の手だった。

        「考えた回数を材料として渡し、主LLM に判断させる」（環-h）は、この実測で否定された。
        `考え=57回目` と渡していても止まらなかった。見えるはずのものが見えていない状況で
        もう一度見ようとするのは自然な判断で、指示では止まらない。**機械の歯止めを置く。**
        """
        return self._thinking_round >= max(1, self._agent.config.max_thinking_rounds)

    @property
    def _thinking_round(self) -> int:
        """この求めで、主LLM を呼ぶのが何回目か（これから呼ぶ回を含む）。

        主LLM を投げっぱなしにしてからは、返りで反復を 0 へ戻すので `[反復] N/M` は
        常に小さいままになり、**何回目かの手がかりが消えた**。器（`self._req.lookups`）は求めの
        終わりに空になるので、そこの `主LLM` を数えれば求めごとの回数になる。

        機械の歯止めは置かない。**回数を材料として渡し、切り上げるかは判断に任せる。**
        """
        return sum(1 for lk in self._req.lookups if lk.action == "主LLM") + 1

    @property
    def _ledger(self) -> IntentLedger:
        """意図の台帳（出-cc）。殻だけの器（`__new__` で組んだ試験の装置）でも、最初に使うときに作る。"""
        led = self.__dict__.get("_ledger_obj")
        if led is None:
            led = self.__dict__["_ledger_obj"] = IntentLedger()
        return led

    @_ledger.setter
    def _ledger(self, value: IntentLedger) -> None:
        self.__dict__["_ledger_obj"] = value

    def _open_lookup(self, action: str, query: str) -> Lookup:
        """意図の器を作り、求めに足し、台帳に載せる（出-cc）。器を作る口はここだけ。"""
        lk = Lookup(
            index=self._next_lookup_index(),
            action=action,
            query=query,
            generation=self._request_generation,
            net=action == "search_deferred",
        )
        self._req.lookups.append(lk)
        self._ledger.open(
            lk, request_id=str(self._req.request_id or ""), origin=self._req.trigger_kind
        )
        return lk

    def _lookup_for(self, c: "Trigger") -> "Lookup | None":
        """完了の器。uuid を持てば台帳で引き（出-cc）、持たなければ語で引く（試験の組み立て）。"""
        if c.intent_id:
            return self._ledger.get(c.intent_id)
        return self._lookup_of(c.query)

    def _drop_orphan_completions(self) -> bool:
        """意図の無い完了を捨てる（出-cc・2026-10-13・本人の決定）。捨てて何も残らなければ真（反復を起こさない）。

        10/13 20:00:33 に、閉じた求めの `look` の完了が取込に数えられ、想起と調停が回ってタイマー中に話した。
        """
        kept = [c for c in self._drained_completions if self._lookup_for(c) is not None]
        for c in self._drained_completions:
            if c not in kept:
                logger.info("event-loop 意図の無い完了を捨てる：%s", chars(c.query))
                self._ledger.late(c.intent_id)
        dropped = len(kept) < len(self._drained_completions)
        self._drained_completions[:] = kept
        return dropped and not kept

    def _lookup_of(self, query: str) -> "Lookup | None":
        """語で1件を引く。同じ語を記憶でもネットでも調べていれば、先に投げたほう（本番の完了は uuid で引く）。"""
        return next((lk for lk in self._req.lookups if lk.query == query), None)

    def _asked_before(self, query: str, *, net: bool) -> "Lookup | None":
        """この求めで、同じ見出しをもう頼んだ器。言い直されて置き換えたものと、開けなかった個人の記録は、調べていないので除く（出-eo 第 30・32 段）。

        端末の画面の行き先は、いま出ているもの（最後に渡したもの）だけと比べる。前の行き先へ戻すのは、もう一度渡す頼みである。
        """
        shown = next(
            (k for k in reversed(self._req.lookups) if k.action in _DEVICE_DESTINATION_ACTIONS),
            None,
        )
        return next(
            (
                lk
                for lk in self._req.lookups
                if lk.query == query
                and lk.net == net
                and lk.result not in (REPLACED_BY_REACTION, NOT_OPENED)
                and (lk is shown or lk.action not in _DEVICE_DESTINATION_ACTIONS)
            ),
            None,
        )

    def _close_open_lookups(self, lookups: "list[Lookup]", *, state: str) -> None:
        """返りを待つのをやめた調べものを、台帳と検索の道具の両方で終わらせる（出-eo 第 30 段）。

        台帳だけを閉じると、検索は道具の中で走り続け、似た問いを「進行中」と断るのに、その返りは捨てられていた。
        """
        dropped = [
            lk.intent_id for lk in lookups if lk.net and self._ledger.get(lk.intent_id) is not None
        ]
        self._ledger.close_request(lookups, state=state)
        dif = self.__dict__.get("_dif")
        if dropped and dif is not None:
            dif.drop_lookups(dropped)

    def _next_lookup_index(self) -> int:
        """この求めの中での通し番号。**器の数から決まる**（別の変数で数えない）。"""
        return len(self._req.lookups) + 1

    def _dispatch_lookup(
        self, action: str, tool_input: dict, query: str, intent_id: str | None
    ) -> None:
        """RH：調べる動作を非同期に実行し、結果を QC へ積む（投げっぱなし・待たない）。"""
        # **この求めで一度調べた語は、二度と調べない。** `deferred` は自前で同じ意図を
        # 止めるが、`recall`・`see`・`look` は素通りで、実機では同じ `recall` を4反復
        # 続けて投げた（語は MD5 まで一致）。4回とも同じ記憶を取ってきて無駄になった。
        # `recall` は DB を引くだけなので、引き直しても結果は変わらず取り直しの意味がない。
        # 止めた調査は完了として積む。投げずに黙って帰ると、完了も時間切れも来ないまま
        # 飛行中の数だけが残り、駆動体が待ち続ける（`deferred` が投げられなかったときと
        # 同じ形にする）。
        if action == "deep_research":
            # 器の見出しを分ける（同じ語の調べものと器が 2 つになり、語で引くと取り違える）。
            query = f"{query}（深く調べる）"
        running = any(lk.in_flight and lk.action == "deep_research" for lk in self._req.lookups)
        if action == "deep_research" and running:
            # 1 回目がまだ走っている。それが届いた反復で答えるので、何も積まない（調べものの 2 回と同じ扱い）。
            logger.info(
                "event-loop 深く調べているあいだなので、もう一度は投げない：%s", chars(query)
            )
            return
        if action == "deep_research" and (
            "deep_research" in self._req.spent_actions or not self._deep_available()
        ):
            # 1 つの求めで 1 回まで・Anthropic のときだけ（出-dh）。調停の候補だけでなく、主LLM が文で書いた呼び出しもここを
            # 通るので、投げる口でも止める（調べものの 2 回と同じ形）。投げずに失敗の完了にする（器は作る）。
            logger.info(
                "event-loop 深く調べるのは使い切ったか使えないので投げない：%s", chars(query)
            )
            lk = self._open_lookup(action, query)
            self._triggers.put_nowait(
                Trigger(
                    kind="完了",
                    query=query,
                    result=f"「{query}」は深く調べられない（この求めでは使い切ったか、いま使えない）",
                    intent_id=lk.intent_id,
                    index=lk.index,
                    failed=True,
                )
            )
            return
        # 記憶を引いた語でも、ネットなら返るものが違うので止めない（出-eo 第 29 段）。ほかは見出しだけで比べる
        # （同じ道具に、調停と主LLM で違う名前が付いていることがある）。
        net = action == "search_deferred"
        seen = self._asked_before(query, net=net)
        if seen is not None and seen.in_flight:
            # まだ返っていない。本物が届いた反復で答えるので、何も積まない（調べものの 2 回と同じ扱い）。ここで完了を
            # 積むと、済んだ扱いになって意図が閉じ、あとから届く本物の結果が捨てられる（出-eo 第 29 段）。
            logger.info("event-loop まだ返っていない調べものなので投げない：%s", chars(query))
            return
        if seen is not None:
            logger.info("event-loop すでに調べた語なので投げない：%s", chars(query))
            # **器は増やさない。** 飛行中の数は器から導くので、数だけ増やして釣り合いを取る必要も
            # ない（環-g・段は）。完了だけを積む——もう返っているので、投げずに黙って帰ると、完了も
            # 時間切れも来ないまま駆動体が待ち続ける。
            #
            # **前に返ったものをそのまま返す**（出-ag-ろ 穴 3）。以前は「結果は W にある」と
            # 返していたが、タイマーの返りの反復は想起をしないので W に無かった。材料の無い W を
            # 見て、調停は掛かっていないタイマーを「セットしました」と言った（実機 2026-09-21 17:34）。
            from ..core.completion_kind import ALREADY_TRIED

            # 前の結果は改行のあとから始める（出-ds）。記憶の道具の行が行の頭に来るので、O に書く文で
            # `workspace.strip_ago` が距離を外せる（前置きのあとに続けると、1 行目の距離が残った）。
            # 前にも返し直していれば、その文をそのまま使う（重ねると、頼むたびに前置きが増える）。
            before = str(seen.result)
            again = (
                before
                if ALREADY_TRIED in before
                else f"「{query}」は{ALREADY_TRIED}。前の結果：\n{before}"
            )
            self._ledger.reopen(
                seen
            )  # 前の意図は閉じているので、台帳に戻して完了を引けるようにする（出-cc）
            self._triggers.put_nowait(
                Trigger(
                    kind="完了",
                    query=query,
                    result=again,  # 完了の表が見る印（`ALREADY_TRIED`）が入る
                    intent_id=seen.intent_id,
                    index=seen.index,
                    # 前の失敗の印を引き継ぐ（出-be）。無いと届いた側が「失敗していない」で上書きし、
                    # 「別の曲が鳴っている」の結果を完了の表が「かけた → 黙る」と読んだ（実機 11:05:16）。
                    failed=bool(seen.failed),
                )
            )
            return

        out = _searches(self._req, arrived=False)
        if _action_family(action) == "search_deferred" and out >= SEARCH_LIMIT:
            # 調べものは 2 回まで（出-dg ろ）。道具を外しても、同時に 2 つ出す・文で書いた呼び出し・調停が選んだ
            # 調べものはここを通る。投げずに、使い切ったことを完了として積む（器は作る・完了の行き先になる）。
            from ..core.completion_kind import SEARCH_SPENT

            self._req.spent_actions.add("search_deferred")
            if out > _searches(self._req, arrived=True):
                # まだ届いていない調べもの（か、積んだ使い切りの完了）がある。それが届いた反復で答えるので、何も積まない
                # （いま積むと、その完了で答えるか黙って閉じ、届いた結果の行き先が無くなる）。
                logger.info(
                    "event-loop 調べものを使い切ったので投げない（届くのを待つ）：%s", chars(query)
                )
                return
            logger.info("event-loop 調べものを使い切ったので投げない：%s", chars(query))
            lk = self._open_lookup(action, query)
            self._triggers.put_nowait(
                Trigger(
                    kind="完了",
                    query=query,
                    result=f"{SEARCH_SPENT}。届いた結果から、分かったことと分からないことを伝える",
                    intent_id=lk.intent_id,
                    index=lk.index,
                )
            )
            return

        if action == "deep_research":
            self._req.spent_actions.add("deep_research")  # 1 つの求めで 1 回まで（出-dh・本人）
        lk = self._open_lookup(action, query)
        # 完了はこの器の uuid を持って戻る（出-cc）。呼び手の `intent_id` はいつも None だった。
        # 記憶を引く人は、投げたいまの求めで決める（裏で走るあいだに次の求めが始まっても、取り違えない・端-b 段 1-ろ-3）。
        task = asyncio.create_task(
            self._run_lookup(
                action, tool_input, query, lk.intent_id, lk.index, people=self._recall_people()
            )
        )
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        self._ensure_wait_watch()

    def _main_llm_in_flight(self) -> bool:
        """主LLM が考えている最中か（返りがまだ来ていない）。"""
        return any(lk.in_flight and lk.action == "主LLM" for lk in self._req.lookups)

    def _sounding(self) -> bool:
        """口の声が合図か考え中の音か（鳴っているあいだ待ちの電子音は休む・出-bu）。声の状態は dif が送る（環-aw 第 5 段）。"""
        return self._paju().voice_state() in ("thinking_cue", "cue")

    def _ensure_wait_watch(self) -> None:
        """待たせている時間の見張りを、**求めごとに 1 本**立てる（出-au 段 2）。立っていれば何もしない。"""
        if self._req.trigger_kind != "発話":
            return  # つなぎは会話の求めだけ（出-aq 段 6）。情動と機器は待たせる相手が居ない
        watch = self.__dict__.get("_wait_watch")
        if watch is not None and not watch.done():
            return
        with contextlib.suppress(RuntimeError):  # 走っている loop が無ければ立てない
            self._wait_watch: "asyncio.Task[None] | None" = asyncio.get_running_loop().create_task(
                self._watch_waiting(self._request_generation)
            )

    def _paju(self) -> PajuState:
        """パジュの状態図（環-aw）。ループを作った時点で作る。`__new__` で組んだ試験の装置では、初めて読んだときに作る。"""
        sm = self.__dict__.get("_paju_state")
        if sm is None:
            # 考えているの子に入るたびに、待ちの電子音を立てる（立っていれば何もしない・決定テ）。
            # 考えているの合計の上限（決定ミ）は設定から渡す。
            # 黙っている依頼の持ち主も状態図で、DB の行は控え（再起動で戻す・第 2 段 項目 4）。控えの口は呼ぶときに
            # `silence_state` から引く（差し替えた試験でも効く）。
            from .. import silence_state

            sm = self._paju_state = PajuState(
                on_child=lambda _child: self._start_beeps(),
                on_idle=self._on_head_idle,
                thinking_limit_sec=self._agent.config.thinking_limit_sec,
                on_limit=self._tell_timed_out,
                on_silence_saved=lambda req: silence_state.save_silence(req),
                on_silence_cleared=lambda: silence_state.clear_silence(),
                restore_silence=lambda: silence_state.load_silence(),
                confirm_ttl_sec=self._agent.config.confirm_ttl_sec,
                heard_ttl_sec=HEARD_CHECK_TTL_SEC,
                on_speech_ended=lambda played: get_shared_voice_guard().after_speech(played=played),
                on_speech_began=lambda: get_shared_voice_guard().before_speech(),
                on_window_owner=self._tell_window_owner,
            )
            # 自分の声の見張り（マイクの門）は、声が出ているかをこの状態図の話しているから読む（環-aw 第 5 段）。
            # 調べながら話す声で聞くかは、その声の呼び手が言い始めに告げる（`_speak` の `hear`・環-bd 段 3）。
            get_shared_voice_guard().attach(lambda: sm.voice_state() == "speaking")
            # タイマーの沈黙（`agent._hush_for_timer`）も同じ状態図へ送る。
            with contextlib.suppress(Exception):
                self._agent.paju_state = sm
        return sm

    def _tell_timed_out(self) -> None:
        """考えているが 3 分に届いた（状態図の数える仕事から）。待ち行列に積み、駆動体が時間切れの答えを言う（項目 8）。

        ここで答えを始めない。列から取り出す口は駆動体の 1 つで、反復と重ならないようにするためである。
        """
        request_id = self._req.request_id
        if request_id:
            self._triggers.put_nowait(Trigger(kind=TIMED_OUT_KIND, query=request_id))

    async def _to_state(self, event: str) -> None:
        """状態図へ事象を送る（環-aw）。状態図が落ちても、会話は止めない。"""
        try:
            sm = self._paju()
            await sm.start()
            await sm.fire(event)
        except Exception:  # noqa: BLE001
            logger.warning("event-loop 状態図に %s を送れなかった", event, exc_info=True)

    async def _open_request(self, event: str) -> None:
        """状態図で求めを開く（寝ていれば起きるまで待つ・`PajuState.open_request`）。状態図が落ちても、会話は止めない。"""
        try:
            await self._paju().open_request(event, mouth=self._req_device())
        except Exception:  # noqa: BLE001
            logger.warning("event-loop 状態図に %s を送れなかった", event, exc_info=True)

    async def _hear_again(self) -> None:
        """求めが閉じる所に届かずに終わった（例外・中断）。電子音を止め、耳を聞く側へ戻す（環-aw・出-dd）。"""
        # 端末が待ち続けない（閉じる所に届かなかった求めも、閉じたと知らせる）。閉じたあとや、同じ求めが 2 度落ちたときは
        # 送り直さない（`_closing_device`）。状態図へ送るあいだに次の求めが始まりうるので、送り先は先に取る。
        device = self._closing_device()
        # 端末が添えた居場所も、閉じる所に届かなかった求めと一緒に外す（見直しの指摘）
        self._req.place = None
        self._stop_beeps()
        try:
            await self._to_state("request_closed")
        finally:
            self._tell_device_closed(device)  # 印を立てたので、待つあいだに落ちても必ず送る

    def _on_head_idle(self) -> None:
        """頭が何もしていないに入った。電子音の仕事を片付け、回数を 0 に戻す（求めの閉じ方によらず、状態の移りで片付ける）。"""
        self._stop_beeps()
        self._beep_count = 0

    def _start_beeps(self) -> None:
        """待ちの電子音の仕事を 1 本立てる（出-bu）。考えているの子に入るときに呼ばれる（環-aw 決定テ）。

        仕事が残っていれば何もしない。鳴らせずに終わった仕事も、答えを言い始める・頭が何もしていないに入る（`_stop_beeps`）
        までは残すので、そのあいだに次の子へ入っても立て直さない。答えのあとの書き留めているでは、もう 1 度だけ鳴らしてみる。
        回数は頭が何もしていないに入るまで数え続ける（`_on_head_idle`）。
        """
        if self.__dict__.get("_beeps") is not None:
            return
        with contextlib.suppress(RuntimeError):  # 走っている loop が無ければ立てない
            # 入るときの動作（状態図の処理の段の中）から呼ばれるので、外の仕事として立てる（`spawn_outside`）。
            # そのままでは、鳴らせないときに送る `limit_reached` に待つ口が付かず、列に残ることがある。
            self._beeps: "asyncio.Task[None] | None" = spawn_outside(
                self._beep_while_waiting(self._request_generation)
            )

    def _stop_beeps(self) -> None:
        """答えの声を出し始めた・求めが閉じた。電子音を止め、この求めでここまで鳴らした回数を 1 行残す。"""
        beeps = self.__dict__.get("_beeps")
        if beeps is None:
            return
        self._beeps = None
        if not beeps.done():
            beeps.cancel()
        logger.info("event-loop 待ちの電子音 %d 回", getattr(self, "_beep_count", 0))

    async def _beep_while_waiting(self, gen: int) -> None:
        """考えているあいだ、いまの子の電子音を間隔をあけて 1 回ずつ鳴らす（出-bu・環-aw 決定テ）。答えを言っているあいだは鳴らさない。

        10/12 22:15 に、合図「はい」から最初のつなぎまで 13 秒無音だった。音楽が鳴っているあいだも鳴らす（出-cl・2026-10-15・
        本人の決定カ・つなぎの声をやめたので、鳴らさないと待ちのあいだ何も鳴らない）。音楽は絞らない（`dif.beep`）。
        合図の声が鳴っている・準備中のあいだは休む。答えを声に出さない求め（`_delivery_block_reason`）でも休む。
        鳴らすのにかかった時間を引いて、次まで待つ。頭が何もしていないに入ると、状態図の動作が止める（`_on_head_idle`）。
        止められた（取り消された）ときは、取り消しをそのまま上へ返す（握り潰さない）。
        """
        interval = float(getattr(self._agent.config, "wait_beep_interval_seconds", 1.0))
        loop = asyncio.get_running_loop()
        sent = ""  # 端末へ送った合図の種類（変わったときだけ送る）
        said = getattr(
            self, "_device_says", 0
        )  # 送った合図のあとに端末へ返事を送ったか（端末は返事で合図を止める）
        while gen == self._request_generation:
            started = loop.time()
            try:
                kind = self._paju().thinking_child()
                # 声を出さない求め（情動と機器で、人が居ない）では鳴らさない。口は相手が居なければ動かない
                # （2026-11-09・本人の決定）。声とキーボードの求めは門が理由を返さないので、いつも鳴らす。
                # 話しかけない発火（seeking・safety）は人が居ても声にしないので、答えの来ない電子音を鳴らさない
                # （決定ロ・2026-11-15）。
                if not kind or self._delivery_block_reason() or self._never_speaks():
                    played: "bool | None" = True
                elif self._req.relay is not None and self._req.relay.device:
                    played = True  # 端末が頼んだ求めではないので、考え中と知らせない（環-bz）
                elif self._req_device():
                    # 端末の求めでは家で鳴らさず、何の合図かだけを端末へ送る（b1・端-b 段 1-ろ-2）
                    says = getattr(self, "_device_says", 0)
                    if kind != sent or says != said:
                        self._to_device("cue", {"kind": kind})
                        sent, said = kind, says
                    played = True
                elif self._sounding():  # 家の声や合図が鳴っているあいだは、家の電子音を重ねない
                    played = True
                else:
                    played = await self._dif.beep(kind)
                    if played is False:
                        # 本物の再生の口は、鳴らせないと例外ではなく偽を返す（`tools/tts._play_via_sounddevice`）。
                        logger.warning(
                            "event-loop 待ちの電子音を鳴らせなかった（再生の口が偽を返した）"
                        )
                    else:
                        self._beep_count = getattr(self, "_beep_count", 0) + 1
            except Exception:  # noqa: BLE001
                logger.warning("event-loop 待ちの電子音を鳴らせなかった", exc_info=True)
                played = False
            if played is False:
                # 鳴らせないなら、仕事を終え、耳を聞く側へ戻す（出-dd・環-aw 決定ミ）。打ち切られていたら、次の求めの耳に触らない。
                # 耳がもう聞いていれば（答えのあとの書き留め）送らない。移りの無い事象は、列に待つほかの事象も退けさせる。
                if gen == self._request_generation and self._paju().is_deaf():
                    await self._to_state("limit_reached")
                return
            await asyncio.sleep(max(0.0, interval - (loop.time() - started)))

    def _deaf_to(self, trigger: "Trigger") -> bool:
        """この声を、考えているあいだの声として捨てるか（環-aw・`設計方針_パジュの状態` v0.7 決定ト、モ）。

        耳が「考えているあいだ聞かない」にいれば捨てる。答えを言っているあいだもそこにいる。次の 2 つは捨てない
        （キーボードはこの判定に来ない）。

        - 確認の問いへの答え。問いを言っているあいだに届いた答えも、列に積んで受ける。
        - 鳴っている最中（`DIF.ringing`）の、名前つきの言葉（新しい動き）。

        判定が例外を出したら聞くほうへ倒す。
        """
        from ..core.wake_window import heard_name

        try:
            if not self._paju().is_deaf() or self._confirming():
                return False
            names = list(getattr(self._agent.config, "agent_names", None) or [])
            return not (self._ringing() and heard_name(trigger.query, names))
        except Exception:  # noqa: BLE001
            logger.warning(
                "event-loop 考えているあいだかを決められず、聞くほうへ倒す", exc_info=True
            )
            return False

    def _stop_wait_watch(self) -> None:
        """求めが閉じた・打ち切られた。見張りを止める。"""
        self._stop_beeps()  # 待ちの電子音も求めと一緒に止める（出-bu）
        watch = self.__dict__.get("_wait_watch")
        if watch is not None and not watch.done():
            watch.cancel()
        self._wait_watch = None

    def _waiting_on(self) -> "list[Lookup]":
        """待たせているもの（調べものと主LLM）。見張りは会話の求めにだけ立つ（出-aq 段 6）。"""
        return [lk for lk in self._req.lookups if lk.in_flight]

    async def _watch_waiting(self, gen: int) -> None:
        """会話の求めで待たせているあいだ、窓を延ばし続ける（2026-10-07 本人の決定）。

        状態図が答えるまでの求めのあいだ窓を保つ（端-b 段 1-い・`PajuState._hold_window`）ようになったので、状態図が
        動いていれば、延ばしても保っている窓は動かない（`_hold_window` は保っていれば何もしない。重なっている。見張りの口と
        試験が多いので、外すのは別の機会にする）。

        窓は 10 秒なので、調べものや主LLM を待つあいだに切れると、出来上がった答えが独り言になる。見張りは
        `WAIT_WATCH_TICK_SEC`（1 秒）ごとに起き、待っているものがあれば窓を延ばす（開いているときだけ）。待ちが終わって
        見張りが閉じたら、最後に延ばしたところから 10 秒で閉じる。**会話の求めだけ**（出-aq 段 6）。

        以前は待ちが 5 秒を超えると「まだかかっている」を積み、軽量LLM が書いたつなぎを言っていた。考えているあいだは合図の
        声と待ちの電子音で分かるので、つなぎはやめた（出-cl 段 2・2026-10-15・本人の決定ア）。
        """
        with contextlib.suppress(asyncio.CancelledError):
            while True:
                await asyncio.sleep(WAIT_WATCH_TICK_SEC)
                if gen != self._request_generation:
                    return  # 打ち切られた求めの見張り
                if not self._waiting_on():
                    return  # もう結果が来ている（次に飛ばすときに立て直す）
                await self._paju().extend_window(time.monotonic(), owner=self._req.device)

    def _dispatch_main_llm(
        self,
        *,
        messages: list,
        system,
        effort: "str | None",
        capped: bool,
        memories: "list[Recalled]",
        w_id_map: dict[str, str],
        verdict_view: "str | tuple[str, ...]",
        recent_frame: str,
        max_tokens: int,
        retries: int = 0,
        send_back: str = "",
        say_asked: bool = False,
    ) -> None:
        """主LLM を投げる（**待たない**・環-h・段は）。

        調べものと同じ扱いにする——求めの台帳（`self._req.lookups`）へ1件積んで飛行中に数え、版に載せ、世代で
        打ち切れるようにする。**重複の判定は通さない**（同じ求めで何度も呼ぶ）。

        発話前の検査の差し戻し（言い直し）も**この口から投げる**。同じ口を通るので、
        言い直しも `action="主LLM"` として積まれ、**考えた回数に数えられる**
        （2026-09-09 の決定）。
        """
        index = self._next_lookup_index()
        lk = self._open_lookup("主LLM", f"主LLM{index}")
        task = asyncio.create_task(
            self._run_main_llm(
                index=index,
                intent_id=lk.intent_id,
                messages=messages,
                system=system,
                effort=effort,
                capped=capped,
                memories=memories,
                w_id_map=w_id_map,
                verdict_view=verdict_view,
                recent_frame=recent_frame,
                max_tokens=max_tokens,
                retries=retries,
                send_back=send_back,
                say_asked=say_asked,
            )
        )
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        self._ensure_wait_watch()  # 主LLM の待ちも見張る（会話の求めだけ・出-au 段 2）

    async def _run_main_llm(
        self,
        *,
        index: int,
        messages: list,
        system,
        effort: "str | None",
        capped: bool,
        memories: "list[Recalled]",
        w_id_map: dict[str, str],
        verdict_view: "str | tuple[str, ...]",
        recent_frame: str,
        max_tokens: int,
        retries: int,
        send_back: str = "",
        intent_id: "str | None" = None,
        say_asked: bool = False,
    ) -> None:
        """RH：主LLM を呼び、返りを QC へ積む（投げっぱなしの担い手）。

        **思わぬ例外でも「決定」を必ず届ける**（出-dd）。届かないと主LLM が飛行中のまま残り、待ちの電子音と、電子音の
        あいだ声を聞かない状態が続く。届けるのは空の返りで、呼び出しの失敗（`_main_llm_turn`）と同じ道に乗る。
        """
        started = time.monotonic()
        result = None
        try:
            # 発話だけに絞る理由は2つあり、**別のことである**（1つの名前へまとめない）。
            # `capped`＝連鎖上限なので、調べさせずに必ず閉じる。
            # `retries`＝発話前の検査に差し戻された言い直し（1 以上）。答え直すのが基本だが、**調べもの（search_deferred）だけは
            # 通す**（出-dk・2026-11-03・本人の決定ア）。検査は「調べれば分かることは search_deferred で確かめてから
            # 話す」で差し戻すのに、調べる呼び出しを捨てると「いま調べています」だけが声になった（19:14）。
            # 上限の回は連鎖を必ず閉じるため、「say で言い直して」の回は文で返したものを言い直すだけのため、say だけにする。
            # この求めで調べものを使い切った・失敗したなら通さない（窓の中は道具の一覧で外せないので、ここで外す）。
            retry_search = (
                retries > 0
                and self._req.relay is None
                and not capped
                and not say_asked
                and "search_deferred" not in self._req.spent_actions
                and "search_deferred" not in self._req.failed_actions
            )
            narrow = ("say", "search_deferred") if retry_search else ("say",)
            # 遅れた答えを伝える求めも say だけ（環-bz）。頼み直しは、家族に聞いてから次の言葉でする。
            say_only = capped or retries > 0 or say_asked or self._req.relay is not None
            # プロンプトキャッシュを使うか（出-bs 段 2）。層 3 が直近 7 日の続き方で入り切りする。使わないなら固定部分と
            # 道具の印を付けない（組を 1 本の文にすれば、どの backend も印を付けない）。
            cache_on = main_llm_cache_on()
            # 窓の会話の中では、say だけの回も道具の一覧を変えない（環-ar 段 D）。一覧を変えると、道具から後ろ（安定部と
            # 窓の会話）のキャッシュが全部外れる。say だけであることは毎回変わる部分（最後）で伝え、ほかの呼び出しは捨てる。
            # キャッシュを使わない日は守るものが無いので、いまどおり say だけを渡す。
            say_only_in_window = (
                say_only
                and cache_on
                and _caches_window(self._agent.backend)
                and self._talk_of(self._req.window_session) is not None
            )
            if say_only_in_window:
                system = _with_round_note(system, RETRY_NOTE if retry_search else SAY_ONLY_NOTE)
            elif retry_search:
                # 窓の外の言い直しは道具を絞って渡すが、調べるあいだは say を呼ばないことは言葉で伝える。
                system = _with_round_note(system, RETRY_NOTE)
            if not cache_on and isinstance(system, tuple):
                system = system_text(system, sep="\n\n")
            # say で言い直すよう差し戻した呼び出しも、言い直しと同じく say だけを渡す（出-ck）。
            tools = self._tools(
                actions=narrow if say_only and not say_only_in_window else _FULL_ACTIONS,
                cache_tools=cache_on,
            )
            result = await self._main_llm_turn(system, messages, tools, max_tokens, effort)
            if say_only_in_window and any(tc.name not in narrow for tc in result.tool_calls):
                # 道具は渡してあるが、この回は say だけ（言い直しなら調べものも）（環-ar 段 D）。ほかの呼び出しは捨てる。
                kept = [tc for tc in result.tool_calls if tc.name in narrow]
                logger.info(
                    "event-loop 主LLM の道具を絞る回（%s）なので道具の呼び出しを捨てた：%s",
                    "/".join(narrow),
                    "/".join(
                        _action_family(tc.name) for tc in result.tool_calls if tc.name not in narrow
                    ),
                )
                result = replace(result, tool_calls=kept)
                if not kept:
                    # 捨てたら何も言えない。黙って終わらないよう、絞った道具だけを渡してもう一度呼ぶ（キャッシュはこの 1 回だけ外れる）。
                    logger.info(
                        "event-loop say が無かったので、%s だけを渡して呼び直す", "/".join(narrow)
                    )
                    # この並びは二度と使わないので、道具にキャッシュの印は付けない（書き込みの割増を払わない）。
                    tools = self._tools(actions=narrow, cache_tools=False)
                    result = await self._main_llm_turn(system, messages, tools, max_tokens, effort)
                    # 文で書いた呼び出しを拾い直すと say 以外も来うるので、もう一度ふるう。
                    result = replace(
                        result, tool_calls=[tc for tc in result.tool_calls if tc.name in narrow]
                    )
            # **生成の秒数は必ず残す**（出-k-い）。何が返ったか（道具・字数・写真の有無）も添える。
            # 所要時間を出していたのは調停だけで、主LLM はログの時刻差から手で引くしかなかった。
            say = next((tc for tc in result.tool_calls if tc.name == "say"), None)
            chars = len(str(say.input.get("text", ""))) if say else len(result.text or "")
            if result.stop_reason == "max_tokens":
                # 予算で切れた。返事は捨てない（`say` が壊れていれば素テキストへ倒れる既存経路）。
                logger.info("event-loop 主LLM の出力が max_tokens=%d で切れた", max_tokens)
            logger.info(
                "event-loop 主LLM %.2f 秒（effort=%s 道具=%s %d 字 写真=%s）",
                time.monotonic() - started,
                effort or "-",
                "/".join(_action_family(tc.name) for tc in result.tool_calls) or "なし",
                chars,
                "あり" if _has_image(messages) else "なし",
            )
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            logger.exception("event-loop 主LLM の前後で失敗: %s", e)
            if result is None:  # 返りがもうあれば、その後の段で落ちても返りは捨てない
                from ..backends.types import TurnResult as _TR

                result = _TR(stop_reason="end_turn", text="")
        self._triggers.put_nowait(
            Trigger(
                kind="決定",
                query=f"主LLM{index}",
                index=index,
                intent_id=intent_id,
                decision=Decision(
                    result=result,
                    memories=memories,
                    w_id_map=w_id_map,
                    verdict_view=verdict_view,
                    recent_frame=recent_frame,
                    system=system,
                    effort=effort,
                    capped=capped,
                    max_tokens=max_tokens,
                    retries=retries,
                    send_back=send_back,
                    say_asked=say_asked,
                ),
            )
        )

    async def _main_llm_turn(
        self, system, messages: list, tools: list[dict], max_tokens: int, effort
    ):
        """主LLM を 1 回呼ぶ。失敗は空の返りにし、文で書いた道具の呼び出しは拾い直す。"""
        agent = self._agent
        started = time.monotonic()
        # 呼ぶ 1 回ごとに切る（出-dd・環-aw 決定マ）。切らないと、固まった呼び出しが飛行中のまま残る。
        limit = agent.config.main_llm_timeout_sec
        # 当たりは層 3 が時刻と道具の数で数える（使わない週も同じ物差し・出-bs 段 2）。
        measure_record("主LLM", 道具=len(tools))
        # 時間切れのときの下書きに、流れてきた地の文を控える（`say` の中身は流れない・項目 8）。
        streamed: list[str] = []
        try:
            result, _raw = await wait_within(
                agent.backend.stream_turn(
                    system=system,
                    messages=messages,
                    tools=tools,
                    # 返事の予算（出-k-ろ）。`config.max_tokens`（4096 固定）は使わない。
                    max_tokens=max_tokens,
                    on_text=streamed.append,
                    effort=effort,
                ),
                limit,
            )
        except asyncio.CancelledError:
            raise
        except asyncio.TimeoutError:
            # 担い手の中の時間切れ（通信など）もここへ来るので、かかった秒数と元の例外を添える
            logger.warning(
                "event-loop 主LLM が時間切れ（%.1f 秒・上限 %.0f 秒）",
                time.monotonic() - started,
                limit,
                exc_info=True,
            )
            from ..backends.types import TurnResult as _TR

            # 時間切れの印を付ける。返りを受ける段が時間切れの答えへ進む（項目 8）。例外の空の返りとは分ける。
            # 途中の文から道具の呼び出しを拾い直さない（書きかけの呼び出しを実行しない）ので、ここで返す。
            return _TR(stop_reason=MAIN_LLM_TIMED_OUT, text="".join(streamed))
        except Exception as e:  # noqa: BLE001
            logger.exception("event-loop 主LLM の呼び出しに失敗: %s", e)
            from ..backends.types import TurnResult as _TR

            self._tell_device_credit(e)
            result = _TR(stop_reason="end_turn", text="")
        if not result.tool_calls and _looks_like_text_tool_call(result.text or ""):
            # 道具呼び出しを**文で**書いてきた（Sonnet 5・`<invoke>` 約 50 回に 1 回、関数呼び出し風
            # `say(text="…")` も・2026-09-15）。読めるなら呼び出しに直す。素テキストのままだと
            # 画面と O にそのまま出るか、沈黙になる。
            recovered = tool_calls_from_text(result.text)
            if recovered:
                logger.info(
                    "event-loop 主LLM が道具呼び出しを文で書いたので拾い直す：%s",
                    "/".join(_action_family(tc.name) for tc in recovered),
                )
                result = replace(result, stop_reason="tool_use", text="", tool_calls=recovered)
        return result

    async def _run_lookup(
        self,
        action: str,
        tool_input: dict,
        query: str,
        intent_id: str | None,
        index: int = 0,
        *,
        people: "list[str] | None" = None,
    ) -> None:
        """調べものを実行し、**かかった秒数を必ず残す**（出-k-い）。中身は `_run_lookup_body`。"""
        started = time.monotonic()
        try:
            await self._run_lookup_body(action, tool_input, query, intent_id, index, people=people)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            # **思わぬ例外でも完了を必ず届ける**（出-dd）。届かないと飛行中のまま残り、待ちの電子音と、電子音のあいだ声を
            # 聞かない状態が続く（音楽・範囲を広げる道具には受け口が無かった）。道具が済んだ後の段（確認の問いを言うなど）で
            # 落ちることもあるので、「使えなかった」とは言わず、できたかは分からないと届ける。
            logger.exception("event-loop %s の実行に失敗: %s", _action_family(action), e)
            self._triggers.put_nowait(
                Trigger(
                    kind="完了",
                    query=query,
                    result=f"「{query}」の途中で思わぬ失敗があり、できたかは分からない",
                    intent_id=intent_id,
                    index=index,
                    failed=True,
                )
            )
        finally:
            # 入力も残す（`days=2`・`query=…`）。無いと「何で呼んだか」が後から分からない。
            logger.info(
                "event-loop 調べもの %s %.2f 秒：%s（%s）",
                _action_family(action),  # 個人の道具は持ち主の英字を出さない（出-es）
                time.monotonic() - started,
                chars(query),
                # 数と真偽はそのまま、言葉は字数だけ（家族の言葉を出さない・出-dn）。
                " ".join(
                    f"{k}={v}" if isinstance(v, (int, float, bool)) else f"{k}={chars(v)}"
                    for k, v in tool_input.items()
                )
                or "入力なし",
            )

    async def _pi_for_arbiter(self, returned: tuple) -> str:
        """情動の求めの最初の判断で、調停に見せる気分とほかの情動の行（記-al 決定 164）。読めなければ空。

        DB の錠を待つとループごと止まるので、別スレッドで読み、待ちに上限を付ける（環-be）。
        """
        if self._req.trigger_kind != "情動" or returned:
            return ""
        try:
            return await wait_within(
                asyncio.to_thread(_pi_ctx, self._req, record=False), _PI_READ_SEC
            )
        except asyncio.TimeoutError:
            logger.warning("気分を %.1f 秒で読めなかったので、調停に渡さない", _PI_READ_SEC)
            return ""

    def _keep_prefetched(self) -> None:
        """自分から見回る求め（SEEKING・SAFETY）で調べものの結果が届いていれば、知らせる値打ちを裏で判定させ、知らせ待ちに置く（記-ag 段 2）。

        見るのは閉じた時点で届いている結果だけ（閉じたあとに届いた結果は捨てる）。打ち切られた求めは見ない（打ち切られた
        時点で、求めの状態はもう次の求めのもの）。判定は軽量LLM（`prefetch.keep`）で、閉じるのを待たせない。打ち切り（`_drop_work`）で消えないよう、申告と同じ
        `_verdict_tasks` に置く（調べ終えた結果は、あとから古くならない）。
        """
        if self._req.trigger_kind != "情動" or self._req.fired_axis not in PATROL_AXES:
            return
        results = self._search_results(weather=True)
        if not results:
            return
        task = asyncio.create_task(
            prefetch.keep(self._agent, results, now=datetime.now(timezone.utc))
        )
        self._verdict_tasks.add(task)
        task.add_done_callback(self._verdict_tasks.discard)

    def _search_results(self, *, weather: bool = False) -> str:
        """この求めで届いた調べもの（search_deferred とサッカーの試合）の結果を、深く調べるの材料の形で（出-dh・知-by）。

        `weather`：天気予報（`get_weather`）の結果も入れる（先回りの知らせ待ち・知-bx・2026-12-07 本人）。
        """
        # サッカーの試合（知-by）も調べものの結果として渡す（深く調べる材料・知らせ待ちの判定・見直しの指摘）。
        # ニュースの見出し（知-ca）も、知らせる値打ちの判定へ回す（`設計方針_ネットを見回る` 決定 (8)）。
        kinds = (
            "search_deferred",
            *_FOOTBALL_ACTIONS,
            *_NEWS_ACTIONS,
            *(_WEATHER_ACTIONS if weather else ()),
        )
        # 天気を先に、試合を後に置く（知らせ待ちの判定に見せるのは頭の 2000 字だけ・長い結果で天気と検索が切れないように）。
        lookups = sorted(
            self._req.lookups,
            key=lambda lk: (
                0
                if _action_family(lk.action) in _WEATHER_ACTIONS
                else 2
                if _action_family(lk.action) in _FOOTBALL_ACTIONS
                # ニュースの見出しは長いので最後に置く（判定に見せる頭の 2000 字から試合の結果を押し出さない・見直しの指摘）
                else 3
                if _action_family(lk.action) in _NEWS_ACTIONS
                else 1
            ),
        )
        return "\n".join(
            f"- {_LOOKUP_LABEL.get(_action_family(lk.action), lk.query)}：{without_long(lk.result or '')}"
            for lk in lookups
            # 使い切って投げなかった器は結果ではない（出-dh）。
            if _action_family(lk.action) in kinds and _has_result(lk)
        )

    def _deep_available(self) -> bool:
        """深く調べる別モデルを呼べるか（主LLM の担い手が Anthropic で、鍵がある・出-dh）。"""
        from ..backends.factory import is_anthropic

        cfg = self._agent.config
        key = getattr(cfg, "api_key", "")
        return is_anthropic(cfg) and isinstance(key, str) and bool(key)

    async def _run_deep(
        self, query: str, *, request: str = "", found: "str | None" = None, heard_at: str = ""
    ) -> "tuple[str, bool]":
        """別モデルに深く調べさせる（出-dh・2026-11-02・本人の決定）。返りは（完了の文, 失敗か）。

        値は `config.py` の既定値（モデル・深さ・検索の回数・出力・時間・長さ）。`deep_timeout_sec` を過ぎたら打ち切って
        失敗にする。求めの打ち切り（`_abort_lookups`）は、この調べものの task ごと止める。待つあいだは電子音を鳴らし声を
        聞かない（本人の決定イ）ので、声で止めることはできない。
        """

        import anthropic

        from ..capability_state import load_summary
        from ..tools import deep_research as dr

        agent, cfg = self._agent, self._agent.config
        me = str(getattr(agent, "_me_md", "") or "")
        self_text = ""
        with contextlib.suppress(Exception):
            self_text = str(
                await asyncio.to_thread(load_summary) or ""
            )  # DB を読むのでループの外で
        adult = self._speaker_adult()
        system = dr.system_prompt(
            me,
            self_text=self_text or me,  # 自己の要約が無ければ ME.md（主LLM と同じ）
            target=int(cfg.deep_reply_target),
            limit=int(cfg.deep_reply_limit),
            adult=adult is not False,  # 分からなければ大人向けの話し方
        )
        # 確かめて始めたとき（出-dh 段 2）は、預かった前の求めの調べものの結果（いまの求めの器には無い）。
        found = self._search_results() if found is None else str(found)
        # 言葉が出た時刻（出-ef）。確かめて始めたとき（出-dh 段 2）は、預かった元の頼みの時刻（いまの求めは「はい」の時刻）。
        # 今日の日付も同じ時刻から取る（夜中をまたいでも食い違わない）。
        at = self._req.began_at
        with contextlib.suppress(ValueError):
            at = datetime.fromisoformat(heard_at) if heard_at else at
        user = dr.user_message(
            today=(at or datetime.now(timezone.utc)).astimezone().date().isoformat(),
            heard=clock.now_local_str(at) if at else "",
            # 確かめて始めたとき（出-dh 段 2）は、預かった元の頼み（いまの求めの言葉は「はい」）。
            request=request or str(self._req.request_text or query),
            recent=self._recent_for_judges(),
            results=found,
        )
        timeout = float(cfg.deep_timeout_sec)
        client = anthropic.AsyncAnthropic(api_key=cfg.api_key, timeout=timeout, max_retries=0)
        try:
            answer = await wait_within(
                dr.research(
                    client,
                    model=str(cfg.deep_model),
                    effort=str(cfg.deep_effort),
                    max_searches=int(cfg.deep_max_searches),
                    max_tokens=int(cfg.deep_max_tokens),
                    system=system,
                    user=user,
                ),
                timeout,
            )
        except asyncio.TimeoutError:
            logger.info("event-loop 深く調べるのが %.0f 秒で終わらなかったので打ち切った", timeout)
            return f"「{query}」は {timeout:.0f} 秒のうちに調べきれなかった", True
        finally:
            with contextlib.suppress(Exception):
                await client.close()
        if answer.failed:
            return f"「{query}」は深く調べられなかった（{answer.why}）", True
        return answer.text, False

    async def _run_lookup_body(
        self,
        action: str,
        tool_input: dict,
        query: str,
        intent_id: str | None,
        index: int = 0,
        *,
        people: "list[str] | None" = None,
    ) -> None:
        """`recall` は同期で結果が返る。deferred は投げるだけで、完了は自身が QC へ積む。

        `people` は思い出す道具が記憶を引く人で、投げた時点の求めで決めてある（`_recall_people`・端-b 段 1-ろ-3）。
        """
        if action in _DEVICE_CLOCK_ACTIONS and self._req_device():
            # 端末の求めのタイマーとアラームは端末の時計アプリへ（端-c c6a）。家の確認待ちは見ない（端末の確認は聞かない）
            self._device_clock(action, tool_input, query, intent_id, index)
            return
        if action in _DEVICE_DESTINATION_ACTIONS:
            self._device_destination(tool_input, query, intent_id, index)
            return
        if action in _DEVICE_MUSIC_ACTIONS and self._req_device():
            # 端末の求めの音楽は端末の Spotify で開く（端-c c6b 段 1）。家では鳴らさない
            await self._device_music(action, tool_input, query, intent_id, index)
            return
        # **確認待ちのあいだ、掛け直しは機械が落とす**（出-ag-ろ・2026-09-21）。
        # 言葉で頼んでも守られなかった——1 回の「3 分測って」で `set_timer` が 3 回投げられ、
        # 確認待ちを作り直したうえで「セットしました」と言った（実機 17:34・掛かっていない）。
        if self._home_only(action):
            # 主LLM が定義に無い名前で呼んでも、家で音が出る道具は端末の求めでは使わない（端-b 段 1-ろ-2）
            logger.info("event-loop 端末の求めなので %s は使わない", _action_family(action))
            self._triggers.put_nowait(
                Trigger(
                    kind="完了",
                    query=query,
                    result="この道具は家の音や家で聞いた確認を扱うので、端末からの頼みではまだ使えない",
                    intent_id=intent_id,
                    index=index,
                    failed=True,
                )
            )
            return
        if self._confirm_blocks(action):
            pc = self._paju().confirm()
            what = getattr(pc, "what", "") or "掛けること"
            self._triggers.put_nowait(
                Trigger(
                    kind="完了",
                    query=query,
                    result=f"いま「{what}」でいいか確かめている。先に答えてもらう",
                    intent_id=intent_id,
                    index=index,
                    failed=True,
                )
            )
            return
        if action == "deep_research":
            out, failed = await self._run_deep(
                query,
                request=str(tool_input.get("request") or ""),
                heard_at=str(tool_input.get("heard_at") or ""),
                found=tool_input.get(
                    "found"
                ),  # 預けて始めたときは、空でも前の求めの結果（いまの求めの器ではない）
            )
            self._triggers.put_nowait(
                Trigger(
                    kind="完了",
                    query=query,
                    result=out,
                    intent_id=intent_id,
                    index=index,
                    failed=failed,
                )
            )
            return
        if action in _WEATHER_ACTIONS:
            # 天気（知-bx）。2 つの予報元を読んでその場で返る。何を言うかは次の反復が決める。
            tool = getattr(self._agent, "_weather_tool", None)
            if tool is None:
                out, failed = "天気の道具が無い", True
            else:
                # 端末から話している人が家の外に居れば、その人がいま居る市区町村の天気（2026-12-13 本人「はい」）。
                # コードは道具の入力（`tool_input`）を通さない（入力はログに出る）
                here = self._device_place()
                out, ok = await tool.call(
                    # 場所を言って聞かれた（知-ce）。名前だけでも渡し、道具が聞き返す
                    *((tool_input,) if tool_input else ()),
                    **({"town": here.town} if here and here.town else {}),
                )
                failed = not ok
            self._triggers.put_nowait(
                Trigger(
                    kind="完了",
                    query=query,
                    result=out,
                    intent_id=intent_id,
                    index=index,
                    failed=failed,
                )
            )
            return
        if action in _NEWS_ACTIONS:
            # ニュースの見出し（知-ca）。トピックのページを読んでその場で返る。何を言うかは次の反復が決める。
            tool = getattr(self._agent, "_news_tool", None)
            if tool is None:
                out, failed = "ニュースの道具が無い", True
            else:
                out, ok = await tool.call(tool_input)
                failed = not ok
            self._triggers.put_nowait(
                Trigger(
                    kind="完了",
                    query=query,
                    result=out,
                    intent_id=intent_id,
                    index=index,
                    failed=failed,
                )
            )
            return
        if action in _FOOTBALL_ACTIONS:
            # サッカーの試合（知-by）。取り先を読んでその場で返る。何を言うかは次の反復が決める。
            tool = getattr(self._agent, "_football_tool", None)
            if tool is None:
                out, failed = "サッカーの道具が無い", True
            else:
                # 家族に頼まれて読んだときだけ、終わっていない試合を覚える（段 2）。自分から見たときは覚えない。
                out, ok = await tool.call(tool_input, watch=self._req.trigger_kind == "発話")
                failed = not ok
            self._triggers.put_nowait(
                Trigger(
                    kind="完了",
                    query=query,
                    result=out,
                    intent_id=intent_id,
                    index=index,
                    failed=failed,
                )
            )
            return
        if action in _CL_ACTIONS:
            # cl に頼む（環-bj）。頼んだ人は道具が話し手から入れる。答えが来なければ覚えて、あとで知らせる。
            tool = getattr(self._agent, "_cl_tool", None)
            if tool is None:
                out, failed = "cl に頼む道具が無い", True
            elif self._req.trigger_kind != "発話":
                # 家族が話しかけた回だけ。自分から話す回に、直前の話し手の名前で頼まない（cl は頼んだ人で書き込みを決める）。
                out, failed = "cl に頼めるのは、家族に頼まれた回だけ", True
            elif not self._one_speaker():
                # 子どもの頼みの途中で本人が話すと、本人の名前で頼んでしまう（出-eo 第 32 段）。
                logger.info("event-loop この求めで話した人が 1 人でないので、cl に頼まない")
                out, failed = (
                    "話した人が途中で変わったので、頼んだ人が自分で頼み直す必要がある",
                    True,
                )
            else:
                out, ok = await tool.call(tool_input)
                failed = not ok
            self._triggers.put_nowait(
                Trigger(
                    kind="完了",
                    query=query,
                    result=out,
                    intent_id=intent_id,
                    index=index,
                    failed=failed,
                )
            )
            return
        if action in ("see", "look"):
            # 飛行中の数は減らさない。`recall` と同じく取込が1件につき1つ減らす。
            out = await self._run_camera(action, tool_input)
            # 頼まれたのに、向けも撮れもしなかった（知-m）。失敗と伝えないと、書き手が「向いた」と言う。見回りは黙って次へ。
            failed = self._req.trigger_kind == "発話" and not any(w in out for w in _CAMERA_DID)
            self._triggers.put_nowait(
                Trigger(
                    kind="完了",
                    query=query,
                    result=out,
                    intent_id=intent_id,
                    index=index,
                    failed=failed,
                )
            )
            return
        if (
            action in _TIMER_ACTIONS
            or action in _ALARM_ACTIONS
            or action in _PRINT_ACTIONS
            or action in _STOPWATCH_ACTIONS
            or action in _CONFIRM_ACTIONS
        ):
            # 呼ぶ前の預かり。**新しい預かりが置かれたか**を、呼んだ後に見比べる。
            before_confirm = self._paju().confirm()
            # タイマー（知-n）／アラーム（知-q）／ストップウォッチ（知-u）の道具。その場で返る。落ちても求めは閉じる。
            if action in _STOPWATCH_ACTIONS:
                tool = getattr(self._agent, "_stopwatch_tool", None)
                if tool is None:
                    out, failed = "ストップウォッチの道具が無い", True
                else:
                    out, ok = await tool.call(action, tool_input, now=self._req.began_at)
                    failed = not ok
            elif action in _CONFIRM_ACTIONS:
                # 確認待ちへの答え（出-y）。預かった入力で機械が掛ける／捨てる。起点は「いい」と言った瞬間。
                out, ok = await self._agent.resolve_confirm(
                    action == "confirm", now=self._req.began_at
                )
                failed = not ok
            elif action in _ALARM_ACTIONS:
                tool = getattr(self._agent, "_alarm_tool", None)
                if tool is None:
                    out, failed = "アラームの道具が無い", True
                else:
                    out, ok = await tool.call(action, tool_input)
                    failed = not ok
            elif action in _PRINT_ACTIONS:
                tool = getattr(self._agent, "_print_tool", None)
                if tool is None:
                    out, failed = "印刷の道具が無い", True
                else:
                    out, ok = await tool.call(action, tool_input)
                    failed = not ok
            else:
                tool = getattr(self._agent, "_timer_tool", None)
                if tool is None:
                    out, failed = "タイマーの道具が無い", True
                else:
                    # 起点は**人が言った瞬間**（調停や主LLM を通る 3 秒は数えない）。
                    out, ok = await tool.call(action, tool_input, now=self._req.began_at)
                    failed = not ok
            # 道具が確認待ちを置いたら、**その場で問いを出す**（出-ag-ろ・2026-09-21）。
            # LLM に任せると、掛けていないのに「掛けた」と言う（実機 17:34）。
            await self._ask_confirm_if_fresh(before_confirm)
            self._triggers.put_nowait(
                Trigger(
                    kind="完了",
                    query=query,
                    result=str(out),
                    intent_id=intent_id,
                    index=index,
                    failed=failed,
                )
            )
            return
        if action in _MCP_LOOKUPS or _personal_action(action):
            # MCP の同期の道具。結果はその場で返るので、完了として積む（`recall` と同じ）。
            # `vault`・`journal` は話者の英字で道具名が決まる（知-g-い・知-az）。主LLM が道具名で呼んだときも、投げるいま
            # 話者ゲートを通った名前に引き直す（考えているあいだに話している人が変わりうる・出-eo 第 32 段）。
            personal = _personal_action(action) or action
            tool_name = (
                self._personal_tool_name(personal)
                if personal in _PERSONAL_PREFIXES.values()
                else _MCP_LOOKUPS[action][0]
            )
            if _personal_action(action) and tool_name != action:
                tool_name = ""  # 頼まれたのは別の人の記録。いま話している人の記録で代えない
            failed = False
            try:
                if tool_name:
                    out, ok = await self._dif.call_tool(tool_name, tool_input)
                elif not self._ACTIONS[personal](self):
                    out, ok = "記録の道具が繋がっていない", False
                else:
                    # 道具の故障ではないので、失敗にしない（失敗にすると、この求めのあいだ本人が話し直しても使えない）。
                    logger.info("event-loop %s は、この求めでは開けない", _action_family(action))
                    out, ok = NOT_OPENED, True
                if not ok:
                    # 生の文（`TypeError …`）は対処できる情報ではない。ログにだけ残し、
                    # 人へは「道具が使えなかった」だけを運ぶ（出-o）。
                    logger.warning(
                        "event-loop %s が使えなかった：%s", _action_family(action), chars(out)
                    )
                    out, failed = f"「{query}」は道具が使えず失敗した", True
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                logger.exception("event-loop %s の実行に失敗: %s", _action_family(action), e)
                out, failed = f"「{query}」は道具が使えず失敗した", True
            self._triggers.put_nowait(
                Trigger(
                    kind="完了",
                    query=query,
                    result=str(out),
                    intent_id=intent_id,
                    index=index,
                    failed=failed,
                )
            )
            return
        if action in _MUSIC_ACTIONS:
            tool = getattr(self._agent, "_music_tool", None)
            if tool is None:
                out, failed = "音楽の道具が無い", True
            else:
                out, ok = await tool.call(action, tool_input)
                failed = not ok
            self._triggers.put_nowait(
                Trigger(
                    kind="完了",
                    query=query,
                    result=str(out),
                    intent_id=intent_id,
                    index=index,
                    failed=failed,
                )
            )
            return
        if action in _WIDEN_ACTIONS:
            out = await self._run_widen(action, tool_input)
            self._triggers.put_nowait(
                Trigger(kind="完了", query=query, result=out, intent_id=intent_id, index=index)
            )
            return
        # 聞き直されたときは前の答えに納得していないので、記憶の答えで済まさない（2026-12-21）。
        if (
            action == "search_deferred"
            and self._req.trigger_kind == "発話"
            and not self._req.re_asked
        ):
            # 聞かれたことを調べる前に、記憶の答えを探す（2026-11-23・本人の決め方：過去の結果は使い、未来は半分で調べ直す）。
            known = await finals.recent_answer(
                self._agent,
                question=self._req.request_text or self._req.utterance or "",
                query=query,
                recalled=self._req.recalled,
                speaker=self._req.asker,
                latest=self._window_lines(),
            )
            if known is not None:
                # 調べていないので、検索の回数（1 つの求めで 2 回まで）にも「調べた求め」にも数えない。
                seen = self._ledger.get(intent_id) if intent_id else self._lookup_of(query)
                if seen is not None:
                    seen.action = "recall"
                self._triggers.put_nowait(
                    Trigger(
                        kind="完了",
                        query=query,
                        result=f"{finals.REUSED_MARK}前に調べて答えた記録：{known}",
                        intent_id=intent_id,
                        index=index,
                    )
                )
                return
        if action != "recall":
            try:
                # 投げっぱなしの道具には意図の uuid を渡し、完了と一緒に返してもらう（出-cc）。
                carried = {**tool_input, "_intent_id": intent_id} if intent_id else tool_input
                text, dispatched = await self._dif.lookup(action, carried)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                logger.exception("event-loop %s の実行に失敗: %s", action, e)
                self._triggers.put_nowait(
                    Trigger(
                        kind="完了",
                        query=query,
                        result=f"「{query}」は道具が使えず失敗した",
                        intent_id=intent_id,
                        index=index,
                        failed=True,
                    )
                )
                return
            if not dispatched:
                # 投げられなかった（クエリが空・同時実行の上限・同じ意図が進行中）。背景
                # タスクが無いので完了も時間切れも来ない。ここで閉じないと飛行中の数が
                # 戻らず、駆動体が完了キューだけを待ち続けて何も処理しなくなる。
                logger.info("event-loop %s は投げられなかった：%s", action, chars(text))
                self._triggers.put_nowait(
                    Trigger(kind="完了", query=query, result=text, intent_id=intent_id, index=index)
                )
                return
            # 投げられた。**ここで飛行中の数を減らさない。** 減らすと、結果が返る前に
            # 「調査中ではない」ことになり、情動や機器で別の反復が起きて同じ調べものを
            # 投げ直す（実機で1つの求めに検索が4本走り、つなぎを4回喋った）。減らすのは
            # 完了の取込1点に揃える。
            return
        # 自分が出した検索が、いま書いた版そのもの（語を丸ごと含む）を拾わないよう、版が書き終わるのを待って、
        # いまの版で除く（出-bz-ろ）。版は列に並んで書くので、待たないと検索が走る時点で版の id が決まっていない。
        tail = self.__dict__.get("_version_tail")
        owner = self.__dict__.get("_version_tail_owner")
        # この想起を始めた求め。待つあいだに求めが変わっても、始めた求めと比べる（見直しの指摘）
        mine = (self._req.request_id, self.__dict__.get("_request_generation", 0))
        written: "str | None" = None
        if tail is not None:
            with contextlib.suppress(Exception):
                written = await asyncio.shield(tail)
        # 前の求めのために並べた版は除かない（この想起の求めにとっては、ふつうの記憶である・見直しの指摘）
        if owner != mine:
            written = None
        # いまの生きている版と、調べ始めの版の両方を除く。片方だけだと、生きている版が別にあるとき、語を丸ごと含む
        # 調べ始めの版を拾った（出-es 第 13 段）。調べ始めの版は、待った版の列の結果（`written`）からも取る。印
        # （`_recall_exclude_id`）を置く仕事は同じ版を待っていて、この想起より後に再開しうる（見直しの指摘）。
        exclude = list(
            dict.fromkeys(
                x for x in (self._req.live_version_id, self._recall_exclude_id, written) if x
            )
        )
        try:
            out, _ = await self._agent._memory_tool.call(
                "recall",
                tool_input,
                exclude_ids=exclude or None,
                people=people,
            )
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            logger.exception("event-loop recall の実行に失敗: %s", e)
            out = f"（recall を実行できなかった：{e}）"
        self._triggers.put_nowait(
            Trigger(kind="完了", query=query, result=str(out), intent_id=intent_id, index=index)
        )
        logger.debug(
            "event-loop RH 完了をQCへ（id=%s qsize=%d 意図=%.8s）",
            id(self),
            self._triggers.qsize(),
            intent_id or "-",
        )

    async def _run_widen(self, action: str, tool_input: dict) -> str:
        """思い出し方を変えて引き直す（出-ah・2026-09-21）。

        **引くのは既存の口**（`workspace.recall`／`Workspace.recent_text`）で、新しい引き方は
        作らない。動かすのは軸だけ——面・件数と重み・時期と幅・直近の窓。**効き目はこの 1 回だけ**
        で、求めには何も残さない（次の反復の W は元の条件で組む）。上限を超えた指定は丸める。
        """
        from ..config import MemoryConfig
        from ..core import recall_options as ro

        if action == "recall_tree":
            return widen.recall_tree(self._agent, tool_input)
        if action == "recall_thread":
            return widen.recall_thread(self._agent, tool_input)
        agent = self._agent
        cfg = MemoryConfig()
        query = str(tool_input.get("query") or self._req.cue or "")
        viewpoint = self._recall_faces()
        head = ""  # 何を広げたか。**返りだけを見て分かるようにする**（出-ah）
        weights = cfg.recall_weights(self._req.trigger_kind)
        k = cfg.recall_k
        time_ref: "float | None" = None
        span: "float | None" = None

        if action == "recall_as":
            name = str(tool_input.get("person") or "").strip()
            pid = agent._pmm.find_person_id_by_name(name) if name else None
            if pid is None:
                return f"「{name}」は家族に見つからないので、その人の面では思い出せない"
            viewpoint = pid
            head = f"（{agent._pmm.get_person_name(pid) or name}の面で思い出した）\n"
        elif action == "recall_deeper":
            k = ro.clamp_k(tool_input.get("n"))
            way = str(tool_input.get("way") or "").strip()
            weights = ro.weights_for(way, weights)
            head = f"（{k} 件まで" + (f"・{way}" if way in ro.WAYS else "") + "思い出した）\n"
        elif action == "recall_when":
            got = ro.parse_when(str(tool_input.get("date") or ""), tool_input.get("span_days"))
            if got is None:
                return "日付が読めない（2026-08-15 の形で渡す）"
            time_ref, span = got
            head = f"（{str(tool_input.get('date')).strip()} のころ・前後 {int(span)} 日で思い出した）\n"
        else:  # recall_recent——直近のやりとりを広げて読み直す
            minutes, turns = ro.clamp_recent(tool_input.get("minutes"), tool_input.get("turns"))
            ws = await workspace.recall(
                agent._oif,
                query,
                viewpoint=viewpoint,
                weights=weights,
                req=self._req,
            )
            ws.max_age_sec = minutes * 60
            body = ws.recent_text(turns)
            head = f"（直近 {minutes} 分・{turns} 往復まで広げた）\n"
            return head + (body or "そのあいだには、まだ何も無い")

        ws = await workspace.recall(
            agent._oif,
            query,
            viewpoint=viewpoint,
            weights=weights,
            req=self._req,
            time_ref=time_ref,
            time_span_days=span,
        )
        # 母数を添える（出-ah）。取りこぼしがあるかどうかを、返りだけで判断できるようにする。
        tail = f"\n（候補 {cfg.recall_primary_n} 件から {min(k, len(ws.memories))} 件・載せられるのは {k} 件まで）"
        body = _widen_lines(ws, k, clock.now_utc())
        return f"{head}{body}{tail}"

    async def _run_camera(self, action: str, tool_input: dict) -> str:
        """目と首を動かし、**見えたものを言葉にして**返す。

        `see` が返すテキストは「撮って保存した」と言うだけで、何が写っているかは画像の
        ほうにある。完了キューはテキストしか運ばないので、`知覚在席` §3-2 が定める
        意味づけ（I 側・必要時・VLM）を通す。`look` も向いた先を撮って帰るので同じ経路（2026-09-16）。

        カメラも VLM も落ちる前提の機器なので、例外はここで畳む。見た事実まで失うと
        求めが閉じないまま残る。
        """
        direction = str(tool_input.get("direction", "") or "") if action == "look" else ""
        if direction in ("右", "左"):
            # 見回りと「テレビの右」は、知っている場所へ向く。ほかは決まった角度だけ回る（知-m・2027-01-02 本人）。
            # 調停が選んだ look も主LLM が選んだ look もここを通る。
            poses = getattr(self._agent, "_poses", None) or []
            # 「はい」で調べ直す求めの言葉は、元の問い（`request_text`）にある。
            asked = (self._req.request_text or "", self._req.utterance or "")
            words = [*asked, *(t for _, t in self._req.added)]
            said = next((w for w in reversed(words) if direction in w), "")  # 言い足しが新しい
            if self._req.trigger_kind == "情動" or beside_a_place(poses, said, direction):
                tool_input = {**tool_input, "to_place": True}
        try:
            text, image_b64 = await self._dif.perceive(action, tool_input)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            logger.exception("event-loop %s の実行に失敗: %s", action, e)
            return "カメラが使えなかった"
        # 「右向いて」だけの頼みは、向いたことをすぐ返す（知-m）。
        turn_only = (
            action == "look"
            and self._req.see_by == "調停"
            and not self._req.added
            and only_turn(getattr(self._agent, "_poses", None) or [], self._req.utterance or "")
        )
        if action not in _CAMERA_ACTIONS or not image_b64:
            turned = any(w in str(text) for w in (TURNED, ALREADY_TURNED))
            return f"{text}{TURN_ONLY}" if turn_only and turned else str(text)
        # 写真の場所は撮った直後に、待ちを挟まずに読む。調べものは並んで走るので、下の定点の名前を
        # 待つあいだに次の `see`・`look` が撮ると、場所が次の写真に書き換わる（出-es 第 6 段）。
        image_path = getattr(self._dif.camera(), "last_capture_path", None)
        # どの定点を見たかを記録に残す。`ユースケース③` の「見た定点の印」で、これが
        # 根づきで薄れ、W 構築で薄れた順に上がることで巡回が創発する。
        where = await self._current_pose_name()
        # 決まった角度だけ回った先には名前が無いので、向きの言葉を残す（知-m・2027-01-02）。
        # 向きの欄には定点の名前も来るので（知-aw）、着いていない場所の名前は残さない。
        side = f"{direction}のほう" if direction in DIRECTIONS else ""
        prefix = f"{where or side}を見た。" if where or side else ""
        # **VLM を待たない。** 意味づけ（Gemini へ画像を送る）は実測 2.3 秒で、`see` の帰りの
        # ほぼ全部だった。まずローカルの人検出（YOLO・COCO 80 種・数十ミリ秒）で即席の印を
        # 書いて完了を積み、主LLM は画像そのものを見て話す（`_seen_image`）。VLM は背景で
        # 投げ、返ったら印を差し替える（`_refine_seen_mark`）——記憶の文はそちらの細かさで残る。
        if self._req.see_by == "調停" and not turn_only:  # 向くだけなら、下の裏で読む道
            return await self._read_photo_into_state(
                str(text), image_b64=image_b64, image_path=image_path, prefix=prefix
            )
        labels = await self._quick_labels(image_path)
        logger.info(
            "event-loop %s見えたもの（即席）%d 件：%.60s",
            f"{where}で" if where else "",
            len(labels),
            "、".join(labels),
        )
        # 印は**見たことだけ**にする。`see` が返す "You see the current view
        # (saved to …)" は撮ったことを LLM へ伝える文で、見た内容ではない。想起は
        # 印の文でベクトルを作るので、毎回同じ英語の定型句とファイルパスが入ると
        # ノイズになる（実機で観測）。
        mark = f"{prefix}見えたもの：{'、'.join(labels)}" if labels else (prefix or "見た。")
        # **書くのはここである。** 実際にカメラを回した経路だけを通る。取込の側で
        # `action == "see"` を見て書くと、重複抑止で弾かれた完了（「すでに調べた。結果は
        # W にある」）まで印になり、見ていないのに見た印が立つ（実機で観測）。
        obs_id = await self._write_seen_mark(mark, image_path=image_path)
        if obs_id:
            task = asyncio.create_task(
                self._refine_seen_mark(
                    obs_id,
                    text=str(text),
                    image_b64=image_b64,
                    image_path=image_path,
                    prefix=prefix,
                    gen=self._request_generation,
                    people_too=turn_only,
                )
            )
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)
        if turn_only:
            return f"{text}{TURN_ONLY}"
        return f"{prefix}{text} 見えたもの：" + "、".join(labels)

    async def _read_photo_into_state(
        self, text: str, *, image_b64: str, image_path: str | None, prefix: str
    ) -> str:
        """調停が見ると決めた帰り：写真を読むのを**待ち**、結果をシステムの状態として残す（出-au 段 5-7a）。

        Jev は写真を見られないので、調停に写真を渡す形（v0.46）はやめた。見えたものは O の記録と完了の文に（W に載る）、
        写っている人の見立ては顔ぶれに（話者は付けない・知-ai）。読めなければ即席のラベル（YOLO）で書く。
        """
        agent = self._agent
        labels, people = await read_photo(
            image_b64, agent._scene_backend, family_md=_family_and_people(agent)
        )
        if not labels:
            labels = await self._quick_labels(image_path)
        who = "、".join((p["name"] or "誰か") + f"（{p['confidence']:.1f}）" for p in people)
        logger.info("event-loop 写真を読んだ：もの %d 件・人 %d 人", len(labels), len(people))
        mark = f"{prefix}見えたもの：{'、'.join(labels)}" + (
            f"。写っている人：{who}" if who else ""
        )
        await self._write_seen_mark(mark, image_path=image_path)
        if people:
            await self._apply_seen_people(people)
        return f"{prefix}{text} {mark[len(prefix) :]}"

    async def _quick_labels(self, image_path: str | None) -> list[str]:
        """即席の意味づけ（ローカルの人検出モデルで、写っているものの名前）。無ければ空。"""
        detector = getattr(self._agent, "_person_detector", None)
        if detector is None or not image_path:
            return []
        try:
            return list(await detector.labels(image_path))
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            logger.exception("event-loop 即席の意味づけに失敗: %s", e)
            return []

    async def _current_pose_name(self) -> str:
        """いま向いている定点の名前。どの定点でもない（移動中）なら空。

        どの定点でもない向きの映像に定点名を付けると、その定点の記録が別の場所の景色で
        汚れる（`知覚在席` §3-3 の振動中ゲートと同じ理由）。
        """
        agent = self._agent
        try:
            camera = self._dif.camera()
            if camera is None:
                return ""
            poses = await agent.poses()
            if not poses:
                return ""
            position = await camera.position()
            if position is None:
                return ""
            pose = nearest_pose(poses, position[0], position[1], agent.config.camera.pose_tolerance)
            return pose.name if pose else ""
        except Exception:  # noqa: BLE001
            logger.debug("いまどの定点を向いているか分からなかった")
            return ""

    async def _intake(self) -> "tuple[int, Decision | None]":
        """取込：駆動体が受けた完了（と QC の残り）を O に書き、open 意図を解決する。

        返りは (取り込んだ件数, 主LLM の決定 or None)。**決定があれば「出す反復」になる**
        （環-h・段は）。決定も器へ入れて飛行中から外すが、**版には中身を載せない**——
        `see` と同じで、中身は `_finish` の「自分が答えた」が持つ。
        """
        # `_drained_completions` は作り直さず中身だけ移す。駆動体は `self._drained_completions.append(await get())` の
        # append を await の前に束縛するので、ここで差し替えると駆動体が捨てられた古い
        # リストへ積み、完了が黙って失われる（実機で観測）。
        # **列には触らない。** 列から取り出す口は `_take_trigger` だけ（2026-09-16）。以前は
        # 3 本のキューだったころの「QC を drain」がそのまま残り、列にいた会話入力を完了として
        # 取ってしまった（Future は誰にも解決されず、GUI が 88 秒待った）。
        await self._to_state("recall_began")  # 頭は考えている/思い出している（環-aw 決定チ）
        items = list(self._drained_completions)
        self._drained_completions.clear()
        logger.debug(
            "event-loop 取込（id=%s items=%d inflight=%d qsize=%d）",
            id(self),
            len(items),
            self._in_flight_count,
            self._triggers.qsize(),
        )

        decided: "Decision | None" = None
        taken = 0
        for c in items:
            if c.kind in _NEW_REQUEST_KINDS:
                # 起きないはずのこと（列の口は 1 つ）。静かに戻さず、大きく失敗させる——
                # 待ち手が居れば例外を返して解放し、無ければ捨てる（次の出入り・発火で再び来る）。
                logger.error("event-loop 取込に %s が紛れた（query=%s）", c.kind, chars(c.query))
                if c.future is not None and not c.future.done():
                    c.future.set_exception(RuntimeError(f"取込に{c.kind}が紛れた"))
                continue
            # 届いた結果を器へ入れる。**これで飛行中でなくなる**（数は導出）。
            query, result_text = c.query, c.result
            lk = self._lookup_for(c)
            if lk is None:
                # 対応する開いた意図が無い完了（打ち切り後・閉じた後に遅れて届いた等）。駆動体が先に捨てるので
                # ここへは来ないはずだが、来ても数えずに捨てる（出-cc：数えると反復が回り、閉じた求めで話した）。
                logger.warning(
                    "event-loop 取込：対応する意図が無い完了を捨てる（query=%s）", chars(query)
                )
                self._ledger.late(c.intent_id)
                continue
            if c.kind == "決定":
                # 器を確かめてから拾う。先に拾うと、閉じた求めの返りが次の求めの言葉と同時に届いたとき、次の求めを
                # 考えずに前の答えを言った（出-eo 第 31 段）。
                decided = c.decision
                # 版には返りの中身を載せない（`see` と同じ）。求めの状態としては
                # 「何番が返ったか」だけあればよい。
                result_text = "（返りを実行した）"
            taken += 1
            action = lk.action
            if action in _CAMERA_ACTIONS:
                self._see_returned = True  # `look` も向いた先を撮って帰る（`see` と同じ扱い）
                # 版には結果を載せない。見たことは `_run_camera` が鎖の外へ独立した
                # 記録として書いており（会話の「自分が答えた」と同じ位置）、版にも
                # 載せると同じ出来事が2件になって、想起でどちらも上がり W の枠を食う。
                # 求めの状態としては「何番が届いたか」だけあればよい。
                # **W のどこにあるかを言う。**「観察に記録した」だと、主LLM は別の場所を
                # 見ろと読み、W の最下位にある `見えたもの` より重く見て `see` を繰り返した
                # （2026-09-12 実機・5回）。
                # 見出しは観察の見出しと同じ関数で作る（記-x・文字を直書きすると、無い行を探させる）。
                from ..tools.memory import subject_line

                seen = subject_line("観察", self._me())
                if self._req.trigger_kind != "発話" or "見えたもの" in (result_text or ""):
                    _, at_end, rest = (result_text or "").partition(AT_END)
                    result_text = f"（見えたものは、作業状態の『{seen}』の行にある）"
                    if at_end:  # 端まで回ったことは、見えたものの行に無いので残す（知-m）
                        result_text = f"{AT_END}{rest.split('。')[0]}。{result_text}"
                # 頼まれて向けない・撮れないなら、返りの文のまま伝える（知-m）。言い足しがあれば、向くだけの頼みではない。
                elif self._req.added:
                    result_text = (result_text or "").replace(TURN_ONLY, "")
            if lk is not None:
                lk.result = result_text
                lk.failed = bool(getattr(c, "failed", False))
                if (
                    self._req.trigger_kind == "発話"
                    and not lk.failed
                    and _action_family(action) in _LOOKUP_ACTIONS
                    and action not in _CAMERA_ACTIONS
                    # 直近を広げる道具の返りは窓の会話そのもので、書けば重なる（出-el）。ほかの思い出し直しは `recall` と同じく書く。
                    and action != "recall_recent"
                    # 投げなかった器は、調べていないので窓の会話に「調べた」と書かない（出-dh・出-eo 第 32 段）。
                    and not not_run(result_text)
                ):
                    # 調べた結果は、窓の会話に短い 1 行で足す（環-ar 段 A・全文は W の作業状態）。
                    # 窓の会話の行は窓の最終版として O に書かれるので、記憶の道具が付けた距離を外す（出-ds）。
                    self._talk_line(
                        self._me(), _talk_result(query, workspace.strip_ago(result_text))
                    )
                sent = not not_run(c.result) and finals.REUSED_MARK not in (c.result or "")
                self._ledger.close(
                    lk.intent_id,
                    state=_intents.RETURNED if sent else _intents.NOT_SENT,
                    failed=lk.failed,
                    result=c.result,
                )
                if lk.index not in self._req.just_returned:
                    self._req.just_returned.append(lk.index)  # W の最上部に載せる（出-x）
                if lk.failed:
                    # その求めのあいだ、この道具を候補から外す（構造で呼び直しを起こさない）。
                    self._req.failed_actions.add(_action_family(lk.action))
                elif (
                    _action_family(lk.action) == "search_deferred"
                    and _searches(self._req, arrived=True) >= SEARCH_LIMIT
                ):
                    # 調べものは合わせて 2 回まで。3 回目は言葉でなく機械が止める（出-dg ろ）。
                    self._req.spent_actions.add("search_deferred")
        if taken:
            # 求めの新しい版を書き、直前の版を畳む（1本の鎖）。主LLM の答えだけなら、書き終わりを待つものが無いので
            # 裏で書く（答えの声を待たせない・出-bz-ろ）。調べものの結果は直後の想起で使うので待つ（本人）。
            if all(c.kind == "決定" for c in items):
                self._write_version_later()
            else:
                await self._write_version()
        return taken, decided

    # この反復で使える動作の表。値＝その動作のツール定義を取り出す関数で、引数はループ。
    # 身体を1つ繋ぐたびにここへ1行足すだけで済むようにしてある（see・look・net など）。
    # **口が持っている機器の定義は口が答える**（`_dif`）。まだ口を通していないものだけが
    # `ip._agent` を見る（カメラは 段3・記憶は OIF の担当）。
    _ACTIONS: dict = {
        "say": lambda ip: ip._dif.speak_defs(),
        "recall": lambda ip: [
            d for d in ip._agent._memory_tool.get_tool_definitions() if d.get("name") == "recall"
        ],
        # 思い出し方を変えて引き直す（出-ah）。説明文に**使いどころ**を書く——道具があっても、
        # いつ使うかが伝わらなければ使われない。
        "recall_as": lambda ip: [_widen_def("recall_as")],
        "recall_deeper": lambda ip: [_widen_def("recall_deeper")],
        "recall_when": lambda ip: [_widen_def("recall_when")],
        "recall_recent": lambda ip: [_widen_def("recall_recent")],
        "recall_tree": lambda ip: [_widen_def("recall_tree")],
        "recall_thread": lambda ip: [_widen_def("recall_thread")],
        # net（投げっぱなしの外部呼び出し）。結果は完了キュー経由で後の反復に届く。
        "search_deferred": lambda ip: ip._dif.lookup_defs("search_deferred"),
        "fetch_deferred": lambda ip: ip._dif.lookup_defs("fetch_deferred"),
        # 身体。カメラが無ければ空を返し、繋がっていない身体は渡さない。
        "see": lambda ip: _camera_tool_def(ip._dif.camera(), "see"),
        "look": lambda ip: _camera_tool_def(ip._dif.camera(), "look"),
        # 家の決まり（`obsidian-memo`・家族ティア）。
        "house_rules": lambda ip: ip._dif.tool_defs("get_house_rules"),
        # 家族の予定（`family-calendar`・知-j）。家族ティアなのでゲート無し。
        "family_schedule": lambda ip: ip._dif.tool_defs("get_family_schedule"),
        # Notion の目次と日次記録（`notion-memo`・知-k）。中身は基本すべて家族ティア。
        "notion_search": lambda ip: ip._dif.tool_defs("search_notion"),
        # 日次記録は 1 人の記録（2026-10-11・知-az）。持ち主があれば `get_journal_<latin>` なので頭で引き、
        # 話者ゲートが本人以外を落とす。持ち主の設定が無い `get_journal` は家族の誰とでも通る。
        "journal": lambda ip: ip._dif.tool_defs_with_prefix("get_journal"),
        # 個人ティアの記録（知-g-い）。`ask_vault_*` を全部出し、話者ゲート（`_gated`）が本人以外を落とす。
        "vault": lambda ip: ip._dif.tool_defs_with_prefix("ask_vault_"),
        # タイマー（知-n）。器（`agent._timer_tool`）が無ければ渡さない。
        "set_timer": lambda ip: _timer_def(ip._agent, "set_timer"),
        "cancel_timer": lambda ip: _timer_def(ip._agent, "cancel_timer"),
        "pause_timer": lambda ip: _timer_def(ip._agent, "pause_timer"),
        "resume_timer": lambda ip: _timer_def(ip._agent, "resume_timer"),
        # アラーム（知-q）。器（`agent._alarm_tool`）が無ければ渡さない。
        "set_alarm": lambda ip: _alarm_def(ip._agent, "set_alarm"),
        "cancel_alarm": lambda ip: _alarm_def(ip._agent, "cancel_alarm"),
        # 行き先（課題9 §8.15）。車の中の端末の求めでだけ渡す。
        "set_destination": lambda ip: [DESTINATION_TOOL] if ip._in_car() else [],
        # 印刷（知-bo）。器（`agent._print_tool`）が無ければ渡さない。
        "print_document": lambda ip: _print_def(ip._agent),
        # 天気（知-bx）。器（`agent._weather_tool`）が無ければ渡さない。
        "get_weather": lambda ip: _weather_def(ip._agent),
        # サッカーの試合（知-by）。器が無い・見ているサッカーが無ければ渡さない。
        "get_football": lambda ip: _football_def(ip._agent),
        # ニュースの見出し（知-ca）。器が無ければ渡さない。
        "get_news": lambda ip: _news_def(ip._agent),
        # cl に頼む（環-bj）。器が無い・口の場所が無ければ渡さない。
        "ask_cl": lambda ip: _cl_def(ip._agent),
        # ストップウォッチ（知-u）。器（`agent._stopwatch_tool`）が無ければ渡さない。
        # 音楽（知-aa）。器が無ければ空（`spotifyd` が居ない機体では渡さない）。
        "play_music": lambda ip: _music_def(ip._agent, "play_music"),
        "stop_music": lambda ip: _music_def(ip._agent, "stop_music"),
        "next_track": lambda ip: _music_def(ip._agent, "next_track"),
        "music_volume": lambda ip: _music_def(ip._agent, "music_volume"),
        "music_suggestion_reply": lambda ip: _suggestion_reply_def(ip._agent),
        "start_stopwatch": lambda ip: _stopwatch_def(ip._agent, "start_stopwatch"),
        "stop_stopwatch": lambda ip: _stopwatch_def(ip._agent, "stop_stopwatch"),
        # 確認待ちへの答え（出-y）。預かりが生きているあいだだけ。
        "confirm": lambda ip: _confirm_defs(ip._agent, "confirm"),
        "decline": lambda ip: _confirm_defs(ip._agent, "decline"),
    }

    def _vault_tool_name(self) -> str:
        """話者の英字から `ask_vault_<latin>` を解く。本人の道具が無ければ空（呼べない）。"""
        return self._personal_tool_name("vault")

    def _personal_tool_name(self, action: str) -> str:
        """話者ゲートを通った道具の名前（`vault` → `ask_vault_<latin>`・`journal` → `get_journal_<latin>`）。

        本人の道具が無ければ空（呼べない）。
        """
        names = {str(d.get("name", "")) for d in self._gated(self._ACTIONS[action](self))}
        return next(iter(sorted(names)), "")

    def _gated(self, defs: list[dict]) -> list[dict]:
        """話者ゲート（知-f）。主LLM の道具と調停の候補は**同じ出口**を通る。

        本人の道具（vault・journal）を誰に開けるかは `_record_askers` が決める。
        """
        md = getattr(self._agent, "_family_md", "")
        members = parsing.parse_family_md(md if isinstance(md, str) else "")
        for speaker in self._record_askers():
            defs = gate_personal_tools(defs, speaker=speaker, members=members)
        return defs

    def _record_askers(self) -> tuple[str, ...]:
        """本人の道具の持ち主でなければならない人たち（全員が持ち主のときだけ開く）。空の名前なら誰の道具も開かない。

        端末の求めでは開けない（端末で押した話者は確かめていない・端-b 段 1-ろ-3・仮）。人に聞かれた求めでは、頼んだ人だけで
        決め、途中で加わった人は見ない（本人・2026-12-25）。黙っていたあいだに聞いた言葉をまとめて答える求めでは、その言葉を
        言った人も頼んだ人に数える（タイマーが鳴って始まった求めでも同じ）。誰にも聞かれていない求めでは、いま話している人で決める。
        """
        if self._req_device():
            return ("",)
        req = self.__dict__.get("_req")
        asked = getattr(req, "trigger_kind", "") == "発話"
        who = str(getattr(req, "asker", "") or "") if asked else self._current_speaker_name()
        return (who, *self._heard_while_silent_from())

    def _heard_while_silent_from(self) -> tuple[str, ...]:
        """黙っていたあいだの言葉を言った人たち（人の言葉でない知らせは数えない）。"""
        held = getattr(self.__dict__.get("_req"), "heard_while_silent", ())
        return tuple(h.who for h in held if h.kind == "会話入力")

    def _request_speakers(self) -> tuple[str, ...]:
        """この求めで話した人たち（いま話している人、聞いた人、途中で言い足した人、黙っていたあいだに話した人）。

        cl へ頼めるか（`_one_speaker`）と、誰の記憶を思い出すかに使う。端末の求めは、端末で押した人だけなので空の名前 1 つ。
        """
        if self._req_device():
            return ("",)
        now = self._current_speaker_name()
        heard = self._heard_while_silent_from()
        req = self.__dict__.get("_req")
        if getattr(req, "trigger_kind", "") != "発話":
            return (now, *heard)
        return (
            now,
            str(getattr(req, "asker", "") or ""),
            *getattr(req, "added_askers", ()),
            *heard,
        )

    def _one_speaker(self) -> bool:
        """この求めで話した人が 1 人だけか（名前と呼び方の違いは同じ人とみなす）。端末の求めは、別の名前を押して言い足した人が居なければ真。"""
        device = self._device_speaker()
        if device is not None:
            return not (self._req.added_askers - {device[1]})
        md = getattr(self._agent, "_family_md", "")
        same = {
            alias: m["name"]
            for m in parsing.parse_family_md(md if isinstance(md, str) else "")
            for alias in aliases_of(m)
        }
        return len({same.get(n, n) for n in self._request_speakers()}) == 1

    def _extra_actions(self, exclude: frozenset[str] = frozenset()) -> tuple[str, ...]:
        """調停に載せる同期の道具（MCP とタイマー）。繋がっているものだけ、かつこの求めで失敗していないもの。

        `exclude`＝この反復で返ってきた道具（`Workspace.returned_actions`・出-x）。返りが「確かめて」でも
        調停が同じ道具を選び直さないよう候補から外す（掛け直しは「いい」の側で機械が行う）。

        **タイマーが鳴った知らせの求めでは、掛ける・測り始めるを載せない**（2026-09-16 実機 17:00）。
        鳴った知らせに応えてタイマーを掛けることはなく、掛け直しは見出しが毎回違うので同語
        二度投げの守りも効かない（3 本掛け直して 3 回「かしこまりました」）。止めるのは残す。
        """
        timer_ringing = self._req.trigger_kind == "機器" and str(self._req.request_text).startswith(
            "[タイマー]"
        )
        return (
            tuple(
                a
                for a in (
                    "get_weather",  # 天気（知-bx）。器が無ければ `_ACTIONS` が空を返して載らない
                    "get_football",  # サッカーの試合（知-by）。見ているサッカーが無ければ載らない
                    "get_news",  # ニュースの見出し（知-ca）
                    *_CL_ACTIONS,  # cl に頼む（環-bj）。選ばれたら主LLM に考えさせる
                    "house_rules",
                    "family_schedule",
                    "notion_search",
                    "journal",
                    "vault",
                    *_TIMER_ACTIONS,
                    *_ALARM_ACTIONS,
                    *_DEVICE_DESTINATION_ACTIONS,
                    *_STOPWATCH_ACTIONS,
                    *_CONFIRM_ACTIONS,
                    # 音楽（知-ak 段 6）。すすめた曲への返事は、返事を待っているときだけ道具の定義が出る（出-ay 段 4-4f）。
                    *_MUSIC_ACTIONS,
                )
                if a not in self._req.failed_actions
                and a not in exclude
                and not self._home_only(a)
                and not (timer_ringing and a in ("set_timer", "start_stopwatch"))
                and self._gated(self._ACTIONS[a](self))
            )
            + self._deep_offer()
        )

    def _deep_offer(self) -> tuple[str, ...]:
        """調停に載せる「深く調べる」（出-dh）。使えて、この求めでまだ使っていないときだけ（1 つの求めで 1 回まで）。

        道具の定義の表（`_ACTIONS`）には入れない。主LLM の道具の並びには出さず、調停の候補にだけ出すため。
        """
        if not self._deep_available() or "deep_research" in self._req.spent_actions:
            return ()
        return ("deep_research",)

    async def _recall_at(self, decision, ws, *, cue, viewpoint, weights):
        """調停が時期を指していたら、その時期を基準に引き直す。指していなければそのまま。

        失敗は飲む（引き直せなくても、いまの基準で引いた W が手元にある）。移したことは
        ログに残す——後から「どの基準で引いた W か」を辿れないと、想起の順を再構成できない。
        """
        if not decision.time_ref:
            return ws
        moved = None
        with contextlib.suppress(Exception):
            moved = await workspace.recall(
                self._agent._oif,
                cue,
                viewpoint=viewpoint,
                weights=weights,
                req=self._req,
                time_ref=datetime.fromisoformat(decision.time_ref).timestamp(),
                time_span_days=decision.time_span_days or None,
            )
            logger.info(
                "event-loop 想起の基準を移す：%s（幅 %s 日）",
                decision.time_ref,
                decision.time_span_days or "既定",
            )
        if moved is None:
            return ws
        # 引き直した W も、同じ窓の会話を持つ（環-ar 段 D：主LLM へ渡す W と system が窓の会話を失わない）。
        try:
            moved.set_window(self._talk_of(self._req.window_session))
        except Exception:  # noqa: BLE001
            logger.warning("event-loop 引き直した W に窓の会話を入れられなかった", exc_info=True)
        return moved

    def _tone_note(self) -> str:
        """いまの相手向けの口調を 1 行で（出-ak・2026-09-23）。分からなければ空。

        **口調の正本は `ME.md`。** ここは「どちらの行を当てるか」だけを決め、行はそのまま
        渡す。写しを持つと、`ME.md` を書き換えても機械の行が古いまま残る。

        規則の側（`personality-from-me`）や顔ぶれの行だけでは効かなかった（実測 0/12）。
        `[返事]` の行に置き、W の過去の発話に相手を添え、顔ぶれに大人と書いて、揃って 11/12。
        """
        from ..core.tone import tone_line

        adult = self._speaker_adult()
        if adult is None:
            return ""  # 話者が分からない・関係が書かれていない人。決めつけない
        line = tone_line(str(getattr(self._agent, "_me_md", "") or ""), adult=adult)
        if not line:
            return ""
        who = "大人" if adult else "子ども"
        return f"いま向き合っている相手は{who}。{line}"

    def _speaker_adult(self) -> "bool | None":
        """いまの話者が大人か（`FAMILY.md` の関係から）。話者が分からない・関係が書かれていなければ None。"""
        from ..core.tone import is_adult

        agent = self._agent
        device = self._device_speaker()
        if device is not None:
            return (
                is_adult(device[1], str(getattr(agent, "_family_md", "") or ""))
                if device[1]
                else None
            )
        try:
            rows = agent._pmm.presence_status()
        except Exception:  # noqa: BLE001
            return None
        speaker = next((r for r in rows if r.get("is_speaker")), None)
        if not speaker:
            return None
        return is_adult(str(speaker.get("name") or ""), str(getattr(agent, "_family_md", "") or ""))

    def _missing_tools(self) -> "list[str]":
        """いま使えない道具の呼び名（出-al・2026-09-22）。

        能力の一覧が「道具の名前で有効になる」と書いているもののうち、いま取れないもの。
        **繋がっていない道具は候補から黙って消える**ので、ここで名前を残さないと、
        無いという事実がどこにも書かれない。数えられなければ空（黙る）。
        """
        from ..capability_state import live_tool_names, load_capabilities, missing_tools

        try:
            manifest = load_capabilities()
            if not manifest:
                import pathlib

                manifest = (
                    pathlib.Path(__file__).resolve().parents[3] / "capabilities.yaml"
                ).read_text(encoding="utf-8")
            live = set(live_tool_names(self._agent))
            return [name for _, name in missing_tools(manifest, live)]
        except Exception:  # noqa: BLE001
            logger.debug("使えない道具を数えられなかった（黙る）", exc_info=True)
            return []

    def _tools(
        self, *, actions: tuple[str, ...] = ("say", "recall"), cache_tools: bool = True
    ) -> list[dict]:
        """この反復で使える動作のツール定義を返す。

        表に無い名前は黙って落とす。まだ繋いでいない身体を渡そうとしても壊れないように
        しておく（段階3 の次で see・look・search_deferred を載せる）。

        **道具の定義もキャッシュに載せる**（出-i）。安定部だけ（3,342トークン）では
        Haiku 系の最小長 4,096 に届かず**1回も効かない**。道具（2,329トークン）を載せると
        跨いで**安定部ごと全部が乗り**、1000ターン1反復で 738円 → 366円 になる。

        印は**最後の1つ**に付ける。`cache_control` は「ここまで」を意味する境目なので、
        道具の並びの末尾に付ければ**道具全体とその前の安定部**が範囲に入る。複数付けると
        区切りが増え、書き込みが増える。

        `cache_tools=False` は、**安定部だけで効くモデル**のためにある（`sonnet-5` は
        最小長が低く、道具を載せると読み出し料が増えて 581円 → 635円 と高くなる）。
        """
        defs: list[dict] = []
        # この求めで道具が使えなかった動作（出-o）と、回数を使い切った動作（出-dg ろ）。求めの器が無い呼び方
        # （土台だけの試験）でも落ちないよう、無ければ空とみなす。
        req = getattr(self, "_req", None)
        blocked = set(getattr(req, "failed_actions", ())) | set(getattr(req, "spent_actions", ()))
        for name in actions:
            build = self._ACTIONS.get(name)
            if build is None:
                logger.debug("event-loop 未接続の動作を要求された（無視する）: %s", name)
                continue
            if name in blocked or self._home_only(name):
                # この求めで道具が使えなかった・使い切った動作は渡さない（出-o・呼び直しを構造で止める）。
                # 端末の求めには、家で音が出る道具と確認の答えを渡さない（端-b 段 1-ろ-2）。
                continue
            with contextlib.suppress(Exception):
                defs.extend(build(self))
        # 話者ゲート（知-f）。個人ティアの道具はその人のターン以外では存在しない。
        # `_ACTIONS` にどう足されても、ここを通る。
        defs = self._gated(defs)
        if cache_tools and defs:
            # **共有されている定義を書き換えない。** `get_tool_definitions()` は同じ辞書を
            # 返すことがあり、そこへ印を付けると次に取ったときも残る（`cache_tools=False`
            # が効かなくなる）。最後の1つだけを写して印を付ける。
            defs[-1] = {**defs[-1], "cache_control": {"type": "ephemeral"}}
        return defs

    async def _begin_request(self, *, kind: str, text: str, utterance: str = "") -> None:
        """求めを始める。**3つの入口（会話入力・情動・機器）はここを通る。**

        やることは同じである——求めをリセットし、来た事実を O へ書き、求めの id を置き、
        起点を控え、手がかりを置く。入口ごとに違うのは、起点の種別・文面・`utterance`
        の3つだけなので、それだけを受け取る（`モジュール分割設計` 環-e-に）。

        **鎖は進めない。** 求めの中は版チェーン（`_write_version` の `改訂`）が担い、
        求めをまたいで畳む理由はない（環-g・段に）。
        """
        self._req.utterance = utterance
        # 前の求めの調べ始めの版を想起から除いた印は持ち越さない（次の求めで前の版を思い出せなかった・出-es）。
        self._recall_exclude_id = None
        # この求めを起こした発話の声（知-ae）。名乗りが話者に付いたら、この声を貯める（段 5）。`_pending_heard` と
        # 同じく脇から受けて空にする（求めの始め方に渡すものは種別・文面・発話の 3 つだけ・環-e-に）。
        self._req.voice = getattr(self, "_pending_voice", None)
        self._pending_voice = None
        self._req.source = getattr(self, "_pending_source", "") if kind == "発話" else ""
        self._pending_source = ""
        self._req.named = bool(getattr(self, "_pending_named", False)) if kind == "発話" else False
        self._pending_named = False
        # 遅れた答えを伝える機器の求め（環-bz）は、宛先の端末と人を知らせが持つ。家の求めなら端末は空。
        notice: "Notice | None" = self.__dict__.pop("_pending_notice", None)
        self._req.notice = notice
        self._req.relay = relay = notice.relay if notice is not None else None
        self._req.device = (
            str(getattr(self, "_pending_device", ""))
            if kind == "発話"
            else (relay.device if relay is not None else "")
        )
        self._req.closed_told = False
        self._req.after_call = self._after_call() if kind == "発話" and not self._req.device else ""
        self._req.credit_told = False
        self._pending_device = ""
        # 端末の求めの話者は求めが持つ（家の顔ぶれにも明示の話者にも書かない・端-b 段 1-ろ-3・b3）。
        self._req.speaker = (
            None
            if not self._req.device
            else (relay.person or None, relay.who)
            if relay is not None
            else self._resolve_device_speaker(str(getattr(self, "_pending_speaker", "") or ""))
        )
        if self._req.speaker is not None and relay is None:
            self._note_device_person(self._req.device, self._req.speaker[0])
        self._pending_speaker = ""
        # 端末が添えた居場所も求めが持つ（ログにも DB にも書かない・家の求めでは空）
        self._req.place = getattr(self, "_pending_place", None) if self._req.device else None
        self._pending_place: "Where | None" = None
        # 言った人は、言葉が届いたときに 1 回だけ引く（出-ef・調べる間に別の家族が話しても変わらない）。待たせた言葉は、
        # 届いたときの話者を持っている（待つあいだに別の人が話すと、いまの話者は言った人ではない・出-eo 第 32 段）。
        heard_from = getattr(self, "_pending_asker", None)
        self._pending_asker: "str | None" = None
        self._req.asker = (
            ""
            if kind != "発話"
            else self._current_speaker_name()
            if heard_from is None
            else heard_from
        )
        self._req.added_askers = set()
        self._req.waited = getattr(self, "_pending_waited", "") if kind == "発話" else ""
        self._req.rang = bool(getattr(self, "_pending_rang", False)) if kind == "発話" else False
        self._pending_waited, self._pending_rang = "", False
        self._req.lifted = (
            bool(getattr(self, "_pending_lifted", False)) if kind == "発話" else False
        )
        self._pending_lifted = False
        self._req.cue_rang = False
        self._req.cue_played = self._req.hai = False
        self._req.skills = []  # 窓の外で選んだスキルは、その求めのあいだだけ（環-au）
        self._req.accepted_offer = ""  # 器は求めをまたいで使い回す（出-dj）
        self._req.re_asked = False
        self._req.look_again = False
        self._req.owed_text = self._req.owed_id = ""
        self._req.device_got = False
        self._req.re_asked_lookups = 0
        self._req.said_on_the_way = []  # 閉じる所に届かなかった求めのひとことを持ち越さない（環-bd 段 2）
        self._req.trigger_kind = kind
        # 人が言った瞬間（タイマーの起点・知-n）。寝ていて待つときも、待つ前に取る（「3 分後」を内省の長さだけ遅らせない）
        self._req.began_at = datetime.now(timezone.utc)
        self._req.said_at = self.__dict__.pop("_pending_said_at", 0.0) if kind == "発話" else 0.0
        # 頭は考えている、耳は聞かない（環-aw）。話しかけない発火は声にしないので、耳を閉じない（決定ザ・2026-11-15）。
        # 頭が寝ていれば、起きるまで待ってから開く（案 A′・2026-11-18 本人の決定）。種別が決まった直後に開くので、窓の番号と
        # 起点の書き込みは起きたあとに決まる。
        await self._open_request(
            "quiet_request_opened" if self._unheard_at_home() else "request_opened"
        )
        self._say_hai()
        # 窓の会話の番号は、人の言葉なら門が決めた番号（環-ar 段 B）。始めるまでに窓が切れても、窓で受けた言葉の求めにする。
        # 門を通らない求め（情動・機器）と、門が番号を付けていない言葉は、いま窓が開いているかで決める。
        wake = self._wake_window()
        session = getattr(self, "_pending_window_session", 0) if kind == "発話" else 0
        self._pending_window_session = 0
        # 窓が別の口のもの（端末の窓のあいだの、家の情動や機器の求め）なら、その窓の会話を読まない（端-b 段 1-ろ）。
        self._req.window_session = session or (
            wake.session
            if self._paju().window_owner_at(time.monotonic()) == self._req.device
            else 0
        )
        limit = 500 if relay is None else RELAY_MAX  # 遅れた答えは切らずに渡す
        self._req.request_text = text[:limit]
        self._req.live_version_id = None
        self._close_open_lookups(self._req.lookups, state=_intents.CLOSED)
        self._req.lookups.clear()
        self._req.iterations = 0
        self._req.iterations_capped = False
        self._req.added = []  # 言い足したことは求めごと（出-au 段 3）
        self._req.added_rang = set()
        self._req.seen_texts = {}  # 見たもの・止められた理由も求めごと（記-t の最終版の材料）
        self._req.block_reason = ""
        self._req.draft = ""
        # 明けた瞬間の求めにだけ載る（情-h）。`__new__` で組んだ装置（テスト）でも落ちないよう既定を持つ。
        self._req.heard_while_silent = getattr(self, "_pending_heard", [])
        self._pending_heard = []
        # 確認待ち（出-y）。この求めの W の最上部に載せる。預かりが無い・寿命切れなら空。
        self._req.confirm_frame = self._confirm_frame()
        await (
            self._owe_device_answer()
        )  # 記録を書く前に覚える（書くのは遅いことがあり、そのあいだに落ちると残らない）
        # **人の言葉は、その人がやったことである。** `actor` の面（`situated_memories`）は
        # 話者に立てる。想起は `_active_memory()`＝話者の面を引くので、`__self__` の面に
        # しか立てないと、**その人の面にはその人が言ったことが1件も無くなる**。
        #
        # 情動と機器はパジュ自身のことなので `__self__` でよい。3つの入口で違うのはここと、
        # 起点の種別・文面・`utterance` である。
        obs_id = await self._write_origin(kind, cl_requests.noted(text) if kind == "機器" else text)
        self._req.request_id = obs_id
        self._notify_request_state(True)
        # このターンを起こした記録を控え、前のターンとつなぐ。控えないと、問いだけが
        # やりとりの関係にも拡散想起の母集合にも入らない。
        self._note_origin(obs_id)
        self._req.cue = text[:limit]

    async def push_utterance(
        self,
        utterance: str,
        on_text=None,
        source: str = "keyboard",
        arrived: "float | None" = None,
        voice: Any = None,
        no_speech: "float | None" = None,
        logprob: "float | None" = None,
        device: str = "",
        speaker: str = "",
        place: "Where | None" = None,
    ) -> str:
        """人の言葉を待ち行列へ積み、**その反復の出力**を返す（環-f-い-2）。

        4つのきっかけ（会話入力・知覚イベント・情動発火・完了）が同じ列に並ぶ。積む口が
        `push_completion`・`push_affect`・`push_device` と揃い、**順序づけは
        `_take_trigger()` の1箇所**にある。

        **返すのは求めの終わりではなく、最初の反復の出力である。** 1反復＝1出力なので、
        ツールを投げた反復は発話を持たず空文字を返す。続きは、完了が列へ届いて駆動体が
        起こす次の反復が担う。呼び手（GUI・CUI）が待っているのもここまでで、これは
        `begin_request` だったころと同じ意味である。

        **門はここで、届いた時刻で判定する**（出-au 段 1-2・`設計方針_判定の段` §2.1）。声は門を通ってから、
        初めて何かを起こす。以前は門より前に打ち切りと時刻の印を付けていたので、窓の外で捨てる声（テレビ・
        家族の話）でも、調べもの・考えている途中の主LLM・情動やタイマーの求めが取り消され、「ひとりの回数」が
        0 に戻った。駆動体の中で判定すると、反復を回している間（調停は最大 5 秒）は判定も打ち切りも遅れる。

        **名前で呼ばれても打ち切らない**（環-aw 決定ホ・第 1 段 項目 9）。名前の無い入力は、飛行中の調べものがある間は
        待たせる（`_take_trigger`）。ただし話しかけない求め（seeking・safety の発火）は、門を通った言葉で駆動体が
        打ち切って答える（決定ジ）。

        `on_text` は出力先（駆動体が起こす反復も使う）。`source` は声（`voice`）かキーボード
        （`keyboard`）か端末（`device`）か（出-as 段 2）。`arrived` は届いた時刻（`time.monotonic()`・出-au 段 1-1）で、
        無ければいま。`device` は届いた端末の名前（家は空・端-b 段 1-ろ）。`speaker` は端末で押した話者の名前
        （端-b 段 1-ろ-3）で、その求めの話者になる（家の話者の状態には書かない）。`place` は端末が添えた居場所
        （一言と市区町村のコード・2026-12-13）で、その求めのあいだだけ話し手の欄と天気の道具に渡す。
        """
        agent = self._agent
        if (source == "device") != bool(device):
            # 出どころと口は対で決まる。食い違えば、どちらの決まりで受けるかが分からない（端-b 段 1-ろ）。
            logger.warning(
                "event-loop 端末の出どころと口の名前が食い違うので受けない（%s）", source
            )
            return ""
        self._on_text = on_text or self._on_text
        self._ensure_driver()
        # 名前が区切りの直後にあれば、そこから後ろだけを受ける（出-bh・10/11 08:18 に前の会話がくっついた呼びかけを捨てた）。
        from ..core.wake_window import from_name

        cut = from_name(utterance, list(getattr(agent.config, "agent_names", None) or []))
        if cut != utterance:
            logger.info("event-loop 名前より前を落とした（%d 字）", len(utterance) - len(cut))
            utterance = cut
        fut: "asyncio.Future[str]" = asyncio.get_running_loop().create_future()
        trigger = Trigger(
            kind="会話入力",
            query=utterance,
            future=fut,
            source=source,
            arrived=time.monotonic() if arrived is None else arrived,
            voice=voice,
            no_speech=no_speech,
            logprob=logprob,
            device=device,
            speaker=speaker if device else "",
            place=place if device else None,
        )
        if await self._swallow_if_unheard(trigger):
            if trigger.ear_dropped:
                return ""  # 耳で捨てた声は画面に知らせず、点数も測らない（いままでの声の門と同じ）
            # 点数を残し、はっきり分かる声なら話者を付け替える（知-as）。吹き出しの名前は知らせた時点の話者を読むので、
            # 門を通った声と同じく、先に話者を決めてから知らせる。
            await self._listen_swallowed_voice(voice, text=utterance)
            self._notify_heard(utterance, trigger.quiet_open, device=trigger.device)
            return ""  # 捨てた・黙っていて控えた。打ち切りも時刻の印も付けない
        shown = utterance
        if trigger.named or trigger.near_name:
            # 窓を開けた聞き違いの名前を直して先へ渡す（窓の中の 1 字違いも・出-db 段 D）。画面には聞こえたままの形に名前を添える（知-ap）。
            from ..core.wake_window import fix_name

            fixed, shown = fix_name(
                utterance, list(getattr(agent.config, "agent_names", None) or [])
            )
            if fixed != utterance:
                logger.info("event-loop 名前の聞き違いを直した：%s", shown[: shown.find("）") + 1])
                trigger.query = fixed
        # 門を通った声で、誰が話しているかを照らす（知-ae）。捨てた声は `_listen_swallowed_voice` が、はっきり分かるときだけ付け替える（知-as）。
        # 吹き出しの名前は知らせた時点の話者を読むので、先に声で話者を決める（10/13 18:56 にももこの名前で出て、返事はパパ宛てだった）。
        await self._match_voice(voice)
        if not device:
            trigger.asker = self._home_speaker_name()
        self._notify_heard(shown, True, device=trigger.device)
        # 届いたときのことを持たせる（環-aw 第 1 段 項目 9）。答えのあとまで待たせたら、それと鳴り終わった音を W に書く。
        trigger.rang = self._ringing()
        # 人が話しかけた時刻の印。**在席の証拠には使わない**（2026-09-17：マイクはテレビ・物音・
        # 聞き違いを拾う）。使い道は「ひとりの回数」のリセット（情-d・`step_drives`）と記録。
        agent._last_human_at = time.time()
        # 名前で呼ばれても、ここでは打ち切らない（環-aw 決定ホ・第 1 段 項目 9）。答えより前の考えているあいだの声は門が
        # 捨て、門を通った言葉（キーボード・鳴っている最中の声）は `_take_trigger` が待たせるか添える。答えのあとの
        # 書き留めのあいだに打ち切ると、版の保存を止めてしまう。
        self._triggers.put_nowait(trigger)
        return await fut

    def _drop_work(self) -> int:
        """動いている仕事（主LLM・調べもの）を止め、まだ取り込んでいない完了を捨てる。捨てた完了の数を返す。

        打ち切り（`_abort_lookups`）と時間切れの答え（`_answer_timed_out`）が使う。世代は進めない（呼び手が決める）。
        """
        for task in list(self._background_tasks):
            task.cancel()
        self._background_tasks.clear()
        drained = 0
        while not self._triggers.empty():
            item = self._triggers.get_nowait()
            # **捨てるのは完了だけ。** 情動と機器は別のきっかけで、言い直しで無かったことに
            # はならない（キューが3本だったころも、打ち切りは完了キューしか触らなかった）。
            if item.kind in _NEW_REQUEST_KINDS:
                self._held.append(item)
            else:
                drained += 1
        drained += len(self._drained_completions)
        self._drained_completions.clear()
        return drained

    async def _on_timed_out(self, trigger: "Trigger") -> None:
        """考えているが 3 分に届いた知らせを受ける（項目 8）。閉じた求めの知らせなら捨てる。"""
        if trigger.query != self._req.request_id:
            logger.debug("event-loop もう閉じた求めの時間切れなので捨てる")
            return
        logger.info("event-loop 考えているが上限に届いたので、時間切れの答えを言って閉じる")
        await self._answer_timed_out()

    def _timeout_drafts(self, partial: str) -> "list[str]":
        """時間切れの答えの下書き（決定ム）。長いと後ろが切れるので、答えに近いものから並べる。

        前の主LLM の返り（考え直しの下書き・まだ取り込んでいない返りの答え）→ 途中の文 → 見たもの → 調べものの結果
        （届いて取り込んだもの、まだ取り込んでいないもの）。

        - まだ取り込んでいない完了は、この求めの意図に当たるものだけを使う（打ち切った前の求めの遅れた完了を混ぜない）。
        - 返りの `say` が調べものと一緒なら、声にしない合いの手なので使わない。
        - 言い直しの返り（`retries` が 1 以上）は使わない。発話前の検査に止められた答えから出た返りで、まだ検査していない
          （同じ取り違えを含みうる・出-es 第 12 段）。止められた元の答えも、器に無いので使わない（2026-12-21）。
        - カメラの結果の行は作業状態の場所を指すだけなので、見えたものの文（`seen_texts`）を使う。
        - 使い切って投げなかった器の文は、調べた結果ではないので使わない。

        言い直しが飛んでいるあいだに 3 分に届くと、言い直す前の答えは止めた仕事の中にあり、ここでは拾えない。
        """
        req = self._req
        said: list[str] = []
        if req.draft:
            said.append(req.draft)
        results: list[str] = []
        for c in self._drained_completions:
            lk = self._lookup_for(c)
            if lk is None:
                continue
            if c.kind == "決定" and c.decision is not None:
                if c.decision.retries:
                    continue  # 言い直しの返りは、まだ検査していない（上の説明）
                calls = c.decision.result.tool_calls
                say = next((tc for tc in calls if tc.name == "say"), None)
                if any(_action_family(tc.name) in _LOOKUP_ACTIONS for tc in calls):
                    text = ""  # 調べものと一緒の say も地の文も声にならない合いの手（出-aq 段 7）
                else:
                    text = str(say.input.get("text", "")) if say else c.decision.result.text
                if text:
                    said.append(text)
            elif (
                c.result
                and not c.failed
                and lk.action not in _CAMERA_ACTIONS
                and not not_run(c.result)
            ):
                results.append(f"「{c.query}」の結果：{c.result}")
        drafts = [f"言おうとしていたこと：{t}" for t in said]
        if partial:
            drafts.append(f"考えかけていたこと：{partial}")
        drafts += [f"見えたもの：{t}" for t in req.seen_texts.values() if t]
        drafts += [
            f"{lk.action}「{lk.query}」の結果：{lk.result}"
            for lk in sorted(req.lookups, key=lambda x: x.index)
            if _has_result(lk)
        ]
        return drafts + results

    async def _write_timeout_answer(self, drafts: "list[str]") -> str:
        """時間切れの答えを軽量LLM に書かせる（決定ム）。失敗・時間切れ・空なら空文字（呼び手が録音を鳴らす）。"""
        agent, req = self._agent, self._req
        limit = int(agent.config.completion_content_max)
        prompt = TIMEOUT_ANSWER_PROMPT.format(
            premise=TIMEOUT_PREMISE,
            asked=req.request_text or req.cue or "（分からない）",
            drafts=("\n".join(drafts) or "（なし）")[:limit],
            said=(
                TIMEOUT_SAID_BLOCK.format(said="\n".join(req.said_on_the_way))
                if req.said_on_the_way
                else ""
            ),
        )
        wait = float(agent.config.timeout_answer_wait_sec)
        started = time.monotonic()
        try:
            from ..core.context_parts import Stance

            system = agent._stance_context(Stance.PAJU)
            reply = await wait_within(
                agent._utility_backend.complete(prompt, 300, system=system), wait
            )
        except asyncio.CancelledError:
            raise
        except asyncio.TimeoutError:
            logger.warning("event-loop 時間切れの答えを軽量LLM が %.1f 秒で書けなかった", wait)
            return ""
        except Exception:  # noqa: BLE001
            logger.warning("event-loop 時間切れの答えを軽量LLM が書けなかった", exc_info=True)
            return ""
        text = str(reply or "").strip()
        logger.info(
            "event-loop 時間切れの答えを書いた %.2f 秒（下書き %d 件・%d 字）",
            time.monotonic() - started,
            len(drafts),
            len(text),
        )
        return text

    async def _explain_failed_check(
        self, decision: "Decision", *, gen: "int | None", timed_out: bool = False
    ) -> str:
        """言い直しも発話前の検査に止まったとき、何がうまくいかなかったかを話して閉じる（2026-12-21・本人の決定）。

        軽量LLM に、聞かれたことと止めた理由だけを渡して書かせる。止められた答えは運ばない（`Decision` に欄が無く、時間切れの下書きにも入らない）。
        書けなければ決まった一言（`CHECK_FAILED_WORDS`）。この説明は検査しない（往復を閉じる）。端末の求めなら、`_speak` が
        その端末へ返す。

        話すのは、答えを待っている人が居るときだけ。情動から始まった求めと、声にできない求めでは、謝らずに静かに閉じる
        （謝りの文を「言いたかったこと」として記憶に残さない・出-eo 第 31 段）。話しかけたい気持ち（bond）なら、言えなかった
        1 回を数えず、次までの間隔を延ばさない（2026-12-25・本人の決定）。
        """
        agent, req = self._agent, self._req
        if req.trigger_kind == "情動" or req.notice is not None or self._delivery_block_reason():
            # 遅れた答えを伝える求め（環-bw）は、あとでやり直すので謝らない
            if req.notice is not None:
                req.notice.refused()
            logger.info("event-loop 答えを待っている人が居ないので、説明せずに閉じる")
            # 途中のひとことが声になっていれば、話しかけた回として数える。閉じると消えるので先に読む
            unsaid = (
                req.trigger_kind == "情動" and req.fired_axis == "bond" and not req.said_on_the_way
            )
            await self._finish("", decision.memories, "沈黙", gen=gen, timed_out=timed_out)
            if unsaid:
                from .. import drive_register

                try:
                    await asyncio.to_thread(drive_register.take_back_firing, "bond")
                except Exception:  # noqa: BLE001
                    logger.warning("event-loop 言えなかった 1 回を戻せなかった", exc_info=True)
            return ""
        prompt = CHECK_FAILED_PROMPT.format(
            asked=req.request_text or req.cue or "（分からない）",
            why=(
                CHECK_FAILED_REASON_MIXED
                if decision.send_back == jev_judges.MIXED_SEND_BACK
                else CHECK_FAILED_REASON_OTHER
            ),
        )
        wait = float(agent.config.timeout_answer_wait_sec)
        text = ""
        try:
            from ..core.context_parts import Stance

            reply = await wait_within(
                agent._utility_backend.complete(
                    prompt, 200, system=agent._stance_context(Stance.PAJU)
                ),
                wait,
            )
            text = str(reply or "").strip()
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            logger.warning(
                "event-loop うまくいかなかったことを軽量LLM が書けなかった", exc_info=True
            )
        if gen is not None and gen != self._request_generation:
            logger.info(
                "event-loop うまくいかなかったことを書いているあいだに打ち切られたので、言わない"
            )
            return ""
        logger.info(
            "event-loop うまくいかなかったことを話す（%d 字）", len(text or CHECK_FAILED_WORDS)
        )
        text = text or CHECK_FAILED_WORDS
        # もう一度調べてよいかを聞く（2026-12-25・本人の決定）。聞くのは家で話しかけられた求めだけ（申し出は家の窓に預ける）。
        # 確認待ちの問いは上書きしない。言い足しが待っていれば、それが問いへの答えとして読まれるので聞かない。
        ask = (
            req.trigger_kind == "発話"
            and not self._req_device()
            and not self._confirming()
            and not self._waiting_words()
        )
        if ask:
            text += LOOK_AGAIN_TEXT
        spoken, outcome = await self._speak(text)
        if ask and outcome == "発話" and (gen is None or gen == self._request_generation):
            await self._paju().make_offer(
                text,
                session=self._wake_window().session,
                # 途中で言い足されたこと（「女子のほうね」）も、元の問いと一緒に調べ直す
                deep={
                    "look_again": "／".join(
                        [req.request_text or req.cue, *(t for _, t in req.added)]
                    )
                },
            )
            logger.info("event-loop もう一度調べるかを聞いた（申し出として預けた）")
        # 言い直しが時間切れだったなら、最終版と終了のログに時間切れと書く（項目 8）。
        await self._finish(spoken, decision.memories, outcome, gen=gen, timed_out=timed_out)
        return spoken

    async def _answer_timed_out(
        self, *, partial: str = "", decision: "Decision | None" = None
    ) -> str:
        """時間切れの答え（環-aw 第 1 段 項目 8・`設計方針_パジュの状態` 決定ム、メ・2026-11-10 本人の決定）。

        考えているが 3 分に届いた（`_on_timed_out`）か、主LLM の 1 回が 60 秒で時間切れになった（`_act_on_decision`）。
        1. 届いていた結果を下書きに集める（届いていない完了も、下書きにしてから捨てる）。
        2. 動いている主LLM と調べものを止める。
        3. 軽量LLM が「考えすぎてよく分からなくなった」を前置きに、下書き（無ければ家族の言葉だけ）から答えを書く。
           待つのは `timeout_answer_wait_sec`（5 秒）まで。
        4. 発話前の検査に掛ける。違反があっても言い、決まった文と数を 1 行残す（決定メ）。
        5. 言って閉じる。最終版には時間切れと書く。深く調べるかの申し出はしない。

        軽量LLM が書けなければ、クレジット切れと同じ形の録音（`TIMEOUT_WORDS`）を鳴らす。鳴らせなければ黙って閉じる。
        主LLM の呼び出しが**例外**で終わったときは、ここへ来ない（いままでどおり沈黙で閉じる）。
        """
        req = self._req
        if req.request_id is None:
            logger.debug("event-loop 閉じた求めなので、時間切れの答えは言わない")
            return ""
        # 書いているあいだに止められると（停止ボタン）、打ち切りが世代を進めて求めを閉じる。入ったときの世代で見張る。
        gen = self._request_generation
        drafts = self._timeout_drafts(partial)
        # 届いていて下書きに使った完了は、器に結果を入れて届いたものにする（打ち切ったと書かない）。
        for c in self._drained_completions:
            lk = self._lookup_for(c)
            if lk is not None and lk.in_flight:
                lk.result = c.result or RECEIVED_EMPTY
        # 止めた調べものは、打ち切りと同じく打ち切ったものとして台帳に残す（下書きを集めたあとで閉じる）。
        self._close_open_lookups([lk for lk in req.lookups if lk.in_flight], state=_intents.ABORTED)
        self._drop_work()
        memories = decision.memories if decision is not None else []
        if req.notice is not None:  # 遅れた答えを伝える求め（環-bw）は、あとでやり直すので謝らない
            await self._finish("", memories, "沈黙", gen=gen, timed_out=True)
            return ""
        # 声にならない求め（話しかけない情動・聞く相手が居ない）なら、書かせず検査もしない（`_speak` が独り言にする）。
        quiet = self._never_speaks() or bool(self._delivery_block_reason())
        text = "" if quiet else await self._write_timeout_answer(drafts)
        if gen != self._request_generation:
            logger.info("event-loop 時間切れの答えを書いているあいだに打ち切られたので、言わない")
            return ""
        if text:
            violation, _verdicts = await self._speech_check_violation(
                text,
                decision.recent_frame if decision is not None else "",
                memories,
                w_id_map=dict(decision.w_id_map) if decision is not None else {},
            )
            if violation:
                # 違反の中身は言葉を含みうるので出さない。
                logger.info(
                    "event-loop 時間切れの答えに発話前の検査の違反があったが、そのまま言う（%d 字）",
                    len(text),
                )
            if gen != self._request_generation:
                logger.info(
                    "event-loop 時間切れの答えを確かめているあいだに打ち切られたので、言わない"
                )
                return ""
            spoken, outcome = await self._speak(text)
        else:
            spoken, outcome = await self._speak(TIMEOUT_WORDS, recording=TIMEOUT_RECORDING)
            if outcome != "発話":
                # 鳴らせなかった・言わなかった決まった一言は、思ったことや言いたかったこととして残さない（黙って閉じる）。
                spoken, outcome = "", "沈黙"
        await self._finish(spoken, memories, outcome, gen=gen, timed_out=True)
        return spoken if outcome == "発話" else ""

    async def _abort_lookups(self) -> None:
        """飛行中の調査を打ち切る（停止ボタン・`abort_current`、話しかけない求めに届いた言葉・決定ジ）。名前で呼ばれても、もう呼ばない（環-aw 決定ホ）。

        飛行中のツール呼び出しを止め、まだ取り込んでいない完了を捨て、**何を打ち切ったかを
        O に残す**。打ち切りも版のひとつなので、直前の版を `改訂` で畳む——鎖は「打ち切った」
        1件へ収束する（親と子をまとめて閉じる操作は要らない・`_write_version`）。

        結果を捨てるのは、残すと次の求めの W に無関係な完了が載るためである。ただし
        **打ち切った事実は残す**（あとで「あのとき何を調べていたか」を辿れる）。
        """
        in_flight = [lk for lk in self._req.lookups if lk.in_flight]
        if not self._background_tasks and not in_flight and self._req.request_id is None:
            return
        dropped = [f"{lk.index}番：{lk.action}（{chars(lk.query)}）" for lk in in_flight]
        drained = self._drop_work()

        self._request_generation += 1
        self._stop_wait_watch()
        if dropped or drained:
            logger.info(
                "event-loop 調べかけを打ち切る（%s／取り込まなかった完了 %d件）",
                "・".join(dropped) or "投げた先なし",
                drained,
            )
        if self._req.request_id:
            # 打ち切りも版のひとつ。何を打ち切ったかは版の content が持つので、
            # **飛行中の一覧を消す前**に、かつ親を捨てる前に書く。
            # 打ち切りの版は、最終版の形で書く（記-t 段 1）。
            pending_final = None
            with contextlib.suppress(Exception):
                pending_final = await self._close_final("打ち切り", "", aborted=True)
            # ここまでが一つのやりとりである。打ち切りの版の親は、この求めの起点だから
            # である。閉じないと並びが次のターンへ持ち越され、一つのやりとりに起点が2つ
            # 入る。答えも要約も無いやりとりになるが、それが起きた事実そのものである。
            _aborted = self._close_exchange()
            _xid = None
            if _aborted:
                with contextlib.suppress(Exception):
                    _xid = self._agent._oif.link(
                        KIND_EXCHANGE, [(i, r, n) for n, (i, r) in enumerate(_aborted)]
                    )
            if pending_final is not None:
                self._spawn_final(pending_final, _xid)
        self._req.speaker = None  # 端末の話者は求めと一緒に外す（端-b 段 1-ろ-3）
        self._req.place = None  # 端末が添えた居場所も求めと一緒に外す
        self._req.request_id = None
        await self._to_state("request_closed")  # 打ち切った求めも閉じる（環-aw）
        self._req.live_version_id = None
        self._recall_exclude_id = None  # 想起から除く印も求めと一緒に外す（出-es）
        self._close_open_lookups(self._req.lookups, state=_intents.ABORTED)
        self._req.lookups.clear()
        self._req.cue = ""
        self._req.told_unsaid = []
        self._req.said_on_the_way = []
        self._req.added = []
        self._req.added_rang = set()
        self._req.draft = ""
        self._req.seen_image_path = None
        self._req.failed_actions.clear()
        self._req.spent_actions.clear()
        self._req.fired_axis = ""

    def _emit(self, text: str) -> None:
        """発話を表示先へ渡す。素テキストと say 動作の両方で知らせる。

        端末の求めの返事は、話しかけた端末へだけ送り、家の画面には出さない（課題9 §4 の 3・端-b 段 1-ろ-2）。
        """
        if not text:
            return
        if self._req_device():
            # 声にする字（ト書きを外し、声のタグは残す）と、画面に出す字（両方外す）を分けて送る。家の声と画面と同じ扱い。
            from .._ui_helpers import clean_spoken_text, strip_stage_directions

            self._to_device(
                "say", {"text": strip_stage_directions(text), "display": clean_spoken_text(text)}
            )
            return
        if self._on_text is None and self._on_action is None:
            # 出口が無いまま話した。起動直後の自発の求め（メモ・タイマー）で起きた（2026-09-15
            # 21:50）——アプリが `set_output` を起動時に渡していなかった。黙って消えると追えない。
            logger.warning("event-loop 表示先が無いまま話した（%d 字）：%s", len(text), chars(text))
        if self._on_text is not None:
            self._on_text(text)
        if self._on_action is not None:
            # 表示先で落ちても発話は止めない。ただし**黙らない**——握りつぶすと
            # 「表示関数に渡したのに画面に無い」を追えない（2026-09-12 実機で露見）。
            try:
                self._on_action("say", {"text": text})
            except Exception:  # noqa: BLE001
                logger.exception("event-loop 表示先が受け取れなかった：%s", chars(text))

    def set_request_state_listener(self, listener) -> None:
        """求めが開いた／閉じたを知らせる先を登録する（環-j）。

        GUI の停止ボタンはこれに従う。会話入力の `Future` は最初の反復で解決するので、
        調べものを投げた時点で GUI のターンは終わり、続きの反復（駆動体の上）には待ち手が
        居ない。求めが開いているあいだ停止を有効にしておき、押されたら `abort_current`。
        """
        self._on_request_state = listener

    def set_heard_listener(self, listener) -> None:
        """会話入力を受けた／捨てたを知らせる先を登録する（出-au 段 1-4）。

        画面は、会話ログに出すのを受けた入力だけにし、捨てた入力は状態の行に「聞いていない」と出す。
        以前は書き起こしが確定した時点・打った時点でログに出しており、窓の外の声も「聞いた」ように見えた。
        """
        self._on_heard = listener

    def _notify_heard(self, text: str, heard: bool, *, device: str = "") -> None:
        listener = getattr(self, "_on_heard", None)  # 殻だけの器（テスト）でも落ちない
        if listener is None or device:
            # 端末の言葉は、家の画面に受けた／捨てたを出さない（返事も端末へだけ返す・端-b 段 1-ろ-2）
            return
        try:
            listener(text, heard)
        except Exception:  # noqa: BLE001
            logger.exception("event-loop 受けた／捨てたを知らせられなかった")

    def set_device_listener(self, listener) -> None:
        """端末の求めの返事の送り先を登録する（端-b 段 1-ろ-2）。

        受け手は `listener(端末の名前, 種類, 中身)` を受ける。種類は `say`（返事・`{"text": 声にする字, "display": 画面の字}`）、`hush`（打ち切ったので
        作っている返事の声をやめる・端末へは送らない・端-c c5）、`cue`（考え中の合図の
        種類・`{"kind": …}`・b1）、`closed`（求めが閉じた・`{}`。返事の無いまま閉じても端末が待ち続けない）、`refused`（届いた言葉を
        断った・`{}`。窓が別の口のものなど・1-ろ-4）。
        """
        self._on_device = listener

    def set_window_listener(self, listener) -> None:
        """窓の持ち主の知らせの送り先を登録する（端-b 段 1-は）。受け手は `listener(持ち主)` を受ける（家は空・端末はその
        名前・閉じていれば None）。窓を開けた・延ばした・切れたたびに呼ぶので、変わったかは受け手が見る。

        登録したときに、いまの持ち主を 1 度渡す（口を開ける前から開いていた窓も、つないだ端末へ正しく伝える）。
        """
        self._on_window = listener
        self._tell_window_owner(self._paju().window_owner_at(time.monotonic()))

    def _tell_window_owner(self, owner: "str | None") -> None:
        if owner is None:
            self._arm_settle()  # 窓が閉じた。静かになってから、この窓の声ごとの反応を結ぶ（記-al 段 1）
        listener = getattr(self, "_on_window", None)  # 殻だけの器（テスト）でも落ちない
        if listener is None:
            return
        try:
            listener(owner)
        except Exception:  # noqa: BLE001
            logger.exception("event-loop 窓の持ち主を端末へ知らせられなかった")

    def _arm_settle(self) -> None:
        """いまの窓の会話の反応を、静かになってから `SETTLE_QUIET_SEC` 秒で結ぶ（記-al 段 1・2026-12-13 本人「閉じてしばらくして結ぶ」）。

        窓が閉じたときと、会話に声か言葉が足されたときに呼び、前の待ちは取り消してやり直す。待ち終えても、その窓が
        開いているか、その窓で始まった求めがまだ考えている・答えているなら、もう一度待つ（会話を途中で切って結ばない）。
        走っている loop が無ければ結ばない。
        """
        talk = self.__dict__.get("_talk")
        if talk is None or not talk.turns:
            return
        old = self.__dict__.get("_settle_timer")
        if old is not None and not old.done():
            old.cancel()

        async def _run() -> None:
            await asyncio.sleep(SETTLE_QUIET_SEC)
            while self._talk_busy(talk):
                await asyncio.sleep(SETTLE_QUIET_SEC)
            self._settle_now(talk)

        with contextlib.suppress(RuntimeError):
            self._settle_timer = asyncio.get_running_loop().create_task(_run())

    def _talk_busy(self, talk: WindowTalk) -> bool:
        """窓の会話がまだ続きうるか：その窓が開いているか、その窓で始まった求めが考えている・答えている（記-al 段 1）。"""
        wake = self._wake_window()
        if wake.session == talk.session and wake.is_open(time.monotonic()):
            return True
        req = self.__dict__.get("_req")
        return (
            req is not None
            and req.window_session == talk.session
            and self._paju().head_state() in ("thinking", "answering")
        )

    def _settle_now(self, talk: "WindowTalk | None") -> None:
        """窓の会話の声と言葉の順を取り出して空にし、反応を裏で結ぶ（記-al 段 1）。書くあいだは取り消されない列に置く。"""
        if talk is None or not talk.turns:
            return
        turns, talk.turns = talk.turns, []
        with contextlib.suppress(RuntimeError):
            writes = self.__dict__.setdefault("_final_writes", set())
            writes.add(
                task := asyncio.get_running_loop().create_task(self._settle_reactions(turns))
            )
            task.add_done_callback(writes.discard)
            writes.add(
                read := asyncio.get_running_loop().create_task(self._note_not_interested(turns))
            )
            read.add_done_callback(writes.discard)

    async def _settle_reactions(self, turns: "list[Turn]") -> None:
        """窓の会話のパジュの声ごとに、反応を声の記録に結ぶ（記-al 段 1・2026-12-13 本人の決定）。

        返事は、声と返事の言葉を関係「反応」で結ぶ。返事なし（失敗）と途切れ（寂しい）は、そのことを独白として書き、
        声と結ぶ（あとで思い出したとき、何を話して返事が無かったかが読める）。
        """
        got = reaction.outcomes(turns)
        if not got:
            return
        oif = self._agent._oif
        done = 0
        for o in got:
            if o.kind == reaction.SATISFIED:
                continue  # 満足は結ばず、独白も書かない（思い出して沈まないように・決定 150）
            other = o.reply_id
            if not other:
                # 求めの子にしない（窓が閉じたあとの、いまの求めとは別のこと）。
                other = (
                    await self._write_said(
                        reaction.note(o.kind, o.said_text),
                        "独白",
                        self._agent._observation_perspective(),
                        aborted=True,
                    )
                    or ""
                )
            if not other:
                continue
            try:
                oif.link(KIND_REACTION, [(o.said_id, reaction.ROLE_SAID, 0), (other, o.kind, 1)])
                done += 1
            except Exception:  # noqa: BLE001
                logger.warning("event-loop 反応を結べなかった（%s）", o.kind, exc_info=True)
        await self._note_feedback(turns, got)
        kinds = [o.kind for o in got]
        logger.info(
            "event-loop 窓が閉じたので反応を結んだ：返事 %d・返事なし %d・途切れ %d・満足 %d（結べたのは %d）",
            kinds.count(reaction.REPLY),
            kinds.count(reaction.NO_REPLY),
            kinds.count(reaction.FADED),
            kinds.count(reaction.SATISFIED),
            done,
        )
        await self._reappraise(turns, got)

    async def _reappraise(self, turns: "list[Turn]", got: "list[reaction.Outcome]") -> None:
        """反応を見て、声の記憶の感情と重みを付け直し、その場の気分を 1 回寄せる（記-al 段 2・2026-12-13 本人の決定）。

        本人「その時話したことの感情評価を変えてほしい」「感情と同じく、重要さも変える」「すぐ動かす」。声ごとに Jev へ会話の
        終わりと反応を見せ、快・不快・掌握と覚えておく値打ちを 1 回で聞く（`jev_judges.judge_outcome`）。感情は声の行に書き
        （高ぶりは機械値のまま）、値打ちが大事なら根づきを +1、不要なら −1（全部の面）。書けた感情を窓 1 つぶんまとめて、
        思い出した記憶と同じ寄せ方（`nudge_current_mood`）で気分を 1 回寄せる。Jev が答えなければ何も変えない。

        同じ呼び出しで聞いたその場の判定（反応が声を快く受け止めたものだった確率）は、見せた文と反応の種類と一緒に表
        `expectation_gaps` に残すだけ（`設計方針_自尊と期待` の決定 105、111・第 1 段）。声の記憶の感情にも気分の寄せにも渡さない。
        Jev が答えなくても反応の行は書く（判定は空）。休む（`rest_gaps`）が夜の差を測る。
        """
        agent = self._agent
        jev = getattr(agent, "_jev", None)
        me = self._me()
        talk = reaction.talk_text(turns, me)
        # Jev が無くても反応の行は全部残す（満足は結び目が無く、ここで書かないと消える。満足だけ残すと率が偏る）。
        # 気分と声の記憶は、Jev の答えが無ければ動かさない
        min_conf = float(getattr(agent.config, "jev_confidence_min", 0.6))
        pads = []
        moved = {"important": 0, "useless": 0}
        from ..store.expectation_gaps import open_store

        # 家族の言葉への答え（返事を求めない声）。その返事にだけ Y を聞く（決定 151。試したのは答えへの返事だけ）
        answers = {t.obs_id for t in turns if t.paju and not t.asks}
        for o in got:
            try:
                outcome = reaction.outcome_text(o)
                unsat = None
                if o.kind == reaction.SATISFIED or jev is None:
                    # 満足は Jev に聞かず、気分も声の記憶も動かさない。反応の行だけ残す（決定 150）
                    emo, keep, good = None, None, None
                else:
                    emo, keep, good, unsat = await jev_judges.judge_outcome(
                        jev,
                        talk=talk,
                        outcome=outcome,
                        min_conf=min_conf,
                        me=me,
                        ask_unsat=o.kind == reaction.REPLY and o.said_id in answers,
                    )
                state = jev_judges.outcome_state(talk=talk, outcome=outcome, me=me)
                try:
                    await asyncio.to_thread(
                        functools.partial(
                            open_store().add,
                            o.said_id,
                            kind=o.kind,
                            state=state,
                            judged=good,
                            predicted=o.predicted,
                            unsatisfied=unsat,
                        )
                    )
                except Exception:  # noqa: BLE001
                    logger.warning(
                        "event-loop 反応の期待との差を残せなかった（%s）", o.kind, exc_info=True
                    )
                if emo is not None:
                    pad = await asyncio.to_thread(agent._oif.set_emotion, o.said_id, *emo)
                    if pad is not None:
                        pads.append(pad)
                if keep in moved:
                    delta = 1 if keep == "important" else -1
                    await asyncio.to_thread(
                        functools.partial(agent._oif.set_groundedness, o.said_id, delta, by=True)
                    )
                    moved[keep] += 1
            except Exception:  # noqa: BLE001
                logger.warning(
                    "event-loop 反応で声の記憶を付け直せなかった（%s）", o.kind, exc_info=True
                )
        if pads:
            from ..mood_register import nudge_current_mood

            try:
                await asyncio.to_thread(nudge_current_mood, [(p, 1.0) for p in pads])
            except Exception:  # noqa: BLE001
                logger.warning("event-loop 反応で気分を寄せられなかった", exc_info=True)
        logger.info(
            "event-loop 反応で声の記憶を付け直した：感情 %d・大事 %d・不要 %d",
            len(pads),
            moved["important"],
            moved["useless"],
        )

    def _closing_device(self) -> str:
        """閉じたを知らせる先（いまの求めの端末）。この求めでまだ知らせていなければ返して、知らせたと印す（出-es 第 5 段）。

        家の求めと、もう知らせた求めは空。待つ前に同期で呼ぶ（待つあいだに次の求めが器を使い始めると、その求めに印してしまう）。
        """
        req = self.__dict__.get("_req")  # 殻だけの器（テスト）でも落ちない
        if req is None or getattr(req, "closed_told", False) or getattr(req, "relay", None):
            return ""  # 遅れた答えを考えている求めは、端末に見せていない（環-bz）
        device = self._req_device()
        if device:
            req.closed_told = True
        return device

    def _tell_device_closed(self, device: str) -> None:
        """端末の求めが閉じたら、その端末へ知らせる（返事の無いまま閉じても、端末が待ち続けない）。閉じる所だけが呼ぶ。

        `device` は `_closing_device` で取る（1 つの求めに 2 度送らない）。空なら送らない。
        """
        if device:
            self._to_device("closed", {}, device=device)

    def _mood_asked(self) -> bool:
        """この求めで、気分を聞かれたか（出-fn）。調べているあいだに言い足した言葉も見る。"""
        return any(asks_mood(t) for t in (self._req.utterance, *(t for _, t in self._req.added)))

    def _re_asked_note(self) -> str:
        """聞き直されたときに主LLM へ添える 1 行（2026-12-21・本人の決定）。聞き直しでなければ空。"""
        req = self.__dict__.get("_req")
        if not getattr(req, "re_asked", False):
            return ""
        if len(getattr(req, "lookups", ()) or ()) > getattr(req, "re_asked_lookups", 0):
            return ""  # もう調べ直しを投げた。届いた結果を読む反復で「調べ直して」を繰り返させない（見直しの指摘）
        return (
            "相手は、パジュが直前に答えたことをもう一度聞いている。前の答えに納得していないようだ。"
            "前の答えを根拠にせず、調べ直して答える"
        )

    def _tell_device_credit(self, err: BaseException) -> None:
        """端末の求めで主LLM が残高切れか利用額の上限で断られたら、その端末へ知らせの文を 1 回返す（環-z・2026-12-21・本人の決定）。

        声は家で鳴らすのと同じ録音を送る（`recorded`・端末の口が録音を読む）。家の求めでは送らない（家は人が来たら鳴らす・
        `Tonic._maybe_tell_credit`）。同じ求めでもう返していれば送らない。
        """
        from ..core import credit

        device = self._req_device()
        req = self.__dict__.get("_req")
        if (
            not device
            or req is None
            or getattr(req, "credit_told", False)
            or getattr(req, "relay", None)
        ):
            return  # 遅れた答えは、次の回に届いた文のまま送る（環-bz）
        name = str(getattr(getattr(self._agent, "backend", None), "credit_name", "") or "")
        key = credit.notice_key(name, err)
        if key is None:
            return
        text = credit.sentence(key)
        req.credit_told = True
        logger.info("event-loop 端末の求めへ、主LLM が使えないことを知らせる（%s）", key)
        self._to_device("say", {"text": text, "display": text, "recorded": f"credit_{key}"})

    def _to_device(self, kind: str, payload: dict, *, device: "str | None" = None) -> bool:
        """端末へ送る（`device` を渡さなければ、いまの求めの端末）。送り先が無い・落ちたら、ログに残して偽を返す（家では鳴らさない）。"""
        current = device is None
        device = self._req_device() if device is None else device
        if kind == "say":
            if current:  # ほかの端末へ遅れた答えを送っても、この求めの返事が届いたことにしない
                self._req.device_got = self.device_since(device) is not None
            # 端末は返事が届くと考え中の合図を止めるので、合図の輪がもう一度送れるよう数える（端-c c4）
            self._device_says = getattr(self, "_device_says", 0) + 1
        listener = getattr(self, "_on_device", None)  # 殻だけの器（テスト）でも落ちない
        if listener is None:
            logger.warning("event-loop 端末へ返す口が無いまま送ろうとした（%s）", kind)
            return False
        try:
            listener(device, kind, payload)
        except Exception:  # noqa: BLE001
            logger.exception("event-loop 端末へ送れなかった（%s）", kind)
            return False
        return True

    def _note_device_person(self, device: str, person: "str | None") -> None:
        """その端末で最後に名前を押した人を覚える（共用の端末で、別の人に答えを見せないため・環-bj）。"""
        self.__dict__.setdefault("_device_last", {})[device] = person or ""

    def device_since(self, device: str) -> "datetime | None":
        """端末がつながった時刻（つながっていない・口が無いなら None）。"""
        link = getattr(self._agent, "_device_link", None)
        return None if link is None else link.since(device)

    async def _owe_device_answer(self, last: "str | None" = None) -> None:
        """端末から聞かれたことを、答えを送れるまで覚える（環-br・`core/device_owed`）。家の求めでは何もしない。

        言い足しも一緒に覚える。`last`＝言い足した人（聞いた人と違うことがある）。
        """
        device, speaker = self._req_device(), self._device_speaker()
        if not device or speaker is None or self._req.relay is not None:
            return  # 遅れた答えは `cl_requests` の行が覚えている
        words = [self._req.owed_text or self._req.request_text, *(t for _, t in self._req.added)]
        names = "|".join(re.escape(n) for n in self._agent.config.agent_names or [] if n)
        if names:  # 確かめる文に、呼びかけの名前を入れない
            words = [re.sub(rf"^(?:{names})(?:[、,。！!？?\s]+|$)", "", w) for w in words]
        text = "／".join(w for w in words if w)
        person, item_id, now = speaker[0] or "", self._req.owed_id, clock.now_utc()

        def job() -> str:
            device_owed.note_person(device, person if last is None else last)
            if not text or device_owed.asked(device, person, now) is not None:
                # 「答えますか？」への答え（「はい」「いいえ」）は、聞かれたこととして覚えない
                return item_id
            return device_owed.owe(device, person, device_owed.QUESTION, text, now, item_id)

        self._req.owed_id = await asyncio.to_thread(job)

    async def _settle_owed(
        self, outcome: str, text: str, *, gen: "int | None", unanswered: bool
    ) -> None:
        """端末の求めを閉じる最初に、覚えた問いを片づける（環-br）。返せていないなら残す。

        残すのは、つながっていないあいだに言ったときと、答えられずに黙ったとき（`unanswered`＝時間切れ、主LLM の失敗）。謝る
        一言でも届いたら、返せたとする（もう一度聞けばよいと相手に分かる）。「続きがあります」の直後の言葉に黙ったなら、続きを
        覚える（本人「イ」）。打ち切られた求めでは何もしない（器はもう次の求めのもの。止めた問いは `abort_current` が消す）。
        """
        device = self._req_device()
        if not device or (gen is not None and gen != self._request_generation):
            return
        if self._req.relay is not None:
            return  # 遅れた答えを伝える求めは、端末から聞かれたことではない（環-bz）
        said = outcome == "発話"
        # cl に頼んで待っている答えは、来たら端末へ届く（`cl_requests`）。返せていないとは数えない
        handed = any(
            lk.action in _CL_ACTIONS and WATCH_MARK in (lk.result or "") for lk in self._req.lookups
        )
        if not handed and ((said and not self._req.device_got) or (not said and unanswered)):
            return
        now, who, item_id = clock.now_utc(), self._addressee()[0] or "", self._req.owed_id
        more = self.__dict__.setdefault("_device_more", {})
        left = more.pop(device, None)
        if said or (left is not None and now - left[3] > device_owed.ANSWER_WITHIN):
            left = None  # 続きの話は済んだ。または、ずっと前の答えなので、いまの沈黙とは関係ない
        asked = [lk for lk in self._req.lookups if lk.action in _CL_ACTIONS]
        if said and asked and _has_more(text):
            # 答えた人（続きも同じ人に頼む・環-bs）。何人かに頼んだなら、いちばん長い答えの人（縮めて言うのは長い答え）。
            parts = [str(lk.result or "").partition(cl_requests.ANSWER_HEAD) for lk in asked]
            # 同じ頼みを 2 回すると、前に断りの文が付く（`ALREADY_TRIED`）ので、名前は最後の行から読む。
            answers = [
                (len(rest), f"\n{name}".rsplit("\n", 1)[1].strip())
                for name, sep, rest in parts
                if sep
            ]
            helper = max(answers, default=(0, "cl"))[1]
            more[device] = (who, self._req.request_text, text, now, helper)

        def job() -> None:
            if left is not None:
                person, request, answer, _, helper = left
                helper = "cl " if helper == "cl" else helper
                rest = (
                    f"{helper}に頼んだ「{request[:100]}」の答え「{answer[:300]}」の続きを、"
                    f"{helper}に頼んで詳しく教えて"
                )
                device_owed.owe(device, person, device_owed.MORE, rest, now)
            if item_id:
                device_owed.clear(item_id)

        await asyncio.to_thread(job)

    def device_heard_more(self, device: str) -> bool:
        """いま「続きがあります」と伝えたばかりか（次の「はい」は続きへの答えなので、別の問いを重ねない・環-br）。"""
        got = self.__dict__.get("_device_more", {}).get(device)
        return got is not None and clock.now_utc() - got[3] <= device_owed.ANSWER_WITHIN

    def device_ready(self, device: str, person: str, *, relaying: bool = False) -> bool:
        """端末へ、`person` が頼んだことの遅れた答えを送れるか（環-bj）。

        その端末の求めが開いていれば、返事と取り違えるので送らない。最後に使ったのが別の人なら、頼んだ人が使うまで待つ。
        `relaying`＝その答えを考えている求め自身が聞いている（環-bz）。ほかの知らせや問いは、終わるまで待たせる。
        """
        if self.__dict__.get("_device_last", {}).get(device, person) != person:
            return False
        link = getattr(self._agent, "_device_link", None)
        if link is None or not link.ready(device):
            return False
        if relaying and self._req.relay is not None and self._req.relay.device == device:
            return True  # いま開いているのは、その答えを伝える求め（環-bz）
        return not (self._req_device() == device and self._device_speaker() is not None)

    async def tell_device_later(
        self,
        device: str,
        text: str,
        person: str,
        *,
        request: str = "",
        name: str = "",
        display: str = "",
        on_sent: "Callable[[bool], None] | None" = None,
    ) -> bool:
        """端末から cl に頼んだこと（`request`）の、遅れて来た答えを、その端末へ送る（環-bj）。家では言わない。

        続けて「詳しく」と聞かれたときに分かるよう、言った事実を、頼んだ人（`person`）だけの面で記憶に書く。返りと `on_sent` は
        送れたか。`on_sent` は、記憶に書くのを待つ前に呼ぶ（待つあいだに止められても、2 度送らない）。
        """
        say = {"text": text, "display": display or text, "late": True}
        sent = self._to_device("say", say, device=device)
        if on_sent is not None:
            on_sent(sent)
        if not sent:
            return False
        self._to_device("closed", {}, device=device)  # 声が続かなくても、アプリの耳を戻す
        if request and _has_more(text):
            self.__dict__.setdefault("_device_more", {})[device] = (
                person,
                request,
                text,
                clock.now_utc(),
                name or "cl",
            )
        face = dict(writer_id=AGENT_SELF_ID, participants=[person] if person else [])
        await self._write_said(f"自分が答えた：{display or text}", "発話", face, aborted=True)
        return True

    def note_called(self, people: "dict[str, str]") -> None:
        """「◯◯あての知らせがあるよ」と呼んだ相手（id → 名前）を控える（環-bw）。"""
        self._called_for = (people, time.monotonic())

    def note_told(self, person: str) -> None:
        """中身を伝えた人を、呼んだ相手の控えから外す。"""
        people, at = self.__dict__.get("_called_for") or ({}, 0.0)
        self._called_for = ({k: v for k, v in people.items() if k != person}, at)

    def _after_call(self) -> str:
        """名前を呼んだ少しあとの言葉なら、書き手に渡す 1 行（環-bw）。"""
        people, at = self.__dict__.get("_called_for") or ({}, 0.0)
        if not people or time.monotonic() - at > AFTER_CALL_SEC:
            return ""
        names = list(people.values())
        if (
            self._agent.home_speaker_known()
        ):  # 声で分かっている人を先に見る（呼んだ人が映っていても）
            speaker = people.get(self._agent._pmm.current_speaker_id)
            return cl_requests.after_call(
                [speaker] if speaker else names, bool(speaker), not speaker
            )
        here = [name for pid, name in people.items() if self._agent.is_here(pid)]
        return cl_requests.after_call(here or names, bool(here))

    def _notify_request_state(self, open_: bool) -> None:
        listener = getattr(self, "_on_request_state", None)  # 殻だけの器（テスト）でも落ちない
        if listener is None:
            return
        try:
            listener(open_)
        except Exception:  # noqa: BLE001
            logger.exception("event-loop 求めの状態を知らせられなかった")

    async def abort_current(self, *, reason: str = "停止") -> None:
        """いま開いている求めを丸ごと打ち切る（停止ボタン・環-j）。話しかけない求めに言葉が届いたときは駆動体も呼ぶ（決定ジ）。

        打ち切りの口（`_abort_lookups`）を使う——飛行中の調べものと
        主LLM の背景タスクを cancel し、未取込の完了を捨て、世代を進め、打ち切った版を
        O に残す。世代が進むので、飛行中だった返りは出す前に畳まれる。**すでに鳴り始めた
        声は止められない**（合成済みの再生は別課題）。
        """
        if self._req.request_id is None and not self._background_tasks:
            return
        logger.info("event-loop %s により求めを打ち切る", reason)
        # 打ち切りは画面の仕事から呼ばれ、待つあいだに次の求めが始まることがある。端末は待つ前に控える。
        hushed, owed_id = self._req_device(), getattr(self._req, "owed_id", "")
        if self._req.relay is not None and self._req.relay.device and self._req.notice is not None:
            # 考えるのをやめる。答えは次の回に、届いた文のまま送る（環-bz）
            self._req.notice.told(False)
            self._req.notice = None
        if hushed and self._req.relay is None:  # 遅れた答えは、考えるあいだ端末に声を出していない
            # 作っている返事の声もやめる（端-c c5・端末へは送らない）。閉じたと知らせたあと（閉じる途中）でもやめるので、
            # 宛先はいまの求めの端末から取る。待つ前に渡す（待つあいだに同じ端末の次の求めが始まると、その声までやめる）。
            self._to_device("hush", {}, device=hushed)
        device = self._closing_device()
        try:
            await self._abort_lookups()
        finally:
            self._tell_device_closed(device)  # 印を立てたので、待つあいだに落ちても必ず送る
        if hushed and owed_id and reason != CLOSED_BY_SHUTDOWN:
            # 停止ボタンで止めた問いは、あとで「答えますか？」と聞かない。パジュを止めるときは、起動し直したあとに聞く（環-br）
            await asyncio.to_thread(device_owed.clear, owed_id)
        self._notify_request_state(False)

    def set_output(self, on_text, on_action=None) -> None:
        """発話の表示先を登録する。人の発話を待たずに出口が定まる（起動時にアプリが渡す）。

        `on_action`：GUI の表示経路。ログ表示・ひとりごと判定・音声タグの除去がそちらに
        集まっているので、同じ約束（`("say", {"text": …})`）で通知すればそのまま効く。
        """
        self._on_text = on_text
        self._on_action = on_action or self._on_action

    def start(self) -> None:
        """駆動体だけを起こす。以後はキュー到来で反復が回る。"""
        self._ensure_driver()

    def push_completion(
        self,
        query: str,
        result: str,
        index: int = 0,
        *,
        failed: bool = False,
        intent_id: "str | None" = None,
    ) -> None:
        """RH（資源ハンドラ）が deferred の完了を QC へ積む。

        投げっぱなしの外部呼び出し（検索・取得）の結果は、完了キュー→O 経由で次の反復の
        入力になる（正本③）。スレッドから呼ばれても届くよう、ループへ委譲する。
        """
        # 打ち切った求めの完了は捨てる。外部呼び出しは投げた時点で飛んでおり、止められない。
        # deferred の完了は必ず器（`_dispatch_lookup`）を作ってから飛ぶので、**器の無い完了は
        # 打ち切られたものしか無い**（打ち切りは器を空にする）。世代だけ見ていると器が
        # 消えたあとの完了が素通りし、停止ボタンで打ち切った求めが反復 2/5 として続いた
        # （2026-09-13 実機・M）。
        # uuid を持つ完了は台帳で引く（出-cc）。台帳に無ければ閉じた後に届いたものとして記録して捨てる。
        _lk = self._ledger.get(intent_id) if intent_id else self._lookup_of(query)
        if _lk is None or _lk.generation != self._request_generation:
            logger.info("event-loop 打ち切った求めの完了なので捨てる：%s", chars(query))
            self._ledger.late(intent_id)
            return
        loop = getattr(self, "_asyncio_loop", None)
        item = Trigger(
            kind="完了",
            query=query,
            result=str(result),
            index=index or (_lk.index if _lk is not None else 0),
            failed=failed,
            intent_id=intent_id,
        )
        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(self._triggers.put_nowait, item)
        else:
            self._triggers.put_nowait(item)

    def push_affect(self, drive_name: str, prompt: str) -> None:
        """T が drive 発火を待ち行列へ積む（AIF 経由・I は時計を見ない）。"""
        self._triggers.put_nowait(Trigger(kind="情動", query=drive_name, result=prompt))

    async def record_device(self, kind: str, content: str) -> None:
        """機器の出来事を、求めを立てずに記憶へ記録だけする（出-as §2.7・人の出入り・メモ）。

        書き方は知らせの求めが始まるときと同じ（`[種別] 中身`・`direction="機器"`・パジュ自身の面）。
        """
        with contextlib.suppress(Exception):
            await self._write_origin("機器", f"[{kind}] {content[:_DEVICE_MAX]}", max_chars=None)

    async def _write_origin(
        self, kind: str, text: str, *, max_chars: "int | None" = _ORIGIN_MAX
    ) -> str:
        """起点の記録を O へ書く（求めの始まり・`record_device` の 2 つの口が共有する・同じ形で書く）。

        会話は話者の面、情動と機器はパジュ自身の面（`__self__`）。
        """
        agent = self._agent
        perspective = (
            agent._conversation_perspective()
            if kind == "発話"
            else agent._observation_perspective()
        )
        return await agent._oif.write(
            MI(
                id="",
                content=text if max_chars is None else text[:max_chars],
                timestamp=None,
                direction=kind,
            ),
            **perspective,
        )

    async def _note_feedback(self, turns: "list[Turn]", got: "list[reaction.Outcome]") -> None:
        """自分から話しかけた声の手応えを残す（記-al 段 3・`core/talk_feedback`）。"""
        from ..core import talk_feedback as tf

        # 読めないときは書かない。窓を結ぶ処理どうしや夜の振り返りと重なっても、錠で 1 つずつ回る（`talk_feedback.update`）。
        try:
            if not await asyncio.to_thread(tf.update, lambda s: tf.note(s, got, turns)):
                logger.warning("event-loop 前の手応えを残せなかった")
        except Exception:  # noqa: BLE001
            logger.warning("event-loop 前の手応えを残せなかった", exc_info=True)

    async def _note_not_interested(self, turns: "list[Turn]") -> None:
        """静かになった会話から、家族が興味を示さなかった話題と、また聞いてきた話題を覚える（記-ap・`core/not_interested`）。"""
        backend = getattr(self._agent, "_utility_backend", None)
        if backend is None or backend is self._agent.backend:
            return  # 軽量LLM が無ければ聞かない（主LLM で毎回聞かない）
        try:
            rows = await asyncio.to_thread(not_interested.load)
            if rows is None:
                return
            raw = await wait_within(
                backend.complete(
                    not_interested.prompt(rows, turns, self._me()),
                    max_tokens=not_interested.MAX_TOKENS,
                ),
                not_interested.TIMEOUT_SEC,
            )
            read = not_interested.parse(raw, turns)
            if read is None:
                logger.warning("event-loop 話題ごとの反応の返りを読めなかった（%s）", chars(raw))
            elif read:
                grew = await asyncio.to_thread(not_interested.note, read, clock.now_utc())
                if grew:
                    await prefetch.drop_refused(backend)
        except Exception:  # noqa: BLE001
            logger.warning("event-loop 興味を示さなかった話題を読めなかった", exc_info=True)

    def _not_interested_frame(self) -> str:
        """`[家族が興味を示さなかった話題]`：自分から動く求めで、調べず、話しかけない話題（記-ap）。"""
        if self._req.trigger_kind != "情動":
            return ""
        return not_interested.frame(not_interested.load() or [], talking=self._talking())

    def _feedback_frame(self) -> str:
        """`[前の手応え]`：話しかけてよいとき（bond）に、前に返事があった話と返事がなかった話（記-al 段 3）。"""
        if not self._talking():
            return ""
        from ..core import talk_feedback as tf

        try:
            return tf.frame(tf.load())
        except Exception:  # noqa: BLE001
            logger.warning("event-loop 前の手応えの枠を作れなかった", exc_info=True)
            return ""

    def _suggestion_frame(self) -> str:
        """`[音楽のおすすめ]`：話しかけてよいとき（bond）に勧める材料、勧めた日の会話では返事の受け方。

        `[遊びのおすすめ]`（環-ba）：話しかけてよいときに、その日まだ誘っていなければ遊びに誘ってよいこと。音楽の
        道具が無くても載せる。両方あるときは空行でつなぐ（どちらを誘うかは書く側が決める）。

        `[前の手応え]`（記-al 段 3）：前に自分から話しかけた声に返事があったか。

        `[自分からもう話しかけた言葉]`（出-fg）：同じ話でまた話しかけない。
        """
        from ..core import self_talk

        frames = (
            self_talk.frame(self._said_lately()),
            self._feedback_frame(),
            self._music_suggestion_frame(),
            self._game_frame(),
            self._not_interested_frame(),
        )
        return "\n\n".join(f for f in frames if f)

    def _music_suggestion_frame(self) -> str:
        if getattr(self._agent, "_music_tool", None) is None:
            return ""
        from ..core import music_suggestion as ms

        try:
            return ms.frame(
                ms.stored(),
                today=ms.today(),
                talking=self._talking(),
                conversation=self._req.trigger_kind == "発話",
            )
        except Exception:  # noqa: BLE001
            return ""

    def _game_names(self) -> "list[str]":
        """誘える遊びの名前。話しかける発火の始めに `_load_skills` で読んだもの（ループの上で skills/ を読まない）。

        種類が遊びのスキルだけ（天気のような、やり方だけのスキルは誘わない・知-bx）。
        """
        return [s.name for s in self.__dict__.get("_skills") or () if s.kind == skills_mod.GAME]

    def _game_frame(self) -> str:
        # 話しかけない求めでは載せない。音楽が鳴っているあいだは、情動がそもそも何もしない（`_begin_affect`）。
        if not self._talking():
            return ""
        # 遊んでいる最中は、もう一度は誘わない（2026-11-15 本人の決定）。bond の求めは窓の外で始まることが多いので、
        # 求めの側のスキルに加えて、窓の会話の中なら窓の会話のスキルを見る（窓が閉じれば遊びも外れる・環-au）。
        if self._req.skills or (self._in_window() and self._window_talk().skills):
            return ""
        from ..core import game_suggestion as gs
        from ..core import music_suggestion as ms

        try:
            return gs.frame(self._game_names(), today=ms.today(), last=gs.last_offered_on())
        except Exception:  # noqa: BLE001
            logger.warning("event-loop 遊びのおすすめの枠を作れなかった", exc_info=True)
            return ""

    def _note_self_talk(self, talked: bool, text: str) -> None:
        """話しかける軸（bond）の求めで声が出たら、その時刻と言葉を残す（出-ee・出-fg）。人への返事と独り言は数えない。

        `talked` は声の前に読んだ「自分から話しかけた声か」（`_talking()`・端末でない・録音でない）。
        """
        if not talked:
            return
        from ..core import self_talk

        if not self_talk.store_talked_at(datetime.now(timezone.utc), text):
            logger.warning("event-loop 自分から話しかけた時刻を残せなかった")

    def _said_lately(self) -> "list[tuple[datetime, str]]":
        """自分から話しかける求めなら、この 1 日に自分から話しかけた言葉（出-fg）。ほかの求めは空。

        この求めでもう声にしていれば空（「調べてみますね」と言ったあとの答えを、同じ話として止めない）。
        """
        if not self._talking():
            return []
        from ..core import self_talk

        said = self_talk.said_lately(datetime.now(timezone.utc))
        began = self._req.began_at
        return [] if began and any(at >= began for at, _ in said) else said

    def _self_talk_note(self) -> str:
        """bond の求めで Jev に渡す「前に自分から話しかけたのは N 分前。」（出-ee）。ほかの求めと、残っていなければ空。"""
        if self._req.trigger_kind != "情動" or self._req.fired_axis != "bond":
            return ""
        from ..core import self_talk

        return self_talk.note(datetime.now(timezone.utc), self_talk.last_talked_at())

    def _note_suggestion_offered(self, said: str) -> None:
        """声にした返事に、すすめたい曲の名前が入っていたら「勧めた」と印をつける（知-aa 段 4）。

        遊びの名前が入っていたら、その日は遊びに誘ったと記録する（環-ba・1 日 1 回まで）。
        """
        if not self._talking():
            return
        from ..core import game_suggestion as gs
        from ..core import music_suggestion as ms

        try:
            day = ms.today()  # 日の区切りは音楽のおすすめと同じ口
            # 名前が入っているかを先に見る（DB を読むのは、入っていたときだけ）。
            if gs.offered(said, self._game_names()) and gs.last_offered_on() != day:
                if gs.store_offered_on(day):
                    logger.info("event-loop 遊びに誘った")
                else:
                    logger.warning(
                        "event-loop 遊びに誘った日を残せなかった（同じ日にまた誘うことがある）"
                    )
        except Exception:  # noqa: BLE001
            logger.warning("event-loop 遊びに誘ったかを確かめられなかった", exc_info=True)
        if getattr(self._agent, "_music_tool", None) is None:
            return
        from ..core import music_suggestion as ms

        with contextlib.suppress(Exception):
            s = ms.stored()
            if ms.mark_offered(s, said, today=ms.today()):
                ms.store(s)
                logger.info(
                    "event-loop 音楽をすすめた：%s", tag(s.candidate.title if s.candidate else "")
                )

    async def _judge_companion(self, utterance: str) -> str:
        """相手の言葉から相手の気分を見立てる（出-av）。会話の求めだけで、情動と機器は見立てない。

        判定は Jev（`Evaluator.infer_companion_mood`・出-au 段 5-6）。落ちても主LLM は止めない——
        分からない（`absent`）として、何も置かない。
        """
        if self._req.trigger_kind != "発話" or not utterance:
            return "absent"
        try:
            mood = await self._agent._evaluator.infer_companion_mood(utterance)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            logger.warning("event-loop 相手の気分を見立てられなかった", exc_info=True)
            return "absent"
        return mood if isinstance(mood, str) else "absent"

    async def _music_now(self) -> str:
        """鳴っているあいだの様子を読んで曲送りを記録し（知-aa 段 2）、`[音楽]` の枠を返す。鳴っていなければ「いまは何も鳴っていない」、読めなければ空。

        読むのは T の見張りと同じ口（`music_watch.observe`）。主LLM が「いま何の曲？」に答えられるように。
        """
        tool = getattr(self._agent, "_music_tool", None)
        if tool is None or getattr(self._agent, "_music_state", None) is None or self._req_device():
            # 端末の求めには家の `[音楽]` を見せない（端-c c6b・「もう鳴っている」と端末の頼みを断らない）
            return ""
        from ..tools.music import NOT_PLAYING

        status = await self._music_status()
        if status == {}:
            return NOT_PLAYING  # パジュはかけていない（読まない・知-ak 段 5）
        try:
            return await tool.frame(status) if status else ""
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            logger.warning("event-loop 音楽の枠を組めなかった", exc_info=True)
            return ""

    @staticmethod
    async def _no_music() -> "dict | None":
        """端末の求めの調停に渡す、家の音楽の様子の代わり（読めない＝None・端-c c6b）。"""
        return None

    async def _music_status(self) -> "dict | None":
        """いまの音楽の様子（鳴っているか・曲名・アーティスト・音量）。パジュがかけていなければ空の辞書、読めなければ None。

        主LLM の `[音楽]` の枠（`_music_now`）と、調停が「いま何の曲？」に答える文（出-bf・`core/music_now`）が同じ
        読み方を使う。読むのは T の見張りと同じ口（`music_watch.observe`）で、曲送りもここで記録する（知-aa 段 2）。
        """
        agent = self._agent
        tool = getattr(agent, "_music_tool", None)
        state = getattr(agent, "_music_state", None)
        if tool is None or state is None:
            return None
        if not music_playing(agent):
            return {}
        from .music_watch import observe

        try:
            status = await observe(
                io=tool._io,
                bus=tool._bus(),
                state=state,
                record=lambda text: self.note_device("音楽", text),
            )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            logger.warning("event-loop 音楽の様子を読めなかった", exc_info=True)
            return None
        return status or None

    def note_device(self, kind: str, content: str) -> None:
        """T から（DIF 経由）：機器の出来事を記録だけする。書くのは非同期なので、タスクとして立てる。"""
        with contextlib.suppress(
            RuntimeError
        ):  # 走っている loop が無ければ記録しない（落とさない）
            task = asyncio.get_running_loop().create_task(self.record_device(kind, content))
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)

    def push_device(
        self, kind: str, content: str, *, passes_gate: bool = False, notice: "Notice | None" = None
    ) -> None:
        """機器の出来事（タイマー、アラーム、音楽の知らせ、先回りして調べておいたこと）を待ち行列へ積む（DIF の `device` 経由。I は時計を見ない）。

        `passes_gate` は、配信ゲート（在席の確かめ）を通り抜けるもの（タイマー〔知-n〕とアラーム〔知-q〕は確かめて掛けた
        もの、音楽の知らせ〔知-aa〕はいつも）。
        """
        self._triggers.put_nowait(
            Trigger(
                kind="機器",
                query=kind,
                result=content,
                passes_gate=passes_gate,
                notice=notice,
            )
        )

    def _ensure_driver(self) -> None:
        """駆動体：待ち行列の到来で次の反復を起こす（イベント駆動・時計は見ない）。

        **装置が event loop より長生きすることがある。** `asyncio.run` を2度呼ぶ形（テスト）や、
        GUI が回す loop を作り直す形である。`asyncio.Queue` は**最初に使った loop に縛られる**
        ので、そのままだと次の loop で `is bound to a different event loop` が出続ける。
        loop が変わったら中身を移して作り直す。
        """
        loop = asyncio.get_running_loop()
        if self._asyncio_loop is not None and self._asyncio_loop is not loop:
            logger.debug("event-loop 別の event loop になったので待ち行列を作り直す")
            old, self._triggers = self._triggers, asyncio.Queue()
            while not old.empty():
                self._triggers.put_nowait(old.get_nowait())
            if self._driver is not None:
                self._driver.cancel()
                self._driver = None
        self._asyncio_loop = loop
        if self._driver is None or self._driver.done():
            self._driver = asyncio.create_task(self._drive())

    async def _take_trigger(self) -> "Trigger | None":
        """次に処理するきっかけを1つ返す。`None` は「届いた完了を取り込んで反復する」。

        **順序づけはここ1箇所にある**（環-f-い-1）。以前は3つに散っていた——キューの分け方
        （調査中は完了キューだけを待つ）・取り出したあとの分岐（機器 ＞ 情動 ＞ 完了）・
        受け箱への溜め方である。入口を1つ足すたびに3箇所を触ることになっていた。

        規則は3つ。

        1. **調査中は、新しい求めを始めるきっかけを待たせる**（保留箱へ）。飛行中の調査が
           あるあいだに情動や人の出入りで別の連鎖を始めると、1つの求めの途中に別の話が
           割り込む。聞いている側には、軽量LLM と主LLM が交互に喋る＝別々の人格が居るように
           聞こえる（実機で観測）。**取りこぼしではなく待たせるだけ**である。
        2. **完了は受け箱へまとめて溜める。** 1反復でまとめて取り込む。
        3. **新しい求めを始めるきっかけは1つだけ選ぶ**（会話入力 ＞ 機器 ＞ 情動）。
           **選ばれなかったものは保留箱へ回す。** 3本のキューだったころは、機器と情動が
           同時に届くと情動を取り出したまま黙って捨てていた
           （`if device is not None: … elif affect …`）。

        **優先順位は「同時に届いた中から1つ選ぶとき」の規則である。** 保留箱で待っている
        ものは**待った順に**片づく（待たせたのだから、待った順で出す）。

        **会話入力は、名前があってもなくても、主LLM が考えている間は待たせる**（出-au 段 1-3、環-aw 決定ホ・第 1 段
        項目 9）。調べものだけが飛んでいるなら、会話の求めのときだけ取り出して添える。情動・機器の求めのときは、その求めが
        閉じるまで待たせる（2026-11-10 本人の決定ア）。新しい求めを始めると `_begin_request` が前の求めの状態を空にし、届く結果の行き場が
        無くなる——打ち切りと同じになる。打ち切るのは停止ボタンと、話しかけない求め（`_quiet_request_open`）に届いた言葉だけである
        （話しかけない求めでは、言葉を主LLM やカメラが飛んでいても取り出し、駆動体が打ち切ってから答える・決定ジ）。
        それ以外は、前の求めの答えが出てから、別の求めとして扱う
        （段 3 で「前の求めに添える」を入れるまでの既定）。飛行中の印は取り込んだ時点で外れるので、届いた
        結果を取り込む反復は必ず先に回る。同じ語を投げずに前の器を戻したとき（`_dispatch_lookup`）は、器が結果を持った
        ままで飛行中に数わらないので、受け箱の完了の器が台帳にあるあいだも、保留箱と新しい求めを待たせる（言葉の扱いは
        変えない・出-eq・2026-12-20）。
        """
        carry: list[Trigger] = []
        while True:
            # **列から取り出す口はここだけ。** 列を空にして仕分ける（完了は完了箱へ、新しい
            # 求めを始めるものは手元へ）。取込（`_intake`）は列に触らない（2026-09-16）。
            batch = carry + []
            carry = []
            while not self._triggers.empty():
                batch.append(self._triggers.get_nowait())
            # 3 分に届いた知らせは、完了箱に入れず先に返す（項目 8）。届いていた完了は下書きになる。
            timed_out = [t for t in batch if t.kind == TIMED_OUT_KIND]
            batch = [t for t in batch if t.kind != TIMED_OUT_KIND]
            fresh = [t for t in batch if t.kind in _NEW_REQUEST_KINDS]
            self._drained_completions.extend(t for t in batch if t.kind not in _NEW_REQUEST_KINDS)
            if timed_out:
                # 名前で呼ばれた言葉も待たせ、時間切れの答えを先に言う（環-aw 決定ホ・第 1 段 項目 9）。
                self._held.extend(fresh)
                return timed_out[-1]
            # ① 会話入力は保留箱より常に先（調査中でも）。保留箱を列より先に返していた近道が、
            #    列で待つ人の言葉より保留箱の入室を先に走らせ、会話入力が別の求めの取込に
            #    横取りされる隙を作った（実機 12:40・88 秒返らず）。
            busy = bool(self._in_flight_count)
            # 主LLM が考えている最中の入力は、名前があってもなくても待たせる（返りの時点で考え直すかを決める・段 3、
            # 環-aw 決定ホ・第 1 段 項目 9）。調べものだけが飛んでいるなら、会話の求めのときだけ取り出して前の求めに添える
            # （`_attach_to_request`）。人の言葉から始まっていない求め（情動・機器）には添えず、その求めが閉じるまで待たせる
            # （添えた言葉に答えが返らないおそれがある・2026-11-10 本人の決定ア）。確認待ち（知-o）の返事は、いままでどおり
            # 取り出して 3 択の求めにする（駆動体の `_confirming` の分かれ）。話しかけない求めのあいだは、いつも取り出す（決定ジ）。
            utterance = None
            quiet = self._quiet_request_open()
            if quiet or (
                not self._main_llm_in_flight()
                and (not busy or self._joins_words() or self._confirm_answered_here())
            ):
                # 調べものが飛んでいる求めに添えるのは、同じ口の言葉だけ（端-b 段 1-ろ）。口の違う言葉は、その求めが閉じるまで待たせる。
                joining = busy and not quiet
                utterance = next(
                    (
                        t
                        for t in self._held + fresh
                        if t.kind in _NEVER_HELD_KINDS and (not joining or self._same_mouth(t))
                    ),
                    None,
                )
            if utterance is not None:
                if utterance in self._held:
                    self._held.remove(utterance)
                    utterance.waited = True  # 待たせた（環-aw 第 1 段 項目 9）
                self._held.extend(t for t in fresh if t is not utterance)
                if self._owned_by_another(utterance):
                    continue
                return utterance
            # 取り込んでいない完了の器が台帳にあれば、いまの求めの続きがまだ回るので、保留箱と新しい求めを待たせる。同じ語を
            # 投げずに前の器を戻した完了は、飛行中に数わらない。待たせないと、保留箱の求めが先に出て、開いている求めを閉じずに
            # 始まり、戻した器を台帳から外した（見回りに先回りの知らせが合流し、完了は捨てられた・出-eq・2026-12-20）。意図の
            # 無い完了は数えない。言葉の扱い（上の取り出し）は変えない。
            if busy or any(self._lookup_for(c) is not None for c in self._drained_completions):
                # 調査中は新しい求めを待たせる（主LLM が考えている最中の会話入力と、情動・機器の求めのあいだの会話入力も）。
                # 取りこぼしではなく待たせるだけ。
                self._held.extend(fresh)
            elif self._held:
                # ② 待たせていたぶんを、待った順に。いま届いたものはその後ろへ。
                self._held.extend(fresh)
                taken = self._held.pop(0)
                taken.waited = True  # 待たせた（環-aw 第 1 段 項目 9）
                if self._owned_by_another(taken):
                    continue
                return taken
            elif fresh:
                # ③ 同時に届いた中から 1 つ選ぶ（機器 ＞ 情動）。選ばれなかったものは保留箱へ。
                chosen = max(fresh, key=lambda t: _TRIGGER_PRIORITY[t.kind])
                self._held.extend(t for t in fresh if t is not chosen)
                if self._owned_by_another(
                    chosen
                ):  # ①・② と同じく、取り出すときの窓の持ち主を見る（端-b 段 1-ろ）
                    continue
                return chosen
            if self._drained_completions:
                return None
            # 何も無い（または調査中に情動・機器だけが届いた）。列を待ち、届いたら同じ仕分けへ。
            if busy and self._paju().head_state() == "thinking":
                # 投げた仕事の返りを待つあいだは、頭は考えている/返りを待っている（環-aw 決定チ）。
                await self._to_state("wait_began")
            carry = [await self._triggers.get()]

    async def _drive(self) -> None:
        """待ち行列の到来で次の反復を起こす（イベント駆動・時計は見ない・正本③）。

        待つのは受ける側だけで、時計を持つのは T（自律機構）である。上限は設けない：
        終了は `close()` の cancel が待ちの最中でも即座に効くので、定期的に目を覚ます
        必要がない（目を覚ますこと自体が「時計を見る」動作になる）。

        **待ち行列は1本である**（IIF・環-f-い-1）。会話入力・知覚イベント・情動発火・完了の
        **4つのきっかけが同じ列に並ぶ**（会話入力・知覚イベント・情動発火・完了）。
        """
        while True:
            try:
                trigger = await self._take_trigger()
                if trigger is not None and trigger.kind == TIMED_OUT_KIND:
                    await self._on_timed_out(trigger)
                    continue
                # 会話入力は `push_utterance` が届いた時刻で門に通してある（出-au 段 1-2）。
                if trigger is not None and trigger.notice and not trigger.notice.still():
                    # 待つあいだに伝える相手が居なくなったか、黙るよう頼まれた。控えに残すと、ほかの人に話してしまう（環-bw）
                    trigger.notice.told(None)
                    continue
                if (
                    trigger is not None
                    and trigger.kind != "会話入力"
                    and await self._swallow_if_unheard(trigger)
                ):
                    continue
                if self._skip_while_confirming(trigger):
                    continue
                if (
                    trigger is not None
                    and trigger.kind == "会話入力"
                    and self._quiet_request_open()
                ):
                    # 話しかけない求め（見回しなど）は、届いた言葉で打ち切って閉じ、新しい求めとして答える（決定ジ）。
                    # 添えると答えが返らず、待たせると見回しが終わるまで答えが遅れる。待ち手がもう居ない言葉では止めない。
                    if trigger.future is None or trigger.future.done():
                        logger.debug(
                            "event-loop 待ち手の居ない言葉なので、話しかけない求めを打ち切らない"
                        )
                        continue
                    try:
                        await self.abort_current(reason="話しかけない求めに届いた言葉")
                    except Exception as e:  # noqa: BLE001
                        # 言葉の待ち手を返してから、駆動体の片付けへ渡す
                        trigger.future.set_exception(e)
                        raise
                if trigger is None and self._drop_orphan_completions():
                    continue  # 意図の無い完了しか無かった（出-cc）
                if trigger is None:
                    logger.debug(
                        "event-loop 駆動体が完了を受領（id=%s inbox=%d）",
                        id(self),
                        len(self._drained_completions),
                    )
                    await self._iterate()
                elif (
                    trigger.kind == "会話入力"
                    and self._in_flight_count
                    # 確認待ちのあいだは添えず、3 択の求めにする（知-o）。端末の求めは家の確認を読まないので添える（端-b 段 1-ろ）
                    and not self._confirm_answered_here()
                ):
                    # 調べもの中の入力は、名前があってもなくても、新しい求めを始めず前の求めに添える（出-au 段 3、環-aw 決定ホ）。
                    # ここへ来るのは会話の求めのときだけ（情動・機器の求めのあいだは `_take_trigger` が待たせる・決定ア。
                    # 話しかけない求めは上で打ち切ってあるので、飛んでいるものは無い・決定ジ）。
                    await self._join_request(trigger)
                elif trigger.kind == "会話入力":
                    logger.debug("event-loop 駆動体が会話入力を受領")
                    await self._begin_utterance(trigger)
                elif trigger.kind == "機器":
                    logger.debug("event-loop 駆動体が機器を受領（%s）", trigger.query)
                    await self._begin_device(
                        trigger.query,
                        trigger.result,
                        passes_gate=getattr(trigger, "passes_gate", False),
                        notice=trigger.notice,
                    )
                else:
                    logger.debug("event-loop 駆動体が情動を受領（%s）", trigger.query)
                    await self._begin_affect(trigger.query, trigger.result)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                logger.exception("event-loop 駆動体で例外: %s", e)
                # 答えの声にも求めを閉じる所にも届かないと、電子音と聞かない状態が残る（出-dd）。ここで止める。
                await self._hear_again()
                # **必ず一度譲る。** 待つ前に投げる例外（作り直し前の待ち行列など）だと、
                # ここで譲らなければ await を挟まない密な繰り返しになり、event loop ごと
                # 止まる（実機では固まって見える）。
                await asyncio.sleep(0)

    def _joins_words(self) -> bool:
        """いまの求めに、人の言葉を添えてよいか。会話の求め（人の言葉から始まった求め）のときだけ添える。

        情動の求めは人と話していなければ声にせず、機器の求めは「人の言葉ではない」と W に書く。どちらに添えても、
        添えた言葉に答えが返らないおそれがある（2026-11-10 本人の決定ア）。
        """
        return self._req.trigger_kind == "発話"

    def _waiting_words(self) -> "list[Trigger]":
        """主LLM が考えているあいだに言い足され、保留箱で待っている言葉（名前があってもなくても・環-aw 決定ホ）。"""
        held = self.__dict__.get("_held", [])  # 殻だけの器（テスト）でも落ちない
        return [t for t in held if t.kind == "会話入力" and self._same_mouth(t)]

    async def _rethink_or_speak(self, draft: str) -> str:
        """主LLM の返りが来たとき、考えているあいだに言い足された言葉（名前があっても・環-aw 決定ホ）があれば、**考え直す**か
        **そのまま出す**かを Jev に決めさせる（出-au 段 5-1・`設計方針_判定の段` §2.2.3・§2.4）。

        待っている言葉が無ければ聞かない。Jev が使えない・確信度が低いときは倒し先の「そのまま出す」——返りを声にし、
        待っている言葉は答えの後に別の新しい求めになる（`_take_trigger` の保留箱）。
        """
        waiting = self._waiting_words()
        if not waiting or not self._joins_words():
            # 情動・機器の求めには考え直して添えない。言葉は答えのあとで新しい求めになる（2026-11-10 本人の決定ア）。
            return jev_judges.AS_IS
        agent = self._agent
        return await jev_judges.judge_rethink(
            getattr(agent, "_jev", None),
            question=self._req.utterance or self._req.cue,
            draft=draft,
            added=[t.query for t in waiting],
            min_conf=float(getattr(agent.config, "jev_confidence_min", 0.6)),
            me=self._me(),  # W と同じ名前（記-z）
        )

    async def _rethink(self, draft: str) -> str:
        """考え直す（出-au 段 5-1）。返事は声にせず、待っていた言葉を前の求めに添え、下書きを W に載せて決め直す。"""
        waiting = self._waiting_words()
        for t in waiting:
            self._held.remove(t)
            await self._attach_to_request(t)
        self._req.draft = draft
        logger.info("event-loop 言い足されたことで考え直す（%d 件）", len(waiting))
        return await self._iterate()

    def _hears_while_speaking(self) -> bool:
        """これから言う途中のひとことや合間の返事で、話しているあいだも聞くか（環-bd 段 3・2026-12-08 本人「話し終えてから応じる」）。

        呼び手（`_say_on_the_way` と `_react_in_gap`）だけが読み、`_speak(hear=…)` で見張りへ告げる。ほかの声（最後の答え・
        時間切れの答え・止めて閉じる返事）は聞かない。人の言葉の求めで、外への調べもの（検索・ページを読む）が台帳で開いた
        まま飛んでいて、深く調べるが飛んでいないときだけ真（待っているあいだは声を聞かない・本人の決定イ）。話しているあいだ、
        ループは列を取り出さないので、聞いた言葉は話し終えて途中のひとことの記録が足されてから、段 2 の合間の反応になる
        （`_join_request`）。
        """
        if self._req.trigger_kind != "発話":
            return False
        out = [lk for lk in self._req.lookups if lk.in_flight and self._ledger.get(lk.intent_id)]
        return any(lk.action in _HEARD_LOOKUPS for lk in out) and not any(
            lk.action == "deep_research" for lk in out
        )

    async def _join_request(self, trigger: "Trigger") -> None:
        """調べもの中の求めに届いた言葉。途中のひとことのあとの合間ならすぐ応じ（環-bd 段 2）、そうでなければ言い足しにする。

        合間は、途中のひとことのあと、主LLM が考えていない（外へ調べた結果だけを待っている）あいだ。主LLM が考えている
        あいだの言葉は、いままでどおり言い足しにして、主LLM が読む。
        """
        thinking = any(lk.in_flight and lk.action == "主LLM" for lk in self._req.lookups)
        if self._req.said_on_the_way and not thinking:
            await self._react_in_gap(trigger)
        else:
            await self._attach_to_request(trigger)

    async def _judge_reaction(self, text: str) -> str:
        agent = self._agent
        return await jev_judges.judge_reaction(
            getattr(agent, "_jev", None),
            asked=self._req.utterance or self._req.cue,
            said="\n".join(self._req.said_on_the_way),
            reaction=text,
            min_conf=float(getattr(agent.config, "jev_confidence_min", 0.6)),
            me=self._me(),
        )

    async def _react_in_gap(self, trigger: "Trigger") -> None:
        """途中のひとことのあとの合間に届いた反応に、主LLM を呼ばずにすぐ応じる（環-bd 段 2・2026-12-06 本人の決定）。

        反応はいつも言い足しとして求めに残す（返りが届いたとき主LLM が W で読む）。応じ方は Jev が選ぶ：黙って待つ
        （倒し先）・軽く返す・調べものを止める（言って閉じる）・調べ直す（飛んでいる調べものを外し、新しい問いで調べる）。
        声にする文と問いは軽量LLM が書く（`_write_gap_reply`）。
        """
        await self._attach_to_request(trigger)
        gen = self._request_generation
        kind = await self._judge_reaction(trigger.query)
        if kind == jev_judges.REACT_WAIT or gen != self._request_generation:
            return
        say, query = await self._write_gap_reply(kind, trigger.query)
        if gen != self._request_generation:
            return
        if kind == jev_judges.REACT_RESEARCH:
            in_flight = [
                lk for lk in self._req.lookups if lk.in_flight and lk.action in _WEB_LOOKUPS
            ]
            asked = query and self._asked_before(
                _query_label("search_deferred", {"query": query}), net=True
            )
            arrived = _searches(self._req, arrived=True)
            if not query or not in_flight or asked or arrived >= SEARCH_LIMIT:
                # 新しい検索が出ないのに、飛んでいるものを捨てて「調べ直す」と言わない（出-eo 第 30 段）
                logger.info(
                    "event-loop 調べ直せない（問い %d 字・飛んでいる調べもの %d 件・もう頼んだ問い %s・届いた検索 %d 件）"
                    "ので、そのまま待つ",
                    len(query),
                    len(in_flight),
                    bool(asked),
                    arrived,
                )
                return
            # 置き換える調べものは器と番号を残して閉じる。新しい問いがその席に入るので、結果を受け取る検索は 2 回までのまま。
            # 返りは届いても捨てる（台帳から外れる）。
            for lk in in_flight:
                lk.result = REPLACED_BY_REACTION
            self._close_open_lookups(in_flight, state=_intents.CLOSED)
            # 言い直されたのは前の答えと違うことなので、聞き直しと同じく記憶の答えで済まさず、必ず調べる（出-eo 第 30 段）
            self._req.re_asked = True
            self._start_lookup(
                self._req.utterance or self._req.cue, {"query": query}, action="search_deferred"
            )
            logger.info(
                "event-loop 合間の反応で調べ直す（置き換えた調べもの %d 件）", len(in_flight)
            )
        spoken, outcome = "", "沈黙"
        if say:
            violation, _verdicts = await self._speech_check_violation(say, "", [], w_id_map={})
            if violation:
                logger.info(
                    "event-loop 合間の反応へのひとことを検査が止めたので言わない：%s", violation
                )
            elif gen == self._request_generation:
                # 止めて閉じる返事は聞かない（求めはすぐ閉じる）。軽い返事と調べ直すひとことは聞く。
                hear = kind != jev_judges.REACT_STOP and self._hears_while_speaking()
                spoken, outcome = await self._speak(say, hear=hear)
        if gen != self._request_generation:
            return
        if kind == jev_judges.REACT_STOP:
            # 言えても言えなくても、止めてと言われた調べものは止めて閉じる。遅れて届いた返りは捨てる。
            logger.info("event-loop 合間の反応で調べものを止めて閉じる")
            said = (spoken or say) if outcome == "発話" else ""
            await self._finish(said, [], "発話" if said else "沈黙", gen=gen)
            return
        if outcome == "発話":
            await self._record_said(spoken or say)
        await self._to_state("looking_resumed")  # 頭は返りを待っているへ（耳は聞いたまま）

    async def _write_gap_reply(self, kind: str, reaction: str) -> "tuple[str, str]":
        """合間の反応へのひとこと（と、調べ直すなら問い）を軽量LLM に書かせる。失敗・時間切れは空。"""
        agent, req = self._agent, self._req
        prompt = GAP_REPLY_PROMPT.format(
            asked=req.utterance or req.cue or "（分からない）",
            said="\n".join(req.said_on_the_way),
            reaction=reaction,
            task=GAP_TASKS[kind],
            query_line="調べる：（検索の問い）" if kind == jev_judges.REACT_RESEARCH else "",
        )
        logger.info("event-loop 合間の反応へのひとことを頼む（%s・%d 字）", kind, len(prompt))
        logger.debug("event-loop 合間の反応の頼み：%s", prompt)
        try:
            from ..core.context_parts import Stance

            reply = await wait_within(
                agent._utility_backend.complete(
                    prompt, 200, system=agent._stance_context(Stance.PAJU)
                ),
                float(agent.config.timeout_answer_wait_sec),
            )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            logger.warning("event-loop 合間の反応へのひとことを書けなかった", exc_info=True)
            return "", ""
        text = str(reply or "")
        say = re.search(r"言う[：:]\s*(.+)", text)
        query = re.search(r"調べる[：:]\s*(.+)", text)
        return (say.group(1).strip() if say else ""), (query.group(1).strip() if query else "")

    async def _attach_to_request(self, trigger: "Trigger") -> None:
        """入力を、調べもの中の求めに添える（出-au 段 3・`設計方針_判定の段` §2.4）。名前があっても添える（環-aw 決定ホ）。

        新しい求めを始めると、`_begin_request` が前の求めの状態を空にし、届く結果の行き場が無くなる。打ち切るのは
        停止ボタンだけである。O へは人の言葉として書き（話者の面）、やりとりの役割は「添え」
        （起点にすると 1 つのやりとりに起点が 2 つになり、境目が崩れる）。結果が届いた後の決める反復で、W の
        作業状態の枠に「言い足したこと」として載る。待っている呼び手（画面）にはすぐ返す。
        """
        text = trigger.query
        obs_id = ""
        with contextlib.suppress(Exception):
            obs_id = await self._write_origin("発話", text) or ""
        self._note_record(obs_id, "添え")
        if trigger.named:
            self._req.named = (
                True  # 名前で呼ばれた（出-db 段 B の読み直し・話し終わりの窓・環-aw 決定ホ）
            )
        if trigger.rang:
            self._req.added_rang.add(
                len(self._req.added)
            )  # 届いたときに鳴っていた（環-aw 第 1 段 項目 9）
        who = self._current_speaker_name() if trigger.asker is None else trigger.asker
        if device := self._req_device():
            person, who = self._resolve_device_speaker(trigger.speaker)
            self._note_device_person(device, person)
        self._req.added.append((obs_id, text))
        self._req.added_askers.add(who)
        await self._owe_device_answer(last=person or "" if device else None)
        self._talk_line(
            who or "相手",
            text,
            obs_id,
            turn=Turn(paju=False, obs_id=obs_id, text=text, who=who or ""),
        )  # 窓の会話（環-ar 段 A）
        logger.info("event-loop 調べているあいだの言葉を求めに添える：%s", chars(text))
        if trigger.future is not None and not trigger.future.done():
            trigger.future.set_result("")

    async def _begin_utterance(self, trigger: "Trigger") -> None:
        """会話入力で新しい連鎖を始め、**その反復の出力を待ち手へ返す**（環-f-い-2）。

        **待ち手が中断したら反復も止める。** GUI の停止ボタンは呼び手のタスクを cancel
        する形で、以前は反復がそのタスクの上で回っていたので cancel がそのまま効いた。
        列へ移すと反復は駆動体の上で回るので、待ち手の cancel を受けてこちらから止める。
        止めたことは駆動体の外へ出さない——駆動体まで畳むと、次のきっかけで起きなくなる。
        """
        fut = trigger.future
        if fut is None or fut.done():
            # 待ち手がもう居ない（中断された・呼び手が消えた）。反復を始める理由がない。
            return
        stopped = False
        self._pending_source = trigger.source  # 声かキーボードか（出-bg：合図は声だけ）
        self._pending_device = trigger.device  # 届いた口（返事の行き先・端-b 段 1-ろ）
        self._pending_speaker = trigger.speaker  # 端末で押した話者（端-b 段 1-ろ-3）
        self._pending_asker = trigger.asker  # 届いたときの家の話者（出-eo 第 32 段）
        self._pending_place = trigger.place  # 端末が添えた居場所（2026-12-13）
        # 名前で呼ばれたか（出-cx：返事の話し終わりから窓を開ける）
        self._pending_named = trigger.named
        self._pending_window_session = (
            trigger.window_session
        )  # 門が決めた窓の会話の番号（環-ar 段 B）
        self._pending_waited = self._waited_note(
            trigger
        )  # 答えのあとまで待たせたか（環-aw 第 1 段 項目 9）
        self._pending_rang = trigger.rang
        self._pending_said_at = time.time() - (time.monotonic() - self._arrival(trigger))
        self._pending_lifted = trigger.lifted  # 入口で黙るのを解いた（出-dz）
        task = asyncio.create_task(self._utterance_iteration(trigger.query, trigger.voice))

        def _stop(f: "asyncio.Future[str]") -> None:
            nonlocal stopped
            if f.cancelled() and not task.done():
                stopped = True
                task.cancel()

        fut.add_done_callback(_stop)
        try:
            spoken = await task
        except asyncio.CancelledError:
            if stopped:
                logger.info("event-loop 待ち手が中断したので反復を止めた")
                await self._hear_again()
                return
            raise
        except Exception as e:  # noqa: BLE001
            if not fut.done():
                fut.set_exception(e)
            await self._hear_again()  # 反復が求めを閉じずに落ちても、閉じたままにしない
            return
        if not fut.done():
            fut.set_result(spoken)
            # **待っている呼び手を、次のきっかけより先に起こす。** 待ち行列が空でなければ
            # `Queue.get()` は譲らずに返るので、譲らなければ駆動体がそのまま次の反復まで
            # 進み、呼び手の `await` はそのあとで再開する。`begin_request` だったころは
            # 反復が呼び手のタスクの上で回っていて、戻った時点が求めの続きより前だった。
            await asyncio.sleep(0)

    async def _utterance_iteration(self, utterance: str, voice: Any = None) -> str:
        """人の言葉を O へ書き、1反復回す。

        前の求めは閉じている。求めが開いているあいだの言葉は、名前があっても待たせるか添えるので（環-aw 決定ホ・第 1 段
        項目 9）、ここへ来るのは前の求めが閉じたあとである。
        """
        self._pending_voice = voice
        await self._begin_request(kind="発話", text=utterance, utterance=utterance)
        # 窓の会話（環-ar 段 A）。求めの窓の番号が決まってから足す（前の求めの番号で、閉じた会話に足さない）。
        origin = str(self._req.request_id or "")
        self._talk_line(
            self._current_speaker_name() or "相手",
            utterance,
            origin,
            turn=Turn(
                paju=False,
                obs_id=origin,
                text=utterance,
                who=self._current_speaker_name() or "",
            ),
        )
        return await self._iterate()

    async def _begin_affect(self, drive_name: str, prompt: str) -> None:
        """情動で新しい連鎖を始める。取込＝来た事実（情動）を O に書き、鎖の起点にする。

        情動は中身を持たないので、取り込み時に想起で状況づける（正本③ 手順1・2）。
        """
        if music_playing(self._agent):
            # 鳴る前に積まれていた発火も、鳴っていれば何もせずに終える（T の発火の口と同じ決まり・環-ba・2026-11-15 本人の決定）。
            logger.info("event-loop 情動 %s：音楽が鳴っているので何もせずに終える", drive_name)
            return
        # 軸は求めを開く前に入れる。開く事象（耳を閉じるか）と電子音の仕事が、話しかける軸かを見る（決定ザ）。
        self._req.fired_axis = str(drive_name or "").lower()  # 内部状態の言葉で明示する（情-f）
        await self._begin_request(kind="情動", text=f"[内的な促し:{drive_name}] {prompt}")
        if self._talking():
            # 遊びに誘う枠と、誘ったかを数える口が使う遊びの名前を、ループの外で読んでおく（環-ba）。
            await self._load_skills()
        if self._req.fired_axis == "bond":
            # BOND は想起の手がかりに家族の予定とメモの新しい行を並べ、W を家族へ寄せる（情-q）。O の起点は変えない。
            from ..core.bond_cue import cue_for
            from . import notes_watch, schedule_watch

            with contextlib.suppress(Exception):
                self._req.cue = cue_for(
                    self._req.cue, schedule_watch.stored() or "", notes_watch.last_added()
                )
        await self._iterate()

    async def _begin_device(
        self, kind: str, content: str, *, passes_gate: bool = False, notice: "Notice | None" = None
    ) -> None:
        """機器の出来事（タイマー、アラーム、音楽の知らせ、先回りして調べておいたこと）で新しい連鎖を始める。取込＝来た事実を O に書き、鎖の起点にする。

        `passes_gate` は配信ゲートを通り抜ける印（確かめて掛けたタイマーとアラーム、音楽の知らせ。知-n、知-q、知-aa）。
        """
        self._pending_notice = notice
        await self._begin_request(kind="機器", text=f"[{kind}] {content}")
        self._req.passes_gate = bool(passes_gate)
        await self._iterate()

    async def close(self) -> None:
        # 閉じたあとに考えているの上限（決定ミ）を送らない。ほかの片付けより先に止める（待つあいだに届かないように）。
        sm = self.__dict__.get("_paju_state")
        if sm is not None:
            try:
                sm.end_counting()
            except Exception:  # noqa: BLE001
                logger.warning("event-loop 考えているの上限を止められなかった", exc_info=True)
            try:
                sm.end_timers()  # 窓などの時間を数える仕事も止める（環-aw 第 2 段）
            except Exception:  # noqa: BLE001
                logger.warning("event-loop 窓の時間を数える仕事を止められなかった", exc_info=True)
        # **待たせたままの呼び手を残さない。** 列と保留箱に会話入力が残っていると、
        # `push_utterance` の `await` が永久に返らない（環-f-い-2）。
        for item in list(self._held) + list(self._triggers._queue):  # type: ignore[attr-defined]
            if item.future is not None and not item.future.done():
                item.future.cancel()
        if self._driver is not None:
            self._driver.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._driver
            self._driver = None
        self._stop_wait_watch()

    async def _iterate(self) -> str:
        """1反復：取込 → W 構築 → 生成 → 出力（発話 or ツール投げ）で終わる。

        本体は `loop/iteration.Iteration`（メソッドオブジェクト・環-ab E）。1 反復の状態と段はそちらが持つ。
        """
        from .iteration import Iteration

        self._mark_ringing()
        return await Iteration(self).run()

    def _mark_ringing(self) -> None:
        """いまタイマーかアラームの音が鳴っているかを、求めに書く（環-aw 第 1 段 項目 9）。W が鳴り終わったかを書くのに使う。"""
        self._req.ringing_now = self._ringing()

    @staticmethod
    def _waited_note(trigger: "Trigger") -> str:
        """答えのあとまで待たせた言葉に添える文（項目 9）。保留箱で待たせていなければ空。"""
        if not trigger.waited:
            return ""
        waited = max(0, int(time.monotonic() - (trigger.arrived or time.monotonic())))
        return workspace.WAITED_NOTE.format(n=waited)

    async def _decide(
        self,
        *,
        utterance: str,
        ws: "workspace.Workspace",
        present_ctx: str,
        capped: bool,
        round_: int,
    ) -> "ArbiterDecision":
        """この反復の分岐を決める。**see の帰りは、出した側が判断する。**

        `ws`＝この反復で組んだ W。調停へ渡す写し・返ったもの・断られたときに縮める口を、ここで取り出す
        （出-bm・反復の本体を短く保つため W ごと受け取る）。

        `ws.returned_actions`＝この反復で道具から返ったもの（出-x）。タイマー・
        アラームの帰りなら、調停の先導文を「返りを受ける」型にし、返った道具を候補から外す。

        主LLM が見ると決めたなら、その続きは主LLM（調停を飛ばす）。画像を受け取るのも主LLM
        だけである（`_user_content`）。ここで軽量LLM に判定し直させると、`light` を選んで
        **画像を見ずに**即席のラベル文だけで答えたり、`recall` へ逸れたりした（2026-09-12
        実機）。判定し直す理由が無いうえ、調停の約 1 秒も消える。思考の深さは see を出した
        ときの値を引き継ぐ。

        調停が見ると決めたなら（v0.44）、帰りも調停が判断する。**そのときは調停にも写真を
        渡す**（v0.46）。即席のラベル（YOLO）はこの部屋で `bench` 1 語になり、材料不足で毎回
        full へ倒れた（実機）。写真があれば `light` で「机と椅子が見えます」と答えられる。
        """
        # 窓が開いていれば、窓の会話の全部を渡す。Jev は W の直近の枠の代わりに、書き手は起点の言葉のすぐ前に、主LLM は
        # system の安定部の後に置き、書き手と主LLM の W からは直近の枠を外す（環-ar 段 B・C・D）。主LLM へ戻る see の帰りも
        # 同じ W を使うので、早く戻る道より前で入れる。
        await self._to_state("decide_began")  # 頭は考えている/決めている（環-aw 決定チ）
        talk = self._talk_of(self._req.window_session)
        await self._look_before_window(talk)
        ws.set_window(talk)
        if self._req.relay is not None:
            # 遅れた答えは主LLM が考える（環-bz）
            return ArbiterDecision(branch="full", effort="low")
        if ws.window_talk is not None:
            logger.debug(
                "event-loop 窓の会話 %d 行（%d 字）:\n%s",
                ws.window_talk.count("\n"),
                len(ws.window_talk),
                ws.window_talk,
            )
        if self._see_returned:
            self._see_returned = False
            self._req.from_knowledge = False  # 見たものを答えるので、検査はふだんどおり
            if self._req.see_by == "主LLM":
                logger.info("event-loop 主LLM が出した see の帰りなので調停を飛ばして主LLM へ戻す")
                # 見えたものを語るだけなので low（課題5 G 章「ループ側で決まる effort」）。
                return ArbiterDecision(branch="full", effort="low")
            # 写真は渡さない（出-au 段 5-7a）。読み取りは状態として W に載っている（`_read_photo_into_state`）。
            logger.info("event-loop 調停が出した see の帰りなので調停が判断する（読み取りは W に）")
        # W の全文は DEBUG。調停が何を見て選んだかは、これが無いと後から追えない（Jev に聞いた回の文は arbiter_records にある）。
        writer_w = ws.for_arbiter
        logger.debug("event-loop 調停へ渡す W:\n%s", writer_w)
        # 判定は Jev、文章は要るときだけ軽量LLM（出-au 段 5-7・`Arbiter`）。
        # 声で話しかけた求めの最初の判断では、聞こえた合図（機械音 A）を鳴らし続け、決まったら反応の合図に替える（出-bg）。
        cue = self._start_reaction_cue(ws.returned_lookups)
        heard = await self._take_heard_check(ws)
        offer, offer_deep = await self._take_offer(ws)
        look_again = str((offer_deep or {}).get("look_again") or "")
        owed, gen = (offer_deep or {}).get("owed"), self._request_generation
        if look_again or owed:
            offer_deep = (
                None  # 深く調べるの入力ではない（もう一度調べてよいか・返せていないことの問い）
            )
        pi_ctx = await self._pi_for_arbiter(ws.returned_lookups)
        try:
            decision = await self._arbiter().decide(
                self._arbiter_input(
                    pi_ctx=pi_ctx,
                    utterance=utterance,
                    workspace_ctx=writer_w,  # 狭い窓（記-h）。窓の中では [直近のやりとり] を外す
                    # 書き手の文で起点の言葉のすぐ前に置く（環-ar 段 C）
                    window_ctx=ws.window_talk or "",
                    present_ctx=present_ctx,
                    capped=capped,
                    round_=round_,
                    returned=ws.returned_actions,
                    returned_lookups=ws.returned_lookups,
                    # Jev へ送る W と [いま湧いたこと] は、重なりを除いて測る（出-bw）。書き手は Jev の字数の上限で記憶を削らない W を見る。
                    jev_workspace=getattr(ws, "for_jev_arbiter", None),
                    jev_utterance=(
                        ws.jev_cue()
                        if utterance and utterance == self._req.cue and hasattr(ws, "jev_cue")
                        else ""
                    ),
                    heard=heard,
                    offer=offer,
                    offer_deep=offer_deep,
                    # パジュ用のスキル（環-au）。判断のたびに読み直す（直したらすぐ効く）。読むのはループの外で。
                    # 問いを聞くのは人の言葉の求めの最初の判断（道具の返りではない回）だけ。載っているものがあれば、書き手の枠の
                    # ためにも読む。
                    skills=await self._load_skills()
                    if (self._req.trigger_kind == "発話" and not ws.returned_lookups)
                    or self._active_skills()
                    else (),
                    active_skills=self._active_skills(),
                ),
                on_decided=cue.decided if cue is not None else None,
            )
            self._keep_skills(decision.skills)
        finally:
            if cue is not None:
                cue.stop()  # 調停が落ちても・時間切れでも、機械音 A は必ず止める
        self._note_confirm_prompt(decision)
        await self._keep_heard_check(decision)
        # 言い足された言葉（予定のことなど）にも一緒に答える回は、検査をふだんどおりにする（見直しの指摘）。
        self._req.from_knowledge = (
            getattr(decision, "from_knowledge", False) is True and not self._req.added
        )
        if getattr(decision, "re_asked", False) is True:
            # 主LLM に 1 行添え、前の答えで調べものを済まさない（2026-12-21）。立てたときの調べものの数を控える。
            self._req.re_asked = True
            self._req.re_asked_lookups = len(self._req.lookups)
        if getattr(decision, "offer_accepted", False) is True:
            self._req.accepted_offer = offer  # 主LLM に 1 行添える（`_build_system`・出-dj）
            self._req.accepted_offer_lookups = len(self._req.lookups)
            if look_again:
                # 「はい」の求めを、元の問いの調べ直しにする。前の結果で済まさない（聞き直しと同じ印）。
                self._req.request_text = look_again
                self._req.look_again = True
                self._req.re_asked = True
                self._req.re_asked_lookups = len(self._req.lookups)
            if (
                owed and gen == self._request_generation
            ):  # 判断のあいだに停止ボタンで止めたら戻さない
                # 「はい」の求めを、返せていなかった問いの求めにする（環-br）。また切れたら、元の問いをもう一度確かめる
                self._req.owed_text = str(owed.get("text") or "")
                self._req.request_text = device_owed.asked_text(owed, clock.now_utc())
                self._req.owed_id = str(owed.get("id") or "")
                await asyncio.to_thread(device_owed.reopen, self._req.owed_id, clock.now_utc())
        elif owed:
            await asyncio.to_thread(device_owed.clear, str(owed.get("id") or ""))  # 別の言葉だった
        if decision.branch == "light" and decision.text:
            # 書き手が文を書いた回だけ、渡した W の記録の番号を 1 行残す（記-an 決定 (8)・軽い道で答えた回を分ける）。
            # 書き手を呼ばなかった回に出すと、見ていない W を「書き手に渡した」と読ませる（見直しの指摘）。
            ws.sent_to_writer()
        # 何を選んだかは INFO（出-k-い の材料。DEBUG では実機で見えなかった）。
        logger.info(
            "event-loop 調停=%s effort=%s action=%s",
            decision.branch,
            decision.effort,
            decision.action if decision.branch == "action" else "-",
        )
        return decision

    def _say_hai(self) -> None:
        """家で名前を呼ばれたら、どう返すかを決める前にすぐ「はいっ」と言う（出-fo・2027-01-02 本人「言ってほしい」「もっと早く」
        「名前を呼んだときだけ」）。録音を流すだけで、声は作らない。"""
        from ..core import reaction_cue as rc

        req = self._req
        if (
            req.trigger_kind != "発話"
            or req.source != "voice"
            or not req.named
            or self._req_device()
            or self._confirm_answered_here()  # 耳が開いていて、自分の「はいっ」を確認への答えと聞きうる
        ):
            return
        try:
            self._dif.play_cue(rc.TOOL)
        except Exception:  # noqa: BLE001
            logger.warning("event-loop 「はいっ」を鳴らせなかった", exc_info=True)
            return
        req.hai = req.cue_played = True

    def _start_reaction_cue(self, returned_lookups) -> "_ReactionCue | None":
        """声で話しかけた求めの最初の判断なら、機械音 A を鳴らし始める（出-bg・2026-10-10 本人の決定）。

        キーボード・情動・機器・道具の返りの反復では鳴らさない。求めに 1 回だけ。
        """
        req = self._req
        if (
            req.trigger_kind != "発話"
            or req.source != "voice"
            or self._req_device()  # 端末の求めでは家で鳴らさない（b1・端-b 段 1-ろ-2）
            or returned_lookups
            or req.cue_rang
        ):
            return None
        req.cue_rang = True
        try:
            thinking = self._dif.start_thinking()
        except Exception:  # noqa: BLE001
            logger.debug("event-loop 機械音を鳴らせなかった", exc_info=True)
            return None
        # 機械音 A が鳴っているあいだ、待ちの電子音は重ねずに休む（声＝考え中の音・`_sounding`）。
        return _ReactionCue(self, thinking)

    def _arbiter(self) -> Arbiter:
        from ..backends.gemini_decision import GeminiDecisionClient
        from ..capability_state import (
            ability_lines,
            filter_enabled,
            live_tool_names,
            load_manifest,
        )

        agent = self._agent
        cfg = agent.config
        # 返すか黙るかを先に聞く口（出-ew・2026-12-19 本人）。鍵は声の合成と同じ Gemini の鍵、待つ秒は Jev と同じ。鍵が無ければ
        # 作らない（軽量LLM だけが判定する）
        key = getattr(getattr(cfg, "tts", None), "gemini_api_key", "")
        decider = (
            GeminiDecisionClient(api_key=key, timeout=float(cfg.jev_timeout_sec))
            if isinstance(key, str) and key
            else None
        )
        return Arbiter(
            jev=getattr(agent, "_jev", None),
            writer=agent._utility_backend,
            min_conf=float(getattr(agent.config, "jev_confidence_min", 0.6)),
            promise_min=float(getattr(agent.config, "arbiter_promise_min", 0.5)),
            overclaim_min=float(getattr(agent.config, "arbiter_overclaim_min", 0.6)),
            # いまできることだけを渡す（繋がっていない道具は「できない」と読ませる・出-fa）
            abilities=lambda: ability_lines(
                filter_enabled(load_manifest(), tools=set(live_tool_names(agent)))
            ),
            reask_min=float(getattr(agent.config, "arbiter_reask_min", 0.5)),
            common_min=float(getattr(agent.config, "arbiter_common_min", 0.80)),
            mood_quiet_min=float(getattr(agent.config, "arbiter_mood_quiet_min", 0.5)),
            me=self._me,  # Jev の問いで自分を書く名前（W と同じ・記-z）
            decider=decider,
        )

    def _arbiter_input(
        self,
        *,
        utterance: str,
        workspace_ctx: str,
        present_ctx: str,
        capped: bool = False,
        round_: int = 1,
        returned: frozenset[str] = frozenset(),
        returned_lookups: "tuple[tuple[str, bool, str], ...]" = (),
        jev_workspace: "Callable[[int], str | None] | None" = None,
        jev_utterance: str = "",
        heard: "dict | None" = None,
        offer: str = "",
        offer_deep: "dict | None" = None,
        window_ctx: str = "",
        skills: "tuple[skills_mod.Skill, ...]" = (),
        active_skills: "tuple[str, ...]" = (),
        pi_ctx: str = "",
    ) -> ArbiterInput:
        """調停へ渡す材料。判定（`_decide`）が見る。"""
        from ..capability_state import load_summary

        agent = self._agent
        silence_note = self._silence_note()
        # 枠は 1 回だけ組む（`_timer_active` と同じ判定・見直しの指摘 8）。
        timer_frame = _timer_frame(agent)
        timer_active = self._timer_active(timer_frame)
        return ArbiterInput(
            utterance=utterance,
            workspace_ctx=workspace_ctx,
            # 文脈に合わない言葉の読み直し（出-db 段 B）。キーボードで打った言葉は話しかけなので、名前が無くても
            # 名前つきと同じに読む（本人の決定ア）。窓の開け閉めには使わない。
            named=self._req.named or self._req.source == "keyboard",
            # 軽く返すか黙るかの判定に渡す（出-db 段 E）。人の言葉の求めのときだけ読む。
            agent_names=tuple(getattr(agent.config, "agent_names", None) or ()),
            recent_ctx=self._recent_for_judges()
            if self._req.trigger_kind == "発話" and not returned_lookups
            else "",
            # 端末の言葉は、家の声と同じく黙るかを判定する（2026-12-12・本人の決定。端末は返事のあと名前の無い言葉も送るので、
            # 締めの「了解」に「はい、了解です。」と返した）。
            typed=self._req.source == "keyboard",
            self_understanding=load_summary() or getattr(agent, "_me_md", ""),
            family_md=getattr(agent, "_family_md", ""),
            people_md=str(getattr(agent, "_people_md", "") or ""),
            family_now=family_now.current_text(),
            self_image=_self_image_text(),
            season_env=_season_env_text(),
            present_ctx=present_ctx,
            now_ctx=f'(now :datetime "{clock.now_local_str()}")'
            + heard_note(self._req.trigger_kind, self._req.began_at)
            + silence_note
            + (self._patrol_note() if self._req.trigger_kind == "情動" else ""),
            capped=capped,
            thinking_round=round_,
            can_see=self._dif.camera() is not None,
            origin=self._req.trigger_kind,
            # 家族の言葉の回だけ、気分の数字と家のふだんの幅（沈んで黙るか・記-al 決定 139）。
            mood_ctx=_mood_ctx() if self._req.trigger_kind == "発話" else "",
            quiet_line=_quiet_line() if self._req.trigger_kind == "発話" else "",
            after_call=self._req.after_call,
            hold_now=_hold_now() if self._req.trigger_kind == "発話" else "",
            extra_actions=self._extra_actions(exclude=returned),
            helpers=tuple(
                (p["name"], p["does"])
                for p in getattr(getattr(agent, "_cl_tool", None), "people", ())
            ),
            spent_actions=frozenset(self._req.spent_actions),
            other_lookups=sum(lk.action != "主LLM" for lk in self._req.lookups) > 1,
            added=bool(self._req.added),
            search_arrived=_search_arrived(self._req),
            search_in_flight=_search_in_flight(self._req),
            tool_return=bool(returned & workspace.RETURN_WITHOUT_RECALL),
            # 完了を機械で分ける（出-ay 段 4-2）。主LLM は外部の道具を道具の名前（`get_family_schedule`）で呼ぶので、
            # 完了の表が引く動作の名前（`family_schedule`）に揃える（段 5b）。揃えないと表に当たらなかった。
            returned=tuple((_action_family(a), failed, r) for a, failed, r in returned_lookups),
            fired_axis=str(
                getattr(self._req, "fired_axis", "") or ""
            ),  # 情動を軸で決める（出-ay 段 4-3）
            self_talk_note=self._self_talk_note(),  # 出-ee
            pi_ctx=pi_ctx,  # 記-al 決定 164
            esteem_low=_esteem_low(),  # 記-al 決定 123
            timer_active=timer_active,  # 操作の言葉の守り（出-aa）
            timer_ctx=timer_frame,  # 軽く返す文にも残りの時間を（ウの 3）
            current_speaker=self._current_speaker_name(),
            silenced=bool(silence_note),
            lifted=self._req.lifted,  # 出-dz
            heard_while_silent=len(self._req.heard_while_silent),
            talking=self._talking(),
            suggestion_ctx=self._suggestion_frame()
            if self._talking()
            else self._not_interested_frame(),  # 知-aq・記-ap
            # 「いま何の曲？」に答えるときだけ読む（出-bf）。端末の求めには家の音楽を見せない（端-c c6b・端末の Spotify は別物）
            music_status=self._no_music if self._req_device() else self._music_status,
            # 鳴っているあいだは曲名の無い play_music を使わない（知-bq）。端末の求めでは家で鳴っていても端末の Spotify を開く
            music_playing=music_playing(agent) and not self._req_device(),
            jev_workspace=jev_workspace,
            jev_utterance=jev_utterance,
            window_ctx=window_ctx,
            skills=skills,
            active_skills=active_skills,
            jev_max_chars=int(getattr(agent.config, "jev_state_max_chars", 28_000)),
            **self._confirm_inputs(),
            **_heard_inputs(heard),
            offer_question=offer,
            offer_deep=offer_deep if offer else None,
        )

    async def _take_heard_check(self, ws) -> "dict | None":
        """会話の求めの最初の判断なら、聞き取りの確認の預かりを状態図から取り出して消す（出-cm）。切れていれば渡さない。

        答えに使うのは 1 回だけ（答えがどれでも消す）。道具の返りの反復・情動・機器では取り出さない。
        """
        if self._req.trigger_kind != "発話" or ws.returned_actions or ws.returned_lookups:
            return None
        return await self._paju().take_heard()

    async def _take_offer(self, ws) -> "tuple[str, dict | None]":
        """会話の求めの最初の判断なら、申し出の預かりを取り出して消す（出-dj・本人の決定 a）。渡すのは申し出た文。

        答えに使うのは次の 1 回だけ（答えがどれでも消す）。窓が閉じた・別の窓の会話になったなら渡さない（名前の無い「はい」は
        窓の外ではどのみち届かない）。道具の返りの反復・情動・機器では取り出さない。
        """
        if self._req.trigger_kind != "発話" or ws.returned_actions or ws.returned_lookups:
            return "", None
        if (device := self._req_device()) and (speaker := self._device_speaker()) is not None:
            # 端末に確かめた「まだ答えていません。答えますか？」への答え（環-br）。機体の窓が閉じたあとに届くことがあるので、
            # 窓の番号では見ない（同じ人の、10 分以内の次の言葉）。
            asked = await asyncio.to_thread(
                device_owed.asked, device, speaker[0] or "", clock.now_utc()
            )
            if asked is not None:
                question, item = asked
                return question, {"owed": item}
        # 門が決めた求めの窓の番号で見る（`_begin_request`）。判断までに窓が切れても、窓で受けた返事なら使う（決定ゲ）。
        # 返りは申し出た文と、はいなら深く調べる入力（出-dh 段 2・深く調べるの問いのときだけ）。
        held = await self._paju().take_offer(session=self._req.window_session)
        return held if held is not None else ("", None)

    async def _keep_heard_check(self, decision) -> None:
        """見立てつきの聞き返しなら、聞き取りの確認として状態図へ預ける（出-cm）。本文はログに出さない。"""
        check, text = getattr(decision, "heard_check", None), getattr(decision, "text", "")
        if not isinstance(check, dict) or not check or not isinstance(text, str) or not text:
            return  # 辞書でない返り（土台だけの調停の差し替え）は預けない
        # どの求めで聞き返したか（ほかの求めで話したら消す・12/05 会話の③）。
        await self._paju().ask_heard({**check, "question": text, "request": self._req.request_id})
        logger.info("event-loop 聞き取りの確認を預けた：%s", check.get("action"))

    def _confirming(self) -> bool:
        """確認待ちが生きているか（知-o）。状態図のデータを読む（300 秒で切れたら無い・決定ゼ）。"""
        return self._paju().confirm() is not None

    def _confirm_answered_here(self) -> bool:
        """いまの求めが、確認待ちの答えを読む求めか。確認を聞くのは家の求めだけなので、端末の求めは読まない（端-b 段 1-ろ）。

        情動を止める・考えているあいだの声を受けるなど、家の決まりは `_confirming` を見たまま（確認待ちは生きている）。
        """
        return self._confirming() and not self._req_device()

    def _confirm_inputs(self) -> dict:
        """確認待ちのあいだ調停へ渡す、問いの文・決まった促し・促す間隔が空いたか（知-o・2026-10-13）。

        確認を聞くのは家の求めだけなので（端末の求めでは、確かめて掛ける道具を使わない）、端末の求めには渡さない。端末の言葉を、
        家で聞いた確認の答えに読まない（端-b 段 1-ろ）。確認待ちそのものは生きたまま（家の言葉で答えられる）。
        """
        if not self._confirm_answered_here():
            return {}
        from ..core.confirm_state import prompt_due, prompt_text

        sm = self._paju()
        pc, last = sm.confirm(), sm.confirm_prompted_at()
        # 問いを言い終える前に言い始めた言葉には、促さない（出-fl・声の鳴り始めは預けてから数秒遅れ、正しく測れない）
        spoken = getattr(pc, "spoken_at", 0.0) or time.time()
        before = 0 < self._req.said_at < spoken
        return {
            "confirm_question": str(getattr(pc, "text", "") or "確認の問い"),
            "confirm_prompt": prompt_text(pc),
            "confirm_prompt_due": not before and prompt_due(last, now=time.time()),
        }

    def _note_confirm_prompt(self, decision) -> None:
        """調停が決まった促しを選んだら、その時刻を残す（次の促しまで 20 秒〔仮〕空ける・知-o）。"""
        prompt = self._confirm_inputs().get("confirm_prompt")
        if prompt and getattr(decision, "branch", "") == "light" and decision.text == prompt:
            self._paju().note_confirm_prompt(time.time())

    def _skip_while_confirming(self, trigger: "Trigger | None") -> bool:
        """確認待ちのあいだ、排他で止めるきっかけか（知-o・2026-10-13・本人の決定）。

        情動の求めは立てない（10/13 20:00:25 に、確認待ちのあいだ見回りを始めた）。意図の無い完了は、確認待ちに関係なく
        駆動体が捨てる（`_drop_orphan_completions`・出-cc）。機器と会話入力はここでは止めない。
        """
        if not self._confirming():
            return False
        if trigger is not None and trigger.kind == "情動":
            logger.info("event-loop 確認待ちなので情動の求めを立てない：%s", chars(trigger.query))
            return True
        return False

    def _talking(self) -> bool:
        """情動が話しかける軸（bond）で起きた求めか（出-at）。"""
        return self._req.trigger_kind == "情動" and self._req.fired_axis in TALKING_AXES

    def _prefetched_turn(self) -> bool:
        """先回りして調べたことを知らせる `機器` の求めか（記-ag 段 3）。"""
        return self._req.trigger_kind == "機器" and prefetch.is_turn(self._req.request_text)

    async def _act_on_decision(self, decision: Decision, *, utterance: str, gen: int) -> str:
        """主LLM の決定を実行する（環-h・段ろ）。

        出口は4つある——打ち切られた求め／道具投げ／発話／素テキスト。**閉じるかどうかは
        決定で決まる**：道具を投げた反復は閉じず、続きは完了で起きる。

        環-h では主LLM が投げっぱなしになり、**返りは別の反復（出す反復）で実行される**。
        いま切り出しておけば、h-は で**呼び元が変わるだけ**になる。

        **器のまま受け取る**（に-5-い）。`Decision` は返りと「投げたときに見ていたもの」を
        束ねた器なので、呼び口でばらさない。ばらせば、欄が増えるたびに呼び口も伸びる。
        引数で足すのは、器が持っていないものだけ——`utterance`（誰の言葉で始まった求めか）
        と `gen`（この反復が属する世代）である。

        差し戻しも投げっぱなしなので（段は-2）、**出す反復は1つの求めで2回起きうる**。
        どの回も検査し、違反なら `speech_check_max_retries` 回まで投げ返す。言い直しも止まったら、軽量LLM が何がうまく
        いかなかったかを話す（`_explain_failed_check`・2026-12-21）。
        """
        agent = self._agent
        say_tc = next((tc for tc in decision.result.tool_calls if tc.name == "say"), None)
        # 上限の反復では調べる動作を渡していないので、返ってきても投げない（連鎖を必ず閉じる）。
        lookup_tc = (
            None
            if decision.capped
            else next(
                (
                    tc
                    for tc in decision.result.tool_calls
                    if _action_family(tc.name) in _LOOKUP_ACTIONS
                ),
                None,
            )
        )
        # 持ち主の英字が付いた道具（`ask_vault_<latin>`・`get_journal_<latin>`）も動作名にそろえて拾う（出-el の見直し）。
        # 名前どおりに比べていたので、主LLM が呼ぶと捨てられて黙りえた。ログには動作名だけを出す（英字は家族の名前）。
        rest = [
            _action_family(tc.name)
            for tc in decision.result.tool_calls
            if _action_family(tc.name) in _LOOKUP_ACTIONS
        ]
        if len(rest) > (0 if decision.capped else 1):
            # 投げるのは最初の 1 つだけ（上限の反復では 1 つも投げない）。ほかは黙って捨てていたので、動作名だけ残す。
            logger.info(
                "event-loop 呼んだ道具を投げない：%s",
                "/".join(rest if decision.capped else rest[1:]),
            )

        # 発話と動作が一緒に来たら、発話はつなぎとして出し、その反復の出力は動作とする。
        # 以前は say を見つけた時点で閉じており、同じ応答に入っていた検索を捨てていた。
        if gen != self._request_generation:
            logger.info("event-loop 打ち切られた求めの反復なので畳む（生成後）")
            return ""

        # 主LLM が時間切れなら、時間切れの答えを言って閉じる（環-aw 第 1 段 項目 8）。言い直しが時間切れなら、止められた
        # 元の答えは言わず、何がうまくいかなかったかを話す（下の「言い直しが say を返さなかった」と同じ道・2026-12-21）。
        if decision.result.stop_reason == MAIN_LLM_TIMED_OUT and decision.retries:
            logger.info("event-loop 言い直しが時間切れだったので、うまくいかなかったことを話す")
            return await self._explain_failed_check(decision, gen=gen, timed_out=True)
        if decision.result.stop_reason == MAIN_LLM_TIMED_OUT:
            logger.info("event-loop 主LLM が時間切れだったので、時間切れの答えを言って閉じる")
            return await self._answer_timed_out(
                partial=decision.result.text or "", decision=decision
            )

        # 返しようがないと主LLM が決めた（出-db 段 F）。say の中に書いても、文だけでも、考え直しや写真の見立てより先に見て、
        # Jev に聞かず、差し戻さず、声にも画面にも出さずに閉じる。「say で言って」と差し戻した返りの印も同じ（出-eo 第 31 段）。
        mark_text = (
            str(say_tc.input.get("text", "")) if say_tc is not None else decision.result.text
        )
        if lookup_tc is None and not decision.retries and _is_silence_mark(mark_text or ""):
            logger.info("event-loop 主LLM が返しようがないと決めたので黙る")
            self._play_silent_cue("主LLM の印")  # 合図（えっと など）の後で黙った（出-dc）
            await self._finish("", decision.memories, "沈黙", gen=gen)
            return ""

        if decision.retries and say_tc is not None and lookup_tc is None:
            # 止められた答えの言い直しが空か黙る印なら、say を返さなかったのと同じに扱い、うまくいかなかったことを話す（下）。
            # 前は、空なら黙って閉じ、印ならその文字を声に出した（出-eo 第 31 段）。
            if not (mark_text or "").strip() or _is_silence_mark(mark_text or ""):
                say_tc = None

        # 主LLM が考えているあいだに言い足されたことがあれば（名前があっても・環-aw 決定ホ）、考え直すかを Jev が決める
        # （出-au 段 5-1）。情動・機器の求めでは考え直さない（`_rethink_or_speak`・2026-11-10 本人の決定ア）。
        # 返事（`say`）を出す返りだけが対象——道具を投げる返りは声にしないので、考え直す理由が無い。
        if say_tc is not None and lookup_tc is None:
            draft = str(say_tc.input.get("text", "")).strip()
            if draft and await self._rethink_or_speak(draft) == jev_judges.RETHINK:
                return await self._rethink(draft)

        if lookup_tc is not None:
            # 調べものと一緒の `say` は、まだ何も返っていなければ声にしない（出-aq 段 7）。待たせる間は合図の声と電子音が
            # 受ける。外へ調べた結果が届いたあとなら、分かったところまでを声にしてから続けて調べる（環-bd 段 1）。
            if lookup_tc.name in _CAMERA_ACTIONS:
                self._req.see_by = "主LLM"
            so_far = str(say_tc.input.get("text", "")).strip() if say_tc is not None else ""
            speak_now = bool(so_far) and lookup_tc.name in _WEB_LOOKUPS and self._lookup_returned()
            # 先に投げてから話す。話すあいだに調べものが進む。
            self._start_lookup(
                utterance or self._req.cue, dict(lookup_tc.input), action=lookup_tc.name
            )
            logger.info("event-loop 出力=%s（続きは完了で起きる）", _action_family(lookup_tc.name))
            if speak_now:
                await self._say_on_the_way(so_far, decision)
            return ""

        if say_tc is not None:
            # 写真からの見立て（出-an）。**口に出すなら機械にも渡す**——調停と同じ道を通す。
            await self._apply_seen_people(say_tc.input.get("seen_people"))
            text = str(say_tc.input.get("text", "")).strip()
            # 言い直した応答も検査し、`speech_check_max_retries` 回まで言い直させる（2026-12-21・本人の決定）。上限まで止まったら
            # 軽量LLM が何がうまくいかなかったかを話す（際限なく往復させない）。
            # 記憶の申告は Jev だけが出す（記-r・2026-10-14・本人の決定）。主LLM が `say` に申告を書いてきても使わない。
            # 検査と同じ呼び出しで聞く（`verdicts`）。検査しなかった返事は `None` で、話したあとに背景で聞く。
            violation, verdicts = await self._speech_check_violation(
                text,
                decision.recent_frame,
                decision.memories,
                w_id_map=decision.w_id_map,
                # 取り違えは主LLM の答えだけで見る（2026-12-21・見直しの指摘）。だれでも知っていることの答えは、家の記憶に
                # 書かれていないのが当たり前で、正しい答えまで止めるので聞かない（知-ch・2027-01-01）。
                ask_mixed=not self._req.from_knowledge,
            )
            if violation and decision.retries >= int(
                getattr(self._agent.config, "speech_check_max_retries", 2)
            ):
                # 言い直しも上限まで止まった。止められた答えは話さず、何がうまくいかなかったかを話す（2026-12-21）。
                logger.info(
                    "event-loop 言い直し %d 回も発話前の検査に止まったので、うまくいかなかったことを話す",
                    decision.retries,
                )
                return await self._explain_failed_check(
                    replace(decision, send_back=violation), gen=gen
                )
            if violation:
                # 差し戻しは新しい1通で投げる。say の tool_use を含む往復をそのまま組むと、
                # 結果を返さないまま次を送ることになり backend が受け付けない。
                #
                # **ここで閉じない。** 話してしまえば、この求めに答えが2件書かれる。言い直しは
                # 完了キューを通って**次の出す反復**が出す（段は-2）。同期で待っていたころは、
                # そのあいだ打ち切りが効かなかった。
                logger.info("event-loop 発話前の検査が違反を捕まえた：%s", violation)
                # 言い直しに根拠を添える（出-n）。違反の一文だけだと、検査しない 2 度目に
                # 別の捏造が出た（2026-09-13 16:32「東京は晴れ 30℃」。言い直しも検査するのは 2026-12-21 から）。
                # 差し戻した返事は声にならないので、申告は当てない（言い直しの返事の検査と一緒に聞く）。
                facts = self._checker_facts(decision.memories, w_id_map=decision.w_id_map)
                self._dispatch_main_llm(
                    messages=[
                        agent.backend.make_user_message(
                            self._user_content(
                                f"{utterance or self._asked_in_full()}\n\n"
                                f"[SELF-CHECK] いま言おうとした「{text}」には問題がある："
                                f"{violation}\n使ってよい事実は次のとおり。事実に無いことは"
                                f"言わない（分からないなら分からないと言う）。\n"
                                f"{facts}\n"
                                f"これを直して、もう一度 say() で答える。",
                                decision.memories,
                            )
                        )
                    ],
                    system=_without_silence_note(decision.system),
                    effort=decision.effort,
                    capped=decision.capped,
                    memories=decision.memories,
                    w_id_map=dict(decision.w_id_map),
                    verdict_view=decision.verdict_view,
                    recent_frame=decision.recent_frame,
                    max_tokens=decision.max_tokens,
                    retries=decision.retries + 1,
                    send_back=violation,
                )
                self._write_version_later()  # 投げ直したあとの版は裏で書く（出-bz-ろ）
                return ""
            if verdicts is not None:
                workspace.apply_memory_verdicts(
                    self._agent._oif,
                    decision.verdict_view,
                    verdicts,
                    decision.w_id_map,
                    origin=self._req.request_id or "",
                )
                # 使った言いたかったことを控える。声に出せたら `_finish` が畳む（出-as 段 7）。
                self._req.told_unsaid = unsaid.told(verdicts, decision.w_id_map, decision.memories)
            spoken, outcome = await self._speak(text)
            if verdicts is None:
                self._declare_light_memory_use(
                    utterance=utterance or self._req.cue,
                    reply=spoken or text,
                    workspace_ctx="",
                    w_id_map=decision.w_id_map,
                    verdict_view=decision.verdict_view,
                    memories=decision.memories,
                    spoken=outcome == "発話",
                    rows=past_rows(decision.memories, decision.w_id_map),
                )
            # 調べものを使い切ったら、深く調べるかを問う（出-dh 段 2）。後始末が器を片づける前に材料を控え、答えを書き残して
            # から問う（窓の会話が答え → 問いの順になる）。そのあいだに打ち切られていたら問わない。
            deep = self._deep_offer_material() if outcome == "発話" else None
            await self._finish(spoken, decision.memories, outcome, gen=gen, unanswered=not text)
            if deep is not None and (gen is None or gen == self._request_generation):
                await self._offer_deep(deep, gen=gen)
            return spoken

        if decision.retries:
            # 言い直しが say を返さなかった。止められた元の答えは話さず、何がうまくいかなかったかを話す（2026-12-21・
            # 本人の決定。それまでは元の答えを出していた）。待つあいだの言い足しは、説明のあとで次の求めになる（ここで
            # 考え直すと、調停が黙ると決めたときに説明も無く終わる・出-eo 第 31 段の見直し）。
            logger.info(
                "event-loop 言い直しが say を返さなかったので、うまくいかなかったことを話す"
            )
            return await self._explain_failed_check(decision, gen=gen)

        # どちらも無ければ素テキストへフォールバック（表示はここで1回）。
        # **声にはならない**（音になるのは say() だけ）。`_finish` が `独白` として残す。
        logger.debug("event-loop 決定=none（素テキスト）")
        text = (decision.result.text or "").strip()
        if text and await self._send_back_for_say(decision, text, utterance=utterance):
            return ""
        if (
            text and not self._req_device()
        ):  # 声にしない独り言は、端末へは送らない（端末は届いた字を声にする）
            self._emit(text)
        # 黙ると決めたときは印で来る。印も文も無いのは、主LLM が落ちたか空で返したとき。
        await self._finish(text, decision.memories, "沈黙", gen=gen, unanswered=not text)
        return text

    async def _send_back_for_say(self, decision: Decision, text: str, *, utterance: str) -> bool:
        """say の無い文が返事なら、主LLM へ 1 回だけ「say で言って」と差し戻す（出-ck・2026-10-15・本人の決定チ）。

        文そのものは機械が声にしない——独り言として書いた文を外に出すことになる（本人）。聞くのは声にしてよい求め
        （会話・情動の bond）で、言い直し（`retries`）でも差し戻しの返り（`say_asked`）でもないときだけ。
        差し戻したら真（呼び手は閉じずに言い直しを待つ）。言い直しは発話前の検査を通す。
        """
        req = self._req
        if decision.retries or decision.say_asked:
            return False
        if req.trigger_kind != "発話" and not self._talking():
            return False
        agent = self._agent
        reply = await jev_judges.judge_bare_reply(
            getattr(agent, "_jev", None),
            heard=utterance or req.cue,
            text=text,
            min_conf=float(getattr(agent.config, "jev_confidence_min", 0.6)),
            me=self._me(),  # W と同じ名前（記-z）
        )
        logger.info(
            "event-loop 主LLM が say を呼ばずに文で返した（起点=%s・%d 字）→ Jev：%s",
            req.trigger_kind,
            len(text),
            "返事" if reply else "独り言",
        )
        if not reply:
            return False
        logger.info("event-loop say で言い直すよう主LLM へ差し戻す")
        self._dispatch_main_llm(
            messages=[
                agent.backend.make_user_message(
                    self._user_content(
                        f"{utterance or req.cue}\n\n[SELF-CHECK] いま返した「{text}」は say() を呼んで"
                        "いないので、相手に聞こえていない。相手への返事なら、say() で言う。",
                        decision.memories,
                    )
                )
            ],
            system=_without_silence_note(decision.system),
            effort=decision.effort,
            capped=decision.capped,
            memories=decision.memories,
            w_id_map=dict(decision.w_id_map),
            verdict_view=decision.verdict_view,
            recent_frame=decision.recent_frame,
            max_tokens=decision.max_tokens,
            say_asked=True,
        )
        self._write_version_later()  # 投げ直したあとの版は裏で書く（出-bz-ろ）
        return True

    async def _speech_check_violation(
        self,
        text: str,
        recent: str,
        memories: "list[Recalled]",
        *,
        w_id_map: "dict[str, str] | None" = None,
        ask_mixed: bool = False,
    ) -> "tuple[str | None, list | None]":
        """発話の前に規則違反を見て、同じ呼び出しで記憶の申告も聞く（出-f・記-r）。`(違反の説明 | None, 申告)` を返す。

        申告は Jev の答え（`[{"id", "verdict"}]`）。検査を切っている・返事が空なら聞いていないので `None`
        （呼び手が背景で聞く）。Jev が使えない・失敗なら空の並び（軽量LLM の道と同じ倒し先：申告しない）。

        **応答の文字列を機械で削らない。** 機械が出すのは、見たか・記憶が載ったかという
        推測の要らない事実だけで、規則に反するかどうかの判断は Jev がする（出-au 段 5-3）。照らす決まりは
        文と事実だけで判断できるものに絞った版（`rules_for_checker`・出-n）。Jev が使えない・確信度が低いときは
        倒し先の「破っていない」。
        """
        from .prompt import rule_list, rules_for_checker

        agent = self._agent
        if not agent.config.speech_check or not text:
            return None, None
        await self._to_state("check_began")  # 頭は考えている/確かめている（環-aw 決定チ）
        started = time.monotonic()
        tts = getattr(agent, "_tts", None)
        # 記憶の中身は事実の欄と申告の問いの 2 か所に載る。上限（出-bw）を超えるなら、届いた結果の長い件だけを縮める（出-dg ろ）。
        rows = past_rows(memories, w_id_map or {})
        bare = self._checker_facts(memories, w_id_map=w_id_map, cap=0, arrived=[])
        room = int(getattr(agent.config, "jev_state_max_chars", 28_000)) - (
            len(bare) + len(recent) + len(text) + 2 * sum(len(v) for v in rows.values())
        )
        got = [a[:ARRIVED_CHARS] for a in self._arrived(memories)]
        arrived = fit_arrived(got, room)
        if arrived != got:
            logger.info(
                "event-loop 発話前の検査：長いので届いた結果 %d 件を %d 字から %d 字に縮める",
                len(got),
                sum(len(a) for a in got),
                sum(len(a) for a in arrived),
            )
        asked: list = []
        # 確認待ちの問いも申し出と読まれる（出-dj の実験 0.94）。確認待ちが答えを読むので、そのあいだは聞かない。
        # 300 秒で切れた確認は無いと見て、申し出を預ける（決定ゼ）。
        confirming = self._confirm_answered_here()
        min_conf = float(getattr(agent.config, "jev_confidence_min", 0.6))
        violation, verdicts = await jev_judges.judge_speech_and_verdicts(
            getattr(agent, "_jev", None),
            response=text,
            recent=recent,
            facts=self._checker_facts(memories, w_id_map=w_id_map, arrived=arrived),
            rows=rows,
            rules=rule_list(
                rules_for_checker(
                    allow_tts_tags=bool(getattr(tts, "understands_tags", False)),
                    confirming=confirming,
                )
            ),
            min_conf=min_conf,
            on_asked=lambda *got: asked.append(got),
            ask_offer=not confirming,
            me=self._me(),
            mixed_min=float(getattr(agent.config, "speech_check_mixed_min", 0.5)),
            # 取り違え（2026-12-21）は主LLM の答えだけで、確認待ちでないときに聞く。合間のひとこと・途中の報告・確認の
            # 問い返しでは線を確かめていない（見直しの指摘）。
            ask_mixed=ask_mixed and not confirming,
        )
        if asked:
            self._record_speech_check(*asked[0], violation=violation)
            if violation is None:
                # 話す返事ごとに置き直す（出-dj）。申し出で終わるなら、次の返事を 3 択で読むために預ける。申し出でない返事を
                # 話したら、前の申し出は預からない（次の「うん」はその返事への答え）。本文はログに出さない。
                sm = self._paju()
                if not confirming and jev_judges.offered(asked[0][2], min_conf):
                    await sm.make_offer(text, session=self._wake_window().session)
                    logger.info("event-loop 申し出を預けた")
                else:
                    await sm.drop_offer()
        logger.info(
            "event-loop 発話前の検査 %.2f 秒（違反=%s）",
            time.monotonic() - started,
            "あり" if violation else "なし",
        )
        return violation, verdicts

    def _record_speech_check(
        self, state: str, questions: dict, answer: Any, *, violation: "str | None"
    ) -> None:
        """発話前の検査で Jev に聞いた回を、調停の記録に道「発話前の検査」で残す（知-bn・本人の決定ア-1）。

        差し戻した返事は声にならず、どこにも残らなかった。検査が正しいのか厳しすぎるのかを比べるため、通った回も残す。
        書くのは別スレッドで、中身はログに出さない（`arbiter_records.record`）。
        """
        from ..store import arbiter_records

        arbiter_records.record(
            origin=self._req.trigger_kind,
            utterance=self._req.request_text or self._req.cue,
            state=state,
            questions=questions,
            answer=dict(getattr(answer, "answers", None) or {}),
            outcome=violation or "破っていない",
            path="発話前の検査",
            final="差し戻した" if violation else "話す",
        )

    def said_so_far(self) -> str:
        """この求めで家族が言ったこと。途中の言い足し（「女子のほうね」）も続けて書く。"""
        return "／".join([self._req.request_text, *(t for _, t in self._req.added)])

    def _asked_in_full(self) -> str:
        """人の言葉が無い求めで、主LLM に渡す頼みの文。手がかり（`cue`）は版の中身なので、遅れた答えは伏せてある（環-bz）。言い直しの回でも全文を渡す。"""
        return self._req.cue if self._req.relay is None else self._req.request_text

    def _checker_facts(
        self,
        memories: "list[Recalled]",
        *,
        w_id_map: "dict[str, str] | None" = None,
        cap: int = PAST_CHARS,
        arrived: "list[str] | None" = None,
    ) -> str:
        """発話前の検査へ渡す事実（出-n）。言い直しにも同じものを添える。

        届いた結果（この求めの open な記録のうち、頼みの記録を除いたもの＝版の調べもの・見た記録・`_arrived`）は、主LLM が
        申告しなくても根拠になる。届いたことはループが知っているので、申告の有無に頼らない。`arrived` を渡せばそれを使う
        （検査が上限に収めた結果）。頼みは別の見出しで 1 回だけ書く（知-bn）。中身は頼みの記録から取る——`request_text` は
        500 字で切れるが、機器の知らせは 1,500 字まで記録に残る（`_DEVICE_MAX`）。記録が W に無ければ `request_text`。
        """
        saw = any(role == "見た" for _, role in self._req.turn_records)
        found = self._seen_image(memories)
        seen_mark = None
        if found is not None:
            rec = next((r for r in memories if getattr(r.mi, "image_path", None) == found[1]), None)
            seen_mark = rec.mi.content if rec is not None else None
        return facts_ctx(
            saw=saw,
            memories=memories,
            picture=found is not None,
            seen=seen_mark,
            past=list(past_rows(memories, w_id_map or {}, cap).values()) if cap > 0 else [],
            arrived=self._arrived(memories) if arrived is None else arrived,
            asked=next(
                (
                    r.mi.content[:ARRIVED_CHARS]
                    for r in memories
                    if r.mi.obs_id == self._req.request_id
                    and r.mi.content
                    # 記録は「はい」なので、元の問いを渡す
                    and not (self._req.look_again or self._req.owed_text)
                    and self._req.relay is None  # 遅れた答えの記録は、中身を伏せてある（環-bz）
                ),
                self._req.request_text,
            ),
            kind=self._req.trigger_kind,
            me=self._me(),
            schedule=self._req.schedule_block,
            common=self._req.from_knowledge,
            mood=_mood_ctx() if self._mood_asked() else "",
            names=call_names_in(
                "\n".join(
                    [self._req.schedule_block]
                    + [
                        k.result or ""
                        for k in self._req.lookups
                        if _action_family(k.action) == "family_schedule"
                    ]
                ),
                str(getattr(self._agent, "_family_md", "") or ""),
            ),
        )

    def _arrived(self, memories: "list[Recalled]") -> "list[str]":
        """この求めで届いた結果（open な記録の中身）。調べものの結果は、記録に書いた版の中身（8,192 字で切る）でなく、
        手元（`lookups`）から組み直し、調べもの 1 件ずつに分ける（出-dg ろ）。想起した記憶に版があってもなくても組む（知-bn）。

        頼みは入れない。頼みの記録（`request_id`）も版の頭（「『…』と聞かれた」）も外し、頼みは `facts_ctx` が
        根拠ではないと書いた見出しの下に 1 回だけ書く（知-bn）。見た記録は届いたものなので残す。"""
        open_set = set(workspace.open_ids(self._req))
        # 調べものの結果は手元（`lookups`）から必ず組む。想起した記憶にいまの版があるかに頼らない（知-bn・2026-12-09）。
        # 版は想起のあとにも書かれ、中身が変われば新しい id になるので、検査の時にはいまの版が記憶に無いことが多く、
        # 届いた結果が 0 件になって、調べた返事を「知っているふり」と差し戻していた（11/03〜12/07 の 14 件中 13 件）。
        # 起動中・失敗・使い切って投げなかった行は、その文のまま渡す（「調べられなかった」「いま調べている」は本当のこと）。
        # 主LLM・カメラの行と、言い直されてやめた器・中身の無い返りは渡さない（`_not_a_lookup_row`）。
        out: list[str] = workspace.lookup_lines(
            self._req, now=time.time(), keep=lambda lk: not _not_a_lookup_row(lk)
        )
        for r in memories:
            if r.mi.obs_id not in open_set or not r.mi.content:
                continue
            # 頼みの記録と版は載せない。版の中身は頭（「…」と聞かれた＝頼み）と上の結果の行なので、重なる（知-bn）
            if r.mi.obs_id in (self._req.request_id, self._req.live_version_id):
                continue
            out.append(r.mi.content)
        return out

    def _declare_light_memory_use(
        self,
        *,
        utterance: str,
        reply: str,
        workspace_ctx: str,
        w_id_map: dict[str, str],
        verdict_view: "str | tuple[str, ...]",
        memories: "list | None" = None,
        spoken: bool = False,
        rows: "dict[str, str] | None" = None,
    ) -> None:
        """発話前の検査で聞かなかった返事の申告を、背景で聞いて当てる（出-h-ろ・判定は Jev・出-au 段 5-5・記-r）。

        軽量LLM が答えた反復と、主LLM の言い直し（検査しない）・検査を切った反復がここを通る。記憶の行の文は、
        軽量LLM の道は W の文（`workspace_ctx`）から、主LLM の道は記憶の中身（`rows`）から取る。

        **待たない。** 申告は答えを出したあとの後片付けで、発話を待たせる理由がない
        （実測 1.03 秒）。

        **投げるときに写して閉じ込める。** 走っているあいだに次の反復が来れば、ループの
        `w_id_map` も申告の面（`verdict_view`）も作り直されている。12桁が偶然当たれば黙って別の記憶へ当たり、
        面が変われば別の人の記憶が育つ。だから引数で受け、ここで写す（環-h ②・出-h-ろ ③）。
        """
        if not w_id_map:
            return
        w_id_map = dict(w_id_map)
        kept = list(memories or [])  # 走っているあいだに作り直されないよう写す
        # 共起の起点も投げた時点で写す（記-s）。届くまでに次の求めが始まれば `request_id` は次のものになる。
        origin = self._req.request_id or ""
        agent = self._agent

        async def _run() -> None:
            try:
                # 判定は Jev（出-au 段 5-5）。使えない・確信度が低い記憶は申告しない（倒し先）。
                raw = await jev_judges.judge_verdicts(
                    getattr(agent, "_jev", None),
                    utterance=utterance,
                    reply=reply,
                    workspace_ctx=workspace_ctx,
                    ids=list(w_id_map),
                    min_conf=float(getattr(agent.config, "jev_confidence_min", 0.6)),
                    rows=rows,
                    me=self._me(),  # W と同じ名前（記-z）
                )
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                # 握りつぶさない。申告が出ていないことに気づけないと、記憶が育たない
                # 理由が分からなくなる。
                logger.warning("event-loop 申告を聞けなかった: %s", e)
                return
            workspace.apply_memory_verdicts(agent._oif, verdict_view, raw, w_id_map, origin=origin)
            # 声に出した返事で使った言いたかったことを畳む（出-as 段 7）。
            if spoken:
                told = unsaid.told(raw, w_id_map, kept)
                if told:
                    await self._fold_told(told)

        self._verdict_tasks.add(task := asyncio.create_task(_run()))
        task.add_done_callback(self._verdict_tasks.discard)

    async def _speak(
        self,
        text: str,
        *,
        branch: str = "full",
        recording: "str | None" = None,
        hear: bool = False,
    ) -> tuple[str, str]:
        """声に出す。返りは **(実際に出した文, 結末)**。**反復は閉じない。**

        身体を持つ以上、発話は相手が居て初めて意味を持つ。出せないとき（情動の軸・窓・出口の門）は
        本文を返して結末を `独白`／`沈黙` にし、`_finish` が「考えたが言わなかった」として O に書く
        （出-as §2.6：保留して後で配ることはしない）。

        **閉じるのは呼び手（`_iterate`）である**（環-e-に・段4）。以前はここが `_finish` を
        3通りに呼び分けており、話す動作が求めの寿命の終わりまで持っていた。核が殻を呼び返す
        形で、結末を決めるのも `memories` を受け取るのも、閉じるためだけだった。
        """
        if not text:
            return "", "沈黙"
        if self._never_speaks():
            # **会話をしようとするのは BOND だけ**（出-as §2.1・本人の決定）。見回る・探すなどの
            # 発火は行動だけで、返事の文は声に出さない（声にしなかっただけの独り言として残る）。
            logger.info(
                "event-loop %s の発火なので話しかけない：%s", self._req.fired_axis, chars(text)
            )
            return text, "沈黙"
        asked_gen = getattr(self, "_request_generation", 0)
        if await jev_judges.judge_same_talk(
            getattr(self._agent, "_jev", None),
            text=text,
            said=[said for _, said in self._said_lately()],
        ):
            # 別の話が無ければ、話しかけない（出-fg・2027-01-01・本人の決定 A）
            logger.info(
                "event-loop 前に話しかけたのと同じ話なので、話しかけない（%d 字）", len(text)
            )
            return "", "沈黙"
        if asked_gen != getattr(self, "_request_generation", 0):
            logger.info("event-loop 同じ話かを確かめるあいだに打ち切られたので、話しかけない")
            return "", "沈黙"
        if self._req.notice is not None and not self._req.notice.still():
            # 考えているあいだに、伝える相手が居なくなった（環-bw）。ほかの家族に話さず、持ち続ける
            self._req.notice.told(None)
            self._req.notice = None
            return "", "沈黙"
        if (relay := self._req.relay) is not None and relay.device:
            return await self._tell_relay(text, relay)
        # **頼まれたことへの返事は窓を見ない**（出-bj・2026-10-11・本人の決定イ）。窓で独り言にしていたが、7.5 秒話し・
        # 書き起こし 2.58 秒・調停 1.5 秒で 10 秒を超え、受けた入力への返事を独り言にした。窓は開け直さない（延ばすのは
        # 開いているときだけ）。
        blocked = self._delivery_block_reason()
        if blocked:
            # **止められた発話は、すべて独り言にする**（出-as §2.6・2026-09-26）。思ったこと自体は残す——
            # 本文を返して `_finish` が「考えたが言わなかった」（役割 `独白`）で O に書く。
            logger.info("event-loop %s ので独り言は言わずに残す（積まない）", blocked)
            self._req.block_reason = blocked  # 最終版の「言えなかった（理由）」（記-t）
            return text, "独白"
        self._stop_beeps()  # 答えの声が始まる。待ちの電子音を止める（出-bu）
        gen, device = (
            getattr(self, "_request_generation", 0),
            self._req_device(),
        )  # 殻だけの器（試験）でも落ちない
        # 自分から話しかけた声かは、声の前に読む。声のあいだに次の求めが始まると `_req` が書き換わる（出-ee・見直しの指摘）。
        # 録音の声（時間切れの一言）は話しかけに数えない。
        talked = self._talking() and not device and not recording
        notice = self._req.notice
        asking = (
            self._req.request_id
        )  # 同じ理由で、どの求めの声かも声の前に読む（聞き返しの見立てを消すか・出-eg）
        # `recording`＝録音済みの声で言う（時間切れの一言・環-aw 第 1 段 項目 8）。門と電子音と状態図は声と同じに通す。
        if not await self._say_aloud(
            text,
            careful=self._careful_voice(branch),
            recording=recording,
            hear=hear,
            must_sound=notice is not None,
        ):
            logger.warning("event-loop 声（録音 %s）を鳴らせなかったので、黙って閉じる", recording)
            return text, "沈黙"
        if notice is not None:
            # 声のあいだに止められても、聞いた答えを言い直さない（環-bw）
            notice.told(True)
            if self._req.notice is notice:
                self._req.notice = None
        self._note_suggestion_offered(text)
        # 聞き返したあと、ほかの求めで話したら、次の「はい」はそれへの答え。見立ては預からない（12/05 会話の③）。
        await self._paju().drop_heard_outside(asking)
        self._note_self_talk(talked, text)
        self._stamp_said()
        await self._extend_window_for_conversation()  # 返事から窓の長さぶん（出-as 段 4）
        if gen != getattr(self, "_request_generation", 0) and (device or self._req_device()):
            # 待つあいだに打ち切られた。端末の求めの返事なら、端末へは閉じたと知らせたので送らない。次の求めが端末のものなら、
            # 古い返事をその端末へも送らない（家の求めの返事は、家の画面に出すいままでのまま）
            logger.info("event-loop 打ち切られた端末の求めの返事は送らない")
            return text, "沈黙"
        self._emit(text)
        return text, "発話"

    async def _tell_relay(self, text: str, relay: "Relay") -> tuple[str, str]:
        """主LLM が考えた遅れた答えを、頼んだ端末へ送る（環-bz）。届いた文をそのまま送るとき（`tell_device_later`）と同じ口を
        使うので、家の窓を開けず、記憶も頼んだ人だけの面に書く。文は返さない（`_finish` がもう一度書かないように）。
        """
        from .._ui_helpers import clean_spoken_text, strip_stage_directions

        notice, self._req.notice = self._req.notice, None
        sent = await self.tell_device_later(
            relay.device,
            strip_stage_directions(text),
            relay.person,
            request=relay.request,
            name=relay.name,
            display=clean_spoken_text(text),
            on_sent=notice.told if notice is not None else None,
        )
        if sent and cl_requests.AGAIN.rstrip("？") in text:
            # 次の「うん」を、頼み直してよいという答えとして読む（家では申し出として預ける所・`device_owed`）
            to = relay.name or "cl "
            again = f"{to}に頼んだ「{relay.request[:200]}」を、もう一度{to}に頼んで。前の返事を伝えたときの言葉「{text[:200]}」"
            await asyncio.to_thread(
                device_owed.asked_again, relay.device, relay.person, again, clock.now_utc()
            )
        return "", final_version.SENT if sent else "沈黙"

    def _delivery_block_reason(self) -> str:
        """配信ゲート。発話を出せない理由を返す（出せるなら空文字）。

        正本③ の「配信ゲート（結果有り＋在席）」。見るのは在席だけで、会話の求めには掛けない（出-as §2.3）。

        **確かめたうえで掛けたタイマーとアラームが鳴った求めは通り抜ける**（知-n、知-q、`passes_gate`）。頼んだ本人が
        「静かな時間でも鳴らしていい」と言ったものなので、在席にも掛けない。音楽の知らせ（知-aa、`tonic`）も、この門はいつも通り抜ける。
        黙っている依頼は入口（`silence_hold.lifts`）で見るので、黙っているあいだに入口を通る機器はタイマーだけである。
        声を鳴らす dif も黙るかを見るが、止めるのは求めの外の声（閉じたあとの申し出、クレジットの知らせ）だけで、
        開いている求めの声は通す（`_say_aloud` の `through_silence`・環-aw 第 5 段）。
        """
        agent = self._agent
        if getattr(self._req, "passes_gate", False):
            return ""
        # 「黙っていて」の依頼は**入口**で見る（`_swallow_if_unheard`・情-h・2026-09-16）。以前は
        # ここ（出口）で止めていたので、発話ごとに求めが立って調停・主LLM が回ってから止まり、
        # 他人への返事を通す例外（案イ）も入り込んだ。黙っているあいだに求めが立つのは解く
        # きっかけ（タイマーが鳴る・本人の「話していい」・止める頼み）だけで、それは通す。
        # **会話の求めは在席で止めない**（出-as §2.3・2026-09-26）。名前で呼ばれた・打たれた窓の中なので、
        # カメラに映っていなくても相手は居る。在席で止めるのは、情動が自分から話しかけるときだけ（§2.1）。
        # 静穏時間の門は外した——夜に話さないことは情動の溜まり方（静穏時間の倍率）が持つ。
        if self._req.trigger_kind == "発話":
            return ""
        if not agent._someone_here():  # 顔ぶれか在席（知-ai）
            return "聞く相手が居ない"
        return ""

    async def _dispatch_arbiter_action(self, decision, *, utterance: str) -> None:
        """調停が選んだ調べもの（see・look・recall・検索・道具）を投げる。

        投げる前につなぎは言わない（出-aq 段 7）。答えまで 5 秒かかったときだけ、待ちの知らせが言う。
        `see`・`look` は帰りの判断も調停がするので、誰が出したかを控える（`_decide`）。
        """
        tool_input = _tool_input_of(decision)
        action = decision.action
        poses = getattr(self._agent, "_poses", None) or []
        if action == "see" and asks_to_turn(poses, utterance) and self._target_in_words(utterance):
            # 「正面向いて」に首を動かさず撮り、「向きました」と答えた（知-m・2027-01-02 実機 09:24）。
            logger.info("event-loop 向く所を名指しされたので、see ではなく look にする")
            action = "look"
        if action == "look":
            tool_input = self._fill_look_target(tool_input, said=utterance)
        if action in _CAMERA_ACTIONS:
            self._req.see_by = "調停"
        self._start_lookup(utterance, tool_input, action=action)

    # ── 黙っているあいだ（情-h）────────────────────────────────────────────

    async def _swallow_if_unheard(self, trigger: "Trigger") -> bool:
        """入口の門：聞けないものは求めを立てない。見る順は耳 → 口（ウの 3 の改め・2026-11-14・本人の決定）。

        - **耳の入口**（`_ear`・`_ear_drops`）：音楽の言葉だけ通す／タイマーの言葉だけ通すにいれば、通さない声をいちばん先で
          黙って捨てる（画面に知らせず、記録もしない。以前は書き起こしの側の声の門が捨てていた）。
        - **知らない声**（知-ar）：声を登録した誰にも基準まで届かない声は、耳の次に捨てる（基準が未設定なら効かない）。
        - **タイマー**（`_timer_gate`）：耳がタイマーで閉じているか、口がタイマーで黙っているときは、名前つきの声と窓の中の
          声を Jev に **1 回だけ** 聞き（宛先とタイマーへの問い）、タイマーへの問いなら通す。控えたものは渡さない。
        - **黙っているよう頼まれている**（情-h）：会話入力・機器・情動のどれも O に残して器
          （`_muted`・`silence_hold`）に控えるだけにする。通すのは解くきっかけだけ（`lifts`）。控えたものは
          聞けるようになった最初の求めへ渡す（`_pending_heard` → `Request.heard_while_silent`）。
        - **窓の外の入力**（出-as 段 3・出-au 段 1-2）：声もキーボードも捨てる。誰も見えないのに声がしたのは
          見に行く理由なので、SEEKING を押し上げる（案ア）。タイマーの操作の言葉にも名前が要る（窓の中なら要らない）。

        会話入力はここを `push_utterance` から**届いた時刻で**通る（駆動体は会話入力をもう一度は見ない）。耳の状態と
        黙っているかは、ここで 1 回だけ読む。名前で呼ばれたか（`Trigger.named`）もここで決める。
        """
        from ..core.silence_hold import lifts
        from ..core.wake_strictness import is_name_only, is_name_repeat, near_name_only
        from ..core.wake_window import fix_name, heard_name
        from ..silence_state import is_silenced

        try:
            # 黙っている依頼の控えを戻し終えてから読む（再起動のすぐあと・第 2 段 項目 4）。
            await self._paju().start()
        except Exception:  # noqa: BLE001
            logger.warning("event-loop 状態図を始められなかった", exc_info=True)
        now = time.time()
        names = list(getattr(self._agent.config, "agent_names", None) or [])
        tentative: "float | None" = None
        name_only = False  # 声で名前だけ（1 字違いは直した形で見る・知-bs）
        near_alone = False  # そのうち 1 字違いの名前だけの声
        ear = EAR_OPEN
        # 1 字違いの名前で、宛先と一緒に聞いたタイマーへの問いの答え（Jev を 1 回にする・この求めの中だけで持つ）
        asked_timer: "bool | None" = None
        # 黙っているかは、状態図の依頼を処理した時刻で決める（期限の仕事が送るより前でも、過ぎていれば聞く）。
        req = None
        with contextlib.suppress(Exception):  # 読めなければ黙っていない扱い（前と同じ）
            req = self._paju().silence_request()
        silenced = is_silenced(req, now=now)
        timer_silence = silenced and (getattr(req, "reason", "") or "").startswith("timer:")
        if trigger.kind == "会話入力" and trigger.source == "voice":
            # 耳の入口がいちばん先（ウの 3 の改め）。歌詞やテレビの声で、知らない声の気配や情動を動かさない。
            ear = await self._ear()
            if self._ear_drops(trigger, ear, names):
                trigger.ear_dropped = True
                logger.info(
                    "event-loop 耳の入口が「%s」なので捨てた（%d 字）",
                    ear,
                    len(trigger.query or ""),
                )
                self._keep_name_like(trigger, "耳の入口")
                return self._swallowed(trigger)
            if self._voice_stranger(trigger.voice):
                # **知らない声は無条件に捨てる**（知-ar）。名前・黙っていての依頼・窓より前。気配として SAFETY だけ上げる。
                await self._nudge_by_voice(trigger, stranger=True)
                return self._swallowed(trigger)
        if trigger.kind == "会話入力":
            # 口と窓の持ち主は、耳の入口と知らない声のあと、考えているあいだの門と、名前と窓を読むどの門よりも先に見る。
            # 端末の求めを考えているあいだ（耳は聞かない）も、家の名前の声に話し中の音を返すため（端-b 段 1-は）。
            mouth = await self._mouth_gate(trigger, names)
            if mouth is not None:
                return mouth
        if trigger.kind == "会話入力" and trigger.source == "voice":
            if self._deaf_to(trigger):
                # 考えているあいだの声は、名前があっても捨てる（環-aw 決定ト、モ）。打ち切りより前なので、調べかけも止めない。
                # 知らない声の気配（SAFETY）は残すので、その後に置く。
                logger.info(
                    "event-loop 考えているあいだの声なので捨てた（%d 字、%s）",
                    len(trigger.query or ""),
                    self._paju().describe(),
                )
                self._keep_name_like(trigger, "考えているあいだ")
                return self._swallowed(trigger)
            if self._own_voice_overlap(trigger):
                # パジュが声を出していたあいだに始まった、家族でない声は、自分の声を拾ったものとして捨てる。書き起こしが届くのは
                # 耳が開いてからなので、考えているあいだの門を通る（出-ev・実機 12/16 17:46・2026-12-17 本人の決定）。
                logger.info(
                    "event-loop 話しているあいだに始まった家族でない声なので捨てた（%d 字・話し終える %.1f 秒前から）",
                    len(trigger.query or ""),
                    get_shared_voice_guard().spoke_until - self._arrival(trigger),
                )
                self._keep_name_like(trigger, "話しているあいだに始まった家族でない声")
                return self._swallowed(trigger)
        if trigger.kind == "会話入力":
            if trigger.source == "voice" and is_name_repeat(trigger.query, names):
                # 名前だけの繰り返しは想定外（2026-10-07 本人の決定）。窓が開いていても、値に関わらず捨てる。
                logger.info(
                    "event-loop 名前の繰り返しなので捨てた（%d 字）", len(trigger.query or "")
                )
                await (
                    self._nudge_by_name()
                )  # 窓は開けないが、情動は動かす（出-ch 段 3・本人の決定タ）
                self._keep_name_like(trigger, "名前の繰り返し")
                return self._swallowed(trigger)
            trigger.named = heard_name(trigger.query, names)
            if trigger.source == "voice" and not trigger.named:
                # 名前の聞こえなかった声だけ、仮の呼びかけの続きかを見る。名前の聞こえた声は名前の基準で決める（宛先を 2 度
                # 聞かない・知-bs）。続きかは届いた時刻で決めるので、状態ではなく届いた時刻を読む。
                tentative = self._paju().tentative_since()
            near = (
                trigger.named and trigger.source == "voice" and near_name_only(trigger.query, names)
            )
            # 完全な名前は `fix_name` で変わらないので、名前だけかは直した形で 1 度だけ見る。
            name_only = trigger.source == "voice" and is_name_only(
                fix_name(trigger.query, names)[0], names
            )
            near_alone = near and name_only
            window_open = self._paju().window_open_at(self._arrival(trigger))
            if near_alone:
                # 1 字違いの名前だけの声（「アジュー」）は、Jev に聞かず、名前で呼ばれたことにもしない。名前だけの道で仮の
                # 呼びかけとして預ける（知-bs・2026-11-02・本人の決定ア）。名前だけの言葉には宛先を決める材料がほとんど無い。
                # 窓が開いていても返事に回さない。
                trigger.named = False
            elif near and window_open:
                # 窓の中の 1 字違いは、名前の証拠にしない。名前の無い言葉と同じに宛先の判定を通す（出-db 段 D・
                # 2026-10-25・本人の決定 3-c）。聞き違えた名前の直し（知-ap）だけは行う（`near_name`）。
                trigger.named = False
                trigger.near_name = True
            elif trigger.named and trigger.source == "voice" and not window_open:
                near_ok = False
                if near:
                    # 1 字違いでだけ当たった名前は、宛先を Jev に確かめてから窓を開ける（出-db 段 D・本人の決定 3-c）。
                    # 以前は言葉の意味を聞いていた（出-ch サ）が、言葉だけでは本物と崩れた声が分からなかった。
                    # Jev が答えなければ捨てる（崩れた音で窓を開けない）。名前がそのまま当たるときは待たない。
                    # タイマーの決まりが効くときは、タイマーへの問いも同じ 1 回で聞く（ウの 3 の改め）。
                    started = time.monotonic()
                    if ear == EAR_TIMER or timer_silence:
                        got = await self._ask_entrance(
                            trigger, addressee=True, timer=True, recent="", drop_unanswered=True
                        )
                        near_ok = got.to_paju == jev_judges.TO_PAJU
                        asked_timer = bool(got.timer_question)
                    else:
                        near_ok = await self._near_name_is_for_me(trigger)
                    logger.info(
                        "event-loop 1 字違いの名前の宛先を聞いた（%.2f 秒）",
                        time.monotonic() - started,
                    )
                trigger.named = self._wake_admits(trigger, names, near_ok=near_ok)
        # 人に頼まれて黙っているときは、耳がタイマーで閉じていても、いままでの枝で控える（本人の決定・見直しの指摘 1）。
        if trigger.kind == "会話入力" and (timer_silence or (ear == EAR_TIMER and not silenced)):
            # タイマーで耳が閉じている／口が黙っている（ウの 3 の改め・2026-11-14・本人の決定）。
            decided = await self._timer_gate(
                trigger,
                ear=ear,
                silenced=timer_silence,
                names=names,
                name_only=name_only,
                tentative=tentative,
                asked_timer=asked_timer,
                now=now,
            )
            if decided is not None:
                return decided
        elif silenced:
            assert req is not None
            lifted = lifts(
                trigger.kind,
                trigger.query,
                names=names,
                reason=getattr(req, "reason", "") or "",
            )
            if not lifted and await self._jev_releases(trigger, names, name_only=name_only):
                # Jev が許しと読んだ名前つきの声（情-u ウ）。確かめずにその場で黙るのを終え（ア）、解く言葉と同じに通す。
                # Jev を待つあいだに依頼が変わっていたら（期限・別の「黙って」）、解かずに控える。
                lifted = self._paju().silence_request() == req and await self._release_silence()
            if lifted:
                trigger.lifted = trigger.kind == "会話入力"  # 出-dz：調停に読み直させない
                if trigger.kind == "会話入力":
                    # 通した言葉（名前つきの「話していいよ」・名前つきのタイマーの操作の言葉・Jev が許しと読んだ声）への返事を声に
                    # するため、窓を開ける（出-as 段 6）。開けないと、返事が「窓が切れた後」になって独り言になる。
                    await self._paju().open_window(self._arrival(trigger))
                    trigger.window_session = self._wake_window().session  # 窓で受けた（環-ar 段 B）
                    self._pending_heard = self._take_muted()  # 解く言葉の求めがまとめの求めになる
                return False
            await self._note_muted(trigger, now)
            return self._swallowed(trigger)
        if trigger.kind == "会話入力" and trigger.source == "voice" and name_only:
            # 声で名前だけなら返事をしない。値が足りれば黙って窓を開け、続けて言う用件を名前なしで受ける。ふつうは
            # 名前のあとに用件が続く（出-ch 段 3・2026-10-16・本人の決定ア・カ）。呼ばれたことで情動はいつも動かす。
            if trigger.named:
                await self._paju().open_window(self._arrival(trigger))
                trigger.quiet_open = True
                state = "開けた"
            elif near_alone and self._paju().window_open_at(self._arrival(trigger)):
                state = "延ばさなかった"  # 窓の中の 1 字違いは名前の証拠にしない。窓の中なので預けもしない
            else:
                # 値が足りない名前と 1 字違いの名前は、仮の呼びかけとして届いた時刻を預ける。窓は開けず、返事もしない（知-bs）。
                await self._paju().call_tentatively(self._arrival(trigger))
                state = "開けず仮の呼びかけとして預けた"
            # 値は捨てても残す（実機で貯めて見直す・出-ch）。本文は出さない。
            logger.info(
                "event-loop 名前だけ%sなので黙って窓を%s（%d 字・無音らしさ %s・確かさ %s）",
                "（1 字違い）" if near_alone else "",
                state,
                len(trigger.query or ""),
                trigger.no_speech,
                trigger.logprob,
            )
            if not trigger.named:
                self._keep_name_like(trigger, "名前だけ（窓を開けなかった）")
            await self._nudge_by_name()
            return self._swallowed(trigger)
        if trigger.kind == "会話入力":
            # タイマーの操作の言葉（止めて・一時停止・再開）にも**名前が要る**（出-au 段 1-2・`設計方針_判定の段`
            # §2.1）。以前は名前が無くても通していたが（出-ab）、そのころの「打ち切りには名前が要る」決まりにそろえた
            # （名前で打ち切ることは環-aw 決定ホでやめた）。窓の中なら名前は要らない（タイマーで黙っていても、`_timer_gate`・案 2）。
            if self._music_word_while_playing(trigger):
                # 鳴っているあいだの音楽の言葉は、名前が無くても受ける（出-cp・2026-10-15・本人の決定ア）。マイクの関門は
                # 通しているのに、ここで捨てて止まらなかった（10/14 23:21）。**窓は開けない**——開けるとテレビや家族の話も
                # 10 秒受ける。家族どうしかも聞かない（「ストップ」は短く、家族どうしと読まれやすい）。返事は頼まれたことへの
                # 返事なので、窓を見ずに話す（出-bj）。
                logger.info(
                    "event-loop 音楽の言葉なので名前なしで受けた（%d 字）", len(trigger.query or "")
                )
                # 窓を開けずに受けたので、仮の呼びかけを捨てる。残すと、残りの 10 秒のテレビの声にも名前を付けて宛先を聞く（知-bs）。
                await self._paju().drop_tentative()
                if self._muted:
                    self._pending_heard = self._take_muted()
                return False
            admitted = await self._wake_window_admits(trigger)
            if not admitted and await self._follows_tentative_call(trigger, tentative, names):
                trigger.named = True  # 名前で呼ばれた用件として受ける（知-bs）
                admitted = await self._wake_window_admits(trigger)
            if not admitted:
                # **窓の外の入力は捨てる**（出-as 段 3）。返事はしない——呼ばれていない話は聞いて
                # いないのと同じ。家族どうしの話や食事のあいさつにまで返事をしていた（実機 09-26）。ただし、家族の声で
                # ほかの家族の呼び名が出た言葉だけは「聞こえた」として残す（記-ae 段 4・2026-11-23 本人の決定）。
                logger.info("event-loop 窓の外の入力なので捨てる：%s", chars(trigger.query))
                # 家族の声でほかの家族の名が出たら残す（記-ae 段 4）
                self._keep_family_talk(trigger)
                self._keep_name_like(trigger, "窓の外")
                await self._nudge_by_voice(trigger)
                return self._swallowed(trigger)
            trigger.window_session = self._wake_window().session  # 窓で受けた（環-ar 段 B）
            if not trigger.named:
                if trigger.source == "voice" and await self._between_family(trigger):
                    # **パジュ宛てでない話は受けない**（家族どうし・どこにも向いていない・出-au 段 5-2・出-db 段 C）。窓の外の入力と
                    # 同じく、何も起こさない。
                    logger.info(
                        "event-loop パジュ宛てでないので受けない（%d 字）", len(trigger.query or "")
                    )
                    self._keep_family_talk(trigger)  # 家族どうしの話（記-ae 段 4）
                    self._keep_name_like(trigger, "パジュ宛てでない")
                    return self._swallowed(trigger)
                await self._paju().extend_window(self._arrival(trigger))
        relay = trigger.notice.relay if trigger.notice is not None else None
        # 黙っていたあいだの家の言葉は、家の求めへ渡す。端末へ伝える求めには載せない（環-bz）
        if self._muted and not (relay is not None and relay.device):
            self._pending_heard = self._take_muted()
        return False

    async def _mouth_gate(self, trigger: "Trigger", names: "list[str]") -> "bool | None":
        """口と窓の持ち主の門（端-b 段 1-ろ・課題9 §7.4）。捨てた（真）・通した（偽）・この先の門に任せる（None）を返す。

        排他の仕組みは窓だけである。窓が開いていて持ち主が別の口なら、その口の言葉は名前があっても断る（窓は開け直さず、
        延ばさず、持ち主も変えない）。家の言葉はこの先の門（耳・知らない声・黙っている・窓）に任せる。

        端末の言葉は、端末の中で名前の合図を聞いてあるので受け、窓をその端末のものとして開ける。名前で呼ばれた言葉とするのは、
        文頭に名前があるときだけ（会話が続くあいだの名前の無い言葉は、家の声と同じく扱う）。
        耳の入口と家の黙っている依頼は家の音と声の決まりなので見ない（b4：黙っているあいだも端末には返事をし、黙るのは
        解かない）。家で控えた言葉は、家の求めへ渡すものなので取らない。
        """
        at = self._arrival(trigger)
        owner = self._paju().window_owner_at(at)
        if owner is not None and owner != trigger.device:
            # 話し中の音は、窓が空いていれば窓を開けた家の言葉（名前で起こせる声・キーボード）にだけ鳴らす（仮）。名前だけの
            # 繰り返しは窓を開けないので鳴らさない。
            from ..core.wake_strictness import is_name_repeat

            addressed = trigger.source != "voice" or (
                not is_name_repeat(trigger.query, names)
                and self._wake_admits(trigger, names, log=False)
            )
            return self._refuse_other_mouth(trigger, owner, addressed=addressed)
        if not trigger.device:
            return None
        # 名前で呼ばれたかは、家の声と同じく文頭の名前で見る。端末は返事のあと 10 秒、名前の無い言葉も送るので、いつも呼ばれた
        # とすると、締めの言葉を読み直して返し、崩れた言葉に聞き返す（2026-12-12 本人の決定・端末の言葉も黙るかを判定する）。
        from ..core.wake_window import heard_name

        trigger.named = heard_name(trigger.query, names)
        # 名前の無い言葉は、端末が会話の続きと見て送ったもの。機体の窓は返事の字を送ったときから数え、端末は声を鳴らし終えて
        # から数えるので、機体の窓が切れたあとに届くことがある（2026-12-12 実機で 0.5 秒）。同じ端末の前の会話の続きとして
        # 受ける（ほかの口が窓を開けたあとなら、`WakeWindow.open` が新しい会話にする）。続きとみなすのは、窓が切れてから
        # `DEVICE_LATE_SEC` まで（名前だけで呼んだ続きや打った字が、長くたってから昔の会話に戻らないように）。
        late = at - self._wake_window().until
        await self._paju().open_window(
            at, owner=trigger.device, resume=not trigger.named and late <= DEVICE_LATE_SEC
        )
        trigger.window_session = self._wake_window().session  # 窓で受けた（環-ar 段 B）
        return False

    def _owned_by_another(self, trigger: "Trigger") -> bool:
        """言葉を列から取り出すとき、窓がいま別の口のものなら断る（真・端-b 段 1-ろ）。

        門で受けてから取り出すまでに（待たせているあいだ、門の中で Jev を待つあいだ）、窓が閉じて別の口が開け直していることが
        ある。門で受けたときの持ち主のまま答えると、窓の持ち主でない口と話すことになる。窓が閉じていれば断らない
        （門で受けた言葉の続き）。
        """
        if trigger.kind != "会話入力":
            return False
        owner = self._paju().window_owner_at(time.monotonic())
        if owner is None or owner == trigger.device:
            return False
        # 門を通った言葉なので、家の言葉ならパジュに話しかけた言葉として話し中の音を返す（仮）。
        return self._refuse_other_mouth(trigger, owner, addressed=True, waited=True)

    def _refuse_other_mouth(
        self, trigger: "Trigger", owner: str, *, addressed: bool, waited: bool = False
    ) -> bool:
        """窓が別の口（`owner`）のものなので、その言葉を断る（真を返す・端-b 段 1-ろ・1-は）。門と取り出しの 2 か所が呼ぶ。

        端末の言葉なら、その端末へ「断った」を返す（`_swallowed`）。家でパジュに話しかけた言葉（`addressed`）なら、家で
        話し中の音を鳴らす（課題9 §7.4「家での断り方」）。家が黙っているあいだと、家の声が話しているあいだ（端末の窓の
        あいだの家の情動の声・自分の声の聞こえ返しに鳴らさず、声に重ねない）は鳴らさない（仮）。鳴り終わりは待たない。
        """
        logger.info(
            "event-loop %s%sの言葉は、窓が%sのものなので断る（%s、%s）",
            "待たせた" if waited else "",
            "端末" if trigger.device else "家",
            "端末" if owner else "家",
            chars(trigger.query),
            self._paju().describe(),
        )
        if (
            not trigger.device
            and addressed
            and self._paju().voice_state() != "speaking"
            and not self._home_silenced()
        ):
            logger.info("event-loop 家で話し中の音を鳴らす")
            try:
                self._dif.play_busy()
            except Exception:  # noqa: BLE001
                logger.warning("event-loop 話し中の音を鳴らせなかった", exc_info=True)
        return self._swallowed(trigger)

    def _home_silenced(self) -> bool:
        """家が黙っているよう頼まれているか（読めなければ黙っていない扱い・門と同じ）。"""
        from ..silence_state import is_silenced

        try:
            return is_silenced(self._paju().silence_request(), now=time.time())
        except Exception:  # noqa: BLE001
            return False

    def _same_mouth(self, trigger: "Trigger") -> bool:
        """その言葉が、いまの求めと同じ口から届いたか（端-b 段 1-ろ）。口の違う言葉は、言い足しにも確認の答えにもしない。"""
        return trigger.device == self._req_device()

    def _device_clock(
        self, action: str, tool_input: dict, query: str, intent_id: str | None, index: int
    ) -> None:
        """端末の求めのタイマーとアラームを、頼んだ端末の時計アプリへ送る（端-c c6a・b2）。

        家のタイマーとアラームには入れない（家で鳴らさず、家の確認も黙りも置かない）。機体は端末の時計に掛かったかを
        知らないので、返りは「頼んだ」と書く（掛からなければ端末の画面に出る）。
        """
        from ..core.device_clock import clock_order

        now = (self._req.began_at or datetime.now()).astimezone()
        order = clock_order(action, tool_input, now=now)
        if action in self._req.spent_actions:
            # 1 つの求めで 1 回まで。家のタイマーは「同時に 1 本」で掛け直しを止めるが、端末の時計は機体から見えない
            result, failed = "この頼みでは、もう端末の時計アプリに頼んである。掛け直さない", True
        elif isinstance(order, str):
            result, failed = order, True
        else:
            kind, payload = order
            self._to_device(kind, payload)
            self._req.spent_actions.add(action)
            logger.info("event-loop 端末の時計アプリへ%sを頼んだ", kind)
            sec = payload["seconds"] if kind == "timer" else 0
            length = f"{sec // 60} 分" + (f" {sec % 60} 秒" if sec % 60 else "")
            what = (
                f"{length}の「{payload['label']}」のタイマー"
                if kind == "timer"
                else f"{payload['hour']}:{payload['minute']:02d} の「{payload['label']}」のアラーム"
            )
            result, failed = (
                f"頼んだ端末の時計アプリに、{what}を頼んだ（家では鳴らない・止めるのは端末の時計で）",
                False,
            )
        self._triggers.put_nowait(
            Trigger(
                kind="完了",
                query=query,
                result=result,
                intent_id=intent_id,
                index=index,
                failed=failed,
            )
        )

    def _in_car(self) -> bool:
        """車の中だと添えた端末の求めか（課題9 §8.15）。"""
        place = self._device_place()
        return place is not None and place.in_car

    def _device_destination(
        self, tool_input: dict, query: str, intent_id: str | None, index: int
    ) -> None:
        """言われた行き先を、頼んだ車の端末の画面へ渡す（課題9 §8.15・2026-12-26 本人）。名前はログに出さない。

        所要時間を引いて出すのは端末で、機体は知らない。届いたかも知らないので「頼んだ」と書く。名前が無いのは失敗にしない
        （失敗にすると、言い足された行き先をこの求めで渡せない）。
        """
        in_car = self._in_car()
        order = destination_order(tool_input) if in_car else "車の中の端末からしか使えない"
        if isinstance(order, str):
            result = order
        else:
            self._to_device("destination", order)
            logger.info(
                "event-loop 端末の画面へ行き先を%sよう頼んだ", "出す" if order["name"] else "消す"
            )
            result = (
                f"車の画面に、行き先「{order['name']}」を出すよう頼んだ（所要時間は画面に出る）。"
                "「画面に出すね」と短く伝えるだけにして、分や距離は言わない"
                if order["name"]
                else "車の画面の行き先を、消すよう頼んだ"
            )
        self._triggers.put_nowait(
            Trigger(
                kind="完了",
                query=query,
                result=result,
                intent_id=intent_id,
                index=index,
                failed=not in_car,
            )
        )

    async def _device_music(
        self, action: str, tool_input: dict, query: str, intent_id: str | None, index: int
    ) -> None:
        """端末の求めの音楽を、頼んだ端末の Spotify で開く（端-c c6b 段 1・b2）。

        探し方は家と同じ（`MusicTool.find`）で、家では鳴らさない（`_play` を通らないので、spotifyd も家の機器も、鳴っている
        印も音量も触らない）。ランダムか順番かは端末の Spotify に任せる。名前が無ければ、家の続きをかけず、端末の Spotify を
        開くだけにする。機体は端末で鳴ったかを知らないので、返りは「開く」と書く。
        """
        from ..core import music_rules
        from ..core.completion_kind import OPENED_ON_DEVICE

        tool = getattr(self._agent, "_music_tool", None)
        said = str(tool_input.get("name") or "").strip()
        uri: "str | None" = None
        if action in self._req.spent_actions:
            result = "この頼みでは、もう端末の Spotify に頼んである。頼み直さない"
        elif tool is None:
            result = "音楽の道具が無い"
        elif not said or music_rules.means_no_name(said):
            uri, result = "", f"{OPENED_ON_DEVICE}を開く（何をかけるかは端末で選んでもらう）"
        else:
            found = await tool.find(tool_input)
            if isinstance(found, str):
                result = found
            else:
                heading, uri, _shuffle = found
                result = f"{heading}、{OPENED_ON_DEVICE}で開く（家では鳴らさない・再生は端末で押してもらう）"
                if tool_input.get("order"):
                    result += "。ランダムか順番かは端末の Spotify のまま（機体からは変えられない）"
                if not re.fullmatch(r"spotify:[!-~]+", uri):
                    # 端末は Spotify の URI しか開かない（`Wire`）。送っても開かないのに「開く」と言わない
                    logger.warning("event-loop 端末の Spotify で開けない URI だった")
                    uri, result = None, "見つけたものは、端末の Spotify で開けない形だった"
        if uri is not None:
            self._to_device("music", {"uri": uri})
            self._req.spent_actions.add(action)
            logger.info("event-loop 端末の Spotify へ%sを頼んだ", "曲" if uri else "開くこと")
        self._triggers.put_nowait(
            Trigger(
                kind="完了",
                query=query,
                result=result,
                intent_id=intent_id,
                index=index,
                failed=uri is None,
            )
        )

    def _home_only(self, action: str) -> bool:
        """端末の求めで使わない道具か（家で音が出る・家で聞いた確認の答え・`_HOME_ONLY_ACTIONS`・端-b 段 1-ろ-2・仮）。"""
        return bool(self._req_device()) and action in _HOME_ONLY_ACTIONS

    def _req_device(self) -> str:
        """いまの求めの口（家は空）。殻だけの器（試験）でも落ちない。"""
        device = getattr(self.__dict__.get("_req"), "device", "")
        return device if isinstance(device, str) else ""

    def _device_place(self) -> "Where | None":
        """端末の求めに端末が添えた居場所（`core/device_place.Where`・2026-12-13）。家の求め・添えていなければ None。

        一言は話し手の欄（`generator._present_ctx`）に添えるので、主LLM・調停の書き手・Jev が読み、Jev の文は調停の記録として
        DB に残る（本人「DBに記録したりJevの判断には必要」）。市区町村のコードは天気の道具に渡す。ログには出さない。
        """
        if not self._req_device():
            return None
        got = getattr(self.__dict__.get("_req"), "place", None)
        return got if isinstance(got, Where) else None

    def _device_speaker(self) -> "tuple[str | None, str] | None":
        """端末の求めの話者（人物 id と呼び名）。家の求めなら None（端-b 段 1-ろ-3・b3）。

        端末で押した話者は求めが持ち、家の話者の状態（顔ぶれ・明示の話者・話者の時刻）には書かない。求めのあいだは
        寿命で切れない。家族に当たらない名前や名前の無い端末は `(None, "")`（誰か分からない）で、家の話者を借りない。
        求めが閉じたら None（求めの話者は閉じる所で外す）。話者を読む口（`speaker_known`・想起の面・会話の書き手・呼び名・
        口調）は、ここを先に見る。
        """
        if not self._req_device():
            return None
        got = getattr(self.__dict__.get("_req"), "speaker", None)
        return got if isinstance(got, tuple) else None

    def _resolve_device_speaker(self, name: str) -> "tuple[str | None, str]":
        """端末で押した名前を（人物 id、呼び名）に引く。求めの始めに 1 回だけ（人物表を毎回引かない）。

        呼び名は家の顔ぶれと同じ（`get_person_name`）。当たらなければ (None, "")。
        """
        pid = None
        if name:
            with contextlib.suppress(Exception):
                found = self._agent._pmm.find_person_id_by_name(name)
                pid = found if isinstance(found, str) and found else None
        if pid is None:
            if name:
                logger.info(
                    "event-loop 端末の話者が家族に当たらないので、誰か分からないとして受ける"
                )
            return None, ""
        call = name
        with contextlib.suppress(Exception):
            got = self._agent._pmm.get_person_name(pid)  # 家の顔ぶれと同じ呼び名にそろえる
            call = got if isinstance(got, str) and got else name
        return pid, call

    def _recall_people(self) -> "list[str] | None":
        """思い出す道具が記憶を引く人。家の求めは None（顔ぶれ）、端末の求めは端末の話者だけ（端-b 段 1-ろ-3）。"""
        device = self._device_speaker()
        if device is None:
            return None
        return [device[0]] if device[0] else []

    def _speaker_id_and_name(self) -> "tuple[str | None, str]":
        """いまの話者の人物 id と、同じ id から引いた名前（期待の 1 行で、ある人の割合に別の人の名前を付けないため）。"""
        device = self._device_speaker()
        if device is not None:
            return device[0], device[1]
        pid = self._agent._pmm.current_speaker_id
        name = ""
        if pid:
            with contextlib.suppress(Exception):
                name = str(self._agent._pmm.get_person_name(pid) or "")
        return pid, name

    def _speaker_id(self) -> "str | None":
        """いまの求めの話者の人物 id（想起の面）。端末の求めは端末の話者、家の求めは家の話者。"""
        device = self._device_speaker()
        if device is not None:
            return device[0]
        return self._agent._pmm.current_speaker_id

    def _recall_faces(self) -> "str | tuple[str, ...]":
        """想起がどの面を引くか。いまの話者の id。この求めか、続いている窓の会話でほかの人も話していれば、その人たちの id を
        後ろに並べる（記-ao）。

        2 人で相談しているとき、もう 1 人とだけ話した記憶も候補に入れるため。いまの話者が分からなければ、パジュ自身の面を先頭に
        置き、ほかに話した人の面を続ける（本人・2026-12-26）。端末の求めは 1 つの面だけを引く。個人の記録を開く判定
        （`_record_askers`）は、窓へ広げない。
        """
        main = self._speaker_id() or AGENT_SELF_ID
        if self._req_device():
            return main
        now, me = self._current_speaker_name(), self._me()
        talk = self._talk_of(self._req.window_session)
        spoke = [_talk_line_parts(line)[0] for line in talk.lines] if talk is not None else []
        found: "list[str | None]" = []
        try:
            for n in dict.fromkeys((*self._request_speakers(), *spoke)):
                # パジュの行（宛先つきの「パジュ（パパへ）」も）と、誰か分からない声の「相手」は、話した人に数えない
                if n and n != now and n.split("（", 1)[0] not in (me, "相手"):
                    found.append(self._agent._pmm.find_person_id_by_name(n))
        except Exception:  # noqa: BLE001 — 引けなければ、いまの話者の面だけで思い出す（答えは落とさない）
            logger.warning("event-loop 話したほかの人の面を引けなかった", exc_info=True)
        faces = tuple(dict.fromkeys((main, *(p for p in found if p))))
        return faces if len(faces) > 1 else main

    async def _ear(self) -> str:
        """耳の入口のいまの状態（`設計方針_パジュの状態` §3.1）。持ち主はタイマーと音楽で、`agent.mic_gate_reason` が
        その場で計算する。列から出た時刻に、入口で 1 回だけ読み、状態図の入口へ写してから、写しで判定する（決定ガ、ギ）。
        読めなければ開いている。"""
        try:
            reason = self._agent.mic_gate_reason()
        except Exception:  # noqa: BLE001
            logger.warning("耳の入口の状態を読めなかった（開いている扱い）", exc_info=True)
            reason = ""
        sm = self._paju()
        await sm.copy_gate(reason if isinstance(reason, str) else "")
        return sm.gate()

    def _ear_drops(self, trigger: "Trigger", ear: str, names: "list[str]") -> bool:
        """耳の入口で捨てる声か（ウの 3 の改め・2026-11-14・本人の決定）。長さでは切らない。

        - 音楽の言葉だけ通す：名前の無い声のうち、音楽の操作の言葉とプレイリスト名でないもの。窓の中でも捨てる。
        - タイマーの言葉だけ通す：名前の無い声で、窓の外で、仮の呼びかけの続きでもないもの。窓の中の声と名前つきの声は、
          この先の決まり（`_timer_gate`）が決める。
        """
        from ..core.timer_rules import is_control_word
        from ..core.wake_window import heard_name

        if ear == EAR_OPEN or heard_name(trigger.query, names):
            return False
        if ear == EAR_MUSIC:
            from ..core.music_rules import is_music_word

            return not is_music_word(trigger.query or "", self._music_table_now())
        if is_control_word(trigger.query):
            return False  # 名前の無い操作の言葉は耳では捨てない（窓の中ならタイマーの入口、窓の外なら情動を押し上げて捨てる）
        at = self._arrival(trigger)
        if self._paju().window_open_at(at):
            return False
        return not self._follows_tentative(at, self._paju().tentative_since())

    async def _timer_gate(
        self,
        trigger: "Trigger",
        *,
        ear: str,
        silenced: bool,
        names: "list[str]",
        name_only: bool,
        tentative: "float | None",
        asked_timer: "bool | None",
        now: float,
    ) -> "bool | None":
        """タイマーで耳が閉じている（`EAR_TIMER`）か、口がタイマーで黙っているときの入口（ウの 3 の改め・2026-11-14・
        本人の決定・`設計方針_タイマー` §9）。捨てた（真）・通した（偽）・この先のいつもの決まりに任せる（None）を返す。

        - 名前つきの操作の言葉と、窓の中の名前の無い操作の言葉：黙っていれば解く（`lifts`・案 2）。黙っていなければ、
          いつもの決まりへ。
        - 名前の無い操作の言葉：黙っていなければ、いつもの決まり（窓の中なら宛先）へ。
        - 名前だけの声：いつもの決まり（黙って窓を開ける、または仮の呼びかけにする）へ。黙っていても控えない。
        - それ以外の名前つきの声と、窓の中か仮の呼びかけの続き（10 秒）の名前の無い声：Jev に **1 回だけ** 聞く
          （宛先が要れば宛先も同じ 1 回で）。パジュ宛てでタイマーへの問いなら通す。窓を開け、溜めたものは渡さない
          （本人「溜まったものは使わないでおいて」）。
        - 通さないもの：耳が閉じていれば記録なしで捨てる（いままでの声の門と同じ）。耳が開いていれば控える。
        """
        from ..core.silence_hold import lifts
        from ..core.silence_rules import is_release
        from ..core.timer_rules import is_control_word

        query = trigger.query or ""
        voice = trigger.source == "voice"
        at = self._arrival(trigger)
        window_open = self._paju().window_open_at(at)
        in_window = voice and window_open
        follows = (
            voice and not trigger.named and not in_window and self._follows_tentative(at, tentative)
        )
        lift = silenced and lifts(trigger.kind, query, names=names, reason="timer:")
        released = False
        if silenced and not lift and is_release(query):
            # 「話していいよ」の形の名前つきの声は Jev に許しかを聞き、許しならタイマーごと解く（2026-11-21 本人の決定 A・
            # 「タイマー毎解く」）。ほかの名前つきの声（タイマーへの問い）は下のいつもの決まりで、Jev の許しは聞かない。
            before = self._paju().silence_request()
            if await self._jev_releases(trigger, names, name_only=name_only, timer=True):
                # 待つあいだに依頼が変わっていたら（別のタイマー・人の「黙って」）解かない。取り消せなければ黙ったまま控える
                if self._paju().silence_request() != before or not await self._release_silence(
                    timer_too=True
                ):
                    return await self._timer_gate_refuses(trigger, ear=ear, now=now)
                released = lift = True
        unnamed_stop = (
            silenced
            and not lift
            and not trigger.named
            and (window_open or follows)
            and is_control_word(query)
        )
        if unnamed_stop and voice:
            # 窓の中か仮の呼びかけの続きの名前の無い操作の言葉は、宛先を 1 回だけ聞き、パジュ宛てのときだけ解く（案 2 と
            # 見直しの指摘 1・2、2026-11-14・本人の決定）。家族どうしの「やめて」で沈黙を解かない。キーボードは聞かない。
            asked = replace(trigger, query=f"{names[0]}、{query}") if follows and names else trigger
            got = await self._ask_entrance(
                asked,
                addressee=True,
                timer=False,
                recent="" if follows else self._recent_for_judges(self._wake_window().session),
                drop_unanswered=True,
            )
            if got.to_paju != jev_judges.TO_PAJU:
                return await self._timer_gate_refuses(trigger, ear=ear, now=now)
        if unnamed_stop or lift:
            # 解く言葉（名前つきの操作の言葉・「話していいよ」・窓の中の操作の言葉）への返事を声にするため、窓を開ける（出-as 段 6）。
            logger.info(
                "event-loop タイマーの沈黙を%sで解いた（%d 字）",
                "名前の無い操作の言葉"
                if unnamed_stop
                else ("Jev が許しと読んだ言葉（タイマーごと）" if released else "解く言葉"),
                len(query),
            )
            # 出-dz：Jev が許しと読んで解いた「話していいよ」だけ、調停に読み直させない。名前つきの操作の言葉（止めて・再開）は
            # 動作が要るので、いままでどおり調停が読む。
            trigger.lifted = released
            await self._paju().open_window(at)
            trigger.window_session = self._wake_window().session  # 窓で受けた（環-ar 段 B）
            self._pending_heard = self._take_muted()  # 解く言葉の求めがまとめの求めになる
            return False
        if not silenced and is_control_word(query):
            return None
        if name_only:
            return None
        passes = False
        if trigger.named and asked_timer is not None:
            passes = asked_timer  # 1 字違いの名前で、宛先と一緒にもう聞いた
        elif trigger.named:
            passes = bool(
                (await self._ask_entrance(trigger, addressee=False, timer=True)).timer_question
            )
        elif in_window or follows:
            if follows:
                # 仮の呼びかけの続きは、頭に呼び名を付けて 1 字違いの名前と同じ宛先の判定に見せる（知-bs）。
                asked = replace(trigger, query=f"{names[0]}、{query}") if names else trigger
                got = await self._ask_entrance(
                    asked, addressee=True, timer=True, recent="", drop_unanswered=True
                )
            else:
                # 窓の中の名前の無い声は `_between_family` と同じ場面なので、Gemini の線も同じ（環-bi B1・見直しの指摘）。
                # Jev 1.16 の線はここで測っていないので渡さない（`WINDOW_LINES_TIMER`）。
                got = await self._ask_entrance(
                    trigger,
                    addressee=True,
                    timer=True,
                    recent=self._recent_for_judges(self._wake_window().session),
                    drop_unanswered=True,
                    window_lines=jev_judges.WINDOW_LINES_TIMER,
                )
            passes = got.to_paju == jev_judges.TO_PAJU and bool(got.timer_question)
        if passes:
            await self._paju().open_window(at)
            trigger.window_session = self._wake_window().session  # 窓で受けた（環-ar 段 B）
            logger.info("event-loop タイマーへの問いなので通す（%d 字）", len(query))
            return False
        return await self._timer_gate_refuses(trigger, ear=ear, now=now)

    async def _jev_releases(
        self, trigger: "Trigger", names: "list[str]", *, name_only: bool, timer: bool = False
    ) -> bool:
        """黙っているあいだの名前つきの声が、また話してよいと許しているか（情-u ウ・2026-11-21 本人の決定 A）。

        聞くのは、入口が名前で呼ばれたと決めた声（`trigger.named`。1 字違いの名前や、厳しい段で退けた声は入らない）で、
        名前だけでない声だけ。人の沈黙では名前つきの声をみな聞き、タイマーの沈黙（`timer`）では呼び手が「話していいよ」の
        形の声だけを渡す。Jev が答えないとき、人の沈黙では字の形（`is_release`）で決め、タイマーの沈黙では解かない
        （タイマーを消さない）。
        """
        from ..core.silence_rules import is_release

        if trigger.kind != "会話入力" or not names or not trigger.named or name_only:
            return False
        agent = self._agent
        query = trigger.query or ""
        try:
            got = await jev_judges.judge_release(
                getattr(agent, "_jev", None),
                text=query,
                names=names,
                min_p=float(agent.config.silence_release_min),
                timer=timer,
            )
        except Exception:  # noqa: BLE001
            logger.warning("黙るのを解く許しを Jev に聞けなかった", exc_info=True)
            got = None
        if got is None:
            return (not timer) and is_release(query)
        return got

    async def _timer_gate_refuses(self, trigger: "Trigger", *, ear: str, now: float) -> bool:
        """タイマーの入口で通さない声：耳がタイマーで閉じていれば記録なしで捨て、耳が開いていれば控える。"""
        if ear == EAR_TIMER:
            trigger.ear_dropped = True
            logger.info(
                "event-loop タイマーで耳が閉じているので捨てた（%d 字）", len(trigger.query or "")
            )
            self._keep_name_like(trigger, "タイマーで耳が閉じている")
            return self._swallowed(trigger)
        await self._note_muted(trigger, now)
        return self._swallowed(trigger)

    async def _ask_entrance(
        self,
        trigger: "Trigger",
        *,
        addressee: bool,
        timer: bool,
        recent: str = "",
        drop_unanswered: bool = False,
        window_lines: "tuple[tuple[str, float], ...]" = (),
    ) -> "jev_judges.EntranceVerdict":
        """入口の Jev を 1 回で聞く（`jev_judges.judge_entrance`）。材料は宛先の判定と同じ（`_ask_addressee`）。"""
        agent = self._agent
        present = ""
        with contextlib.suppress(Exception):
            # 判定するのは届いた言葉で、いまの求めの端末の居場所ではない（家の声に端末の人の居場所を添えない・見直しの指摘）
            present = _present_ctx(agent, place=False)
        started = time.monotonic()
        got = await jev_judges.judge_entrance(
            getattr(agent, "_jev", None),
            text=trigger.query,
            recent=recent,
            present=str(present or ""),
            names=list(getattr(agent.config, "agent_names", None) or []),
            voice=self._voice_line(trigger.voice),
            addressee=addressee,
            timer=timer,
            min_conf=float(getattr(agent.config, "jev_confidence_min", 0.6)),
            drop_unanswered=drop_unanswered,
            window_lines=window_lines,
        )
        logger.info("event-loop 入口で Jev に聞いた（%.2f 秒）", time.monotonic() - started)
        return got

    def _confirm_frame(self) -> str:
        """`[確認待ち]` の枠（`agent.confirm_frame`）。器が無ければ空（`__new__` で組んだ装置でも落ちない）。"""
        fn = getattr(self._agent, "confirm_frame", None)
        try:
            return str(fn() or "") if callable(fn) else ""
        except Exception:  # noqa: BLE001
            return ""

    def _timer_active(self, frame: "str | None" = None) -> bool:
        """タイマーが動いている／一時停止中（`[タイマー]` の枠がある）か、音が鳴っているか。

        `frame` は組んだ枠（呼び手が組んであれば渡す。枠は DB を読むので 2 回組まない・見直しの指摘 8）。"""
        if frame is None:
            frame = _timer_frame(self._agent)
        return bool(frame) or self._ringing()

    def _ringing(self) -> bool:
        """タイマーかアラームの音が、いま鳴っているか（`DIF.ringing`）。DIF はループが持つ（`agent` には無い）。"""
        return bool(getattr(self.__dict__.get("_dif"), "ringing", False))

    def _wake_window(self) -> WakeWindow:
        """窓のデータ。持ち主は状態図で（環-aw 第 2 段）、ここでは読むだけに使う。変えるのは状態図の口（`open_window`
        など）で、窓の状態は事象で移る。"""
        return self._paju().wake

    def _window_talk(self) -> WindowTalk:
        """いまの窓の会話（環-ar 段 A）。窓の番号が変わったら、新しい空の会話にする。

        開いた時刻は、窓の器が持つ時刻（`time.monotonic()`）を、いまの時計に引き直して見出しに使う。
        """
        wake = self._wake_window()
        talk = self.__dict__.get("_talk")
        if talk is None or talk.session != wake.session:
            # 前の窓の会話はもう続かないので、待たずに反応を結ぶ（記-al 段 1）。
            self._settle_now(talk)
            ago = max(0.0, time.monotonic() - wake.started) if wake.session else 0.0
            opened = datetime.now(clock.local_tz()) - timedelta(seconds=ago)
            talk = self.__dict__["_talk"] = WindowTalk(session=wake.session, opened_at=opened)
        return talk

    def _play_silent_cue(self, why: str) -> None:
        """合図を鳴らした後で黙ると決まったら、黙る音を 1 回鳴らす（出-dc・2026-10-26・本人の決定イ）。

        鳴らすのは、決まった動作の合図が実際に鳴った求め（`cue_played`）で、まだ道具を使っていない（頼まれたことをやり終えて
        黙るのではない）ときだけ。待ちの電子音は、黙ると決まったので止める（鳴り続けると、まだ考えているように聞こえる）。
        """
        self._stop_beeps()
        # 主LLM の呼び出しも `lookups` に「主LLM」として積まれる。数えるのは道具だけ（`_main_llm_in_flight` と同じ見分け）。
        used_tool = any(lk.action != "主LLM" for lk in self._req.lookups)
        if not self._req.cue_played or used_tool or self._req_device():
            return
        from ..core import reaction_cue as rc

        logger.debug("event-loop 黙ったので黙る音を鳴らす（%s）", why)
        try:
            # 鳴っているあいだ、待ちの電子音は休む（声＝合図・`_sounding`）。
            self._dif.play_cue(rc.SILENT)
        except Exception:  # noqa: BLE001
            logger.warning("event-loop 黙る音を鳴らせなかった（%s）", why, exc_info=True)

    def _skill_store(self) -> "list[str]":
        """選んだスキルの貯め場所（環-au）。窓の会話の中なら窓の会話（窓が閉じるまで）、窓の外ならいまの求め。"""
        talk = self._talk_of(self._req.window_session)
        return talk.skills if talk is not None else self._req.skills

    def _active_skills(self) -> "tuple[str, ...]":
        """いま載せるスキルの名前。"""
        return tuple(self._skill_store())

    def _keep_skills(self, names: "tuple[str, ...]") -> None:
        """調停の Jev が選んだスキルを貯める（足すだけで、外さない・本人の決定ア）。"""
        kept = self._skill_store()
        kept[:] = skills_mod.merged(tuple(kept), names)

    async def _load_skills(self) -> "tuple[skills_mod.Skill, ...]":
        """スキルを読み直す（判断のたびに・直したらすぐ効く）。読むのはループの外。主LLM の枠も、この読んだものを使う。"""
        self._skills = tuple(await asyncio.to_thread(skills_mod.load_skills))
        return self._skills

    async def _skills_text(self) -> str:
        """主LLM へ渡す [やり方] の枠（書き手と同じ文・環-au）。載せるものが無ければ空。"""
        names = self._active_skills()
        if not names:
            return ""
        loaded = self.__dict__.get("_skills")
        skills = loaded if loaded is not None else await self._load_skills()
        logger.debug("event-loop 主LLM にスキルを載せる：%s", "・".join(names))
        return skills_mod.skills_frame(skills, names)

    def _talk_line(
        self, who: str, text: str, obs_id: str = "", *, turn: "Turn | None" = None
    ) -> None:
        """窓の会話に 1 行足す（環-ar 段 A）。窓が開いているときか、いまの求めがその窓の中で始まったときだけ。

        窓が閉じた後に届いた返事（出-bj）は、その求めが窓の中で始まっていれば同じ会話の行にする。窓の外で始まった
        求めの声や結果は、閉じた会話に足さない。`turn` はパジュの声か家族の言葉のときに渡す（反応を読む・記-al 段 1）。
        """
        if self._in_window():
            self._window_talk().add(datetime.now(clock.local_tz()), who, text, obs_id, turn=turn)
            if turn is not None:
                self._arm_settle()  # 会話が続いた。結ぶのは静かになってから（記-al 段 1）

    def _me(self, to: str = "") -> str:
        """窓の会話でパジュ自身を書く名前（記-x）。宛先があれば「パジュ（パパへ）」。呼び名が無ければ「わたし」。"""
        from ..core.parsing import me_name

        me = me_name(getattr(self._agent.config, "agent_names", None))
        return f"{me}（{to}へ）" if to else me

    def _in_window(self) -> bool:
        """いまの窓の会話の中か（環-ar 段 A）。窓が開いているか、いまの求めがその窓の中で始まったとき。"""
        wake = self._wake_window()
        if wake.session == 0:
            return False
        # 窓が別の口のものなら、その窓の会話の中ではない（端-b 段 1-ろ・家の求めが端末の窓の会話に行を書かない）。
        return (
            self._paju().window_owner_at(time.monotonic()) == self._req_device()
            or self._req.window_session == wake.session
        )

    def _recall_kind(self, trigger: str, chain: int) -> dict:
        """想起の型を聞くなら、`workspace.recall` へ渡す問いと窓の状態（記-ak）。聞かない想起なら空。

        重みはふだんのまま反復が持ち（時期を指した引き直しもそれを使う）、型の重みは採点の段でだけ使う。
        """
        jev = getattr(self._agent, "_jev", None)
        said = self._req.utterance
        if not recall_kind.asks(
            trigger=trigger, chain=chain, round_=self._thinking_round, jev=jev, utterance=said
        ):
            return {}
        return {
            "kind_of": functools.partial(jev_judges.judge_recall_kind, jev, text=said),
            "window_fresh": self._window_fresh(),
        }

    def _window_fresh(self) -> bool:
        """窓が開いたばかりで、窓の会話にまだパジュの行が無いか（記-ak：会話中の型はこのときだけ）。窓の外なら偽
        （窓の外は、直前のやりとりが W に載っている）。"""
        talk = self._talk_of(self._req.window_session)
        return talk is not None and not talk.said_by(self._me())

    def _window_lines(self) -> str:
        """いまの求めの窓の会話の行（記憶の答えの前の文脈の判定に見せる・出-ef）。窓の外なら空。

        窓の最終版は裏で書くので、すぐの聞き直しでは DB にまだ無い。手元の行をそのまま渡す。
        """
        talk = self._talk_of(self._req.window_session)
        return talk.render() if talk is not None else ""

    def _talk_of(self, session: int) -> "WindowTalk | None":
        """窓の会話の番号 `session` の会話がいまの会話なら、その会話。違えば None（環-ar 段 B）。

        判定（宛先・返すか黙るか）と Jev へ送る W は、これで窓の会話か直近かを決める。前の窓の番号を持つ声や求めは、
        新しい窓の会話を見ない。
        """
        if not session or session != self._wake_window().session:
            return None
        return self._window_talk()

    async def _look_before_window(self, talk: "WindowTalk | None") -> None:
        """窓の会話に、窓が開く前のやりとりを入れる（記-ar）。窓ごとに 1 度だけ引く。読めなければ無しで進み、次の判断で引き直す。"""
        if talk is None or talk.before is not None:
            return
        memory = self._agent.config.memory
        try:
            talk.before, talk.before_ids = await asyncio.to_thread(
                workspace.before_window,
                self._agent._oif,
                talk.opened_at,
                memory.before_window_turns,
                memory.before_window_max_sec,
                set(talk.ids),
            )
        except Exception:  # noqa: BLE001
            logger.warning("event-loop 窓の前のやりとりを引けなかった", exc_info=True)
            return
        logger.info("event-loop 窓の前のやりとり %d 行", len(talk.before_ids))

    async def _extend_window_for_conversation(self) -> None:
        """会話の求めで返事を出したら、そこから窓の長さ（10 秒）へ延ばす（開いているときだけ）。"""
        if self._req.trigger_kind == "発話":
            await self._paju().extend_window(time.monotonic(), owner=self._req.device)

    @staticmethod
    def _arrival(trigger: "Trigger") -> float:
        """会話入力が届いた時刻（`time.monotonic()`）。付いていなければいま。"""
        return trigger.arrived or time.monotonic()

    def _wake_admits(
        self, trigger: "Trigger", names: "list[str]", *, near_ok: bool = False, log: bool = True
    ) -> bool:
        """窓が閉じているときの声で、名前で窓を開けてよいか（2026-10-05 実機の聞き違い「パジュー」・本人の決定）。

        基準は 2 段（`core/wake_strictness`）。**厳しい**のは、誰の声か分からないときだけ。居ない（顔ぶれも在席も無い）だけでは
        厳しくしない（知-bg ア・2026-10-19 本人の決定）——カメラに写らなくなって 1〜2 分のうちに家族の声で呼んだのを、誰も
        居ない部屋の音と同じ基準で捨てていた（10/17 17:22・10/18 07:56）。居るかどうかはログにだけ残す。捨てたら段と値を
        ログに残す（本文は出さない・値は実機で貯めて見直す）。最後に人を見た定点と秒も残す（知-bg 段 2・2026-10-17・
        本人の決定ウ）。呼んだ時点で在席がどれだけ切れていたかを、この行だけで数えるため。
        """
        from ..config import STTConfig
        from ..core.wake_strictness import admits

        cfg = getattr(self._agent.config, "stt", None)
        if not isinstance(cfg, STTConfig):
            cfg = STTConfig()
        alone = True
        with contextlib.suppress(Exception):
            alone = not self._agent._someone_here()
        unknown = self._voice_unknown(trigger.voice)
        strict = unknown  # 居ないだけでは厳しくしない（知-bg ア）
        ok, why = admits(
            trigger.query,
            names,
            strict=strict,
            no_speech=trigger.no_speech,
            logprob=trigger.logprob,
            cfg=cfg,
            near_ok=near_ok,
        )
        if not log:
            return ok  # 窓を開けない問い（話し中の音を鳴らすか・端-b 段 1-は）。名前で起こす値のログに混ぜない
        # 通したときも値を残す（出-ch）。捨てた値だけでは、上限を上げて物音で起きたかを見直せない。本文は出さない。
        logger.info(
            "event-loop %s：%s（無音らしさ=%s・確かさ=%s・%d 字・%s・声%s）%s",
            "名前で起こした" if ok else "名前で起こさなかった",
            ("厳しい" if strict else "ふだん") if ok else why,
            "-" if trigger.no_speech is None else f"{trigger.no_speech:.3f}",
            "-" if trigger.logprob is None else f"{trigger.logprob:.3f}",
            len(trigger.query or ""),
            "居ない" if alone else "居る",
            "が分からない" if unknown else "が当たる",
            self._last_seen_note(),
        )
        return ok

    def _last_seen_note(self) -> str:
        """名前で起こす判定のログの末尾：最後に人を見た定点と秒（知-bg 段 2）。読めなければ何も足さない。"""
        sensor = self._dif.sensor()
        if sensor is None:
            return "・在席の見張りなし"
        try:
            seen = sensor.last_person()
        except Exception:  # noqa: BLE001
            return ""
        if seen is None:
            return "・起動してから人を見ていない"
        if not (isinstance(seen, tuple) and len(seen) == 2 and isinstance(seen[1], (int, float))):
            return ""
        return f"・最後に人を見たのは {seen[0]}・{seen[1]:.0f} 秒前"

    def _voice_unknown(self, voice: Any) -> bool:
        """誰の声か分からないか：声の特徴が無い、または、どの家族にも付け替えの閾値（0.35）以上で当たらない。"""
        if voice is None:
            return True
        try:
            cfg = self._agent.config.recognition
            scores = self._voice_scores(voice)
            return not any(v >= cfg.voice_switch_threshold for v in scores.values())
        except Exception:  # noqa: BLE001
            return True

    def _voice_stranger(self, voice: Any) -> bool:
        """知らない声か（知-ar）：声紋があり、声を登録した誰にも `voice_stranger_threshold` まで届かない。

        `_voice_unknown`（声紋が無いと真・付け替えの閾値で見る）とは別物。判断できないもの（基準が未設定・声紋が無い・
        登録した声が 1 つも無い・点数を読めない）は知らない声にしない。
        """
        threshold = getattr(self._agent.config.recognition, "voice_stranger_threshold", None)
        if threshold is None or voice is None:
            return False
        try:
            scores = self._voice_scores(voice)
        except Exception:  # noqa: BLE001
            logger.warning("知らない声か確かめられなかった（通す）", exc_info=True)
            return False
        if not scores:
            return False
        best = max(scores.values())
        if best >= threshold:
            return False
        logger.info(
            "event-loop 知らない声なので捨てた（最も近い %.2f・基準 %.2f）", best, threshold
        )
        return True

    def _voice_scores(self, voice: Any) -> "dict[str, float]":
        """人ごとの似かた（登録の重心と今日の重心のうち近いほう・`core/voice_speaker.scores`）。読めなければ例外。

        門を通った声（`_match_voice`）も、窓の外で捨てた声（`_listen_swallowed_voice`）も、ここで測る。捨てた声は測って
        記録し、はっきり分かる声（`voice_outside_switch_threshold` 以上）でだけ話者を付け替える。今日の声には足さない（知-as）。
        """
        from ..core import voice_speaker

        store = self._voice_store()
        today = clock.today_local()
        return voice_speaker.scores(
            voice,
            store.centroids("voice", "registered"),
            store.centroids("voice", "today", day=today),
        )

    def _log_voice_scores(self, heard: bool, scores: "dict[str, float]", verdict: Any) -> None:
        """声の似かたを 1 行（知-as 段 1）。全員の点数・いまの話者・在席と付け替えの基準・判定。本文は出さない。"""
        cfg = self._agent.config.recognition
        occupied = self._occupied()
        strict = cfg.voice_switch_threshold if occupied else cfg.voice_alone_threshold
        current = self._current_speaker_pid()
        who = self._call_name_for(verdict.person_id) if verdict.person_id else None
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        logger.info(
            "声の似かた：%s・いま %s・在席%s（付け替え %.2f）→ %s%s %s %.2f｜%s",
            "通した" if heard else "捨てた",
            tag(self._call_name_for(current) or current) if current else "既定",
            "あり" if occupied else "なし",
            strict,
            "" if heard else "通していたら ",
            verdict.action,
            tag(who or verdict.person_id) if (who or verdict.person_id) else "-",
            verdict.score,
            "・".join(f"{tag(self._call_name_for(pid) or pid)} {v:.2f}" for pid, v in ranked)
            or "基準なし",
        )

    async def _listen_swallowed_voice(self, voice: Any, *, text: str = "") -> None:
        """窓の外で捨てた声も、点数と「通していたら」の答えを残す（知-as 段 1）。

        会話の中（返事から 60 秒）で、はっきり指定した話者の持ち時間（60 秒）が過ぎていて、点数が
        `voice_outside_switch_threshold`（0.55・仮）以上で別の人に当たれば、話者を付け替える（知-as 段 2・2026-11-21）。
        二人が交互に話しても、パジュの名前を呼ばない限り話者が変わらなかったため。返事はしない（捨てた声のまま）。
        今日の声には足さず、誰にも当たらないときに既定の人へ戻すこともしない（窓の外の声は確かさが低い）。
        """
        if voice is None:
            return
        from ..core import voice_speaker

        cfg = self._agent.config.recognition
        try:
            scores = self._voice_scores(voice)
            strict = cfg.voice_switch_threshold if self._occupied() else cfg.voice_alone_threshold
            verdict = voice_speaker.decide(
                self._current_speaker_pid(), scores, loose=cfg.voice_threshold, strict=strict
            )
            self._log_voice_scores(False, scores, verdict)
            if text:
                # 記-ae：捨てた声のうち、家族の声か・ほかの家族の呼び名が出たかを数える（言葉も名前も出さない）。記録するのは
                # 窓の外と家族どうしの 2 つの枝だけ（`_keep_family_talk`）で、ここは数えるだけ。
                family = bool(verdict.person_id) and verdict.score >= cfg.voice_threshold
                named = self._other_family_named(text, verdict.person_id if family else None)
                logger.info(
                    "窓の外の声を数えた（記-ae）：家族の声 %s・ほかの家族の呼び名 %s",
                    "はい" if family else "いいえ",
                    "はい" if named else "いいえ",
                )
        except Exception:  # noqa: BLE001
            logger.warning("捨てた声の似かたを測れなかった", exc_info=True)
            return
        if not (
            verdict.action == "switch"
            and verdict.person_id
            and verdict.score >= cfg.voice_outside_switch_threshold
        ):
            return
        agent = self._agent
        try:
            now = time.time()
            hold = float(agent.config.speaker_hold_sec)
            # はっきり指定した話者（`/speaker`・名乗り・写真・門を通った声）は、指定が生きているあいだ上書きしない。
            if now - float(getattr(agent, "_speaker_set_at", 0.0) or 0.0) < hold:
                return
            # 付け替えるのは会話の中（パジュが返事してから 60 秒・`_speaker_confirmed_at`）だけ。顔が見えているだけでは
            # 会話の中としない。会話の外の窓の外の声（テレビなど）で誰かを決めない。返事の時刻が生きていれば、
            # 付け替えたあとも自律機構の「指定が切れた」は既定の人へ戻さない。
            if now - float(getattr(agent, "_speaker_confirmed_at", 0.0) or 0.0) >= hold:
                return
            name = self._call_name_for(verdict.person_id)
            if not name:
                return
            # 時刻の印（`_speaker_set_at`・`_speaker_confirmed_at`）は新しくしない。窓の外の声は誰かを決める根拠にならず、
            # 分かっている話者を、会話の中で別の人へ移すだけ。
            agent._persons.set_active(name)
            with contextlib.suppress(Exception):
                await agent._sync_pmm_speaker(name)
            logger.info("話者を付けた：%s（窓の外の声 %.2f）", tag(name), verdict.score)
        except Exception:  # noqa: BLE001
            logger.warning("窓の外の声で話者を付け替えられなかった", exc_info=True)

    def _music_word_while_playing(self, trigger: "Trigger") -> bool:
        """声で、名前が無く、窓が閉じていて、音楽が鳴っていて、音楽の言葉か（出-cp）。"""
        if trigger.source != "voice" or trigger.named:
            return False
        if self._paju().window_open_at(self._arrival(trigger)):
            return False
        if not music_playing(self._agent):
            return False
        from ..core.music_rules import is_music_word

        return is_music_word(trigger.query or "", self._music_table_now())

    def _music_table_now(self) -> tuple:
        """音楽の表（`MUSIC.md`）。読めなければ空（耳の入口と、名前の無い音楽の言葉が使う）。"""
        with contextlib.suppress(Exception):
            got = self._agent._music_table()
            if isinstance(got, tuple):
                return got
        return ()

    async def _wake_window_admits(self, trigger: "Trigger") -> bool:
        """会話入力を窓で受けるか（出-as 段 3・出-au 段 1-2・`設計方針_判定の段` §2.1）。受けたら窓を開ける／延ばす。

        **声もキーボードも**、名前があれば開けて受け、窓が開いていれば延ばして受ける。判定は**届いた時刻**で
        する。**カメラに誰も映っていなくても**窓の中なら受ける（呼ばれた・打たれたことが居る証拠）。
        """
        now = self._arrival(trigger)
        if trigger.named:
            await self._paju().open_window(now)
            return True
        # 名前の無い入力は、窓の中なら受ける。**延ばすのは宛先を決めた後**（出-au 段 5-2・`_swallow_if_unheard`）——
        # 家族どうしの話で窓を延ばさないため。
        return self._paju().window_open_at(now)

    def _recent_for_judges(self, session: "int | None" = None) -> str:
        """判定に渡す直前のやりとり。窓が開いていれば窓の会話の全部、閉じていれば直近 3 往復（W と同じ時間の上限）。

        窓が開いたばかりで行がまだ無ければ空（環-ar 段 B）。前の窓の話を、いまの会話の直前として載せない。
        時間の上限を付けないと、再起動をまたいだ前の晩のやりとりが「直前」に載る（出-ae(2) と同じ）。読めなければ空。
        """
        talk = self._talk_of(self._req.window_session if session is None else session)
        if talk is None:
            return self._recent_from_memory(talk=True)
        # 窓の会話はやりとりの代わり。タイマー・入室などの [そのあいだに起きたこと] は Jev の W と同じく添える。
        return "\n\n".join(p for p in (talk.render(), self._recent_from_memory(talk=False)) if p)

    def _recent_from_memory(self, *, talk: bool) -> str:
        """記録から引いた直近 3 往復（W と同じ時間の上限）。`talk` が偽なら [そのあいだに起きたこと] だけ。読めなければ空。"""
        with contextlib.suppress(Exception):
            agent = self._agent
            _rows, recent, _ids = workspace.render_recent(
                agent._oif,
                workspace.recent_chains(agent._oif, 3),
                3,
                max_age_sec=int(agent.config.memory.recent_exchanges_max_sec),
                talk=talk,
            )
            return str(recent or "")
        return ""

    async def _between_family(self, trigger: "Trigger") -> bool:
        """窓の中の名前の無い声がパジュ宛てでないか（家族どうし・どこにも向いていない）を Jev に聞く（出-au 段 5-2・出-db 段 C・
        `設計方針_判定の段` §2.2.3）。

        送るのはその言葉・直前のやりとり（窓の会話の全部・`_recent_for_judges`）・顔ぶれ・ME.md の呼び名・声の似かた。ロボット宛ての確率が
        `jev_judges.ADDRESSEE_ROBOT_MIN` 未満なら宛てでない（真）。Jev が使えないときは受ける（偽）。
        """
        # 判定に来た家族の声は、続柄で捨てても「最初の声」を使う。家族と分からない声（パジュ自身の声の終わり・テレビ）は使わない。
        first = self._first_after_paju(trigger)
        called = self._called_family(trigger)
        if called:
            # 家族の話の途中で家族を続柄で呼んでからの頼みは、聞かずに宛てでない。jev-1.14.0 は「ママ、いま何時？」をパジュ宛てと
            # 読み（8 回中 7 回）、問いの書き足しでは直らなかった（出-er・2026-12-10・本人「流れも見て直す」）。
            logger.info(
                "event-loop 家族を呼んだ言葉なので、パジュ宛てでない（%s・%d 字）",
                called,
                len(trigger.query or ""),
            )
            return True
        if first:
            # 自分から話しかけた声（と先回りの知らせ）の直後の最初の声が家族の声なら、聞かずに返事として受ける。返すか黙るかは
            # 調停が決める。家族の声と分からない声（パジュ自身の声の終わり・テレビ）は、いまどおり聞く。Jev は話しかけへの返事を 0.10〜0.26 と読み、受けなかった（出-et・実機 12/16・2026-12-17 本人の決定）。
            logger.info(
                "event-loop 話しかけた直後の最初の声なので、返事として受ける（%d 字）",
                len(trigger.query or ""),
            )
            return False
        # 窓の会話かは、門で受けたときの番号で見る。判定するまでに窓が切れても、窓の会話で判定する。
        # モデルごとの線（Gemini 0.10・Jev 1.16 0.4）は、ここ（窓の中の名前の無い声）でだけ測った（環-bi）。
        verdict = await self._ask_addressee(
            trigger,
            recent=self._recent_for_judges(trigger.window_session),
            window_lines=jev_judges.WINDOW_LINES,
        )
        return verdict == jev_judges.NOT_TO_PAJU

    def _own_voice_overlap(self, trigger: "Trigger") -> bool:
        """声の録音が、聞かずに鳴らしたパジュの声が鳴っている最中に始まり、どの家族の声とも分からないか（出-ev）。
        聞きながら話した声（調べながらのひとこと・合間の返事・環-bd 段 3）に重ねた声は見ない。

        家族の声（付け替えの閾値 0.35 以上・`_voice_unknown` の逆）なら、話し終わりに重ねた返事として捨てない（出-et）。
        家族の声か比べられない声（声の特徴が無い短い声・登録した声が無い）と、確認の問いへの答えも捨てない。
        """
        if trigger.kind != "会話入力" or trigger.source != "voice" or not trigger.arrived:
            return False
        if trigger.voice is None or not get_shared_voice_guard().own_voice_at(trigger.arrived):
            return False  # 声の特徴の無い短い声（1.5 秒未満）は、家族の声か比べられないので捨てない
        try:
            if self._confirming():
                return False  # 確認の問いを言い終える前に始めた答えも受ける（決定ト）
            scores = self._voice_scores(trigger.voice)
            switch = float(self._agent.config.recognition.voice_switch_threshold)
        except Exception:  # noqa: BLE001
            logger.warning(
                "event-loop 自分の声と重なったかを決められず、聞くほうへ倒す", exc_info=True
            )
            return False
        # 比べる家族の声が 1 つも無ければ、家族でないとは言えない。点数は 1 回だけ読む（`_voice_unknown` と同じ境目）。
        return bool(scores) and not any(v >= switch for v in scores.values())

    def _first_after_paju(self, trigger: "Trigger") -> bool:
        """その声の窓の会話で、返事を求めるパジュの声（自分から話しかけた声・先回りの知らせ）が最後の声で、そのあとに判定へ
        来た最初の家族の声か（出-et）。真を返したら、その声を使ったと印を付ける（続けて届いた声や、捨てた声の次の声は最初でない）。
        家族と分からない声（パジュ自身の声の終わり・テレビ）は最初の声を使わない。"""
        talk = self._talk_of(trigger.window_session)
        last = talk.turns[-1] if talk is not None and talk.turns else None
        if talk is None or last is None or not (last.paju and last.asks):
            return False
        key = (len(talk.turns), last.text)
        if talk.heard_after == key or self._voice_unknown(trigger.voice):
            return False
        talk.heard_after = key
        return True

    def _called_family(self, trigger: "Trigger") -> str:
        """窓の中の言葉が、家族を続柄（ママ・パパなど）で呼んでからの頼みなら、その続柄。でなければ空（出-er・本人「流れも見て直す」）。

        次のすべてを満たすときだけ：文の頭（「ねえ」のあとでもよい）の続柄に読点・感嘆・空白が続き、そのあとに中身がある
        （「ママ！」だけはパジュの問いへの答えにもなる）。パジュの呼び名（崩れた書き起こしも・続柄のすぐあとは 1 字違いも）を
        含まない。窓の会話の最後の 3 行に、返事を待つパジュの言葉（問いかけ「…？」、頼み「…て」）が無い（パジュが問いかけた・
        頼んだあとの「ママ、いいって！」は、あいだに 1〜2 行はさまっても、パジュへの返事でありうる。答えただけの「七時だよ」の
        あとの家族の話は、待っていない）。名前やあだ名では見ない（「まあ」「なんか」のような文の頭の言葉と
        重なりうる）。どれかが外れたら Jev に聞く。
        """
        from ..core.silence_rules import mentions_me, starts_like_me

        text = trigger.query or ""
        names = list(getattr(self._agent.config, "agent_names", None) or [])
        if mentions_me(text, names):
            return ""
        if self._confirming() or getattr(self._paju(), "question", None) is not None:
            return ""  # 確認・申し出・聞き返しの答えを待っている（窓の会話に問いの行が無いこともある・見直しの指摘）
        talk = self._talk_of(trigger.window_session)
        if talk is not None and any(
            who.startswith(self._me()) and _waits_for_reply(said)
            for who, said in map(_talk_line_parts, talk.lines[-_PAJU_SPOKE_LINES:])
        ):
            return ""
        # 続柄は、呼びかけの語（ねえ）を削る前の文でも見る（「ねえね、…」の「ねえ」を削ると、続柄が消える・見直しの指摘）
        heads = (text.lstrip(), re.sub(r"^\s*(ねえ|ねぇ|ね)?[、,，\s]*", "", text))
        for head, role in ((h, r) for h in heads for r in _FAMILY_ROLES):
            rest = head[len(role) :]
            body = rest.strip("".join(_CALL_MARKS))
            if head.startswith(role) and rest[:1] in _CALL_MARKS and body:
                # 続柄のすぐあとが崩れたパジュの呼び名（1 字違い）なら、パジュを呼んでいる（「ママ、パチュー音楽かけて」）
                after = re.sub(r"^(ねえ|ねぇ|ね|あのさ|あの)?[、,，\s]*", "", body)
                return "" if starts_like_me(after, names) else role
        return ""

    @staticmethod
    def _follows_tentative(at: float, tentative: "float | None") -> bool:
        """届いた時刻 `at` が、仮の呼びかけ（`tentative`・預けた時刻）から `WAKE_WINDOW_SEC` 未満（窓と同じ 10 秒）か（知-bs）。
        耳の入口・タイマーの入口・仮の呼びかけの続きの判定が、ここだけで決める（見直しの指摘 9）。"""
        from ..core.wake_window import WAKE_WINDOW_SEC

        return tentative is not None and 0 <= at - tentative < WAKE_WINDOW_SEC

    async def _follows_tentative_call(
        self, trigger: "Trigger", tentative: "float | None", names: "list[str]"
    ) -> bool:
        """窓の外の声が、仮の呼びかけ（名前だけで確かさの足りなかった声）の続きか（知-bs・2026-11-02・本人の決定）。

        預けた時刻から `WAKE_WINDOW_SEC` 未満（窓と同じ）の声だけ、頭に呼び名を付けて 1 字違いの名前と同じ宛先の判定に見せる
        （頭を付けないと頼みでもロボット宛てが下限すれすれだった・実験 0.33〜0.67）。`tentative` は声で、名前の聞こえなかった
        ときだけ門が渡す。
        """
        if not names or not self._follows_tentative(self._arrival(trigger), tentative):
            return False
        # 宛てでない声（せき・テレビ）では消さない。10 秒のうちの次の用件を受けられるように残す（本人の決定イ）。続きとして
        # 受けても消さない（受けた用件が窓を開け、窓が残りを覆う・2026-11-12 本人の決定）。
        started = time.monotonic()
        ok = await self._near_name_is_for_me(replace(trigger, query=f"{names[0]}、{trigger.query}"))
        logger.info(
            "event-loop 仮の呼びかけの続き%s（%d 字・%.2f 秒）",
            "として受けた" if ok else "だがパジュ宛てでないので捨てる",
            len(trigger.query or ""),
            time.monotonic() - started,
        )
        return ok

    async def _near_name_is_for_me(self, trigger: "Trigger") -> bool:
        """窓が閉じているときの 1 字違いの名前が、パジュ宛てか（出-db 段 D・本人の決定 3-c）。Jev が答えなければ偽（捨てる）。

        直前のやりとりは送らない。窓が閉じたなら会話は終わっていて、終わった話の続きと読まれると崩れた音でも
        ロボット宛てが上がる（以前の意味の判定も送っていなかった。線 0.3 を測った実験でも、窓の閉じた言葉は 0 行だった）。
        """
        verdict = await self._ask_addressee(trigger, recent="", drop_unanswered=True)
        return verdict == jev_judges.TO_PAJU

    async def _ask_addressee(
        self,
        trigger: "Trigger",
        *,
        recent: str,
        drop_unanswered: bool = False,
        window_lines: "tuple[tuple[str, float], ...]" = (),
    ) -> str:
        """宛先の判定（`jev_judges.judge_addressee`）に、顔ぶれ・呼び名・声の似かたを添えて聞く。"""
        agent = self._agent
        present = ""
        with contextlib.suppress(Exception):
            # 判定するのは届いた言葉で、いまの求めの端末の居場所ではない（家の声に端末の人の居場所を添えない・見直しの指摘）
            present = _present_ctx(agent, place=False)
        return await jev_judges.judge_addressee(
            getattr(agent, "_jev", None),
            text=trigger.query,
            recent=recent,
            present=str(present or ""),
            names=list(getattr(agent.config, "agent_names", None) or []),
            voice=self._voice_line(trigger.voice),
            drop_unanswered=drop_unanswered,
            window_lines=window_lines,
        )

    def _voice_line(self, voice: Any) -> str:
        """宛先の判定に渡す声の似かた（呼びかけ名と点数・近い順）。読めなければ空（出-db 段 C・本人の決定 3-d）。

        声だけで止める決まりにはしない（声の登録が弱い人やお客さんの本当の頼みまで黙る）。判定の材料にするだけ。
        """
        if voice is None:
            return ""
        try:
            scores = self._voice_scores(voice)
            best: dict[str, float] = {}
            for pid, v in scores.items():
                name = self._call_name_for(pid)
                if name and v > best.get(name, -2.0):
                    best[name] = v  # 同じ呼びかけ名に人物が 2 つあれば、近いほうだけ
        except Exception:  # noqa: BLE001
            logger.warning("宛先の判定に声の似かたを渡せなかった", exc_info=True)
            return ""
        ranked = sorted(best.items(), key=lambda nv: nv[1], reverse=True)
        return "・".join(f"{n} {v:.2f}" for n, v in ranked)

    async def _nudge_by_voice(self, trigger: "Trigger", *, stranger: bool = False) -> None:
        """窓の外で捨てた声で、欲求を押し上げる（情-p・2026-10-10・本人の決定）。

        カメラに誰か居るとき（顔ぶれか在席）だけ。知っている声（家族に 0.35 以上・`_voice_unknown` が偽）なら BOND を
        `voice_bond_nudge`（0.05）、知らない声（当たらない・声の特徴が無い）なら SAFETY を `voice_safety_nudge`（0.10）。
        誰も居なければ何もしない。声で届いた入力だけ（キーボードは押し上げない）。`stranger` は門の先で捨てた知らない声
        （知-ar）で、いつも SAFETY 側。以前は誰も見えないとき SEEKING へ
        0.50 足し、家族の会話のあいだ声 2 つごとに検索した（10/10 の SEEKING からの検索 68 回）。
        """
        if trigger.source != "voice" or self._nobody_here():
            return
        from ..config import DriveConfig

        cfg = DriveConfig()
        with contextlib.suppress(Exception):
            if stranger or self._voice_unknown(trigger.voice):
                if not stranger and self._known_person_in_view():
                    # 誰か分かった人が見えているなら、聞こえた声もたいてい家族かテレビ。SAFETY は上げない（情-r・2026-11-02・
                    # 本人の決定ア）。11/02 22:26 に、家族の声と認められない声 10 回ほどで 1 分のうちに発火した。知-ar の基準で
                    # 弾いた声（`stranger`）は家族でないとはっきりしているので、いまどおり上げる。
                    logger.info(
                        "drive 知らない声だが、誰か分かった人が見えているので safety を上げない"
                    )
                    return
                await self._agent._nudge_drive(
                    "safety", cfg.voice_safety_nudge, "知らない声がした（誰か居る）"
                )
            else:
                await self._agent._nudge_drive(
                    "bond", cfg.voice_bond_nudge, "知っている声がした（誰か居る）"
                )

    def _quiet_at_cap(self) -> bool:
        """部屋を見回っている求めか（`iteration.looks_around`・情-r・2026-11-02・本人の決定イ）。真なら、反復の上限の回は主LLM を呼ばずに黙って閉じる。

        SAFETY の発火は話しかけないので、上限の回に主LLM を呼んで書かせても声にならない（11/02 22:27 に画像つきで書かせて
        捨てた）。見回しの上限は、そのときの気分で決まる（`iteration.max_chain_now`・環-bo）。閉じるのは反復の組（`Iteration`）で、ここは決めるだけ。
        """
        from .iteration import looks_around

        if not looks_around(self._req, self._returned_now):
            return False
        logger.info("event-loop 見回りで上限に達したので、主LLM を呼ばずに閉じる")
        return True

    def _never_speaks(self) -> bool:
        """人が居ても話しかけない求めか。情動の求めで、話しかける軸（bond、`_talking`）でないもの（出-as §2.1）。

        返事の文を声にしない口（`_speak`）、時間切れの答えを書かない口（`_answer_timed_out`）、電子音を鳴らさない口
        （`_beep_while_waiting`・決定ロ）が、この 1 つで決める。
        ログは出さない（電子音が毎秒呼ぶ）。
        """
        return self._req.trigger_kind == "情動" and not self._talking()

    def _unheard_at_home(self) -> bool:
        """家では声にせず、だれも返事を待っていない求めか。話しかけない発火と、端末へ伝える遅れた答え（環-bz）。耳を閉じず、
        言葉が届いたら打ち切って、そちらに答える。"""
        relay = self._req.relay
        return self._never_speaks() or (relay is not None and bool(relay.device))

    def _quiet_request_open(self) -> bool:
        """家で声にしない求め（`_unheard_at_home`）が、いま開いているか。届いた言葉はこの求めを打ち切って答える（決定ジ）。"""
        return self._req.request_id is not None and self._unheard_at_home()

    def _known_person_in_view(self) -> bool:
        """誰か分かった人（顔・声・手入力のどれかで）が、いま顔ぶれに居るか（情-r・本人の決定ア）。読めなければ偽。

        名前の分からない札は数えない。しばらく合図の無い（古い）顔ぶれは、もう見えていないとみる。
        """
        try:
            pmm = self._agent._pmm
            stale = set(
                pmm.stale_present_ids()
            )  # しばらく合図の無い顔ぶれは、もう見えていないとみる
            return any(pid not in stale for pid in pmm.get_present_ids())
        except Exception:  # noqa: BLE001
            logger.warning("顔ぶれを読めなかったので、見えている人は無いとみる", exc_info=True)
            return False

    async def _nudge_by_name(self) -> None:
        """声で名前だけを聞いたら BOND を `voice_name_bond_nudge`（0.05）押し上げる（出-ch 段 3・本人の決定カ・サ）。

        `_nudge_by_voice` と違い、居るか・誰の声かは見ない。呼ばれたことが、誰かが居る証拠になる。
        """
        from ..config import DriveConfig

        with contextlib.suppress(Exception):
            await self._agent._nudge_drive(
                "bond", DriveConfig().voice_name_bond_nudge, "名前を呼ばれた"
            )

    def _nobody_here(self) -> bool:
        """出口の門と同じ「居る」（`agent._someone_here`・顔ぶれか在席・知-ai）が無いか。読めなければ居る扱い。"""
        try:
            return not self._agent._someone_here()
        except Exception:  # noqa: BLE001
            return False

    def _swallowed(self, trigger: "Trigger") -> bool:
        if trigger.future is not None and not trigger.future.done():
            trigger.future.set_result("")  # 呼び手（GUI）は吹き出しだけ出して待たない
        if trigger.device:
            # 端末の言葉は、捨てたらその端末へ「断った」を返す。返さないと、端末は返事を待ち続ける（端-b 段 1-ろ-4）。
            self._to_device("refused", {}, device=trigger.device)
        return True

    async def _note_muted(self, trigger: "Trigger", now: float) -> None:
        """黙っていたあいだに届いたものを O に残し、器に控える。"""
        agent = self._agent
        if trigger.kind == "会話入力":
            # 黙っていたあいだに聞くのは家の言葉だけ（端末の言葉は黙るのを見ない・b4）。開いている端末の求めの話者ではなく、
            # 家の話者のものとして残す（端-b 段 1-ろ-3）。
            who = self._home_speaker_name()
            text = trigger.query
            content = f"（黙っていたあいだに聞いた）{trigger.query}"
            perspective = agent._conversation_perspective(home=True)
        elif trigger.kind == "機器":
            who = ""
            text = f"{trigger.query}（{trigger.result}）"
            content, perspective = (
                f"（黙っていたあいだに起きた）[{trigger.query}] {trigger.result}",
                agent._observation_perspective(),
            )
        else:
            who = ""
            text = trigger.query
            content, perspective = (
                f"（黙っていたあいだに湧いた）[内的な促し:{trigger.query}]",
                agent._observation_perspective(),
            )
        obs_id = ""
        with contextlib.suppress(Exception):
            obs_id = (
                await agent._oif.write(
                    MI(id="", content=content[:500], timestamp=None, direction=trigger.kind),
                    **perspective,
                )
                or ""
            )
        if self._muted_since is None:
            self._muted_since = now
        self._muted.append(Heard(kind=trigger.kind, text=text, who=who, obs_id=obs_id, at=now))
        logger.info("黙っているので聞くだけ：%s %s", trigger.kind, chars(text))

    def _take_muted(self) -> "list[Heard]":
        items, self._muted = self._muted, []
        self._muted_since = None
        return items

    def _confirm_blocks(self, action: str) -> bool:
        """確認待ちのあいだ落とす動作か（出-ag-ろ・`core/confirm_state.blocks`）。"""
        from ..core.confirm_state import blocks

        # 状態図のデータを読む（置いた口は待つ前にデータを置く・決定ズの 1）。並んで走った 2 つめの `set_timer` も落ちる。
        ttl = float(getattr(getattr(self._agent, "config", None), "confirm_ttl_sec", 300.0))
        return blocks(action, self._paju().confirm(), now=time.time(), ttl=ttl)

    def _deep_offer_material(self) -> "dict | None":
        """調べもの 2 回を使い切った会話の求めなら、深く調べるの入力（元の頼み・届いた結果）を控える（出-dh 段 2・出-dg ろ）。

        深く調べるが使えて、この求めでまだ深く調べておらず、確認待ちが無いときだけ。後始末（`_finish`）が器を片づける前に呼ぶ。
        """
        spent = self._req.spent_actions
        if (
            self._req.trigger_kind != "発話"
            or self._req_device()  # 問いは求めが閉じたあとに言うので、閉じたと知らせた端末へは問わない（端-b 段 1-ろ-2）
            or "search_deferred" not in spent
            or "deep_research" in spent
            or not self._deep_available()
            or self._confirm_answered_here()
            or not str(self._req.request_text or "").strip()  # 頼みが空なら、何を深く調べるかが無い
            or self._paju().offer_waiting()  # 答えが申し出で終わった（出-dj）。問いを 2 つ続けない
        ):
            return None
        return {
            "request": str(self._req.request_text or ""),
            "found": self._search_results(),
            # 元の頼みの言葉が出た時刻（出-ef・「はい」の時刻ではなく）。
            "heard_at": self._req.began_at.isoformat() if self._req.began_at else "",
        }

    async def _offer_deep(self, deep: dict, *, gen: "int | None" = None) -> None:
        """パジュから「もっと詳しく、時間をかけて調べましょうか？」と問い、申し出として預ける（出-dh 段 2・本人の決定ア）。

        確認待ち（タイマーと同じ・5 分 3 択だけで読む）ではなく、申し出の預かり（出-dj）を使う。次の 1 回の返事だけを、同じ
        窓のあいだだけ 3 択で読み、はいなら預かった頼みで深く調べる。それ以外はふつうに読む（ほかの頼みを止めない）。決まった
        問いを機械が話す（答えの検査が置いた申し出の預かりは、この問いで置き直す）。話してよい門が閉じていれば問わない。
        """
        from ..tools.deep_research import OFFER_TEXT

        if self._delivery_block_reason():
            return
        if not await self._say_aloud(OFFER_TEXT):
            # 黙っていて dif が止めた。言っていない問いを預けない（環-aw 第 5 段）
            logger.info("event-loop 黙っているので、深く調べるかを問わなかった")
            return
        if gen is not None and gen != self._request_generation:
            return  # 問いのあいだに次の求めが始まった。古い問いを預けない
        to = self._current_speaker_name()
        self._talk_line(self._me(to), OFFER_TEXT, turn=Turn(paju=True, obs_id="", text=OFFER_TEXT))
        self._stamp_said()
        self._emit(OFFER_TEXT)
        await self._extend_window_for_conversation()  # 答えを窓で受ける（開いているときだけ延ばす）
        await self._paju().make_offer(OFFER_TEXT, session=self._wake_window().session, deep=deep)
        logger.info("event-loop 深く調べるかを問うた（申し出として預けた）")

    async def _ask_confirm_if_fresh(self, before) -> None:
        """道具の呼び出しで**新しく置かれた**預かりだけ、その場で問いを出す（出-ag-ろ）。"""
        pc = self._paju().confirm()
        if pc is None or pc is before:
            return
        try:
            await self._ask_confirm_aloud(pc)
        finally:
            pc.spoken_at = time.time()

    async def _ask_confirm_aloud(self, pc) -> None:
        """確認の問いを**機械が出す**（出-ag-ろ・本人の決定）。

        枠に用意した文をそのまま読む。LLM に作らせると、掛けていないのに「掛けた」と言う
        （実機 17:34）。配信の門（在席・静穏・黙っていて）はふだんの発話と同じく効く。
        """
        text = getattr(pc, "text", "") or ""
        if not text or self._delivery_block_reason():
            return
        self._stop_beeps()  # 問いを言うあいだは電子音を鳴らさない（出-dd）
        await self._say_aloud(text)
        # 問いの話し終わりに窓が開き、答えはその窓で受ける。答える相手が読めるよう、問いを窓の会話の行にする（環-ar 段 B）。
        # 人の言葉で始まった求めでなければ、宛先は書かない（いまの話者の名前は、前に話した人のことがある）。
        to = self._current_speaker_name() if self._req.trigger_kind == "発話" else ""
        self._talk_line(self._me(to), text, turn=Turn(paju=True, obs_id="", text=text))
        self._stamp_said()
        self._emit(text)
        logger.info("確認の問いを出した：%s", chars(text))

    def _careful_voice(self, branch: str) -> bool:
        """じっくり読む声で読むか（環-u・2026-09-21・`core/voice_rules`）。

        主LLM の発話で、かつ**外へ問い合わせた返り**から起きた反復のときだけ真。合成に 3.4 秒
        かかるが、その場面は相手がすでに数秒待っている。
        """
        from ..core.voice_rules import careful_voice

        return careful_voice(branch, getattr(self, "_returned_now", frozenset()))

    async def _say_aloud(
        self,
        text: str,
        *,
        careful: bool = False,
        gain: "float | None" = None,
        recording: "str | None" = None,
        hear: bool = False,
        must_sound: bool = False,
    ) -> bool:
        """声を出す口（本応答・つなぎ・確認の問い）。**`dif.speak` を呼ぶのはここだけ**。

        倍率はここで必ず付ける（`gain` を渡さなければ `_voice_gain()`）。口が分かれていたころ、つなぎの声だけ
        倍率を渡し忘れ、普段の 4 倍の声で鳴った（2026-10-07 実機 23:18:39「承知いたしました。少々お待ちください。」）。

        `recording` を渡すと、声を作らずに録音済みの声 `sounds/<recording>.wav` を鳴らす（時間切れの一言・項目 8）。
        返りは、録音を鳴らせなかったときと、黙っていて dif が止めたときに偽（声はいままでどおり、出せなくても真）。
        `must_sound` なら、声が出なかったときも偽（遅れた答えは、聞こえなければやり直す・環-bw）。

        求めが開いているあいだ（頭が考えている・言っている）の声は、黙っていても通す印（`through_silence`）を付けて渡す。
        黙っていて入口を通る求め（タイマーを掛ける・鳴る、本人の「話していい」）の返事だからである。閉じたあとの声
        （深く調べるかの申し出）には付けない。dif が止めたら（None）、言ったことにせず、窓も開けない（環-aw 第 5 段）。
        """
        # 窓が開いていれば、話しているあいだは開けておき、話し終わりから 10 秒にする。保つのは状態図の声の話している
        # （dif が送る・環-aw 第 5 段）。閉じていれば触らない——声で窓を開け直さない（確認待ちと名前で受けた話しかけと、
        # 話しかける発火の一言は話し終わりに開ける・下の finally）。
        wake = self._wake_window()
        # 言い始めを送るのは、頭が考えているときだけ。何もしていないとき（求めを閉じたあとの、深く調べるかの申し出）と、
        # もう言っているとき（内側の声）は送らない（移りが無く、捨てたログになる）。言い終わりも、言っているあいだに
        # 打ち切られて頭が何もしていないへ戻っていたら送らない。
        head = self._paju().head_state()
        began = head == "thinking"
        through = head in ("thinking", "answering")  # 求めが開いている
        if began:
            await self._to_state("speech_began")  # 頭は答えを言っている（環-aw 決定ツ）
        played = True
        held = False  # 黙っていて dif が止めた（None）
        voiced = False  # 声が出たか（落ちたり録音を鳴らせなかったりしたら偽。話しかける発火の窓はこれで開ける）
        try:
            if self._req_device():
                # 端末の求めの返事は家で声にしない。字は呼び手が `_emit` で端末へ送る（端-b 段 1-ろ-2）。
                out, played = text, True
            elif recording is not None:
                out = await self._dif.say_recorded(
                    recording,
                    gain=self._voice_gain() if gain is None else gain,
                    through_silence=through,
                )
                played = bool(out)
            else:
                # この声で聞くかを見張りへ告げる（途中のひとことと合間の返事だけ・環-bd 段 3）。話し終えたら見張りが消す。
                get_shared_voice_guard().hear_this_voice(hear)
                out = await self._dif.speak(
                    text,
                    gain=self._voice_gain() if gain is None else gain,
                    careful=careful,
                    through_silence=through,
                )
                played = bool(out) if must_sound else out is not None
            held = out is None
            voiced = played
        finally:
            get_shared_voice_guard().hear_this_voice(
                False
            )  # 黙っていて止められた声などで、次の声へ持ち越さない
            # 再生に失敗しても話し終えたことにする（決定ツ）。頭は書き留めている、耳は聞く（決定モ）。
            # 自分が言い始めを送った呼び出しだけが言い終わりを送る（言っているあいだの内側の声で、外の答えを終えない）。
            if began and self._paju().head_state() == "answering":
                await self._to_state("speech_ended")
            if not held and (
                self._confirming()
                or (
                    self._req.trigger_kind == "発話" and (self._req.named or bool(self._req.device))
                )
                or ((self._talking() or self._prefetched_turn()) and voiced)
            ):
                # 確認待ちのあいだの声（問い・聞き返し）は、窓が閉じていても話し終わりから開ける（出-cw・本人の決定イ）。
                # 10/18 07:55 に 12.9 秒の頼みで窓が問いの前に閉じ、名前の無い「はい」を窓の外として捨てた。
                # 名前で受けた話しかけの返事も同じ（出-cx・2026-10-21 本人の決定）。名前つきで 10 秒を超えて話すと窓は
                # 話し始めから 10 秒で切れていて、返事のあとの名前なしの声を捨てていた。考えている最中には開けない。
                # 開け直しても、同じ窓の会話の続き（環-ar 段 A）。
                # 端末の言葉は、名前の無い続きでも開け直す（窓はその端末のもの・2026-12-12）。名前の印は文頭の名前で決めるので、
                # 印だけで決めると、返事のあいだに家が窓を取り、端末の次の言葉を断る。
                # 話しかける発火（bond）の一言も同じ（環-ba・2026-11-15 本人の決定）。「しりとりしない？」や
                # 「いま話していい？」への名前の無い「いいよ」を、門で捨てずに受ける。パジュから始めた求めなので、声が出なかった
                # ときは開けない（何も言っていないのに、家族どうしの会話を受けてしまう）。
                # 先回りの知らせも同じ（記-al 段 1・2026-12-13 本人「3も4も、反応がなければ失敗したと感じて欲しい」）。名前の無い
                # 「へえ、そうなんだ」を返事として受けないと、返事が無かったと取り違える。
                await self._paju().open_window(
                    time.monotonic(),
                    resume=self._req.window_session == wake.session,
                    owner=self._req.device,
                )
        return played

    def _voice_gain(self) -> float:
        """この求めの声の倍率。タイマーが鳴った知らせ（`[タイマー]`）だけ `TIMER_VOICE_GAIN`（既定 1.0）。

        機器の音量には触らず、その 1 回の再生データにだけ掛ける。鳴り終わった次の発話は元の音量。
        """
        text = str(self._req.request_text)
        if self._req.trigger_kind == "機器" and (
            text.startswith("[タイマー]") or text.startswith("[アラーム]")
        ):
            with contextlib.suppress(Exception):
                return float(getattr(self._agent.config, "timer_voice_gain", 1.0) or 1.0)
        # 普段の声は `TTS_GAIN`（環-q-ろ）。ミキサーは音を基準に決めたので声は下げる。
        with contextlib.suppress(Exception):
            raw = getattr(self._agent.config, "tts_gain", 1.0)
            if isinstance(raw, (int, float)) and raw > 0:
                return float(raw)
        return 1.0

    def _stamp_said(self) -> None:
        """自分が声を出した時刻を打つ（話者の寿命・`speaker_hold_sec`・2026-09-17）。

        起点が人の発話で、相手が分かっているなら、話者の指定も延びる（`_speaker_confirmed_at`・
        知-t）——会話中は切れない。
        """
        agent = getattr(self, "_agent", None)
        if agent is None or self._req_device():
            return  # 端末への返事は家で声にしていない。家の話者の持ち時間を延ばさない（端-b 段 1-ろ-2）
        now = time.time()
        req = getattr(self, "_req", None)
        if getattr(req, "trigger_kind", "") == "発話":
            with contextlib.suppress(Exception):
                if agent.speaker_known():
                    agent._speaker_confirmed_at = now

    def _patrol_note(self) -> str:
        """`[いま]` に添える「見ていない順」の 1 行（知-c・2026-09-17）。センサが無ければ空。

        見た印は W に浮かないことがある（印が無い定点は想起に掛からない・08-01）ので、在/不在の層が
        持つ「最後に見た時刻」から出す。渡すのは情動が起点の求めだけ（呼び手が決める）。
        """
        sensor = self._dif.sensor()
        if sensor is None:
            return ""
        try:
            order = sensor.stale_order()
        except Exception:  # noqa: BLE001
            return ""
        if not order:
            return ""
        parts = [f"{p} 未" if s is None else f"{p} {int(s // 60)} 分" for p, s in order]
        return "\n見ていない順：" + "・".join(parts)

    def _target_in_words(self, said: str) -> dict:
        """人の言葉だけで決まる首の行き先。無ければ空（知-m）。"""
        if (
            getattr(self._req, "trigger_kind", "") != "発話"
            or self._req.added  # 言い足しで行き先が変わりうる
            or any(lk.action == "look" for lk in self._req.lookups)  # 2 回目は別の所へ行ける
        ):
            return {}
        return asked_target(getattr(self._agent, "_poses", None) or [], said)

    def _fill_look_target(self, tool_input: dict, *, said: str = "") -> dict:
        """情動が起点で調停が `look` の行き先を書かなかったら、最も長く見ていない定点を機械で入れる。

        人に頼まれた `look`（起点が発話）は、言葉に定点の名前があればそこへ、無ければ LLM が読んだ行き先をそのまま使う（知-m）。
        """
        if target := self._target_in_words(said):
            return target
        if tool_input.get("pose") or tool_input.get("direction"):
            return tool_input
        if getattr(self._req, "trigger_kind", "") != "情動":
            return tool_input
        sensor = self._dif.sensor()
        if sensor is None:
            return tool_input
        try:
            pose = sensor.stalest_pose()
        except Exception:  # noqa: BLE001
            return tool_input
        if not pose:
            return tool_input
        logger.info("event-loop look の行き先を機械で決めた：%s（最も長く見ていない定点）", pose)
        return {**tool_input, "pose": pose}

    def _silence_note(self) -> str:
        """調停へ渡す「いま黙っている」の一行（無ければ空）。黙っている前提が無いと「解かれた」と読めない。

        端末の求めには渡さない。「黙って」は家で声を出さない頼みで、端末への返事は妨げない（b4・端-b 段 1-ろ）。
        """
        if self._req_device():
            return ""
        with contextlib.suppress(Exception):
            from ..core.silence_rules import silence_note

            note = silence_note(self._paju().silence_request(), now=time.time())
            return f"\n{note}" if note else ""
        return ""

    async def _apply_requests(self, decision, *, utterance: str = "") -> Any:
        """調停が読んだ人の求め（沈黙の依頼・名乗り）を掛ける（反復本体の呼び口は 1 つ・番人 231 行）。

        返すのは調停の結果。黙る依頼を受けたら、軽く返す返事を分数と戻し方を伝える文にしたもの（情-u・`_with_silence_reply`）。
        """
        minutes = await self._apply_silence(decision, utterance=utterance)
        # **否定が先**（出-am）。「ちがう、ママだよ」で パパ を外してから ママ を付ける。
        # 逆だと、付けたばかりの人を否定で消すことになる。
        await self._apply_not_person(getattr(decision, "not_person", ""))
        await self._apply_speaker_claim(decision)
        return self._with_silence_reply(decision, minutes, utterance=utterance)

    async def _apply_seen_people(self, people: "list | None") -> None:
        """調停が写真から見立てた人を、顔ぶれへ入れる（出-ae-は・2026-09-22）。

        **推し量ること自体は禁じない。推し量ったなら顔ぶれにも使う**（本人の決定）。15:57 は、
        写真を見て「パパ、おかえりなさい！」と言いながら機械は `unconfirmed` のままだった。

        - **写った人を顔ぶれに入れるか、持ち時間を数え直すだけ**（知-ai・2026-10-05・`set_guessed_present`）。
          写っていない人は消さない——写真は部屋の一部しか写さない。人ごとの持ち時間（10 秒・知-bg）で切れる。
          以前（知-ag）は見立てで入った人をこの並びに置き換えていたので、見回りのたびに顔ぶれが入れ替わった。
        - **話者は付けない**（知-ai）。話者は声・名乗り・`/speaker`・`[名前]` が決める。
        - 家族に当たらない名前と名前の無い人は、**名前の分からない顔ぶれ**として数だけ残す。
          `participants` には入らないので、誰にも対応しない記憶空間は作らない。
        - 見立てが空の反復では顔ぶれを触らない。写真を見ていない反復で顔ぶれを消さないため。

        呼び口は**並び**で受ける。写真の読み取り（`scene.read_photo`・出-au 段 5-7a）と、主LLM の申告
        （`say()` の `seen_people`・出-an）が同じ道を通る——どちらも写真からの推し量りで、
        証拠の種類は同じなので、確信度の上限も揃える。
        """
        from ..core.seen_people import SEEN_CONFIDENCE_MAX, parse_seen_people

        people = list(people or [])
        if not people:
            return
        agent = self._agent
        known, unknown = parse_seen_people(people, str(getattr(agent, "_family_md", "") or ""))
        pmm = getattr(agent, "_pmm", None)
        if pmm is None:
            return
        seen: list[tuple[str, float]] = []
        for name, conf in known:
            pid = pmm.find_person_id_by_name(name)
            if pid is None:
                unknown += 1  # 家族の記述にはあるが人物表に無い。居たことは残す
                continue
            seen.append((pid, conf))
        await pmm.set_guessed_present(seen)
        pmm.note_unknown_present(unknown, confidence=SEEN_CONFIDENCE_MAX)
        # 見立てで話者は付けない（知-ai・2026-10-05・本人の決定ア）。顔ぶれは誰が居るか、話者は誰が話しているかで、
        # 話者は声・名乗り・`/speaker`・`[名前]` が決める。以前（出-as 段 9a）は 1 人なら話者にしていたので、
        # SEEKING の見回りの写真と声が話者を交互に書き換えた。

    async def _apply_not_person(self, claim: str) -> None:
        """身元を否定されたら、その人を顔ぶれから外し、話者を戻す（出-am・2026-09-22）。

        顔ぶれへ**入る**口は 3 つある（顔・声の名乗り・写真からの見立て）のに、**出る**口は
        時間切れと顔の消失しか無かった。誤った見立ては寿命が来るまで残る。

        **由来は問わない**（本人の決定・2026-09-22）。顔で入った人でも、目の前の人が
        「パパじゃない」と言えば外す。名前を言わずに否定されたら、いま話者としている人を
        外す——他に指すものが無く、否定は目の前のやりとりについて言われる。その名前は Jev が選択肢
        「いま話者としている人」から選んで書いてくる（`loop/arbiter`）。

        **空は「打ち消しなし」**（出-ax・2026-10-07）。以前は空ならいまの話者を外していたが、この関数は
        調停のたびに無条件で呼ばれるので、声で付けた話者が毎回 0.4〜2.3 秒で外れた（実機 12:49〜13:28 の 6 回）。
        """
        from ..core.speaker_claim import resolve_claim

        agent = self._agent
        family = str(getattr(agent, "_family_md", "") or "")
        raw = (claim or "").strip()
        if not raw:
            return
        if self._req_device():
            # 端末の言葉は、家のそばに居る人のことを言っていない（端-b 段 1-ろ-3・b3）。
            logger.info("event-loop 端末の求めなので、否定で家の顔ぶれを変えない")
            return
        name = resolve_claim(raw, family)
        if name is None:
            logger.info("否定された「%s」は家族に無いので何もしない", tag(raw))
            return
        # 声の聞き違いなので、頼んだ人からも外す。外さないと、その人の個人の記録が開いたままになる（出-eo・2026-12-25）。
        # 調べている途中の言い足しは調停の読みを通らず、ここへ来ない。
        req = self.__dict__.get("_req")
        if req is not None and resolve_claim(req.asker, family) == name:
            req.asker = ""
        pid = agent._pmm.find_person_id_by_name(name)
        if pid is None:
            logger.info("否定された「%s」は人物表に無いので何もしない", tag(name))
            return
        await agent._pmm.person_left(pid)  # 顔ぶれから外す（話者だったら話者も外れる）
        agent._persons.reset_to_default()
        logger.info("「%s ではない」と言われたので顔ぶれから外した", tag(name))

    async def _apply_speaker_claim(self, decision) -> None:
        """調停が読んだ名乗り（`speaker_claim`）を、**その発話の声が名乗った本人に当たるとき**だけ話者に付ける。

        知-ai（2026-10-05・本人の決定・`設計方針_在席と顔ぶれ` v0.1）で改めた。名乗りは言葉だけでは顔ぶれに入れず、
        名乗った本人に対する声の閾値を下げる印にする（`voice_claim_threshold`・0.30）。在席（カメラ）は見ない。
        当たれば `/speaker` と同じ効きで話者に付け（顔ぶれにも入る）、その声を登録の声と今日の声に足す。
        本人の声の基準がまだ無い・声の特徴が無い・届かないときは何もしない（最初の登録は `/voice`）。

        以前（知-w・知-w-ろ）は在席があれば名乗りだけで付け、無ければ 30 秒預かっていた。テレビの「パパだよ」でも
        付きえたうえ、在席を顔ぶれの門に使う上下が逆の形だった。
        """
        from ..core.speaker_claim import resolve_claim

        claim = str(getattr(decision, "speaker_claim", "") or "")
        if not claim:
            return
        agent = self._agent
        name = resolve_claim(claim, str(getattr(agent, "_family_md", "") or ""))
        if name is None:
            logger.info("名乗り「%s」は家族に無いので話者にしない", tag(claim))
            return
        voice = getattr(self._req, "voice", None)
        pid = agent._pmm.find_person_id_by_name(name)
        if voice is None or not pid:
            logger.info("名乗り「%s」に声の特徴が無いので話者にしない", tag(name))
            return
        score = self._claim_score(pid, voice)
        threshold = agent.config.recognition.voice_claim_threshold
        if score is None or score < threshold:
            logger.info(
                "名乗り「%s」の声が本人に当たらない（%s・閾値 %.2f）",
                tag(name),
                "基準なし" if score is None else f"{score:.2f}",
                threshold,
            )
            return
        await self._set_speaker(name, f"名乗り＋声 {score:.2f}")
        # 確かめたのはこの求めを起こした言葉の声なので、聞いた人もこの人である（出-eo 第 32 段）。
        self._req.asker = name
        self._learn_voice(name, voice)

    def _claim_score(self, pid: str, voice: Any) -> "float | None":
        """名乗った本人の登録の声・今日の声に対する似かた（近いほう）。本人の基準が無ければ None。"""
        from ..core import voice_speaker

        try:
            store = self._voice_store()
            today = clock.today_local()
            registered = {
                k: v for k, v in store.centroids("voice", "registered").items() if k == pid
            }
            todays = {
                k: v for k, v in store.centroids("voice", "today", day=today).items() if k == pid
            }
        except Exception:  # noqa: BLE001
            logger.warning("名乗りの声を照らせなかった", exc_info=True)
            return None
        return voice_speaker.scores(voice, registered, todays).get(pid)

    def _learn_voice(self, name: str, voice: Any) -> None:
        """名乗りが本人の声に当たった発話の声を、その人の登録の声と今日の声に足す（知-ae 段 5・知-ai）。

        登録の声（日をまたいで残る）を育てるのは、名乗りが当たったときと `/voice` だけにする——付け替えの閾値の
        当たり（`_match_voice`）は今日の声にだけ足す。すでに同じ話者でも足す。失敗しても話者の付け方は変えない。
        """
        if voice is None:
            return
        pid = self._agent._pmm.find_person_id_by_name(name)
        if not pid:
            return

        cfg = self._agent.config.recognition
        try:
            store = self._voice_store()
            today = clock.today_local()
            store.add(pid, "voice", "registered", voice, cap=cfg.registered_max)
            store.add(pid, "voice", "today", voice, cap=cfg.today_max, day=today)
            logger.info("名乗りの声を %s の基準に足した", tag(name))
        except Exception:  # noqa: BLE001
            logger.warning("名乗りの声を基準に足せなかった（話者は付けた）", exc_info=True)

    def _voice_store(self):
        """声の特徴の器（共有接続・短く使う・知-ae）。"""
        from ..db import get_db
        from ..store.recognition_embeddings import RecognitionEmbeddingStore

        return RecognitionEmbeddingStore(get_db().conn())

    def _current_speaker_pid(self) -> "str | None":
        """いまの話者の人物 id。既定の人（話者が明示されていない）なら None。"""
        persons = self._agent._persons
        if not getattr(persons, "active_is_explicit", False):
            return None
        return self._agent._pmm.find_person_id_by_name(str(persons.active_name or ""))

    def _keep_name_like(self, trigger: "Trigger", why: str) -> None:
        """名前に似た語がある捨てた声を、期限まで調停の記録に残す（2026-12-06 本人の選択 3）。

        呼んでも起きなかった声を、あとで本人が分けるため。窓の外の声は記録しない決まり（出-as 段 3）を、期限
        （`STTConfig.name_like_record_until`）まで一時的に変える。記憶には混ぜず（道「名前に似た声」）、本文はログに出さない。
        知らない声（客）は残さない（知-ar）。黙っているあいだの声は `_note_muted` が中身ごと残すので、ここでは残さない。
        起こす判定が 1 字違いの名前と読む声（`near_name_only`）も残す。終わりの 2 音が崩れた「パジー」を、起こす判定は名前として
        扱って捨てたのに、記録から漏らしていた（2026-12-10 実機 07:50・本人「Aで」）。同じ関数で読むので、どの門で捨てても
        起こす判定と読みがそろう。
        """
        try:
            self._keep_name_like_now(trigger, why)
        except Exception:  # noqa: BLE001 — 記録のために声を捨てる道を止めない
            logger.warning("event-loop 名前に似た声を記録できなかった", exc_info=True)

    @staticmethod
    def _just_talked() -> bool:
        """自分から話しかけた声を言い終えて `AFTER_TALK_RECORD_SEC` 秒以内か（出-ee の時刻を読む）。"""
        from ..core import self_talk

        last = self_talk.last_talked_at()
        if last is None:
            return False
        return 0 <= (datetime.now(timezone.utc) - last).total_seconds() <= AFTER_TALK_RECORD_SEC

    def _keep_name_like_now(self, trigger: "Trigger", why: str) -> None:
        from datetime import date

        from ..core.wake_strictness import near_name_only
        from ..core.wake_window import sounds_like_name
        from ..store import arbiter_records

        until = getattr(getattr(self._agent.config, "stt", None), "name_like_record_until", "")
        if trigger.source != "voice" or not trigger.query or not isinstance(until, str):
            return
        if date.today().isoformat() > until:
            return
        # 自分から話しかけた直後に、パジュ宛てでないと外した声も残す（返事の取りこぼしかを本人が分ける・2026-12-06 本人の決定）。
        soon = why == "パジュ宛てでない" and self._just_talked()
        if soon:
            why = f"{why}（話しかけた直後）"
        else:
            names = list(self._agent.config.agent_names or [])
            if not sounds_like_name(trigger.query, names) and not near_name_only(
                trigger.query, names
            ):
                return
        arbiter_records.record(
            origin="会話入力",
            utterance=trigger.query,
            state=(
                f"無音らしさ={trigger.no_speech} 確かさ={trigger.logprob} "
                f"在席={'あり' if self._occupied() else 'なし'}"
            ),
            questions={},
            answer={},
            outcome=why,
            path="名前に似た声",
            final="捨てた",
        )
        logger.info("event-loop 名前に似た声を記録した（%s・%d 字）", why, len(trigger.query))

    def _keep_family_talk(self, trigger: "Trigger") -> None:
        """窓の外の家族の話を「聞こえた」として残す仕事を、裏で立てる（記-ae 段 4・2026-11-23 本人の決定）。

        呼ぶのは、パジュ宛てでないと分かって捨てる 2 つの枝だけ（窓の外・家族どうし）。考えている最中の声や、知らない声は来ない。
        吹き出しの表示と話者の付け替えを、埋め込みと DB の書き込みで待たせないよう、裏で書く。
        """
        if trigger.source != "voice" or trigger.voice is None or not trigger.query:
            return
        with contextlib.suppress(RuntimeError):  # 走っている loop が無ければ記録しない
            task = asyncio.get_running_loop().create_task(
                self._record_heard(trigger.query, trigger.voice)
            )
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)

    async def _record_heard(self, text: str, voice: Any) -> None:
        """声で家族の誰かと分かり、ほかの家族の呼び名が出た言葉だけを、話した人の記録で残す。パジュは何もしない。

        書いたその場で「誰について話したか」を Jev に聞き、その人の about の面を立てる（`_spawn_about`・夜の REST は控え）。
        夜に畳むのは about を見直す 2 日を過ぎてから（`loop/rest_fold`）。
        """
        from ..core import voice_speaker

        try:
            cfg = self._agent.config.recognition
            scores = self._voice_scores(voice)
            strict = cfg.voice_switch_threshold if self._occupied() else cfg.voice_alone_threshold
            verdict = voice_speaker.decide(
                self._current_speaker_pid(), scores, loose=cfg.voice_threshold, strict=strict
            )
            pid = verdict.person_id
            if (
                not pid
                or verdict.score < cfg.voice_threshold
                or not self._other_family_named(text, pid)
            ):
                return
            kept = text[:_ORIGIN_MAX]
            obs_id = await self._agent._oif.write(
                MI(id="", content=kept, timestamp=None, direction=HEARD_DIRECTION),
                writer_id=pid,
            )
            logger.info("窓の外の声を記録した（記-ae・%d 字）", len(kept))
        except Exception:  # noqa: BLE001
            logger.warning("窓の外の声を記録できなかった", exc_info=True)
            return
        if obs_id:
            self._spawn_about(obs_id)

    def _other_family_named(self, text: str, speaker_pid: "str | None") -> bool:
        """`text` に、話した人（`speaker_pid`）以外の家族の呼び名が出るか（記-ae）。2 字に満たない呼び名は見ない。"""
        from ..core import parsing
        from ..core.speaker_claim import aliases_of

        members = parsing.parse_family_md(str(getattr(self._agent, "_family_md", "") or ""))
        for row in self._agent._pmm.list_persons():
            pid = str(row.get("id") or "")
            if not pid or pid in (AGENT_SELF_ID, speaker_pid):
                continue
            name = str(row.get("name") or "")
            member = next((m for m in members if m.get("name") == name), None)
            calls = aliases_of(member) if member else [name]
            if any(len(c) >= 2 and c in text for c in calls):
                return True
        return False

    def _call_name_for(self, person_id: str) -> "str | None":
        """人物 id から呼びかけ名（話者の帳面の書き方）。`FAMILY.md` に無ければ人物表の名前。"""
        from ..core import parsing
        from ..core.speaker_claim import call_name_of

        row = next(
            (p for p in self._agent._pmm.list_persons() if str(p.get("id")) == person_id), None
        )
        if row is None:
            return None
        name = str(row.get("name") or "")
        family = str(getattr(self._agent, "_family_md", "") or "")
        member = next((m for m in parsing.parse_family_md(family) if m.get("name") == name), None)
        return call_name_of(member) if member else (name or None)

    async def _match_voice(self, voice: Any) -> None:
        """門を通った声で、誰が話しているかを決める（知-ae 段 4・知-ai 段 4・`設計方針_在席と顔ぶれ` v0.1）。

        **在席（カメラ）を待たない**（知-ai）。声で誰か分かるなら、それは顔ぶれの証拠になる。規則は
        `core/voice_speaker.decide`：いまの話者は緩い閾値（0.25）で続け、別の人への付け替えは状況で変える——在席あり
        `voice_switch_threshold`（0.35）、無し `voice_alone_threshold`（0.45）。どちらでもなければ既定の人に戻す。
        続けたときも、その人の顔ぶれの持ち時間を数え直す。付け替えの閾値で当たった声は今日の声に足す。
        失敗しても会話は止めない。
        """
        if voice is None:
            return

        from ..core import voice_speaker

        cfg = self._agent.config.recognition
        try:
            store = self._voice_store()
            today = clock.today_local()
        except Exception:  # noqa: BLE001
            logger.warning("声で話者を照らせなかった（会話は続ける）", exc_info=True)
            return
        # 昨日までの今日の声を消すのは後片付けで、いまの声が誰かには関わらない。落ちても照らす（出-es 第 13 段）。
        try:
            store.drop_old_today(today)
        except Exception:  # noqa: BLE001
            logger.warning(
                "昨日までの今日の声を消せなかった（話者の付け方は続ける）", exc_info=True
            )
        try:
            scores = self._voice_scores(voice)
            strict = cfg.voice_switch_threshold if self._occupied() else cfg.voice_alone_threshold
            verdict = voice_speaker.decide(
                self._current_speaker_pid(),
                scores,
                loose=cfg.voice_threshold,
                strict=strict,
            )
        except Exception:  # noqa: BLE001
            logger.warning("声で話者を照らせなかった（会話は続ける）", exc_info=True)
            return
        if verdict.sure and verdict.person_id:
            # 今日の声の保存は次の照らしを良くするだけ。落ちても、いまの声の話者は付け替える（出-es・見直しの指摘）。
            try:
                store.add(verdict.person_id, "voice", "today", voice, cap=cfg.today_max, day=today)
            except Exception:  # noqa: BLE001
                logger.warning("今日の声を足せなかった（話者の付け方は続ける）", exc_info=True)
        with contextlib.suppress(Exception):
            self._log_voice_scores(True, scores, verdict)
        try:  # 付け替えも DB を読む。届かなくても、声の言葉は失わない（見直しの指摘）
            await self._apply_voice_verdict(verdict)
        except Exception:  # noqa: BLE001
            logger.warning("声で話者を付け替えられなかった（会話は続ける）", exc_info=True)

    async def _apply_voice_verdict(self, verdict: Any) -> None:
        """`_match_voice` の判定（付け替える・分からない・続ける）を話者へ当てる。"""
        if verdict.action == "switch" and verdict.person_id:
            name = self._call_name_for(verdict.person_id)
            if name:
                await self._set_speaker(name, f"声 {verdict.score:.2f}")
        elif verdict.action == "unknown" and self._current_speaker_pid() is not None:
            self._agent._persons.reset_to_default()
            with contextlib.suppress(Exception):
                self._agent._pmm.clear_speaker()
            logger.info(
                "声が誰にも当たらないので、話者を既定の人に戻した（最も近い %.2f）", verdict.score
            )
        elif verdict.action == "keep" and verdict.person_id:
            with contextlib.suppress(Exception):
                self._agent._pmm.refresh_signal(verdict.person_id)  # 顔ぶれの持ち時間を数え直す

    def _occupied(self) -> bool:
        try:
            return float(self._agent._occupancy() or 0.0) > 0.0
        except Exception:  # noqa: BLE001
            return False

    async def _set_speaker(self, name: str, why: str) -> None:
        """話者を付ける（`/speaker` と同じ効き：`set_active`・`_speaker_set_at`・PMM 同期）。名乗りと写真の見立てが使う。"""
        agent = self._agent
        if str(getattr(agent._persons, "active_name", "") or "") == name and getattr(
            agent._persons, "active_is_explicit", False
        ):
            # 同じ話者のままでも、その人だと分かる印なので顔ぶれの持ち時間は数え直す（知-ai）。
            with contextlib.suppress(Exception):
                pid = agent._pmm.find_person_id_by_name(name)
                if pid:
                    agent._pmm.refresh_signal(pid)
            return
        agent._persons.set_active(name)
        agent._speaker_set_at = time.time()
        with contextlib.suppress(Exception):
            await agent._sync_pmm_speaker(name)
        logger.info("話者を付けた：%s（%s）", tag(name), why)

    async def _apply_silence(self, decision, *, utterance: str = "") -> "int | None":
        """調停が読んだ沈黙の依頼を掛ける／解く（反復本体の呼び口は 1 つ）。

        **名前の関門は窓にまとめた**（出-as §2.5・2026-09-26）。ここへ来る会話入力は、入口で窓を通った
        もの（名前で呼ばれてから 1 分・またはキーボード）だけなので、ここでは名前を見ない。解くのは、
        調停が読めなくても「話していい」と言えば解く（2026-09-16 実機「話していいよ」が効かなかった）。
        """
        from ..core.silence_rules import is_release

        if self._req_device():
            # 端末の言葉では、家の「黙って」を掛けも解きもしない（b4・端-b 段 1-ろ）。
            if decision.silence_minutes or decision.lift_silence:
                logger.info("event-loop 端末の求めなので、家の黙る依頼は掛けも解きもしない")
            return None
        if decision.silence_minutes:
            return await self._accept_silence(decision.silence_minutes)
        if decision.lift_silence or is_release(utterance):
            await self._release_silence()
        return None

    async def _release_silence(self, *, timer_too: bool = False) -> bool:
        """「もう話していいよ」と解かれたら、依頼を消す（2026-09-16 実機）。

        「待てぃ」を調停が「黙っていて」と読み 60 分の依頼になったあと、解く口が無かった
        （解ける条件が退室と期限だけで、`clear_silence()` に呼び手が無かった）。話しかけられた
        だけでは解かない（黙っていてほしい人が用事だけ言うことはある）。解くのは、誰でも、入口の Jev が許しと読んだ
        名前つきの声か、調停が解くと読んだとき（出-as §2.5・2026-11-21 本人の決定 A）。タイマーで黙っているときは、入口の Jev が許しと読んだとき（`timer_too`）だけ、
        そのタイマーを取り消して解く（2026-11-21 本人の決定）。
        解いたら真（解く依頼が無い・タイマーを取り消せない・解けなかったは偽）。
        """
        try:
            sm = self._paju()
            await sm.start()  # 控えを戻してから読む
            req = sm.silence_request()
            if req is None:
                return False
            if req.reason.startswith("timer:") and not timer_too:
                # 調停の読み（`lift_quiet`）や字の形では、タイマーの沈黙を解かない（読み違いでタイマーを消さない）。
                logger.info(
                    "話していいと読まれたが、タイマーの沈黙なので解かない（入口の Jev が解く）"
                )
                return False
            if req.reason.startswith("timer:"):
                # タイマーで黙っているときは、入口の Jev が許しと読んだら、タイマーごと解く（2026-11-21 本人の決定「タイマーの沈黙は、話していいよに
                # なったら、タイマー毎解く認識です」）。取り消すのは、黙る依頼のもとのタイマー（`timer:<id>`）だけ（一時停止中の
                # ほかのタイマーは残す）。道具は例外を出さず (文面, 成功) を返すので、成功を見る。取り消せなければ黙ったまま。
                tool = getattr(self._agent, "_timer_tool", None)
                if tool is not None:
                    _text, ok = await tool.call("cancel_timer", {"id": req.reason[len("timer:") :]})
                    if not ok:
                        logger.warning(
                            "話していいと言われたが、タイマーを取り消せないので黙ったまま"
                        )
                        return False
                await sm.unhush()
                logger.info("話していいと言われたので、タイマーごと黙るのを解いた")
                return True
            # **誰が言っても解く**（出-as §2.5）。話者が分からない家では本人かを決められなかった。控えも状態図が消す。
            await sm.unhush()
            logger.info(
                "話していいと言われたので黙るのを解く（頼んだのは %s）",
                tag(req.person) if req.person else "不明",
            )
            return True
        except Exception:  # noqa: BLE001
            logger.warning("黙るのを解けなかった", exc_info=True)
            return False

    async def _accept_silence(self, asked_minutes: int) -> "int | None":
        """黙っている依頼を受ける。宛先は、いま話している相手。受けたら黙る分数を返す（受けられなければ None）。

        `asked_minutes` は調停が読み取った分数で、`-1` は「頼まれたが長さの指定なし」。
        既定と上限は Config が持つ。
        """
        agent = self._agent
        with contextlib.suppress(Exception):
            from ..silence_state import SilenceRequest

            # **話者が分からなくても受ける**（出-as §2.5）。頼んだ人は分かれば記録し、分からなければ空。
            who = self._current_speaker_name()
            from ..silence_state import resolve_minutes

            minutes = resolve_minutes(
                asked_minutes,
                default=max(1, int(getattr(agent.config, "silence_minutes", 15))),
                maximum=max(1, int(getattr(agent.config, "silence_max_minutes", 60))),
            )
            if minutes <= 0:
                return None
            # 状態図が黙っているへ移り、控え（`save_silence`）を書く。
            await self._paju().hush_with(
                SilenceRequest(person=who, until=time.time() + minutes * 60)
            )
            return minutes
        return None

    def _with_silence_reply(self, decision, minutes: "int | None", *, utterance: str = ""):
        """黙ると受けたら、軽く返す返事を、分数と戻し方を伝える決まった文にする（情-u・2026-11-21 本人の決定「分数と戻し方を
        伝える」）。家族が戻し方を知らず困った（情-u のもと）。軽く返す道（`light`）のときだけ替え、ほかは触らない。"""
        from dataclasses import replace as _replace

        if self._req_device() and getattr(decision, "branch", "") == "light":
            # 端末の「黙って」「話していいよ」は、家の黙るのを掛けも解きもしない（b4）。できない約束をしない（端-b 段 1-ろ-2・言い回しは仮）。
            if getattr(decision, "silence_minutes", None):
                return _replace(decision, text="この端末からは、家のパジュを静かにできないよ。")
            from ..core.silence_rules import is_release

            silent = self._paju().silence_request() is not None
            if silent and (getattr(decision, "lift_silence", False) or is_release(utterance)):
                return _replace(
                    decision, text="この端末からは、家のパジュが静かにしているのを解けないよ。"
                )
        if not minutes or getattr(decision, "branch", "") != "light":
            return decision

        return _replace(
            decision,
            text=f"{minutes} 分しずかにするね。{self._me()}、話していいよって言えば戻るよ。",
        )

    def _current_speaker_name(self) -> str:
        """いま話している相手の名前。分からなければ空文字。

        顔ぶれ表の `is_speaker` を先に見て、無ければ `/speaker` で明示された名前を使う。
        黙っている依頼の宛先を決めるのと、その依頼を誰の返事に掛けるかを決めるのは、
        同じ「誰が話しているか」なので 1 箇所で引く。
        """
        device = self._device_speaker()
        if device is not None:
            return device[1]  # 端末の求めは、端末で押した話者（家の顔ぶれは見ない・端-b 段 1-ろ-3）
        return self._home_speaker_name()

    def _home_speaker_name(self) -> str:
        """家の話者の名前（`_current_speaker_name` の家の側）。開いている端末の求めがあっても、家で聞いた言葉はこちらで読む。"""
        agent = self._agent
        with contextlib.suppress(Exception):
            for row in agent._pmm.presence_status():
                if row.get("is_speaker"):
                    return str(row.get("name") or "")
        if getattr(agent._persons, "active_is_explicit", False):
            known = True
            with contextlib.suppress(Exception):
                known = bool(
                    agent.home_speaker_known()
                )  # 切れていれば「分からない」（知-t）。家の話者の寿命だけを見る（端-b 段 1-ろ-3）
            if known:
                return str(agent._persons.active_name or "")
        return ""

    def _start_lookup(self, utterance: str, tool_input: dict, *, action: str = "recall") -> None:
        """open 意図を O に残し、RH へ投げる（待たない）。意図は常に高々1件に保つ。"""
        # **戻る前に投げる（器を開く）。** 別の仕事の中で投げていたので、反復が戻ってから器が開くまでのあいだ、駆動体は
        # 「何も飛んでいない」と見て列の求めを取り出し、開いている求めに合流させていた（見回りに先回りの知らせが合流し、
        # 頭は見回りのまま耳だけが聞かないへ移った・出-eq・ふだんのログで 10 回）。版は投げてから書く（版の content は
        # 飛行中の一覧を含む）。投げられなかった場合（重複など）は完了が積まれ、次の取込で版が書かれる。
        cl_tool = getattr(self._agent, "_cl_tool", None) if action in _CL_ACTIONS else None
        if cl_tool is not None and tool_input.get("to"):
            tool_input = cl_tool.named(tool_input)
        self._dispatch_lookup(action, tool_input, _query_label(action, tool_input), None)
        # 版も戻る前に列へ並べる。想起は走り出したときに版の列の末尾を待つので、並べるのが遅れると、いま書く版を
        # 除けずに拾う（出-bz-ろ）。
        version = self._queue_version(self._version_content())
        request_id = self._req.request_id  # 「調べ始めた」は投げた求めに付ける（出-es）
        self._background_tasks.add(
            t := asyncio.create_task(self._write_lookup_version(version, request_id))
        )
        t.add_done_callback(self._background_tasks.discard)

    async def _write_lookup_version(
        self, version: "asyncio.Future[str | None]", request_id: "str | None"
    ) -> None:
        """並べた版が書けるのを待ち、O の求めに「調べ始めた」を足す（`_start_lookup` が投げて並べたあと）。

        `request_id` は投げた時点の求め（出-es）。版が書けなくても「調べ始めた」は足す。
        """
        version_id = None
        try:
            # 打ち切り（`_drop_work`）がこの仕事を止めても、版の書き込みは止めない。止めると、列の前の版まで止まり、
            # 書けたのに id を失った版が残りうる（出-es）。
            version_id = await asyncio.shield(version)
        except Exception:  # noqa: BLE001
            # 打ち切りでなく書けなかった（DB・埋め込み）。記録して、調べ始めた印は足す（出-es）。
            logger.exception("event-loop 調べ始めの版を書けなかった")
        # 自分が出した検索が、いま書いたばかりの版そのものを拾わないように狭く除外する。
        # 版の content は語を丸ごと含むので、その語で探せば必ず上位に来る。次の求めに移っていれば触らない。
        # 求めの番号が空なら、求めをまたいで等しく見えるので置かない（見直しの指摘）。
        if version_id and request_id is not None and self._req.request_id == request_id:
            self._recall_exclude_id = version_id
        # 発話の記録は鎖の外だが、検索を始めたことはそこからも辿れたほうがよい。
        # 一度だけ足す（何を調べているかは版の側が持つ）。埋め込みの作り直しを含むので
        # 別スレッドへ逃がす（同期呼び出しでイベントループを止めない）。
        if request_id:
            with contextlib.suppress(Exception):
                await self._agent._oif.append(request_id)

    async def _write_said(
        self, content: str, direction: str, perspective: dict, *, aborted: bool
    ) -> "str | None":
        """言った・言わなかった文を、いまの求めの子として O に書く（打ち切られた求めなら親を付けない）。書けなければ None。"""
        with contextlib.suppress(Exception):
            return await self._agent._oif.write(
                MI(
                    id="",
                    content=content[:500],
                    timestamp=None,
                    direction=direction,
                    parent_id=None if aborted else self._req.request_id,
                ),
                **perspective,
            )
        return None

    async def _record_said(
        self, text: str, *, aborted: bool = False, memories: "list[Recalled] | None" = None
    ) -> "str | None":
        """声になった答えを「自分が答えた」として O に書き、窓の会話とこの求めの記録に足す（返りは書いた id）。

        閉じるとき（`_finish`）と、調べながら話した途中の声（`_say_on_the_way`・環-bd 段 1）の 1 か所。途中の声も次の反復の
        W に載り、閉じたあとのやりとりに入る。打ち切られた求めの声は、言った事実だけを書く（次の求めの id を親にしない）。
        """
        if not text:
            if not aborted:
                self._note_record(None, "答え")
            return None
        # 書く前に読む。書くあいだに返事が次の求めを始めると、`_req` は次の求めのものになる（すぐ返事が来た
        # 話しかけた声ほど印を落とす・記-al 段 3 の見直し）。打ち切られていなければ、ここではまだこの求めである。
        # 窓の会話の行も書く前に足し、書けた id はあとで埋める。書くあいだに届いた家族の返事が、声より前に並ばないように
        # する（並びが逆だと返事なしに数える）。
        talking = self._talking()
        prefetched = self._prefetched_turn()
        request_id = self._req.request_id
        talk, turn = None, None
        if not aborted and (self._req.trigger_kind == "発話" or talking or prefetched):
            # 声になった返事だけを、窓の会話に足す（環-ar 段 A）。声にしなかった文は相手に届いていない。人の言葉への
            # 返事と、パジュから話しかけた言葉だけで、タイマーなどの知らせは会話の行にしない（確認の問いは
            # `_ask_confirm_aloud` が足す）。先回りの知らせは、聞いた人が答えやすいので会話の行にする（記-ag 段 3）。
            # 返事を求める声（自分から話しかけた声・先回りの知らせ）は、返事が無ければ失敗と感じる（記-al 段 1）。名前だけを
            # 呼んだ声（環-bw）は、聞いた人あてではないことが多いので、反応を読む行にしない（満足にも失敗にも数えない）。
            talk = self._window_talk() if self._in_window() else None
            if not cl_requests.call_say(self._req.request_text):
                asks = talking or prefetched
                turn = Turn(paju=True, obs_id="", text=text, asks=asks, talking=talking)
            self._talk_line(self._me(self._current_speaker_name()), text, turn=turn)
        answer_id = await self._write_said(
            f"自分が答えた：{text}", "発話", self._agent._observation_perspective(), aborted=aborted
        )
        if aborted:
            return answer_id
        if talk is not None and turn is not None and answer_id:
            talk.fill(turn, str(answer_id))
            if not turn.asks and memories is not None:
                # 家族の言葉への答え：満足してもらえる見込みを背景で聞く（決定 151・声は遅らせない）
                self._spawn_prediction(talk, str(answer_id), memories)
        # 書くあいだに次の求めが始まっていたら、その求めのやりとりに足さない。
        if self._req.request_id == request_id:
            self._note_record(answer_id, "答え")
        return answer_id

    def _spawn_prediction(self, talk, answer_id: str, memories: "list[Recalled]") -> None:
        """答え（`answer_id`）が声になったら、Jev に W と答えまでの会話の終わりを見せて見込み P を聞き、窓の会話の
        その声の行に埋める（決定 151）。窓が閉じると反応と一緒に表へ書かれる。間に合わなければ空のまま（期待は基準のまま）。
        仕事は最終版の列に置く（求めの取り消しに巻き込まれない・`_spawn_about` と同じ）。"""
        jev = getattr(self._agent, "_jev", None)
        if jev is None or not getattr(jev, "available", False):
            return
        me = self._me()
        w = "\n".join(f"- {reaction.short(r.mi.content)}" for r in memories[:12])

        async def _run() -> None:
            try:
                turns = list(talk.turns)
                upto = next((i for i, t in enumerate(turns) if t.obs_id == answer_id), None)
                if upto is None:
                    return
                p = await jev_judges.judge_answer_prediction(
                    jev, w=w, talk=reaction.talk_text(turns[: upto + 1], me), me=me
                )
                if p is not None:
                    talk.predict(answer_id, p)
            except Exception:  # noqa: BLE001
                logger.warning("答えの見込みを聞けなかった（期待は基準のまま）", exc_info=True)

        with contextlib.suppress(RuntimeError):  # 走っている loop が無ければ聞かない
            writes = self.__dict__.setdefault("_final_writes", set())
            writes.add(task := asyncio.get_running_loop().create_task(_run()))
            task.add_done_callback(writes.discard)

    def _lookup_returned(self) -> bool:
        """この求めで、外へ調べた結果が 1 つ以上届いているか（失敗と、思い出す・見るなどの返りは数えない・環-bd 段 1）。"""
        return any(
            lk.action in _WEB_LOOKUPS and lk.result is not None and not lk.failed
            for lk in self._req.lookups
        )

    async def _say_on_the_way(self, text: str, decision: "Decision") -> None:
        """調べながら話す（環-bd 段 1・2026-12-06 本人の決定）：続けて調べる前に、分かったところまでを声にする。

        発話前の検査に通し、違反なら声にせず捨てる（言い直しは投げない。続きの調べもので答え直せる）。声になったら
        答えの記録と窓の会話に足す（`_record_said`）。話し終えたら `looking_resumed` で頭は返りを待っているへ戻り、耳は
        聞いたまま、合間に届いた反応を受ける（段 2・`_react_in_gap`）。端末の求めと、声にできない求めでは言わない。
        """
        if (
            self._req_device()
            or self._never_speaks()
            or self._req.notice is not None  # 遅れた答えは、最後の声だけで伝えたと数える（環-bw）
            or self._delivery_block_reason()
        ):
            # 端末の求め（端末は最初の say を答えとして受ける）と、声にできない求めでは、途中のひとことは言わない。
            return
        gen = self._request_generation
        violation, verdicts = await self._speech_check_violation(
            text, decision.recent_frame, decision.memories, w_id_map=decision.w_id_map
        )
        if violation or gen != self._request_generation:
            logger.info(
                "event-loop 調べながら話すひとことを言わない：%s", violation or "打ち切られた"
            )
            return
        spoken, outcome = await self._speak(text, hear=self._hears_while_speaking())
        if outcome != "発話":
            return
        aborted = gen != self._request_generation
        await self._record_said(spoken or text, aborted=aborted, memories=decision.memories)
        if aborted:
            return
        self._req.said_on_the_way.append(spoken or text)  # 合間の反応にすぐ応じる印（段 2）
        if verdicts is not None:
            # 言った「言いたかったこと」は、閉じるときに畳む（`_finish` の `_fold_told`・出-as 段 7）。
            self._req.told_unsaid = [
                *self._req.told_unsaid,
                *unsaid.told(verdicts, decision.w_id_map, decision.memories),
            ]
        # 頭は返りを待っているへ戻る。耳は聞いたまま、合間の反応を受ける（段 2）。
        await self._to_state("looking_resumed")
        logger.info("event-loop 調べながら、分かったところまで話した（%d 字）", len(text))

    async def _finish(
        self,
        text: str,
        memories: "list[Recalled]",
        outcome: str,
        *,
        gen: "int | None" = None,
        timed_out: bool = False,
        unanswered: bool = False,
    ) -> None:
        """求めが閉じた反復の後始末：総括ログと永続化。

        閉じ方は `outcome` が持つ——`発話`（声になった）・`沈黙`（地の文だけで声にならず
        `独白` として残る）・`保留`（配信ゲートに止められた）・`独白`（相手が居ない独り言。
        積まずに、思ったことだけ残す・情-c）。**発話だけではない。**

        `timed_out`＝考えすぎて時間切れで閉じた（環-aw 第 1 段 項目 8）。結末とは別に持つ——言った答えは結末 `発話` の
        まま「自分が答えた」として残し、最終版と終了のログにだけ時間切れと書く。
        `unanswered`＝黙ると決めたのではなく、主LLM が落ちるなどで答えが無い（端末の問いを覚えたままにする・環-br）。

        **ここでは何も畳まない。** 求めの版チェーンは `_write_version` が `改訂` で畳み、
        自分が答えた記録は鎖の外にある。要約と内省は背景で遅れて来て、その記録を supersede
        する。
        """
        await self._settle_owed(outcome, text, gen=gen, unanswered=timed_out or unanswered)
        await self._settle_versions(gen=gen)  # 裏で書いている版を待ってから閉じる（出-bz-ろ）
        agent = self._agent
        logger.info(
            # **数えるのは考えた回数**。反復は主LLM の返りで 0 へ戻るので、閉じた時点では
            # 常に 0 で、この求めに何回かかったかを伝えない（環-h）。
            "event-loop 終了: 考えた回数=%d 結末=%s 上限到達=%s 時間切れ=%s text_len=%d",
            self._thinking_round - 1,
            outcome,
            "はい" if self._req.iterations_capped else "いいえ",
            "はい" if timed_out else "いいえ",
            len(text),
        )
        # 自分が言ったことを、**発話の時点で同期に** O へ書く。背景の永続化（要約・内省）を
        # 待つと2秒遅れ、そのあいだに次の反復が起きると「さっき何と言ったか」を拾えない
        # （実機で「それだけ？」に聞き返した）。要約は後から来て、この記録を supersede する。
        #
        # **声になったかで書き分ける。** 主LLM が `say` を呼ばず地の文だけを返した反復は、
        # 画面には出るが**声にはなっていない**（規則 `voice-only-from-say`）。それを
        # 「自分が答えた」と書くと、相手が聞いていない文が答えとして残り、直近のやりとりの枠が
        # 「わたし」として読み返す。**残す価値はある**ので、区別して残す——役割 `独白` は
        # やりとりの項にならないが（`recent_exchanges` が引く役割に無い）、拡散想起の
        # 母集合には入る（`HIDDEN_ROLES` に入れない）。
        # **打ち切られた求めの後始末は、次の求めに触らない**（出-au 段 1-5）。求めの状態は 1 つを共有しており、
        # 返事を声にしている最中に打ち切られると（停止ボタン）、状態はもう次の求めのものになっている。声になった
        # 事実だけを書き（次の求めの id を親にしない）、状態・やりとり・背景の後始末には触らない。
        aborted = gen is not None and gen != self._request_generation
        if aborted and outcome != "発話":
            return
        if aborted:
            logger.info("event-loop 打ち切られた求めの返事なので、言った事実だけ残す")
        else:
            # 頭は考えている/書き留めている（環-aw 決定カ）。打ち切られた求めの後始末は、次の求めの子を動かさない。
            await self._to_state("note_began")
        spoken = outcome == "発話"
        if not aborted and self._req.notice is not None:
            self._req.notice.told(False)  # 声になったときは `_speak` が知らせてある
            self._req.notice = None
            text, outcome = "", "沈黙"  # 頼んだ人あての中身を、言いたかったこととして残さない
        # **話そうとして止められた発話は「〇〇に言いたかったこと」**（出-as 段 7・§2.6）。相手の面に立て、
        # 根づきを 2 にする——情動が発火して相手が映ったとき、想起で上がってくるように。相手が分からなければ
        # パジュ自身の面に「誰かに」。声にしなかっただけの独り言（結末「沈黙」）はいままでどおり。
        wanted = outcome == "独白"
        who_id, who_name = self._addressee() if wanted else (None, "")
        answer_id = None
        if spoken:
            answer_id = await self._record_said(text, aborted=aborted, memories=memories)
        elif text:
            content = unsaid.content(who_name, text) if wanted else f"考えたが言わなかった：{text}"
            perspective = (
                dict(writer_id=AGENT_SELF_ID, participants=[who_id])
                if who_id and not aborted
                else agent._observation_perspective()
            )
            answer_id = await self._write_said(content, "独白", perspective, aborted=aborted)
            if wanted and answer_id:
                with contextlib.suppress(Exception):
                    agent._oif.set_groundedness(answer_id, unsaid.GROUNDEDNESS)
        if aborted:
            return
        if spoken and self._req.told_unsaid:
            await self._fold_told(list(self._req.told_unsaid))
        if not spoken:
            self._note_record(answer_id, "独白")
        # **自分が答えた記録は鎖の外**。何も畳まない。求めの版チェーンは、最後の版
        # （結果が届いた状態）のまま残る。まとめ知識の MI を作る場合は、それが最後の版を
        # 畳む（未実装・`設計方針_求めの版チェーン`）。
        # **最終版を書く**（記-t 段 1）。求めの状態を消す前に組む。収まれば閉じたその場で、超えれば下で背景に出す。
        self._keep_prefetched()  # 先回りして調べた結果を知らせ待ちへ（記-ag 段 2）。求めの状態を消す前に
        # 閉じたを知らせる端末は待つ前に取る（待つあいだに次の求めが器を使い始めると、その端末に送って印を立ててしまう）。
        # 印を立てたので、閉じる途中で落ちても必ず送る（落ちたあとの `_hear_again` は、印を見て送らない）。
        device = self._closing_device()
        # 会話の要約は裏で書くので、書き手と顔ぶれは閉じる前のいまの求めで決める（端末の話者は閉じる所で外す・端-b 段 1-ろ-3）。
        # 感情の材料（情-t）も同じ所で決める。どちらも最初の待ちの前に読む（待つあいだに次の声の求めが始まると、言葉と
        # 話し手が次の人のものになる）。話し手は会話の書き手と同じ（端末の話者、または家の話者が分かるときだけ）。
        # 読むのは try の中（読めずに落ちても、下の finally で端末へ閉じたを送る）。
        try:
            perspective = agent._conversation_perspective()
            heard = self._req.utterance or ""
            writer = perspective.get("writer_id")
            person_id = writer if heard and writer and writer != DEFAULT_PERSON_ID else None
            pending_final = await self._close_final(outcome, text, timed_out=timed_out)
            self._stop_wait_watch()  # 待たせている時間の見張りは求めと一緒に閉じる（出-au 段 2）
            self._req.speaker = None
            self._req.place = None
            self._req.request_id = None
            await self._to_state("request_closed")  # 頭は何もしていない、耳は聞く（環-aw）
            self._req.live_version_id = None
            self._recall_exclude_id = None  # 想起から除く印も求めと一緒に外す（出-es）
            self._close_open_lookups(self._req.lookups, state=_intents.CLOSED)
            self._req.lookups.clear()
            self._req.told_unsaid = []
            self._req.said_on_the_way = []
            self._req.added = []
            self._req.added_rang = set()
            self._req.draft = ""
            self._req.seen_image_path = None
            self._req.failed_actions.clear()
            self._req.spent_actions.clear()
            self._req.fired_axis = ""
            self._req.iterations = 0
            self._req.iterations_capped = False
        finally:
            self._tell_device_closed(device)
        self._notify_request_state(False)
        # やりとりへ渡す区間を取り出してから捨てる（渡す前に消すと空で渡る）。共起はターンの記録を使わない
        # （起点と答えに使った記憶だけ・記-s）。
        noted = self._close_exchange() or []
        self._req.turn_records, self._req.exchange_start = [], 0
        # **やりとりの関係はここで同期で書く。** 背景（要約待ち）で書くと、閉じた 0.1 秒後に
        # 起きた反復（待たされていた入室）が直近のやりとりを空で引く（2026-09-13 実機）。
        # 要約は背景でできたときに、この関係の末尾へ足される。
        exchange_id: int | None = None
        if noted:
            with contextlib.suppress(Exception):
                exchange_id = agent._oif.link(
                    KIND_EXCHANGE, [(i, r, n) for n, (i, r) in enumerate(noted)]
                )
        if pending_final is not None:
            self._spawn_final(pending_final, exchange_id)
        try:
            origin = self._req.utterance or self._req.cue
            if not spoken and self._req.trigger_kind == "機器":
                origin = cl_requests.noted(origin)
            elif (relay := self._req.relay) is not None:
                origin = cl_requests.relayed(relay.who, relay.request, relay.name)
            arousal = await agent._turn_arousal(origin, text)
            agent._spawn_background_task(
                agent._run_post_response_pipeline(
                    user_input=origin,
                    heard=heard,  # 家族の言葉だけ（cue は渡さない・情-t）
                    person_id=person_id,
                    final_text=text,
                    camera_used=False,
                    arousal=arousal,
                    memories=memories,
                    # 会話要約は背景で作られるので、向こうでこの関係の末尾に足す。
                    exchange_id=exchange_id,
                    perspective=perspective,
                ),
                name="event-post-response",
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("event-loop persistence spawn failed: %s", e)


class _ReactionCue:
    """話しかけたときの合図の 1 回分（出-bg）。Jev が決めたら機械音 A を止め、決めた動作に合わせた合図を流す。"""

    def __init__(self, ip: "InformationProcessing", thinking: Any) -> None:
        self._ip = ip
        self._thinking = thinking
        #: 合図を始めた求めの世代。決まるまでに打ち切られて次の求めになっていたら、合図の印を次の求めに立てない（出-dc）。
        self._gen = getattr(ip, "_request_generation", 0)

    def decided(self, final: str) -> None:
        from ..core import reaction_cue as rc

        self.stop()
        cue = rc.cue_for(final)
        if cue == rc.NONE or self._gen != getattr(self._ip, "_request_generation", 0):
            # 決まるまでに打ち切られて次の求めになっていたら、古い求めの合図も待ちの電子音も鳴らさない（出-dc）。
            return
        if self._ip._req.hai:
            return  # もう「はいっ」と言った（出-fo）
        task = self._ip._dif.play_cue(cue)
        if task is None:
            return
        # 黙ったら黙る音を鳴らす目印（出-dc）。合図が鳴っているあいだ、待ちの電子音は休む（声＝合図・`_sounding`）。
        self._ip._req.cue_played = True

    def stop(self) -> None:
        with contextlib.suppress(Exception):
            self._thinking.stop()
