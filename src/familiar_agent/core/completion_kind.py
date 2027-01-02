"""完了（自分の動作の結果が届いた）を、機械が「何が起きたか」に分ける（出-ay 段 4-2・2026-10-09・`設計方針_判定の段` §2.2.5）。

調停の組み替えで、完了の 1 回目（何が起きたか）は機械が決め、2 回目（どうするか）は選択肢が 2 つ以上のときだけ Jev に聞く
と決めた（本人）。ここは道具の名前・失敗の印・結果の文・求めの起点から、種類と並べる動作を返すだけで、何も呼ばない。

動作の鍵：`silent`（黙る）・`tell_light`（軽く伝える）・`reply_light`（軽く返す）・`talk_light`（軽く話しかける）・
`reply_full`（考えて返す＝主LLM）・道具の名前（そのまま投げる）。

失敗で特別に扱うのは 3 つだけ。頼まれて開いたページと人への頼みは、主LLM が続きを決める（知-ck）。「別の曲が鳴っている」（知-al）はかけ直し、検索の結果が空なら記憶か調べ直すかを Jev に聞く。
ほかの失敗（使えない・見つからない・時間切れ・知らない文）は、どれも軽く伝える。道具ごとに言い回しが違うので、言い回しで
細かく分けない。
"""

from __future__ import annotations

#: 同じ求めで同じ見出しの操作をもう一度投げようとして、投げずに前の結果を返したときの印（`event_loop._dispatch_lookup`）。
ALREADY_TRIED = "この求めですでに調べた"

#: この求めで調べもの（`search_deferred`）を使い切って、投げなかったときの印（出-dg ろ・`event_loop._dispatch_lookup`）。
SEARCH_SPENT = "この求めの調べもの（合わせて 2 回）は使い切った"

#: 合間の反応で調べ直したとき、置き換えた調べものに付ける結果（環-bd 段 2）。調べた結果ではないので、調べものの 2 回にも、
#: すでに調べた語にも数えない（出-eo 第 30 段）。
REPLACED_BY_REACTION = "（言い直されたので、この調べものはやめて調べ直した）"


def is_spent(result: "str | None") -> bool:
    """使い切って投げなかった調べものの完了か（出-dh）。器は完了の行き先なので作るが、調べた結果ではない。"""
    return SEARCH_SPENT in (result or "")


#: 話者ゲートで開かず、投げなかった個人の記録に付ける結果（出-eo 第 32 段）。道具の失敗ではなく、調べた結果でもない。
#: 失敗にも、すでに調べた語にも数えないので、本人が聞き直せば引ける。
NOT_OPENED = "この求めでは開けない個人の記録なので見ていない（持ち主が自分で聞き直せば見られる）"


def not_run(result: "str | None") -> bool:
    """投げなかった調べものの完了か（使い切った・開けなかった）。調べた結果として数えない。"""
    return is_spent(result) or NOT_OPENED in (result or "")


#: 調べものの道具（頼まれたら答えを返す・自分からなら覚えておく）。`ask_vault_` で始まる本人の記録も含む。
_RESEARCH = frozenset(
    {
        "search_deferred",
        "fetch_deferred",
        "recall",
        "recall_as",
        "recall_deeper",
        "recall_when",
        "recall_recent",
        "recall_tree",
        "recall_thread",
        "house_rules",
        "family_schedule",
        "get_weather",  # 天気（知-bx）
        "get_football",  # サッカーの試合（知-by）
        "get_news",  # ニュースの見出し（知-ca）
        "ask_cl",  # cl に頼む（環-bj）。あとで知らせると言えるのは覚えた印（WATCH_MARK）があるときだけ
        "notion_search",
        "journal",
        "vault",
    }
)
#: 頼まれたら、帰りの答えをいつも主LLM が作る調べもの（2026-12-21・本人の決定）。家の記録・予定・思い出すは含めない。
_ANSWERED_BY_MAIN = frozenset(
    {"search_deferred", "fetch_deferred", "get_weather", "get_football", "get_news"}
)
_LOOK = frozenset({"look", "see"})
#: 首を向けるだけの頼み（「右向いて」）の返りに付ける印（`event_loop._run_camera`）。
TURN_ONLY = "（頼まれたのは向くことだけ）"
#: 首の道具（`tools/camera`）の返りに入る言葉：向いた・もう端か、その先に知っている場所が無くて向かなかった。
TURNED = "のほうを向いた"
NOT_TURNED = "首は動かさなかった"
#: 横へ回って端に着いたときに、向いた返りへ足す文の書き出し（知-m・2027-01-02）。
AT_END = "そこが端で、"
#: 頼まれた所を、頼まれる前から向いていたときの返りの言葉（「向いた」と言うと、動かないのに動いたと聞こえる）。
ALREADY_TURNED = "のほうは、もう向いていた"

#: 端末の求めの音楽を端末の Spotify で開いたときの返りに入る字（端-c c6b・`event_loop._device_music`）。
#: 家では鳴った音で分かるので黙るが、端末では何を開いたか・再生は端末で押すことを軽く伝える。
OPENED_ON_DEVICE = "頼んだ端末の Spotify"
#: 掛ける道具（`set_timer`・`set_alarm`）が確認待ちを置いたときの返りの書き出し。
NOT_SET_YET = "まだ掛けていない"
#: 印刷の道具が確認待ちを置いたときの返りの書き出し（知-bo・`tools/print_tool` がここから読む）。
NOT_PRINTED_YET = "まだ刷っていない"
#: 刷ったときの返り（出-fr・2027-01-02・本人）。このまま声にする。軽量LLM に渡すと、紙に出した中身をもう一度全部話した。
PRINTED = "印刷したよ。"
#: 確かめを置く道具と、そのときの返りの書き出し。
_ASKS_FIRST = {
    "set_timer": NOT_SET_YET,
    "set_alarm": NOT_SET_YET,
    "print_document": NOT_PRINTED_YET,
}

#: 成功した操作 → 並べる動作（本人の表・2026-10-09）。
_DONE: "dict[str, tuple[str, tuple[str, ...]]]" = {
    # 深く調べた答え（出-dh）。調停が書き直さずにそのまま話す（`arbiter._completion_by_rule` の `speak_result`）。
    "deep_research": ("深く調べた答えが届いた", ("speak_result",)),
    "play_music": ("音楽をかけた", ("silent",)),
    "stop_music": (
        "音楽を止めた",
        ("silent",),
    ),  # 止まったことは音で分かる（2026-10-09 本人・正解の 6）
    "next_track": ("次の曲・音量を変えた", ("silent",)),
    "music_volume": ("次の曲・音量を変えた", ("silent",)),
    "set_timer": ("タイマー・アラームを掛けた", ("tell_light",)),
    "set_alarm": ("タイマー・アラームを掛けた", ("tell_light",)),
    "cancel_timer": ("タイマー・アラームを止めた・一時停止・再開した", ("tell_light",)),
    "pause_timer": ("タイマー・アラームを止めた・一時停止・再開した", ("tell_light",)),
    "resume_timer": ("タイマー・アラームを止めた・一時停止・再開した", ("tell_light",)),
    "cancel_alarm": ("タイマー・アラームを止めた・一時停止・再開した", ("tell_light",)),
    "start_stopwatch": ("ストップウォッチで測り始めた", ("tell_light",)),
    "stop_stopwatch": ("ストップウォッチを止めた", ("tell_light",)),
    "set_destination": ("車の画面に行き先を出した・消した", ("tell_light",)),
    "confirm": ("確認待ちに答えた", ("tell_light",)),
    "decline": ("確認待ちに答えた", ("tell_light",)),
}


def is_research(action: str) -> bool:
    """調べもの（検索・記憶・家の記録）の完了か。返りが長く W に載っているもの。"""
    return _research(action)


def _research(action: str) -> bool:
    return action in _RESEARCH or action.startswith("ask_vault_")


def kind_of(
    action: str,
    *,
    failed: bool,
    result: "str | None",
    origin: str,
    spent_with_results: bool = False,
) -> "tuple[str, tuple[str, ...]] | None":
    """(何が起きたか, 2 回目に並べる動作)。表に無い道具は None（いままでの判定に任せる）。

    `spent_with_results`：この求めで調べものを使い切っていて、ほかに結果の届いた調べものがある（出-dh）。
    """
    text = (result or "").strip()
    if ALREADY_TRIED in text:
        # 同じ求めで同じ操作をもう一度選んだ（出-be）。投げずに前の結果が返ってきたので、もう一度かけ直す・調べ直すと
        # 反復の上限まで同じことが続く。道具に関係なく、前の結果を軽く伝えて終える。
        return "同じことをもう一度頼もうとした", ("tell_light",)
    if is_spent(text):
        # 調べものを使い切った（出-dg ろ）。届いた結果から、分かったことと分からないことを主LLM が答える。
        # 自分から調べた（情動）なら頼まれていないので、話しかけるまで。
        if origin == "情動":
            return "自分から調べに行ったが使い切った", ("silent", "talk_light")
        return "調べものを使い切った", ("reply_full",)
    if NOT_OPENED in text:
        # 話者ゲートで開かなかった（出-eo 第 32 段）。見ていないので、軽量LLM に「できた」と渡さず、ネットでも調べない。
        if origin == "情動":
            return "開けない個人の記録だったので見ていない", ("silent",)
        return "開けない個人の記録だったので見ていない", ("reply_full",)
    if failed and spent_with_results and action == "search_deferred":
        # 使い切ったあとに、まだ届いていなかった調べものが失敗して届いた（出-dh）。いまやることは使い切ったときと
        # 同じで、届いた結果から答える。軽く伝えると、1 回目の結果が軽く触れるだけで終わる。
        if origin == "情動":
            return "自分から調べに行ったが使い切った", ("silent", "talk_light")
        return "調べものを使い切った（最後の 1 回は失敗した）", ("reply_full",)
    if failed:
        if "別の曲が鳴っている" in text:
            return "頼んだものと違うものになった", ("play_music",)
        if action in ("fetch_deferred", "ask_cl") and origin != "情動":
            # ページを開けなかった・人に頼めなかった（知-ck）。人に頼むか、ほかの結果から答えるかを主LLM が決める。
            return "頼まれて開いたページか、頼んだ人が、うまくいかなかった", ("reply_full",)
        return "うまくいかなかった", ("tell_light",)
    if action == "search_deferred" and not text:
        return "検索の結果が 0 件", ("recall", "search_deferred")
    self_started = origin == "情動"
    if _research(action):
        if self_started and action in ("get_weather", "get_football"):
            # 自分から天気予報を見た（知-bx）。天気は検索に任せない（古い抜粋で晴れと伝えた）ので、調べ直すを並べない。
            # サッカーの試合も同じ（知-by 候補 1・探す気持ちで自分から試合を見る）。
            return "自分から調べに行った結果が届いた", ("silent", "talk_light")
        if action in _ANSWERED_BY_MAIN and not self_started:
            # 頼まれた調べもの（検索・天気・試合・ニュース）の帰りは、いつも主LLM が答える（2026-12-21・本人の決定）。
            # 12/21 18:14・18:15、試合の道具が別のチームの順位を取ってきたのに、軽量LLM がそのまま短く答えた。主LLM なら問いと
            # 結果の食い違いに気づいて調べ直せる。調べ直しも主LLM が選ぶので、ここで調べ直すを並べない。
            return "頼まれた調べものの答えが届いた", ("reply_full",)
        if self_started:
            return "自分から調べに行った結果が届いた", ("silent", "talk_light", "search_deferred")
        return "頼まれた調べものの答えが届いた", ("reply_full", "reply_light", "search_deferred")
    if action == "play_music" and OPENED_ON_DEVICE in text:
        return "端末の Spotify で開いた", ("tell_light",)
    if action == "music_suggestion_reply":
        # すすめた曲への返事（段 4-4f・本人の決定ア）。かけたら音で分かるので黙り、断られたら受け取ったと軽く伝える。
        if "もう勧めない" in text:
            return "すすめた曲を断られた", ("tell_light",)
        return "すすめた曲をかけた", ("silent",)
    if action in _LOOK:
        if self_started:
            return "自分から見に行った結果が届いた", ("look", "talk_light", "silent")
        if NOT_TURNED in text:
            return "頼まれた向きへは、首を動かせなかった", ("tell_light",)
        if ALREADY_TURNED in text and TURN_ONLY in text:
            return "頼まれた所は、頼まれる前からもう向いていた", ("reply_light",)
        if TURN_ONLY in text:  # 見直すことは無いので、Jev に聞かずに短く伝える（知-m）
            return "頼まれて首を向けた結果が届いた", ("reply_light",)
        if action == "see":  # 首を動かしていないのに「向きました」と言った（2027-01-02 実機 09:24）
            return "頼まれて、首は動かさずに見た結果が届いた", ("reply_light", "look")
        return "頼まれて見た結果が届いた", ("reply_light", "look")
    if text == PRINTED:
        return "印刷を頼んだ", ("speak_result",)
    if action in _ASKS_FIRST and text.startswith(_ASKS_FIRST[action]):
        # 確認の問いは機械が読み上げている（出-ag-ろ）ので、完了では話さない（10/13 19:19 に軽量LLM が同じ問いをもう一度言った）。
        return "確認の問いを出した", ("silent",)
    return _DONE.get(action)
