"""記録に「明日」「今夜」を残さない。保存の口で日付に置き換える（出-ek の 3・2026-12-07 本人「そもそも、相対日付による
記録を許さないようにしてほしい」→「保存をアにして」）。

12/06 に書いた「明日の試合」を 12/07 に読むと、今日の試合なのに明日と読める。記録を書く入口（`materialize_save_event`・
埋め込みを作る前）で、書いた日から見たその日を「12月7日（月）」と書き、相対の言葉を残さない。
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import date, datetime, timezone
from unittest.mock import patch

import numpy as np
import psycopg2
import psycopg2.extras

from familiar_agent.core.dates_from_now import absolutize

SUN = date(2026, 12, 6)


def test_day_words_become_dates():
    assert absolutize("明日の試合が楽しみ", SUN) == "12月7日（月）の試合が楽しみ"
    assert absolutize("今日は雨", SUN) == "12月6日（日）は雨"
    assert absolutize("昨日と一昨日", SUN) == "12月5日（土）と12月4日（金）"
    assert absolutize("明後日9時から", SUN) == "12月8日（火）9時から"


def test_times_of_day_keep_their_part():
    assert absolutize("今夜は早く寝る", SUN) == "12月6日（日）の夜は早く寝る"
    assert absolutize("今朝は寒かった", SUN) == "12月6日（日）の朝は寒かった"
    assert absolutize("昨夜の試合", SUN) == "12月5日（土）の夜の試合"


def test_more_words_and_what_paju_copied_from_w():
    """**見直しの指摘（3 回目）**：「明朝」「明晩」と、パジュが W から写して言った「3日後」も日付にし、写った添え書きは外す。"""
    assert absolutize("明朝出かける", SUN) == "12月7日（月）の朝出かける"
    assert absolutize("明晩の試合", SUN) == "12月7日（月）の夜の試合"
    assert absolutize("3日後の試合（12月9日・水）が楽しみ", SUN) == "12月9日（水）の試合が楽しみ"
    assert absolutize("明日の試合（12月7日・月）", SUN) == "12月7日（月）の試合"


def test_a_quote_over_lines_is_left_alone():
    """**見直しの指摘（3 回目）**：行をまたぐかぎかっこ（歌詞など）の中はそのまま。"""
    text = "歌詞：「今日も晴れ\n明日も晴れ」"
    assert absolutize(text, SUN) == text


def test_a_word_with_its_own_date_drops_the_word():
    """書いた日から見て、言葉と日付が同じ日なら、言葉を外して日付だけを残す。違う日なら言葉を日付にする。"""
    assert absolutize("明日12/7（月）はテニス", SUN) == "12/7（月）はテニス"
    assert absolutize("昨日は12/1の話をした", SUN) == "12月5日（土）は12/1の話をした"


def test_what_is_not_a_day_word_is_left_alone():
    """**反証の側**：語の頭（「明日葉」）・ひらがな（「あさって」は「漁って」でもある）・かぎかっこの中（曲や番組の名前）は
    そのまま。日付の無い文は変わらない。"""
    for text in (
        "明日葉を食べた",
        "ゴミをあさってた",
        "「明日があるさ」を流した",
        "毎日楽しい",
        "12月10日の試合",
    ):
        assert absolutize(text, SUN) == text


# ── 保存の口（テスト DB）────────────────────────────────────────────────────────

_FIXED_VEC = np.zeros(1024, dtype=np.float32)
_FIXED_VEC[0] = 1.0


def _content_of(obs_id: str) -> str:
    conn = psycopg2.connect(
        os.environ["DATABASE_URL"], cursor_factory=psycopg2.extras.RealDictCursor
    )
    with conn.cursor() as cur:
        cur.execute("SELECT content FROM observations WHERE id = %s", (obs_id,))
        row = cur.fetchone()
    conn.close()
    return str(row["content"])


def test_a_saved_record_has_no_relative_day_word():
    """記録の時刻（`at`）の日から見た日付で保存し、埋め込みも置き換えた文から作る。"""
    from familiar_agent.tools.memory import ObservationMemory, _EmbeddingModel

    with patch.object(_EmbeddingModel, "pre_warm"):
        mem = ObservationMemory()
    tag = uuid.uuid4().hex[:8]
    with patch.object(_EmbeddingModel, "encode_document", return_value=[_FIXED_VEC]) as enc:
        obs_id, _ = mem.save_with_id(
            f"明日の試合が楽しみ {tag}",
            materialize_now=True,
            at=datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc),  # 家の日付でも 12/06
        )
        # **見直しの指摘（3 回目）**：後で書かれる記録（`materialize_now=False`）も、言葉を受け取った日から見る。
        queued, _ = mem.save_with_id(f"今日は雨 {tag}", materialize_now=False)
    assert obs_id is not None
    assert _content_of(obs_id) == f"12月7日（月）の試合が楽しみ {tag}"
    assert enc.call_args_list[0].args[0] == [f"12月7日（月）の試合が楽しみ {tag}"]
    assert queued is not None
    with patch.object(_EmbeddingModel, "encode_document", return_value=[_FIXED_VEC]):
        with patch(
            "familiar_agent.store.clock.now_utc",
            return_value=datetime(2027, 1, 1, tzinfo=timezone.utc),
        ):
            stored = mem._observations.materialize_save_event(queued, _payload_of(queued))
    today = date.today()
    assert (
        _content_of(stored)
        == f"{today.month}月{today.day}日（{'月火水木金土日'[today.weekday()]}）は雨 {tag}"
    )


def _payload_of(event_id: str) -> dict:
    conn = psycopg2.connect(
        os.environ["DATABASE_URL"], cursor_factory=psycopg2.extras.RealDictCursor
    )
    with conn.cursor() as cur:
        cur.execute("SELECT payload_json FROM memory_events WHERE event_id = %s", (event_id,))
        row = cur.fetchone()
    conn.close()
    return dict(json.loads(row["payload_json"]))


# ── 出-ek の残り（2026-12-08・本人「出-ek の残り」）──────────────────────────────────────────


def test_a_greeting_is_not_a_date():
    """「今日は！」はあいさつ。**反証の側**：「今日は。」「今日は？」「今日は、雨」は日付にする（見直しの指摘）。"""
    assert absolutize("今日は！", SUN) == "今日は！"
    assert absolutize("パパ、今日は！", SUN) == "パパ、今日は！"
    assert absolutize("いつ？今日は。", SUN) == "いつ？12月6日（日）は。"  # 「いつ？」への答え
    assert absolutize("今日は？", SUN) == "12月6日（日）は？"
    assert absolutize("今日は、雨", SUN) == "12月6日（日）は、雨"


def test_years_months_and_weeks_become_dates():
    """週は月曜から（仮）。年度・再来週などの組みの言葉は読まない。"""
    assert absolutize("去年の夏", SUN) == "2025年の夏"
    assert absolutize("来年から", SUN) == "2027年から"
    assert absolutize("今年は暑い", SUN) == "2026年は暑い"
    assert absolutize("来月の発表会", SUN) == "2027年1月の発表会"
    assert absolutize("先月", SUN) == "2026年11月"
    assert absolutize("来週は忙しい", SUN) == "12月7日（月）からの週は忙しい"
    assert absolutize("先週の試合", SUN) == "11月23日（月）からの週の試合"
    assert absolutize("今週末は雨", SUN) == "12月5日（土）〜6日（日）は雨"
    assert absolutize("来週末", SUN) == "12月12日（土）〜13日（日）"
    assert absolutize("来週の月曜に", SUN) == "12月7日（月）に"
    assert absolutize("来週水曜日から", SUN) == "12月9日（水）から"
    for text in ("来年度の予算", "今年度", "再来週", "再来月", "再来年", "「去年の今頃」を聴いた"):
        assert absolutize(text, SUN) == text


def test_a_week_word_read_back_later_is_said_from_then():
    """保存した形を、後の日に W で読むと、いまから見た言い方になる（往復）。"""
    from datetime import timedelta as _td
    from datetime import timezone as _tz

    from familiar_agent.core.dates_from_now import rewrite

    stored = absolutize("来週末は雨", SUN)
    later = datetime(2026, 12, 10, 9, 0, tzinfo=_tz(_td(hours=9)))
    assert rewrite(stored, later, max_days=31) == "明後日〜3日後は雨（12月12日・土、12月13日・日）"


def test_window_lines_over_midnight_keep_their_own_day():
    """窓の会話が真夜中をまたいでも、行ごとにその日から見た日付にする（時刻が戻ったら次の日）。"""
    from datetime import timedelta as _td
    from datetime import timezone as _tz

    from familiar_agent.core.dates_from_now import absolutize_lines

    opened = datetime(2026, 12, 7, 23, 40, tzinfo=_tz(_td(hours=9)))
    lines = [
        "- 23:50:00 パパ：明日の試合",
        "- 23:59:30 パジュ：今夜は寒い",
        "- 00:05:00 パパ：明日も晴れ",
    ]
    assert absolutize_lines(lines, opened) == [
        "- 23:50:00 パパ：12月8日（火）の試合",
        "- 23:59:30 パジュ：12月7日（月）の夜は寒い",
        "- 00:05:00 パパ：12月9日（水）も晴れ",
    ]


def test_the_window_final_is_dated_line_by_line_before_it_is_shortened():
    import inspect

    from familiar_agent.loop.event_loop import InformationProcessing

    src = inspect.getsource(InformationProcessing._spawn_final)
    assert "absolutize_lines(" in src
    assert src.index("absolutize_lines(") < src.index("shorten_final(")


def test_period_words_inside_longer_words_are_left_alone():
    """**見直しの指摘**：長い語の中（「将来年金」「以来月に」「未来年表」）は読まない。週末の後ろの土曜・日曜はその日にする。
    「去年の12月10日」は年つきの日付にする（W がその年の日付と読めるように）。"""
    for text in ("将来年金が心配", "それ以来年に一度", "以来月に会う", "未来年表"):
        assert absolutize(text, SUN) == text
    assert absolutize("今週末の土曜に", SUN) == "12月5日（土）に"
    assert absolutize("来週末日曜日", SUN) == "12月13日（日）"
    assert absolutize("去年の12月10日に転んだ", SUN) == "2025年12月10日に転んだ"
    assert absolutize("今日はー公園に行った", SUN) == "12月6日（日）はー公園に行った"


def test_a_window_line_a_moment_before_the_opening_stays_on_that_day():
    """**見直しの指摘**：開いた時刻よりわずかに前の時刻の行（時計の読みのずれ）で日を進めない。"""
    from datetime import timedelta as _td
    from datetime import timezone as _tz

    from familiar_agent.core.dates_from_now import absolutize_lines

    opened = datetime(2026, 12, 7, 10, 0, 1, tzinfo=_tz(_td(hours=9)))
    assert absolutize_lines(["- 09:59:59 パパ：明日の試合"], opened) == [
        "- 09:59:59 パパ：12月8日（火）の試合"
    ]


def test_review_round_two():
    """**見直しの指摘（2 回目）**：「去年の今日」はその年の同じ日・「来週の今日」は 7 日後。「12月10日前後」は日付のまま。
    あいさつの後ろに改行と日付が来ても、あいさつは読まない。"""
    assert absolutize("去年の今日は雨", SUN) == "2025年12月6日（土）は雨"
    assert absolutize("先月の今日", SUN) == "11月6日（金）"
    assert absolutize("来週の今日", SUN) == "12月13日（日）"
    assert absolutize("12月10日前後", SUN) == "12月10日前後"
    assert absolutize("今日は！\n12月10日に試合", SUN) == "今日は！\n12月10日に試合"


def test_a_window_opened_just_after_midnight():
    from datetime import timedelta as _td
    from datetime import timezone as _tz

    from familiar_agent.core.dates_from_now import absolutize_lines

    opened = datetime(2026, 12, 8, 0, 0, 1, tzinfo=_tz(_td(hours=9)))
    assert absolutize_lines(["- 23:59:58 パパ：明日", "- 00:00:30 パパ：明日"], opened) == [
        "- 23:59:58 パパ：12月8日（火）",
        "- 00:00:30 パパ：12月9日（水）",
    ]


def test_review_round_three():
    """**見直しの指摘（3 回目）**：同じ日の窓で 12 時間を超えて離れた行は前の日にしない。「今週中」は月曜から日曜まで、
    「今週末の月曜」は読めないのでそのまま。"""
    from datetime import timedelta as _td
    from datetime import timezone as _tz

    from familiar_agent.core.dates_from_now import absolutize_lines

    opened = datetime(2026, 12, 7, 8, 0, tzinfo=_tz(_td(hours=9)))
    assert absolutize_lines(
        ["- 08:00:05 パパ：明日の試合", "- 21:30:00 ママ：明日は雨"], opened
    ) == [
        "- 08:00:05 パパ：12月8日（火）の試合",
        "- 21:30:00 ママ：12月8日（火）は雨",
    ]
    assert absolutize("今週中に返す", SUN) == "11月30日（月）〜12月6日（日）に返す"
    assert absolutize("来週いっぱい休み", SUN) == "12月7日（月）〜13日（日）休み"
    assert absolutize("今週末の月曜", SUN) == "今週末の月曜"
    assert absolutize("今年中に", SUN) == "2026年中に"
