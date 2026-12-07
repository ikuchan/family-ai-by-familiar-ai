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
