"""直近のやりとりは、人との言葉だけ（出-ar・2026-09-24）。

やりとりの**起点**を数えると、発話 309・情動 175・機器 130 で、**人以外が半分**を占めていた。
実機 15:49 の `[直近のやりとり]` は `[タイマー]` の 1 行だけで、**人とのやりとりが 1 行も
無いのに枠の名前は「直近のやりとり」**だった。

機器（タイマー・メモ・入室）は**起きたこと**、情動は**湧いたこと**で、どちらもやりとりでは
ない（本人・2026-09-24）。枠を分ける。保留（話したかったが話せなかったこと）と
「届いたもの」は、もともと別の枠にあるので触らない。

**これは読みやすさの直しである。** 枠を分けても、つなぎのあとの挨拶のやり直し（出-aj #4）は
止まらない（実測 6/6）。
"""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

from familiar_agent.loop import workspace

_WHEN = datetime(2026, 9, 21, 15, 48, tzinfo=timezone.utc)


def _said(obs_id: str, content: str, *, role: str = "起点", direction: str = "発話"):
    return SimpleNamespace(
        obs_id=obs_id, role=role, content=content, when=_WHEN, direction=direction
    )


class _OIF:
    def voices(self, ids):
        return {}


def _render(rows):
    return workspace.render_recent(_OIF(), [("o", rows)], 3)[1]


# ── 人の言葉だけが「やりとり」に残る ─────────────────────────────────────


def test_a_persons_words_stay_in_the_exchange_frame():
    got = _render([_said("o1", "こんにちは")])
    assert "[直近のやりとり" in got
    assert "こんにちは" in got.split("[そのあいだに起きたこと]")[0]


def test_my_own_reply_stays_with_it():
    got = _render([_said("o1", "こんにちは"), _said("o2", "自分が答えた：やあ", role="答え")])
    head = got.split("[そのあいだに起きたこと]")[0]
    assert "こんにちは" in head and "やあ" in head


# ── 機器と情動は「起きたこと」へ ─────────────────────────────────────────


def test_a_device_line_moves_to_what_happened():
    got = _render([_said("o1", "[タイマー] 「パスタ」の時間", direction="機器")])
    assert "[そのあいだに起きたこと]" in got
    assert "タイマー" in got.split("[そのあいだに起きたこと]")[1]
    assert "タイマー" not in got.split("[そのあいだに起きたこと]")[0]


def test_an_urge_moves_too():
    got = _render([_said("o1", "[内的な促し:SEEKING] 探索したい", direction="情動")])
    assert "探索したい" in got.split("[そのあいだに起きたこと]")[1]


def test_both_frames_appear_in_order():
    """人との言葉が先、起きたことが後。"""
    got = _render(
        [
            _said("o1", "[タイマー] 鳴った", direction="機器"),
            _said("o2", "こんにちは"),
        ]
    )
    assert got.index("[直近のやりとり") < got.index("[そのあいだに起きたこと]")


# ── 空なら枠ごと出さない ──────────────────────────────────────────────────


def test_no_device_lines_means_no_second_frame():
    assert "[そのあいだに起きたこと]" not in _render([_said("o1", "こんにちは")])


def test_no_words_means_no_exchange_frame():
    got = _render([_said("o1", "[タイマー] 鳴った", direction="機器")])
    assert "[直近のやりとり" not in got
    assert "[そのあいだに起きたこと]" in got


def test_nothing_at_all_is_empty():
    assert _render([]) == ""


# ── id の対応表は両方から作る ────────────────────────────────────────────


def test_ids_from_both_frames_are_in_the_map():
    rows = [_said("o1", "こんにちは"), _said("o2", "[タイマー] 鳴った", direction="機器")]
    _, _, id_map = workspace.render_recent(_OIF(), [("o", rows)], 3)
    assert set(id_map.values()) == {"o1", "o2"}


# ── 窓の前のやりとり（返すか黙るかの判定・2026-12-19 本人）──────────────────────


def test_the_talk_before_the_window_keeps_only_rows_before_it_under_its_own_heading():
    """窓の前のやりとりは、窓が開いた時刻より前の行だけを、渡された見出しで載せる。窓の中の行は窓の会話の側に載る。"""
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from familiar_agent.io.oif import OIF
    from familiar_agent.loop import workspace

    opened = datetime(2026, 12, 19, 11, 27, 54, tzinfo=timezone.utc)

    def row(obs_id, role, content, ago):
        return SimpleNamespace(
            obs_id=obs_id,
            role=role,
            content=content,
            when=opened - timedelta(seconds=ago),
            direction="発話",
        )

    mem = MagicMock()
    mem.voices_of = MagicMock(return_value={})
    mem.exchange_roles_of = MagicMock(return_value={})
    oif = OIF(mem, names=lambda: ["パジュ"])
    rows = [
        row("a", "起点", "予定を見て", 120),
        row("b", "答え", "自分が答えた：朝9時が重なっています", 100),
        row("c", "起点", "もう書いてあるわ", -5),  # 窓の中の行
    ]
    _, text, _ = workspace.render_recent(
        oif, [("a", rows)], 3, now=opened, until=opened, heading="[窓の前]"
    )
    assert text.startswith("[窓の前]\n")
    assert "朝9時が重なっています" in text and "予定を見て" in text
    assert "もう書いてあるわ" not in text  # **反証の側**：窓の中の行は載せない
    # **反証の側**：区切りが無ければ、いまどおり全部の行を、いつもの見出しで載せる
    _, plain, _ = workspace.render_recent(oif, [("a", rows)], 3, now=opened)
    assert "もう書いてあるわ" in plain and plain.startswith("[直近のやりとり")


def test_the_talk_before_the_window_also_cuts_rows_without_a_time_zone():
    """**反証の側**：時刻帯の無い行でも区切れる（混ぜて比べると TypeError になり、呼び手が握りつぶして常に空になる）。"""
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from familiar_agent.io.oif import OIF
    from familiar_agent.loop import workspace

    opened = datetime(2026, 12, 19, 11, 27, 54, tzinfo=timezone.utc)
    naive = opened.replace(tzinfo=None)
    mem = MagicMock()
    mem.voices_of = MagicMock(return_value={})
    mem.exchange_roles_of = MagicMock(return_value={})
    oif = OIF(mem, names=lambda: ["パジュ"])
    rows = [
        SimpleNamespace(
            obs_id="a",
            role="起点",
            content="予定を見て",
            when=naive - timedelta(seconds=60),
            direction="発話",
        )
    ]
    _, text, _ = workspace.render_recent(oif, [("a", rows)], 3, until=opened, heading="[窓の前]")
    assert "予定を見て" in text


def test_without_happenings_a_blank_line_in_a_record_keeps_the_newest_lines():
    """やりとりの枠だけを出すとき、記録の本文に空行があっても、あとの（新しい）行が切れない（見直しの指摘）。"""
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from familiar_agent.io.oif import OIF
    from familiar_agent.loop import workspace

    now = datetime(2026, 12, 19, 11, 30, tzinfo=timezone.utc)
    mem = MagicMock()
    mem.voices_of = MagicMock(return_value={})
    mem.exchange_roles_of = MagicMock(return_value={})
    oif = OIF(mem, names=lambda: ["パジュ"])
    rows = [
        SimpleNamespace(
            obs_id="a",
            role="答え",
            content="自分が答えた：一つめ。\n\n二つめ。",
            when=now - timedelta(seconds=60),
            direction="発話",
        ),
        SimpleNamespace(
            obs_id="b",
            role="起点",
            content="[タイマー] 3 分たった",
            when=now - timedelta(seconds=50),
            direction="機器",
        ),
        SimpleNamespace(
            obs_id="c",
            role="答え",
            content="自分が答えた：重なっています",
            when=now - timedelta(seconds=40),
            direction="発話",
        ),
    ]
    _, text, _ = workspace.render_recent(oif, [("a", rows)], 3, now=now, happened=False)
    assert "重なっています" in text and "[タイマー]" not in text
