"""ネットを見回る仕組みが、設計文書の約束を守るか（出-eo 第 16 段・`設計方針_守るべき振る舞いの検証` §4.19）。

law は `設計方針_ネットを見回る` の決定 (7)（返す見出し）、(10)（同じトピックを読み直さない・知らないトピック）、(12)（前回と
同じ先を避ける）、(13)（天気の選択肢の文）から起こす。境目ちょうどの扱い（48 時間ちょうど、30 分ちょうど、1 時間ちょうど）は、
コードの動きを読んで先に同じ文書に書いた。

本物の見出しの読み（`news.headlines`）と道具（`news.NewsTool.call`）、本物の探索の選び直し（`arbiter._not_the_last_seeking`）と
天気の選択肢の文（`arbiter._with_last_seen`）に、生成したページ、時刻、確率、前回の先を流す。期待は文書の文から書いた模型で
出し、コードの関数で出さない。見出しと出どころは作り物である。

範囲の外：調停が探索で何を並べるか（`tests/test_arbiter_affect_by_rule.py`）、Jev の確率そのもの、ページの読み取りの形
（`tests/test_news_tool.py`）、知らせ待ちの判定へ回す順（決定 (10) の後半・`tests/test_seeking_looks_for_family_interests.py`）。
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from familiar_agent.loop import arbiter
from familiar_agent.store import arbiter_records, intents
from familiar_agent.tools import news

LAWFUL = settings(
    max_examples=300,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)

#: 文書の値（決定 (7)・(10)・(13)）。
DOC_MAX_ITEMS = 10
DOC_MAX_AGE = timedelta(hours=48)
DOC_CACHE = timedelta(minutes=30)
DOC_TOP = "トップニュース"
DOC_WEATHER = (
    "天気予報（気象庁とウェザーニュース）は家族の外出や洗濯の役に立つので、いつも気にかけている。"
)
DOC_WEATHER_TAIL = "（予報は半日ほどで新しくなる）"

SEEKING = ("search_deferred", "get_weather", "get_football", "get_news")


# ---- 決定 (7)：返す見出し ------------------------------------------------------------------------------------


def _item(title: str, at: "str | None", site: str, rid: int) -> str:
    time_tag = f'<div><time datetime="{at}">前</time></div>' if at is not None else ""
    return (
        f'<div><img srcset="https://x.example/faviconV2?url=https://{site}&amp;client=N 1x">'
        f'<a href="./read/R{rid}?hl=ja">{title}</a>{time_tag}</div>'
    )


#: 見出し（6 字以上）。同じ見出しが重なるように数を絞る。
TITLES = [f"架空の町の出来事その{i}です" for i in range(14)]
SITES = ["a.example.jp", "b.example.jp", "c.example.jp"]

#: 見出しの古さ（分）。48 時間ちょうどとその前後を含める。
AGES = st.one_of(
    st.integers(min_value=0, max_value=60 * 72),
    st.sampled_from([48 * 60 - 1, 48 * 60, 48 * 60 + 1]),
)
ITEMS = st.lists(
    st.tuples(
        st.sampled_from(TITLES),
        st.one_of(st.none(), AGES),  # 時刻の無い見出しも混ぜる
        st.sampled_from(SITES),
    ),
    max_size=30,
)


def _page(items) -> str:
    return (
        "<html>"
        + "".join(
            _item(t, None if m is None else (NOW - timedelta(minutes=m)).isoformat(), s, i)
            for i, (t, m, s) in enumerate(items)
        )
        + "</html>"
    )


def _model(items) -> "list[tuple[str, str, datetime]]":
    """文書の文から書いた模型：時刻の無いもの、48 時間より古いもの、前に出た見出しを外し、新しいものから 10 件。"""
    out, seen = [], set()
    for t, m, s in items:
        if m is None or t in seen:
            continue
        at = NOW - timedelta(minutes=m)
        if NOW - at > DOC_MAX_AGE:
            continue
        seen.add(t)
        out.append((t, s, at))
    out.sort(key=lambda x: x[2], reverse=True)
    return out[:DOC_MAX_ITEMS]


@LAWFUL
@given(ITEMS)
def test_headlines_are_the_newest_ten_within_two_days_without_repeats(items):
    """決定 (7)：見出し、出どころ、時刻を、新しいものから 10 件。48 時間より古い見出し（ちょうどは残す）と同じ見出しは外す。"""
    got = news.headlines(_page(items), now=NOW)
    want = _model(items)
    assert len(got) <= DOC_MAX_ITEMS
    assert [at for _t, _s, at in got] == sorted((at for _t, _s, at in got), reverse=True)
    assert all(NOW - at <= DOC_MAX_AGE for _t, _s, at in got)
    assert len({t for t, _s, _a in got}) == len(got)
    # 同じ時刻の並びはどちらでもよいので、時刻ごとの組で比べる
    assert sorted(got, key=lambda x: (x[2], x[0])) == sorted(want, key=lambda x: (x[2], x[0]))


def test_only_the_newest_ten_of_many_fresh_headlines_are_returned():
    """決定 (7)：新しい見出しが 10 件を超えても、新しいものから 10 件だけ（生成では 10 件を超えにくいので、ここで確かめる）。"""
    items = [(TITLES[i], 10 + i, SITES[i % 3]) for i in range(14)]
    got = news.headlines(_page(items), now=NOW)
    assert [t for t, _s, _a in got] == TITLES[:DOC_MAX_ITEMS]


def test_a_headline_exactly_two_days_old_is_kept_and_a_minute_older_is_not():
    """決定 (7) の境目ちょうど：48 時間ちょうどは残し、それより 1 分古ければ外す（格子でも確かめる）。"""
    items = [(TITLES[0], 48 * 60, SITES[0]), (TITLES[1], 48 * 60 + 1, SITES[1])]
    assert [t for t, _s, _a in news.headlines(_page(items), now=NOW)] == [TITLES[0]]


# ---- 決定 (10)：同じトピックを読み直さない・知らないトピック -----------------------------------------------------


def _tool(fetched: list) -> news.NewsTool:
    async def fetch(url: str) -> str:
        fetched.append(url)
        return _page([(TITLES[0], 10, SITES[0])])

    tool = news.NewsTool(fetch_text=fetch, now=lambda: NOW)
    return tool


TOPICS = list(news.TOPICS)
ASKED = st.one_of(st.sampled_from(TOPICS), st.sampled_from(["", "架空の話題", "天気"]))


@LAWFUL
@given(
    st.lists(
        st.tuples(ASKED, st.sampled_from([0, 60, 29 * 60 + 59, 30 * 60, 30 * 60 + 1, 3600])),
        min_size=1,
        max_size=6,
    )
)
def test_a_topic_is_read_again_only_after_half_an_hour(calls):
    """決定 (10)：同じトピックは 30 分のあいだ読み直さず、前の返りを使う（30 分ちょうどからは読み直す）。知らないトピックは
    トップニュースを読み、無いことを添える。何を頼んでも読めた返りになる（失敗にしない）。"""
    fetched: list[str] = []
    clock = [1000.0]
    tool = _tool(fetched)
    read_at: dict[str, float] = {}
    with patch.object(news.time, "monotonic", lambda: clock[0]):
        for asked, wait in calls:
            clock[0] += wait
            topic = asked if asked in news.TOPICS else DOC_TOP
            before = len(fetched)
            text, ok = asyncio.run(tool.call({"topic": asked} if asked else {}))
            assert ok
            fresh = topic not in read_at or clock[0] - read_at[topic] >= DOC_CACHE.total_seconds()
            assert (len(fetched) == before + 1) is fresh
            if fresh:
                read_at[topic] = clock[0]
                assert news.TOPICS[topic] in fetched[-1]
            unknown = bool(asked) and asked not in news.TOPICS
            assert (f"「{asked}」というトピックは無い" in text) is unknown
            assert f"見出し（{topic}・" in text


# ---- 決定 (12)：前回と同じ先を避ける --------------------------------------------------------------------------

PROBS = st.dictionaries(
    st.sampled_from(SEEKING), st.floats(min_value=0.0, max_value=1.0), min_size=0, max_size=4
)
LAST = st.one_of(st.none(), st.just(""), st.sampled_from(SEEKING), st.just(RuntimeError("DB")))


def _avoid(picked, probs, last, actions=SEEKING) -> str:
    def last_final(**_kw):
        if isinstance(last, Exception):
            raise last
        return last

    answer = SimpleNamespace(answers={"action": {"choice": picked, "probabilities": probs}})
    with patch.object(arbiter_records, "last_final", last_final):
        return asyncio.run(arbiter._not_the_last_seeking(picked, answer, actions, 1.0))


@LAWFUL
@given(PROBS, LAST, st.sampled_from(SEEKING))
def test_seeking_takes_the_second_only_when_the_top_was_last_time(probs, last, picked):
    """決定 (12)：Jev がいちばん高く付けた先が前回の探索と同じなら、ほかの並べた先のうち確率がいちばん高いものを選ぶ。前回と
    違う、前回が読めない、ほかに確率の付いた先が無いなら、いちばん高い先のまま。"""
    got = _avoid(picked, probs, last)
    others = {a: p for a, p in probs.items() if a != picked}
    if isinstance(last, Exception) or last != picked or not others:
        assert got == picked
    else:
        assert got != picked and got in others
        assert probs[got] == max(others.values())


def test_seeking_never_picks_a_place_that_was_not_offered():
    """決定 (12)：2 番目は並べた先からだけ選ぶ（確率が並べていない先に付いていても選ばない）。"""
    probs = {"get_news": 0.3, "get_football": 0.6, "search_deferred": 0.1}
    offered = ("get_football", "search_deferred")
    assert _avoid("get_football", probs, "get_football", offered) == "search_deferred"


# ---- 決定 (13)：天気の選択肢の文 -----------------------------------------------------------------------------


def _weather(hours_ago) -> str:
    def last_seen(actions):
        if isinstance(hours_ago, Exception):
            raise hours_ago
        at = None if hours_ago is None else NOW - timedelta(hours=hours_ago)
        return dict.fromkeys(actions, at)

    class _Frozen(
        datetime
    ):  # 試験の中で時計を止める（読みと書きのあいだに進むと、境目の手前で 1 時間ずれる）
        @classmethod
        def now(cls, tz=None):
            return NOW

    with (
        patch.object(intents, "last_seen", last_seen),
        patch.object(arbiter, "datetime", _Frozen),
    ):
        texts = {"get_weather": arbiter._AFFECT_TEXT["get_weather"]}
        return asyncio.run(arbiter._with_last_seen(texts, 1.0))["get_weather"]


@LAWFUL
@given(
    st.one_of(
        st.floats(min_value=0.0, max_value=24 * 30),
        st.sampled_from([0.999, 1.0, 1.001, 23.99, 24.0, 48.5]),
    )
)
def test_the_weather_choice_says_hours_since_it_was_looked_at(hours):
    """決定 (13)：本人の文に、前に見てからの時間を時間の単位で書く（日に直さない）。1 時間に満たなければ「1 時間以内」。"""
    text = _weather(hours)
    hours = (
        timedelta(hours=hours).total_seconds() / 3600
    )  # 記録の時刻はマイクロ秒までなので、その丸めのあとで見る
    ago = "前に見たのは 1 時間以内" if hours < 1 else f"前に見たのは {int(hours)} 時間前"
    assert text == DOC_WEATHER + ago + DOC_WEATHER_TAIL
    assert "日前" not in text


def test_exactly_one_hour_is_one_hour_ago():
    """決定 (13) の境目ちょうど：1 時間ちょうどは「1 時間前」（生成に頼らず確かめる）。"""
    assert "前に見たのは 1 時間前" in _weather(1.0)


def test_the_weather_choice_without_a_record_or_a_reading():
    """決定 (13)：見た記録が無ければ「記録は無い」と書く。記録を読めなければ、使い道も時間も書かない前の文のまま。"""
    assert _weather(None) == DOC_WEATHER + "前に見た記録は無い" + DOC_WEATHER_TAIL
    plain = _weather(RuntimeError("DB"))
    assert plain == arbiter._AFFECT_TEXT["get_weather"] and "前に見た" not in plain
