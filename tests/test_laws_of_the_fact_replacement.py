"""事実の置き換えの、判定の頼みと返りの読み取りと W の注記が、設計文書の約束を守るか（出-eo 第 22 段・
`設計方針_守るべき振る舞いの検証` §4.25）。

law は `設計方針_事実の移り変わり` §3（b 判定・c 思い出し方・d いつから）と §5 の段 2・段 3 から起こす。

- 段 2：組を軽量LLM にまとめて渡し、組ごとに置き換えたかと、いつから（YYYY-MM-DD）を返させる。
- 段 3：置き換えられた事実のある記録の行の末尾に「（「話題」は YYYY-MM-DD に置き換わった・新しい記録 id:…）」を添える。日付は家の暦。
  注記は話題（古い鍵）ごとに 1 つで、写しの記録ぶんの置き換えがあっても、いちばん早いものを書く。

本物の純関数（`core/fact_replace.build_prompt`・`parse`・`note`）に、生成した組、返り、置き換えを流す。

範囲の外：候補の拾い方（`store/fact_keys.replace_candidates`・DB）、置き換えの書き込み（`RelationStore`）、W の組み立て
（`tests/test_replaced_facts_in_w.py`）。
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from familiar_agent.core import fact_replace as fr
from familiar_agent.store.relations import Replacement

LAWFUL = settings(
    max_examples=300,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)

HOME = timezone(timedelta(hours=9))
WHEN = st.datetimes(
    min_value=datetime(2025, 1, 1),
    max_value=datetime(2027, 12, 31),
    timezones=st.just(timezone.utc),
)
TEXT = st.text(alphabet="あいうえおかきくけこ水泳サッカー\n 。", min_size=0, max_size=600)


# ---- 段 2：頼み ----

PAIR = st.builds(
    fr.Pair,
    topic=st.text(alphabet="習い事好きな食べ物", min_size=1, max_size=10),
    old_obs=st.just("o"),
    old_key=st.integers(0, 5),
    old_text=TEXT,
    old_at=WHEN,
    new_obs=st.just("n"),
    new_key=st.integers(0, 5),
    new_text=TEXT,
    new_at=WHEN,
)


@LAWFUL
@given(st.lists(PAIR, min_size=1, max_size=10))
def test_every_pair_is_numbered_with_its_dates_and_a_cut_one_line_text(pairs):
    """組はすべて番号つきで並び、古い記録と新しい記録の日付を添える。本文は 1 件 400 字までで、改行は空白にする。"""
    prompt = fr.build_prompt(pairs)
    for i, p in enumerate(pairs):
        old = p.old_text[: fr.MAX_CHARS].replace("\n", " ")
        new = p.new_text[: fr.MAX_CHARS].replace("\n", " ")
        assert f"[{i}] 話題：{p.topic}\n" in prompt
        assert f"  古い記録（{p.old_at:%Y-%m-%d}）：{old}\n" in prompt or prompt.endswith(
            f"  古い記録（{p.old_at:%Y-%m-%d}）：{old}"
        )
        assert f"  新しい記録（{p.new_at:%Y-%m-%d}）：{new}" in prompt
    assert f"[{len(pairs)}]" not in prompt


# ---- 段 2：返りの読み取り ----

ROW = st.fixed_dictionaries(
    {
        "i": st.one_of(st.integers(-2, 12), st.text(max_size=2), st.none(), st.booleans()),
        "replaced": st.one_of(st.booleans(), st.sampled_from(["true", 1, None])),
    },
    optional={
        "since": st.one_of(
            st.dates().map(lambda d: d.isoformat()),
            st.sampled_from(
                ["2026-1-5", "2026/01/05", "先月", "", "2026-01-05T00:00", "2026-10-01\n"]
            ),
            st.integers(),
        )
    },
)


def _model_parse(rows: list, n: int) -> list:
    """文書の約束：番号が 0〜n−1 で、置き換えたかが真偽の行だけを読む。いつからは YYYY-MM-DD の形のときだけ持つ。後の行が勝つ。"""
    out: list = [None] * n
    for row in rows:
        i = row.get("i")
        if type(i) is not int or not 0 <= i < n or type(row.get("replaced")) is not bool:
            continue
        since = row.get("since")
        ok = (
            isinstance(since, str)
            and len(since) == 10
            and since[4] == since[7] == "-"
            and (since[:4] + since[5:7] + since[8:]).isdigit()
        )
        out[i] = fr.Verdict(replaced=row["replaced"], since=since if ok else None)
    return out


@LAWFUL
@given(
    st.lists(ROW, max_size=14), st.integers(1, 10), st.sampled_from(["", "```json\n", "判定：\n"])
)
def test_each_pair_gets_a_verdict_only_from_a_well_formed_row(rows, n, before):
    """§5 段 2：組ごとに置き換えたかといつからを読む。番号の合わない行、判定の無い行は読まず、その組は判定なし（None）。"""
    raw = (
        before
        + json.dumps(rows, ensure_ascii=False)
        + ("\n```" if before.startswith("```") else "")
    )
    assert fr.parse(raw, n) == _model_parse(rows, n)


@LAWFUL
@given(
    st.sampled_from(["", "置き換えはありません", '{"i": 0}', "[1, 2", "null"]), st.integers(1, 5)
)
def test_an_unreadable_reply_is_no_answer_at_all(raw, n):
    """返りが読めなければ、どの組にも判定を付けない（None）。"""
    assert fr.parse(raw, n) is None


def test_true_from_a_json_string_is_not_a_verdict():
    """境目：置き換えたかが文字の "true" や 1 の行は読まない（真偽だけを読む）。"""
    assert fr.parse('[{"i": 0, "replaced": "true"}, {"i": 1, "replaced": 1}]', 2) == [None, None]


# ---- 段 3：W の注記 ----


def _rep(old_key: int, at: "datetime | None", sentence: str = "習い事はサッカー") -> Replacement:
    return Replacement(
        old_key=old_key,
        old_sentence=sentence,
        new_obs=str(uuid.uuid4()),
        new_key=0,
        new_sentence="習い事は水泳",
        valid_at=at,
    )


REPS = st.lists(
    st.builds(_rep, st.integers(0, 3), st.one_of(st.none(), WHEN)),
    max_size=8,
)


@LAWFUL
@given(REPS)
def test_one_note_per_topic_and_the_earliest_dated_one(reps):
    """§5 段 3：注記は話題（古い鍵）ごとに 1 つで、いちばん早い置き換えを書く。日付は家の暦で書き、日付の無い置き換えは、
    日付のあるものが無いときだけ「?」で書く。id は新しい記録の id の頭 12 字。"""
    text = fr.note(reps, HOME)
    keys = list(dict.fromkeys(r.old_key for r in reps))
    want = []
    for k in keys:
        mine = [r for r in reps if r.old_key == k]
        dated = [r for r in mine if r.valid_at is not None]
        pick = min(dated, key=lambda r: r.valid_at) if dated else mine[0]
        when = pick.valid_at.astimezone(HOME).strftime("%Y-%m-%d") if pick.valid_at else "?"
        want.append(
            f"（「{pick.old_sentence}」は {when} に置き換わった・新しい記録 id:{pick.new_obs.replace('-', '')[:12]}）"
        )
    assert text == "".join(want)


def test_the_date_is_written_in_the_home_calendar():
    """境目：家の暦で日付が変わる時刻（UTC 15 時）は、次の日として書く。"""
    at = datetime(2026, 11, 30, 15, 0, tzinfo=timezone.utc)
    assert "は 2026-12-01 に置き換わった" in fr.note([_rep(0, at)], HOME)
    assert "は 2026-11-30 に置き換わった" in fr.note([_rep(0, at - timedelta(seconds=1))], HOME)


def test_a_long_text_stops_at_four_hundred_characters():
    """境目：本文は 400 字で切る。401 字目は頼みに載らない。"""
    at = datetime(2026, 11, 20, tzinfo=timezone.utc)
    p = fr.Pair("習い事", "o", 0, "あ" * 400 + "い", at, "n", 0, "う" * 400 + "え", at)
    prompt = fr.build_prompt([p])
    rows = prompt[len(fr.PROMPT) :]
    assert "あ" * 400 + "\n" in rows and "あい" not in rows
    assert rows.endswith("う" * 400) and "うえ" not in rows


def test_a_true_number_or_a_date_with_a_newline_is_not_read():
    """境目（見直しの指摘・12/21）：番号が真偽（JSON の true は 1 として読める）の行は読まない。いつからの末尾に改行があれば形が違うので持たない。"""
    assert fr.parse('[{"i": true, "replaced": true}]', 2) == [None, None]
    assert fr.parse('[{"i": 0, "replaced": true, "since": "2026-10-01\\n"}]', 1) == [
        fr.Verdict(True, None)
    ]
