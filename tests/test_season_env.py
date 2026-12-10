"""いまの季節とまわり——季節の層の中身（知-ac 段 1・2026-09-26・`設計方針_季節の層` v0.1）。

4 つの欄（暦・天気・まわり・家の話題）。暦は日付から機械が毎回計算し、ほかは REST 内省の季節の層が
晩に 1 回書く。置き場は DB（`agent_state` の鍵 `season_env`）。古さで渡し方を変える。
"""

from __future__ import annotations

from datetime import date

from familiar_agent.core import season_env as se


def _env(written_on=date(2026, 9, 26), **rows):
    return se.SeasonEnv(
        written_on=written_on,
        rows={k: tuple(se.Row(*r) for r in v) for k, v in rows.items()},
    )


GOOD = dict(
    天気=[("10/25（日）：曇時々雨、15〜21℃、雨60%",)],
    まわり=[("守谷では金木犀が咲き始めた。",)],
    家の話題=[("さぶろうの運動会が近いと話していた。", "obs-1")],
)


# ── 暦（機械が計算する） ─────────────────────────────────────────────────


def test_the_calendar_names_the_last_and_the_next_solar_term():
    assert se.calendar_line(date(2026, 9, 26)) == (
        "秋分（9/23）を過ぎたころ。次は寒露（10/8）。次の祝日は10/12（月）スポーツの日。"
    )


def test_the_calendar_says_today_on_the_day():
    assert se.calendar_line(date(2026, 9, 23)) == (
        "今日は秋分（9/23）。次は寒露（10/8）。今日は祝日（秋分の日）。次の祝日は10/12（月）スポーツの日。"
    )


def test_the_calendar_wraps_around_the_new_year():
    assert se.calendar_line(date(2027, 1, 2)) == (
        "冬至（12/22）を過ぎたころ。次は小寒（1/6）。次の祝日は1/11（月）成人の日。"
    )
    assert se.calendar_line(date(2026, 12, 30)) == (
        "冬至（12/22）を過ぎたころ。次は小寒（1/6）。次の祝日は1/1（金）元日。"
    )  # 年をまたいで次の祝日を探す


# ── 検査（通すかどうかは機械） ───────────────────────────────────────────


def _check(env):
    return se.check(env, material_ids={"obs-1"})


def test_a_good_env_passes():
    assert _check(_env(**GOOD)) is None


def test_a_line_over_forty_chars_is_refused():
    long = "あ" * 41
    assert "40" in _check(_env(**{**GOOD, "まわり": [(long,)]}))


def test_three_rows_pass():
    """行数は頼むときの目安で、機械は弾かない（知-av・10/10 に家の話題 3 行で晩の書き直しを丸ごと捨てた）。"""
    three = [("金木犀が咲いた。",)] * 3
    assert _check(_env(**{**GOOD, "まわり": three})) is None


def test_an_unknown_field_is_refused():
    assert _check(_env(**GOOD, 服装=[("長袖。", "")])) is not None


def test_the_calendar_is_not_written_by_the_llm():
    """暦は機械が計算する。LLM が書いてきたら通さない。"""
    assert _check(_env(**GOOD, 暦=[("秋分。", "")])) is not None


def test_weather_and_surroundings_need_no_quote():
    """天気は機械が表から書き、まわりは引用の検査をしない（知-ac・2026-10-24・本人の決定）。"""
    assert _check(_env(**{**GOOD, "まわり": [("来週後半は強い寒気が来るらしい。", "")]})) is None


def test_a_house_topic_without_a_known_event_is_refused():
    bad = {**GOOD, "家の話題": [("運動会が近い。", "obs-999")]}
    assert _check(_env(**bad)) is not None


def test_empty_fields_are_fine():
    """ページを読めなかった晩は、天気とまわりが空でよい。"""
    assert _check(_env(家の話題=GOOD["家の話題"])) is None


# ── 渡し方（古さで変える） ───────────────────────────────────────────────


def test_a_fresh_env_is_given_whole():
    text = se.render(_env(**GOOD), today=date(2026, 9, 26))
    assert text.startswith("[いまの季節とまわり]（2026-09-26 の晩に書いた）")
    assert "- 暦：秋分（9/23）を過ぎたころ。" in text
    assert "- まわり：守谷では金木犀が咲き始めた。" in text
    assert "- 家の話題：さぶろうの運動会が近いと話していた。" in text
    assert "obs-1" not in text and "金木犀が咲き始めました" not in text  # 出典は渡さない


def test_seven_days_is_still_fresh():
    assert "日前の様子" not in se.render(_env(**GOOD), today=date(2026, 10, 3))


def test_after_seven_days_the_age_is_told():
    text = se.render(_env(**GOOD), today=date(2026, 10, 6))
    assert "（10 日前の様子）" in text.splitlines()[0]
    assert "金木犀" in text


def test_after_thirty_days_only_the_calendar_is_given():
    text = se.render(_env(**GOOD), today=date(2026, 10, 27))
    assert "金木犀" not in text and "運動会" not in text
    assert "- 暦：霜降（10/24）を過ぎたころ。" in text


def test_nothing_written_gives_only_the_calendar():
    text = se.render(None, today=date(2026, 9, 26))
    assert text == (
        "[いまの季節とまわり]\n- 暦：秋分（9/23）を過ぎたころ。次は寒露（10/8）。次の祝日は10/12（月）スポーツの日。"
    )


# ── 置き場（テスト DB） ──────────────────────────────────────────────────


def test_store_read_and_clear_round_trip():
    assert se.stored() is None
    env = _env(**GOOD)
    assert se.store(env) is True
    assert se.stored() == env
    assert se.clear() is True
    assert se.stored() is None
