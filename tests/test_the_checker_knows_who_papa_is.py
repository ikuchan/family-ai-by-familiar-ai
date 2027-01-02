"""発話前の検査に、予定表の名前と家での呼び名の結び付きを渡す（出-fq・2027-01-02・本人の決定）。

予定表には名前で書いてあり、返事は呼び名（「パパの予定は」）で言う。検査はその 2 つが同じ人だと知らず、予定どおりの答えを
「知らないことを言っている」と 6 回差し戻した（19:35 の実機）。渡すのは予定に名前が出ている人の分だけ。
"""

from __future__ import annotations

from familiar_agent.loop.event_loop import InformationProcessing
from familiar_agent.loop.request import Lookup
from familiar_agent.loop.speech_check import call_names_in
from tests.test_event_loop import _agent

FAMILY = """## 父
- **名前**：山田ゆたか
- **呼び方**：パパ、ゆたか、ゆたかさん
- **関係**：家族の父。大人。釣りが好き

## 母
- **名前**：山田みどり
- **呼び方**：ママ、みどり

## 子
- **名前**：山田そら
- **呼び方**：そら、そらくん
"""
CALENDAR = "- 01-03（日） 10:00〜11:00 【そら】稽古\n- 01-03（日） 19:15〜21:15 ゆたか読書会"


def _ip(family: object = FAMILY):
    a = _agent(stream_returns=[])
    a._family_md = family
    return InformationProcessing(a)


def _lookup(action: str, result: str, **kw) -> Lookup:
    return Lookup(index=1, action=action, query="", generation=0, result=result, **kw)


def test_a_name_in_the_calendar_is_tied_to_the_call_name():
    assert call_names_in(CALENDAR, FAMILY) == "ゆたか＝パパ"


def test_a_person_who_is_not_in_the_calendar_is_not_sent():
    """**反証の側**：名前が出ていない人（母）も、紹介文も渡さない。"""
    line = call_names_in(CALENDAR, FAMILY)
    assert "ママ" not in line and "みどり" not in line and "釣り" not in line


def test_only_the_longest_way_of_writing_a_name_is_sent():
    assert call_names_in("- 01-03（日） 山田ゆたか 健診", FAMILY) == "山田ゆたか＝パパ"


def test_a_name_shared_by_two_people_is_not_tied():
    """2 人に当たる言い方は、だれのことか決められないので渡さない。"""
    shared = FAMILY.replace("ママ、みどり", "ママ、みどり、山田さん").replace(
        "ゆたかさん", "山田さん"
    )
    assert call_names_in("- 01-03（日） 山田さん 来客", shared) == ""


def test_the_checker_gets_it_from_the_weeks_schedule():
    ip = _ip()
    ip._req.schedule_block = CALENDAR
    assert "ゆたか＝パパ" in ip._checker_facts([])


def test_the_checker_gets_it_from_the_schedule_that_was_looked_up():
    ip = _ip()
    ip._req.lookups.append(_lookup("family_schedule", CALENDAR))
    assert "ゆたか＝パパ" in ip._checker_facts([])


def test_the_checker_gets_it_when_the_main_llm_looked_it_up():
    """主LLM が自分で呼んだ調べものは、動作名でなく道具の名前（`get_family_schedule`）で載る。"""
    ip = _ip()
    ip._req.lookups.append(_lookup("get_family_schedule", CALENDAR))
    assert "ゆたか＝パパ" in ip._checker_facts([])


def test_a_name_inside_another_members_name_is_not_tied():
    """「はな」（母）は「はなこ」（子）の一部。はなこの予定を、ママの予定と書かない。"""
    family = "## 母\n- **名前**：はな\n- **呼び方**：ママ\n\n## 子\n- **名前**：はなこ\n- **呼び方**：ねえね\n"
    assert call_names_in("- 01-03（日） はなこ 歯医者", family) == "はなこ＝ねえね"
    both = call_names_in("- 01-03（日） はなこ 歯医者\n- 01-03（日） はな 買い物", family)
    assert set(both.split("、")) == {"はな＝ママ", "はなこ＝ねえね"}


def test_a_name_found_elsewhere_is_not_tied():
    """**反証の側**：ネットの調べものに同じ名前が出ても渡さない（渡すのは予定に出ている人だけ）。"""
    ip = _ip()
    ip._req.lookups.append(_lookup("search_deferred", "俳優のゆたかが受賞"))
    assert "＝パパ" not in ip._checker_facts([])


def test_without_the_family_file_nothing_is_added():
    ip = _ip("")
    ip._req.schedule_block = CALENDAR
    assert "家での呼び名" not in ip._checker_facts([])
