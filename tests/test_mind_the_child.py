"""子どもに渡さないほうがいい話は避ける、の一文が、2 つの返事の決まりにある（記-ao、2026-12-24 本人）。"""

from familiar_agent.loop.arbiter import _FIELD_TEXT
from familiar_agent.loop.prompt import EVENT_SYSTEM_PROMPT

LINE = "子どもに渡さないほうがいい話があったら、避ける。"


def test_both_kinds_of_reply_have_the_line():
    assert LINE in EVENT_SYSTEM_PROMPT
    assert LINE in _FIELD_TEXT["text"]
