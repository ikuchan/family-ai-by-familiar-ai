"""端末が言葉に添えた居場所を、主LLM へ渡す一言にする（2026-12-13 本人「聞いてる人は今「」にいる、という説明でいい」）。純関数。

端末（g-bowl）は `say` に `place`（`name`＝地名・`in_car`＝車の中）を添える。地名にするのは端末で、緯度経度は送らない。
地名は端末から来た字なので、主LLM の文に差し込む前に検める（短く、引用符・改行・制御文字を落とす）。形が崩れていれば
居場所だけを捨て、言葉は受ける。一言は求めのあいだだけ持ち（`Request.place`）、話し手の欄に添える（主LLM・調停の書き手・
Jev が読み、Jev の文は調停の記録として DB に残る）。ログには出さない。
"""

from __future__ import annotations

import unicodedata

#: 地名の長さの上限（端末の `Wire.PLACE_MAX` と同じ・仮）。超えれば地名を捨てる（車の中は残す）。
NAME_MAX = 40

_DROP = "「」『』\"'"
_TAIL = "聞かれたことに答えるときの参考にする"


def _name(v: object) -> str:
    if not isinstance(v, str):
        return ""
    # 改行・制御文字（Cc・Cf）と引用符を落とす。主LLM の文の括りを崩させない
    s = "".join(c for c in v if c not in _DROP and unicodedata.category(c) not in ("Cc", "Cf"))
    s = " ".join(s.split())
    return s if len(s) <= NAME_MAX else ""


def note(raw: object) -> str:
    """居場所の一言。地名も車の中も無ければ空。"""
    if not isinstance(raw, dict):
        return ""
    name = _name(raw.get("name"))
    in_car = raw.get("in_car") is True
    if name:
        return f"聞いている人はいま「{name}」にいる{'（車の中）' if in_car else ''}。{_TAIL}"
    if in_car:
        return f"聞いている人はいま車の中にいる。{_TAIL}"
    return ""
