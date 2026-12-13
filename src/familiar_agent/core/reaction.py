"""パジュが話したあとの反応（記-al 段 1・2026-12-13 本人の決定）。純関数。

窓が閉じたら、窓の会話の声と言葉の順（`window_talk.Turn`）から、パジュの声ごとの反応を読む。

- **返事**（`REPLY`）：パジュの声の次に、家族の言葉が来た。
- **返事なし**（`NO_REPLY`）：返事を求める声（自分から話しかけた声・先回りの知らせ）が最後の声で、窓の中で家族の返事が
  1 つも無かった。パジュは失敗したと感じる（本人「3も4も、反応がなければ失敗したと感じて欲しい」）。
- **途切れ**（`FADED`）：家族の返事が 1 回以上あったあと、最後の声に返事が無いまま窓が閉じた。パジュは寂しがる
  （本人「反応があった直後に黙って窓が閉じたら少し寂しがるような反応を作りたい」）。

家族の頼みへの答えに家族が黙るのは、用が済んだだけなので数えない。ただし、答えに家族が返事をして会話が続いたあと
最後の声に黙ったなら、頼みへの答えでも途切れとする（決定 (3)：返事が 1 回以上あったあと黙って閉じたら寂しがる）。記録の無い声（確認の問い・深く調べるかの問い）は、
次の言葉を前の声への返事にしないための区切りにだけ使う。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .window_talk import Turn

REPLY = "返事"
NO_REPLY = "返事なし"
FADED = "途切れ"
#: 関係「反応」で、パジュの声の役割。もう一方の項の役割は反応の種類（返事・返事なし・途切れ）。
ROLE_SAID = "声"

_NOTES = {
    NO_REPLY: "話しかけたが返事がなかった：",
    FADED: "話したあと会話が途切れた：",
}


@dataclass(frozen=True)
class Outcome:
    """パジュの声 1 つへの反応。`reply_id`・`reply_text` は返事の言葉の記録と本文（返事のときだけ）。"""

    kind: str
    said_id: str
    said_text: str
    reply_id: str = ""
    reply_text: str = ""


def outcomes(turns: "Sequence[Turn]") -> list[Outcome]:
    """窓の会話の声と言葉の順から、パジュの声ごとの反応を返す（古い順）。"""
    got: list[Outcome] = []
    for i, t in enumerate(turns):
        if t.paju and t.obs_id and i + 1 < len(turns):
            nxt = turns[i + 1]
            if not nxt.paju and nxt.obs_id:
                got.append(
                    Outcome(REPLY, t.obs_id, t.text, reply_id=nxt.obs_id, reply_text=nxt.text)
                )
    last = turns[-1] if turns else None
    if last is not None and last.paju and last.obs_id:
        if got:
            got.append(Outcome(FADED, last.obs_id, last.text))
        elif last.asks:
            got.append(Outcome(NO_REPLY, last.obs_id, last.text))
    return got


def note(kind: str, said_text: str) -> str:
    """返事なし・途切れを記録に書く文（「話しかけたが返事がなかった：…」）。"""
    return f"{_NOTES[kind]}{said_text}"


#: Jev に見せる会話の終わりの声と言葉の数（記-al 段 2）。
TALK_TAIL = 8
#: Jev に見せる声と言葉 1 つの字数（記-al 段 2）。長い答えで、後ろに置いた反応が切れないように縮める。
TEXT_MAX = 120


def _short(text: str) -> str:
    body = " ".join(str(text or "").split())
    if len(body) <= TEXT_MAX:
        return body
    half = (
        TEXT_MAX // 2
    )  # 頭と終わりを残す（終わりの問いや誘い「傘、持っていく？」が消えないように）
    return body[:half] + "…" + body[-half:]


def talk_text(turns: "Sequence[Turn]", me: str) -> str:
    """Jev に見せる会話の終わり（パジュの声と家族の言葉の終わりから `TALK_TAIL` 個・古い順・1 行ずつ）。"""
    return "\n".join(f"{me if t.paju else '家族'}：{_short(t.text)}" for t in turns[-TALK_TAIL:])


def outcome_text(o: Outcome) -> str:
    """Jev に見せる、どの声にどんな反応だったか（記-al 段 2）。"""
    said = _short(o.said_text)
    if o.kind == REPLY:
        return f"「{said}」に、家族が「{_short(o.reply_text)}」と返事をした"
    if o.kind == NO_REPLY:
        return f"「{said}」と話しかけたが、誰も返事をしなかった"
    return f"「{said}」と言ったあと、誰も答えないまま会話が終わった"
