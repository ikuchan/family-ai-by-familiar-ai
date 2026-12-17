"""パジュが話したあとの反応（記-al 段 1・2026-12-13 本人の決定）。純関数。

窓が閉じたら、窓の会話の声と言葉の順（`window_talk.Turn`）から、パジュの声ごとの反応を読む。

- **返事**（`REPLY`）：パジュの声の次に、家族の言葉が来た。
- **返事なし**（`NO_REPLY`）：返事を求める声（自分から話しかけた声・先回りの知らせ）が最後の声で、窓の中で家族の返事が
  1 つも無かった。パジュは失敗したと感じる（本人「3も4も、反応がなければ失敗したと感じて欲しい」）。
- **途切れ**（`FADED`）：家族の返事が 1 回以上あったあと、最後の声に返事が無いまま窓が閉じた。パジュは寂しがる
  （本人「反応があった直後に黙って窓が閉じたら少し寂しがるような反応を作りたい」）。

- **満足**（`SATISFIED`）：家族の言葉から始まった会話で、家族の言葉への言い切りの答えが最後の声で、それに返事が無い
  まま窓が閉じた（その前の返事の有無によらない）。パジュから始めた会話（遊びなど）の言い切りの声は満足にしない。家族はその答えに満足して黙ったと見る。気分は動かさず、自尊では返事と同じ「うまくいった」に数える
  （`設計方針_自尊と期待` の決定 150・本人「むしろ聞き手が満足したということで、自尊が上がってほしい」）。

問いかけで終えた答えに一度も返事が無いまま閉じたのは数えない。返事が 1 回以上あったあと、問いかけで終えた最後の声に
黙ったなら途切れとする（決定 (3)：返事が 1 回以上あったあと黙って閉じたら寂しがる）。記録の無い声（確認の問い・深く調べるかの問い）は、
次の言葉を前の声への返事にしないための区切りにだけ使う。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .window_talk import Turn

REPLY = "返事"
NO_REPLY = "返事なし"
FADED = "途切れ"
SATISFIED = "満足"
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
    #: 声の会話の行が持っていた見込み P（決定 151・`Turn.predicted`）。
    predicted: "float | None" = None


def is_question(text: str) -> bool:
    """声が問いかけで終わるか（最後の文に「？」がある・決定 147）。`say("…")` の書式なら中の文で見る。"""
    found = re.findall(r'say\("(.*?)"\)', text or "")
    body = (found[-1] if found else text or "").strip()
    return bool(re.search(r"[？?][^。！!？?]*$", body))


def outcomes(turns: "Sequence[Turn]") -> list[Outcome]:
    """窓の会話の声と言葉の順から、パジュの声ごとの反応を返す（古い順）。"""
    got: list[Outcome] = []
    for i, t in enumerate(turns):
        if t.paju and t.obs_id and i + 1 < len(turns):
            nxt = turns[i + 1]
            if not nxt.paju and nxt.obs_id:
                got.append(
                    Outcome(
                        REPLY,
                        t.obs_id,
                        t.text,
                        reply_id=nxt.obs_id,
                        reply_text=nxt.text,
                        predicted=t.predicted,
                    )
                )
    last = turns[-1] if turns else None
    if last is not None and last.paju and last.obs_id:
        # 家族の問いから始まり、パジュから話しかけた声の無い会話（パジュから始めた遊びなどは除く）
        family_started = not turns[0].paju and not any(t.paju and t.asks for t in turns)
        if family_started and not last.asks and not is_question(last.text):
            got.append(Outcome(SATISFIED, last.obs_id, last.text, predicted=last.predicted))
        elif got:
            got.append(Outcome(FADED, last.obs_id, last.text, predicted=last.predicted))
        elif last.asks:
            got.append(Outcome(NO_REPLY, last.obs_id, last.text, predicted=last.predicted))
    return got


def note(kind: str, said_text: str) -> str:
    """返事なし・途切れを記録に書く文（「話しかけたが返事がなかった：…」）。"""
    return f"{_NOTES[kind]}{said_text}"


#: Jev に見せる会話の終わりの声と言葉の数（記-al 段 2）。
TALK_TAIL = 8
#: Jev に見せる声と言葉 1 つの字数（記-al 段 2）。長い答えで、後ろに置いた反応が切れないように縮める。
TEXT_MAX = 120


def short(text: str) -> str:
    body = " ".join(str(text or "").split())
    if len(body) <= TEXT_MAX:
        return body
    half = (
        TEXT_MAX // 2
    )  # 頭と終わりを残す（終わりの問いや誘い「傘、持っていく？」が消えないように）
    return body[:half] + "…" + body[-half:]


def talk_text(turns: "Sequence[Turn]", me: str) -> str:
    """Jev に見せる会話の終わり（パジュの声と家族の言葉の終わりから `TALK_TAIL` 個・古い順・1 行ずつ）。"""
    return "\n".join(f"{me if t.paju else '家族'}：{short(t.text)}" for t in turns[-TALK_TAIL:])


def outcome_text(o: Outcome) -> str:
    """Jev に見せる、どの声にどんな反応だったか（記-al 段 2）。"""
    said = short(o.said_text)
    if o.kind == REPLY:
        return f"「{said}」に、家族が「{short(o.reply_text)}」と返事をした"
    if o.kind == NO_REPLY:
        return f"「{said}」と話しかけたが、誰も返事をしなかった"
    if o.kind == SATISFIED:
        return f"「{said}」と答え、家族はそれ以上何も言わずに会話が終わった"
    return f"「{said}」と言ったあと、誰も答えないまま会話が終わった"
