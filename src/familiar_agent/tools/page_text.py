"""読んだページを、主LLM と照らしに渡す文にする（知-bp・知-br）。

fetch はリンクを `[文字](URL)` にしてから切るので、全文で読み、URL を消してから切る。
"""

from __future__ import annotations

import re

FETCH_ALL = 999_999  # fetch が受ける上限
PAGE_CHARS = 8000
#: 見える字がこれより少なければ、ほとんど読めていないとみなす（仮・知-ck）。2027-01-02 に読めなかった 5 回は 105〜162 字、読めた
#: 2 回は 1 万字を超えた。開いたあとに中身を作るページと、ロボットを断る確認画面がここに落ちる。
UNREAD_CHARS = 400
# URL と題（`(URL "題")`）。URL の中の空白と 1 段の括弧（…/X_(Y)）まで。行はまたがない
_URL = r"\((?:[^()\n]|\([^()\n]*\))*\)"
_IMAGE = re.compile(r"!\[([^\]\n]*)\]" + _URL)
# 見える文字の中の 1 段の角括弧（Wikipedia の注 `[[1]](…)`）まで
_LINK = re.compile(r"\[((?:[^\[\]\n]|\[[^\[\]\n]*\])*)\]" + _URL)


def visible(text: str) -> str:
    """画像とリンクを見える文字だけにする（`![説明](URL)`→説明・`[文字](URL)`→文字）。"""
    return _LINK.sub(r"\1", _IMAGE.sub(r"\1", text))


def unread_note(url: str, seen: int) -> str:
    """ほとんど読めなかったページに添える文。読めていれば空（知-ck・本人「ワトソンとかに頼むように」）。"""
    if seen - len(url) >= UNREAD_CHARS:  # fetch が頭に付けるアドレスのぶんは数えない
        return ""
    return (
        f"\n（このページはほとんど読めなかった：{seen} 字だけ。ブラウザで開かないと中身が出ないか、サイトが止めている。"
        "取れた字にも、ほかの検索結果にも答えが無ければ、読めたふりをせず、ask_cl で、宛先を省いて、"
        f"知りたいことを先に、ページのアドレス {url} を最後に書いて見てもらう。頼めなければ「ページを見られなかった」と言う）"
    )


def fit_page(text: str) -> "tuple[str, int]":
    """見える文字にして `PAGE_CHARS` で切る。切ったら末尾に印を付ける（主LLM が全文と思わない・知-br）。

    返すのは（渡す文、見える文字の数）。
    """
    seen = visible(text)
    if len(seen) <= PAGE_CHARS:
        return seen, len(seen)
    return (
        f"{seen[:PAGE_CHARS]}\n（ページはここまで：全 {len(seen):,} 字のうち {PAGE_CHARS:,} 字）",
        len(seen),
    )
