"""cl に頼む道具（環-bj・2026-12-18 本人と決めた・`設計方針_clに頼む`）。

このサーバで動く対話の Claude Code のセッション「cl」に、家族の頼み（時間のかかる調べもの、本人がつないだ道具を使うこと、
この機械での作業）を渡す。主LLM だけが呼ぶ（調停の候補には載せない）。頼んだ人は主LLM に書かせず、機械がいまの話し手を
入れる（主LLM に書かせると「パパが言ってた」で通る）。話し手が分からなければ送らない（決定 6）。

送ったら、答えを `wait_sec` まで待つ。来れば、その文が道具の返り（主LLM が言う）。来なければ頼み中として覚え、T の輪が
あとで引いて、頼んだ人だと分かったときに伝える（`core/cl_requests.settle`・環-bw）。あとで知らせると言ってよいのは、覚えた回だけ
（返りに `WATCH_MARK` を書く・約束の見張りが見る）。
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Callable
from typing import Any

from ..core import cl_requests as cr
from ..core import device_owed
from ..core.football_watch import WATCH_MARK
from ..core.redact import chars
from ..store import clock

logger = logging.getLogger(__name__)

#: 道具の回で答えを待つ長さ（秒・仮）。試しでは、受けた印も答えも 4〜14 秒で返った（2026-12-18）。
WAIT_SEC = 20.0
#: 返事を引く間（秒）。
POLL_EVERY_SEC = 1.0

NO_SPEAKER = "話し手が分からないので cl に頼めない"
NO_CL = "cl が居ないので頼めない"
#: 宛先を選んだ頼みを、口が受けなかったとき（番号 → 主LLM に返す文）。ほかの人へは替えない（別の人に届いたと分からなくなる）。
REFUSED = {
    403: "{name}には、頼んだ人からは頼めない（決まり）。ほかの人に替えて頼まない",
    404: "その名前の人は名簿に居ないので頼めない。ほかの人に替えて頼まず、だれのことかを家族に聞く",
    503: "{name}はいま居ないので頼めない。ほかの人に替えて頼まない",
}
#: 宛先を選んだ頼みで、その場の答えを待つ長さ（秒・仮）。すぐ返る答え（「用件にしました」など）だけを拾い、待たせない。
WAIT_NAMED_SEC = 2.0
NOT_TAKEN = "cl が頼みを受けなかった"
#: メールの送信・転送・返信の頼みは、だれの頼みでも cl に送らない（環-bl・2026-12-19 本人「両方に置く」）。cl の側でもフック
#: （ObsidianMemo の paju-guard）が送信の道具を止める。ここは送る前に断って、家族に下書きの道を伝えるため。
NO_MAIL_SEND = "メールの送信・転送・返信は、パジュからは cl に頼めない（持ち主の決まり）。下書きを作ることなら頼める"
#: 送る頼みとみなす確率の境目（仮・2026-12-19 作った頼みで試した値）。
SENDS_MAIL_MIN = 0.5
TOOL_DEF: "dict[str, Any]" = {
    "name": "ask_cl",
    "description": (
        "このサーバで動いている cl（Claude Code のセッション）に頼む。cl は、何ページも読んで比べる調べもの、自分の道具では読めなかったページをブラウザで開いて読むこと、"
        "持ち主がつないだ道具（Gmail・Google カレンダー・ドライブ・Notion）を読む・使うこと、この機械での作業ができる。"
        "家族が cl と言わなくても、メール、ドライブ、予定を新しく入れること、この機械の様子を頼まれたら使う。"
        "ふつうの調べもの（search_deferred）や家の予定・記録の道具で足りるときは使わない。"
        "頼んだ人は機械が添える（書かない）。答えが 20 秒ほどで来ればそのまま返る。来なければ、"
        "覚えた印のある返りのときだけ「あとで知らせる」と言ってよい。"
        "頼んだことについて相手から聞き返しが来て（「期限はいつ？」など）、家族が答えたら、聞き返しとその答えを書いて、もう一度この道具で頼む。"
        "答えは要点だけで来る。家族が詳しく聞きたがったら、前の頼みと答えを書き添えて「詳しく」と cl に頼み直す（cl が前の頼みを覚えているとは限らない）。"
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "request": {
                "type": "string",
                "description": "cl への頼み。家族の言ったことを、何をしてほしいかが分かるように書く",
            }
        },
        "required": ["request"],
    },
}


#: 相手を選んだのに名簿が消えていたとき（ほかの人へ替えない・決定 17）。
NO_ROSTER = "だれに頼めるかをいま確かめられないので、頼めなかった。ほかの人に替えて頼まない"
#: 名簿があるときだけ道具の説明に足す（名前と受け持ちはコードに書かず、口から読む）。
PEOPLE_NOTE = (
    "\n名前を言われた人か、受け持ちに合う人が居れば、`to` にその人を書いて頼む。合う人が居なければ `to` を省く"
    "（ふだんの頼みを受ける人に届く）。家の予定表・記録・記憶・自分の道具で答えられることは、頼まずに自分で答える。"
    "名前は聞き取りで崩れることがあるので、音の近い人を選ぶ。家族が言った名前が名簿のだれとも違えば、言われた名前を"
    "そのまま `to` に書く。頼んですぐ返ることが多いので、「◯◯に聞いてみるね」と言い、答えはあとで知らせる。"
    "家族には「cl」と言わず、頼んだ人の名前で言う。\n頼める人：\n"
)


class AskClTool:
    """cl に頼む器。`speaker` はいまの話し手の名前（分からなければ空）を返す口。"""

    def __init__(
        self,
        *,
        speaker: "Callable[[], str]",
        judge: Any,
        device: "Callable[[], tuple[str, str]]" = lambda: ("", ""),
        said: "Callable[[], str]" = lambda: "",
        wait_sec: float = WAIT_SEC,
        poll_sec: float = POLL_EVERY_SEC,
    ) -> None:
        self._speaker = speaker
        self._judge = judge  # 判定の相手（メールを送る頼みかを聞く）。必ず渡す（渡し忘れで守りが抜けないように・見直しの指摘）
        self._device = device  # いまの求めの端末（家は空）と人の id。遅れた答えを返す先
        self._said = said  # 家族が言った元の言葉。答えが遅れて来たときに、主LLM が見る（環-bz）
        self._wait_sec = wait_sec
        self._poll_sec = poll_sec
        self.people: "tuple[dict[str, str], ...]" = ()  # 頼める人の名簿（口から読む・無ければ宛先なしで頼む）
        self._people_next = 0.0

    def _known(self, to: str) -> "dict[str, str] | None":
        """名簿のうち、宛先か名前が `to` の人。"""
        return next((p for p in self.people if to and to in (p["to"], p["name"])), None)

    def named(self, tool_input: "dict[str, Any]") -> "dict[str, Any]":
        """宛先を人の名前に置き換えた入力（見出しに出るので、記号でなく名前にする）。"""
        known = self._known(str(tool_input.get("to") or "").strip())
        return {**tool_input, "to": known["name"]} if known is not None else tool_input

    async def refresh_people(self, now: float) -> None:
        """名簿を読み直す（1 時間に 1 回・読めなければ 1 分後）。変わらなければ同じ順で持ち、道具の説明を変えない。"""
        if now < self._people_next:
            return
        self._people_next = now + cr.PEOPLE_RETRY_SEC
        try:
            got = await cr.people()
        except cr.Unreachable:
            return  # 前の名簿のまま
        self._people_next = now + cr.PEOPLE_SEC
        if tuple(got) != self.people:
            self.people = tuple(got)
            logger.info("cl：頼める人の名簿を読んだ（%d 人）", len(self.people))

    async def _sends_mail(self, request: str) -> bool:
        """メールの送信・転送・返信を頼んでいるか。判定が答えなければ偽（送る・実際の送信は cl のフックが止める）。"""
        from ..core import jev_judges

        try:
            p = await jev_judges.judge_sends_mail(self._judge, text=request)
        except Exception:  # noqa: BLE001
            logger.warning("cl：メールを送る頼みかを聞けなかったので、そのまま送る", exc_info=True)
            return False
        if p is None:
            logger.info("cl：メールを送る頼みかの判定が答えなかったので、そのまま送る")
            return False
        if p >= SENDS_MAIL_MIN:
            logger.info("cl：メールを送る頼みなので頼まない（%.2f・%s）", p, chars(request))
            return True
        return False

    def get_tool_definitions(self) -> "list[dict[str, Any]]":
        """口の待ち受けの場所が無い機体（`XDG_RUNTIME_DIR` が無い）では渡さない。"""
        if not cr.socket_path():
            return []
        if not self.people:
            return [dict(TOOL_DEF)]
        listed = "\n".join(f"- {p['to']}：{p['name']}（{p['does']}）" for p in self.people)
        schema = TOOL_DEF["input_schema"]
        to = {"type": "string", "description": "頼む相手（頼める人の一覧の、コロンの前）。省ける"}
        return [
            {
                **TOOL_DEF,
                "description": TOOL_DEF["description"] + PEOPLE_NOTE + listed,
                "input_schema": {
                    **schema,
                    "properties": {**schema["properties"], "to": to},
                },
            }
        ]

    @staticmethod
    def _to_whom(device: str) -> str:
        """答えが遅れて来たときに、だれへどう伝わるか（主LLM への言い方）。"""
        if device:
            return "この端末のアプリに送る（開いているときに届く）"
        return "頼んだ人に知らせる"

    async def call(self, tool_input: "dict[str, Any]") -> "tuple[str, bool]":
        """（返りの文, 頼めたか）。"""
        request = str(tool_input.get("request") or "").strip()
        if not request:
            return "頼みが空", False
        try:
            who = str(self._speaker() or "").strip()
        except Exception:  # noqa: BLE001
            logger.warning("cl：話し手を読めなかったので頼まない", exc_info=True)
            who = ""
        device, person = self._device()  # 送るのを待つあいだに求めが替わりうるので、先に読む
        said = self._said()
        if not who:
            logger.info("cl：話し手が分からないので頼まない（%s）", chars(request))
            return NO_SPEAKER, False
        # 名簿の先頭は、ふだんの頼みを受ける人。その人を選んだときは、宛先なしと同じに待つ。
        to = str(tool_input.get("to") or "").strip()
        if to and not self.people:
            logger.info("cl：名簿が無いので、選んだ相手に頼まない")
            return NO_ROSTER, False
        known = self._known(to)
        if known is not None:
            to = "" if known is self.people[0] else known["to"]
        name = known["name"] if known is not None and to else ""
        if await self._sends_mail(request):
            return NO_MAIL_SEND, False
        request_id = uuid.uuid4().hex
        began = time.monotonic()
        try:
            status = await cr.send(request_id, request, who, to)
            if to and status in REFUSED:
                logger.info("cl：選んだ相手には頼めなかった（%d）", status)
                return REFUSED[status].format(name=name or "その人"), False
            if status != 200:
                return NOT_TAKEN, False
        except cr.Unreachable as exc:
            logger.info("cl：口につながらないので頼めなかった（%s）", exc)
            return NO_CL, False
        logger.info("cl：頼んだ（%s）", chars(request))
        # 送ったらすぐ覚える（待ちのあいだに止められても、cl は仕事を続けるので、答えを拾えるように・見直しの指摘）。
        kept = await asyncio.to_thread(
            cr.remember,
            request_id,
            request,
            clock.now_utc(),
            device=device,
            person=person,
            name=name,
            who=who,
            said=said,
        )
        wait_sec = min(self._wait_sec, WAIT_NAMED_SEC) if to else self._wait_sec
        if device:  # 続きを頼み直せたので、返せていない「続き」を消す
            await asyncio.to_thread(device_owed.clear_more, device, person, clock.now_utc())
        taken = False
        seen: "list[dict]" = []
        while True:
            try:
                got = await cr.replies(request_id)
            except cr.Unreachable:
                got = None if not seen else seen
            if got:
                seen = got
                taken = True
                answer = cr.answer_of(got)
                if answer is not None:
                    logger.info(
                        "cl：答えが来た（%s・%.1f 秒）", chars(answer), time.monotonic() - began
                    )
                    if kept:  # その場で答えたので見張りから外す（外せなくても、見張りが 2 度目を知らせるだけ）
                        await asyncio.to_thread(cr.forget, [request_id], clock.now_utc())
                    if answer == cr.PRIVATE:
                        return f"{name or 'cl'}に{cr.PRIVATE_TOLD}", True
                    return f"{name or 'cl'}{'' if name else ' '}{cr.ANSWER_HEAD}{answer}", True
                count, text = cr.progress_of(got)
                if kept and text:  # 途中の知らせが来たら、答えを待たずにそれを伝える（環-bw）
                    logger.info("cl：途中の知らせが来た（%s）", chars(text))
                    await asyncio.to_thread(cr.heard_progress, request_id, count)
                    return (
                        f"{WATCH_MARK}{name or 'cl'}からの途中の知らせ（答えはまだ）：{text}。"
                        f"これを短く伝える。答えが来たら、{self._to_whom(device)}",
                        True,
                    )
            if time.monotonic() - began >= wait_sec:
                break
            await asyncio.sleep(self._poll_sec)
        logger.info(
            "cl：%.0f 秒で答えが来なかった（受けた印 %s・覚えた %s）",
            time.monotonic() - began,
            "あり" if taken else "なし",
            "はい" if kept else "いいえ",
        )
        if not kept:
            return (
                "cl に頼んだが、答えはまだ来ていない。覚えられなかったので、あとで知らせられない",
                True,
            )
        to_whom = self._to_whom(device)
        if to:
            say = f"「{name or 'その人'}に聞いてみるね」と言う"
            return f"{WATCH_MARK}{name or 'その人'}に頼んだ。{say}。答えが来たら、{to_whom}", True
        so_far = "cl が受けた。答えはまだ" if taken else "cl からまだ返事が無い"
        return f"{WATCH_MARK}{so_far}。答えが来たら、{to_whom}", True
