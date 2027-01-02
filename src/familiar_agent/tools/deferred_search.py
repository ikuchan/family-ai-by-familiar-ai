"""Deferred search tool: fire-and-forget search, result injected on next turn."""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import date, datetime, timedelta
from typing import TYPE_CHECKING, Any, Awaitable, Callable

from ..core.structured_ask import ask_yes_no
from .page_text import FETCH_ALL, fit_page, unread_note
from ..core.redact import chars

if TYPE_CHECKING:
    from ..core.search_relevance import Checked

logger = logging.getLogger(__name__)

_MAX_CONCURRENT = 3
_MAX_PENDING = 10
_SEARCH_TIMEOUT_SEC = 30


async def _cancel_after(task: "asyncio.Task[object]", delay: float) -> None:
    await asyncio.sleep(delay)
    if not task.done():
        task.cancel()


_SOURCE_TO_TOOL = {
    "brave": "brave_web_search",
    "tavily": "tavily_search",
}

#: 「いつの事実か」を外す書き方（出-ef・2026-12-04 本人の決定：既定は指定し、指定なしで調べるべきときだけ外す）。
NO_PERIOD = "なし"
_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
#: 期間で絞れる担い手。入っている Brave の MCP は query・count・offset しか受けない（tavily-mcp 0.2.22 は start_date・end_date）。
_FILTERS_BY_DATE = "tavily"


def period_of(
    tool_input: dict, source: str, *, today: date, default_days: int
) -> "tuple[date, date] | None":
    """調べる事実（試合・出来事・予報の対象）の日の幅（はじめ, 終わり）。「なし」なら None（出-ef）。

    日は 1 つでも 2 つ（はじめ〜終わり）でもよく、先の日（明日の予報）でもよい。書かれていればどの担い手でも持つ（Brave で外れて
    Tavily へ移ったときに使う）。書かれていない・読めない・逆さのときは、既定で指定する：Tavily（日によって変わること）なら今日
    までの `default_days` 日。Brave（変わらない事実）は日で絞れないので絞らない。ページの日付への写し方は `_args_for`。
    """
    when = str(tool_input.get("when", "") or "").strip()
    if NO_PERIOD in when or when.lower().startswith("none"):
        return None
    written = written_days(when)
    if written is not None:
        return written
    if source != _FILTERS_BY_DATE:
        return None
    return today - timedelta(days=default_days), today


def written_days(when: str) -> "tuple[date, date] | None":
    """`when` に書かれた日の幅（1 つなら同じ日）。書かれていない・読めない・逆さなら None。"""
    days = []
    for g in _DAY.findall(when or "")[:2]:
        try:
            days.append(date.fromisoformat(g))
        except ValueError:
            return None
    if not days or days[0] > days[-1]:
        return None
    return days[0], days[-1]


def _args_for(
    tool: str, query: str, period: "tuple[date, date] | None", *, today: date, margin_days: int
) -> dict:
    """検索の道具へ渡す引数。日付で絞れない道具（Brave へ移ったとき）には問いだけを渡す（12/03 は問いの文の日付が効かなかった）。

    Tavily の `start_date`・`end_date` が見るのはページのメタデータの日付で、結果の日を決める手がかりのいちばん下（本人：本文の
    出来事の日付 → 本文の最終更新日 → メタデータの更新日）。なので粗い下限にだけ使う：はじめは出来事の日より `margin_days` 日前
    （前の日に出た予報・予告も入る）、終わりはいまの次の日（出来事の後に更新されたページも入る）。はじめは昨日までに丸める
    （Tavily ははじめの日を世界時で見て、日本の今日を「先」として 400 で断った・2026-12-04）。前の年のページはこれで外れ、
    期間の外の出来事は照らしの判定が本文の日付で外す。
    """
    if period is None or tool != _SOURCE_TO_TOOL[_FILTERS_BY_DATE]:
        return {"query": query}
    start = min(period[0] - timedelta(days=margin_days), today - timedelta(days=1))
    return {
        "query": query,
        "start_date": start.isoformat(),
        "end_date": (today + timedelta(days=1)).isoformat(),
    }


def asked_with_period(query: str, period: "tuple[date, date] | None") -> str:
    """照らしの判定に渡す問い。期間があれば、調べる事実の日を添える（出-ef・照らしが本文の日付で前の年のページを外す）。"""
    if period is None:
        return query
    return f"{query}（調べる事実の日：{period[0].isoformat()}〜{period[1].isoformat()}）"


_SAME_INTENT_PROMPT = (
    "次の2つの検索クエリは同じ調査の意図ですか？ yes か no だけ答えてください。\nA: {a}\nB: {b}"
)


class DeferredSearchTool:
    """Starts an MCP search in the background and returns immediately.

    The caller gets an instant acknowledgement; completed results are
    injected into the system-prompt variable block on the next turn via
    ``pending_context()``.
    """

    def __init__(
        self,
        search_fn: Callable[[str, dict], Awaitable[Any]],  # MCP の `call_result`（本文・画像・ok）
        utility_backend: Any = None,
        context: Any = None,
        judge: "Callable[[str, str, str], Awaitable[Checked | None]] | None" = None,
        *,
        default_days: int = 7,
        margin_days: int = 7,
        today: "Callable[[], date] | None" = None,
    ) -> None:
        self._search_fn = search_fn
        # いつの事実かを書かなかったときの既定の幅（出-ef・`config.AgentConfig.search_default_days`）と、今日（家の暦）。
        self._default_days = default_days
        self._margin_days = (
            margin_days  # ページの日付の下限を出来事の日より前へ広げる幅（`_args_for`）
        )
        self._today = today or (lambda: datetime.now().astimezone().date())
        # 返りが問いに合うかを照らす口（知-an）。(問い, 返りの文, 返した道具) → 合う結果だけの文と読みに行く
        # ページ（知-bm）、1 件も合わなければ None。渡さなければ照らさない。
        self._judge = judge
        self._utility_backend = utility_backend
        # `context(stance)` は立ち位置と文脈を返す（出-e）。渡さなければ
        # 立ち位置を渡さない（いままでと同じ）。
        self._context = context
        self._pending: list[dict] = []
        # 完了の渡し先（RH → 完了キュー）。繋がっていれば溜めずにここへ渡す。
        # 繋がっていなければ従来どおり `_pending` に溜めてポーリングで拾われる（排他）。
        self._completion_sink = None
        # 走っている検索の意図の uuid と問い、返りを待つのをやめた意図の uuid（`drop`・出-eo 第 30 段）。
        self._live: dict[str, str] = {}
        self._dropped: set[str] = set()
        self._running: int = 0
        self._running_queries: set[str] = set()
        self._user_turn: bool = False

    def set_completion_sink(self, sink) -> None:
        """完了の渡し先を繋ぐ（引数は (query, result, *, failed)）。"""
        self._completion_sink = sink

    def _deliver(
        self, query: str, result: str, *, failed: bool = False, intent_id: str = ""
    ) -> bool:
        """完了を渡し先へ。渡せたら True（溜めない＝二重配信を避ける）。

        `failed` は**道具が使えなかった**（出-o）。結果ではないので、受け手は候補から外す。`intent_id` は意図の uuid（出-cc）で、
        完了と一緒に返す。返りを待つのをやめた検索の結果も渡す（ループの台帳が「遅れて届いた」と記録して捨てる）。
        """
        if self._completion_sink is None:
            return False
        try:
            if not intent_id:
                self._completion_sink(query, result, failed=failed)
            else:  # 意図の uuid を持つときだけ渡す（出-cc）
                self._completion_sink(query, result, failed=failed, intent_id=intent_id)
            return True
        except Exception as e:  # noqa: BLE001
            logger.warning("完了キューへ渡せなかったので溜める: %s", e)
            return False

    def set_user_turn(self, value: bool) -> None:
        """Mark whether the current agent turn is user-initiated (vs. autonomous desire)."""
        self._user_turn = value

    # ── Tool definition ───────────────────────────────────────────────

    def get_tool_definitions(self) -> list[dict]:
        return [
            {
                "name": "search_deferred",
                "description": (
                    "バックグラウンドで検索を開始し、結果を待たずに即座に返答できるようにする。"
                    "「調べておくね」と伝えて会話を続けたいときに使う。"
                    "結果は次のターンで自動的にコンテキストに提供される。"
                    # 担い手の使い分け（知-am・2026-10-07）。書いていなかったので、数字が要る問い（天気）でも Brave を
                    # 使い「リンクの一覧しか出てこない」と答えた。
                    # 数字が要るかでは分けられなかった（知-bm・2026-10-22）。変わるか変わらないかで分ける。
                    # 天気はこれで調べない（知-bx・2026-12-07：古い抜粋で雨の日を晴れと伝えた）。天気を取る道具がある。
                    "天気は調べない（天気を取る道具 get_weather を使う）。"
                    # 家族が見ているサッカーの試合も調べない（知-by・2026-12-10：日付の無い抜粋から「まだ結果が出ていない」と答えた）。
                    "試合の道具 get_football があれば、家族が見ているサッカーの大会と代表の試合はそれを使う（調べない）。"
                    # 綴りだけは調べてよい（2026-12-21・日本語のチーム名を英語に直し違え、別のチームの順位を取った・本人の決定）。
                    "ただし、get_football に渡す海外のチーム名の英語の綴りが確かでないときは、綴りだけを調べてよい"
                    "（試合や順位は get_football で見る。綴りが分かっていれば調べない。調べものは 1 回の求めで 2 回まで）。"
                    "担い手は問いで選ぶ：いまの情報（ニュース・値段・時刻表・ほかの試合の結果など、日によって変わること）は "
                    "Tavily。変わらない事実（意味・由来・歴史・人や物の説明など）は Brave。Brave の結果に答えが無ければ、"
                    "合いそうなページを機械が読んで一緒に届ける。"
                    " 結果の出来事の日は、本文に出てくる試合・出来事の日付、本文に書かれた最終更新日、ページの更新日の順で見る"
                    "（出-ef）。"
                    " 結果が届いたターンでは必ず say() を使って自分の言葉（だよ・みたい口語）で報告すること。"
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "検索クエリ",
                        },
                        "source": {
                            "type": "string",
                            "enum": ["brave", "tavily"],
                            "description": "担い手（省略時: brave。ただし when に日を書けば tavily）。日によって変わることなら tavily、変わらない事実なら brave",
                        },
                        # 出-ef（2026-12-04 本人の決定）：既定は指定する。12/03 に問いの文へ日付を入れても去年の同じ日の
                        # 試合を拾った。期間は文でなく検索の引数で渡す（Tavily の start_date・end_date）。
                        "when": {
                            "type": "string",
                            "description": (
                                "いつの事実を調べるか。言葉が出た時刻（heard）と、いま（now）から見て、調べる事実（試合・"
                                "出来事・予報の対象）の日の幅を「YYYY-MM-DD〜YYYY-MM-DD」で書く。既定は書く。試合やニュースは"
                                "現地の日付が日本とずれるので、前に 2〜3 日の余裕を持たせる。変わらない事実（意味・由来・"
                                f"歴史・説明）で、日で絞ると答えが落ちるときだけ「{NO_PERIOD}」"
                            ),
                        },
                    },
                    "required": ["query"],
                },
            }
        ]

    # ── Tool execution ────────────────────────────────────────────────

    async def _is_same_intent(self, new_query: str, existing_query: str) -> bool:
        """Return True if new_query and existing_query share the same search intent."""
        if self._utility_backend is None:
            return new_query == existing_query
        # **読めなかったら文字列の一致で決める**（出-d）。以前は `.startswith("yes")` で
        # 見ており、モデルが「はい、同じです」と日本語で答えると**偽**になった。偽になると
        # 同じ調査を二重に投げる（`求めの版チェーン`「同じ語は二度と調べない」）。
        # 例外時の落とし先とも揃える（以前は例外なら文字列比較、読めなければ「いいえ」と
        # 割れていた）。
        # **外から測る立ち位置。** 語の比較で、感情も人格も関わらない。
        from ..core.context_parts import Stance

        # `getattr` で引くのは、`__init__` を通さずに組み立てる呼び出しがあるためである
        # （`getattr` 形は grep に出ないので、撤去のときは名前で探しても見つからない）。
        ctx = getattr(self, "_context", None)
        system = ctx(Stance.INSTRUMENT) if ctx else None
        answer = await ask_yes_no(
            self._utility_backend,
            _SAME_INTENT_PROMPT.format(a=existing_query, b=new_query),
            max_tokens=5,
            system=system,
        )
        return answer if answer is not None else (new_query == existing_query)

    async def call(self, tool_name: str, tool_input: dict) -> tuple[str, None]:
        if tool_name != "search_deferred":
            return f"Unknown tool: {tool_name}", None
        text, _dispatched = await self.dispatch(tool_input)
        return text, None

    async def dispatch(self, tool_input: dict) -> tuple[str, bool]:
        """検索を投げる。2つ目の返り値は**背景タスクを作ったか**である。

        作らずに帰る経路が3つある（クエリが空・同時実行の上限・同じ意図が進行中）。その
        場合は完了も時間切れも永久に来ないので、飛行中として数えた側が自分で閉じなければ
        ならない。文面で見分けると文言を直すたびに壊れるため、投げたかどうかを明示して返す。
        """
        query = str(tool_input.get("query", "")).strip()
        if not query:
            return "クエリが空です。", False

        if self._running >= _MAX_CONCURRENT:
            return (
                f"同時に検索できるのは {_MAX_CONCURRENT} 件までです。"
                "しばらくしてから再度お試しください。",
                False,
            )

        # Deduplicate: skip if same intent is already running or pending.
        # existing_queries is empty on the first search → no utility LLM call needed.
        existing_queries = list(self._running_queries) + [item["query"] for item in self._pending]
        for existing in existing_queries:
            if await self._is_same_intent(query, existing):
                return (
                    f"「{existing}」の調査がすでに進行中です。結果は次のターンで届きます。",
                    False,
                )

        intent_id = str(tool_input.get("_intent_id") or "")  # 検索の相手には渡さない
        if intent_id in self._dropped:
            # 上で比べているあいだに、返りを待つのをやめた。投げると、次の似た問いを「進行中」と断ってしまう
            self._dropped.discard(intent_id)
            return "もう待っていない調べものなので、投げなかった。", False

        source = str(tool_input.get("source", "brave"))
        if "source" not in tool_input and _DAY.search(str(tool_input.get("when", "") or "")):
            # 担い手を書かずに期間を書いた：日で絞れるのは Tavily だけ（出-ef・仮）。Brave と書いたなら Brave のまま絞らない。
            source = _FILTERS_BY_DATE
        period = period_of(tool_input, source, today=self._today(), default_days=self._default_days)
        # 照らしに添えるのは書かれた日だけ。既定の幅（今日までの 7 日）を添えると、明日の予報を違う日として捨てる（見直しの指摘）。
        told = (
            period
            if period is not None and written_days(str(tool_input.get("when", "") or ""))
            else None
        )
        mcp_tool = _SOURCE_TO_TOOL.get(source, "brave_web_search")
        logger.info(
            "deferred search 調べる事実の期間：%s",
            f"{period[0]}〜{period[1]}" if period else "指定なし",
        )
        user_initiated = self._user_turn
        # Increment synchronously before task starts to prevent race conditions.
        self._running += 1
        self._running_queries.add(query)
        if intent_id:
            self._live[intent_id] = query
        task = asyncio.create_task(
            self._run(query, mcp_tool, source, user_initiated, period, told, intent_id)
        )
        asyncio.create_task(_cancel_after(task, _SEARCH_TIMEOUT_SEC))
        return (
            f"「{query}」を {source} でバックグラウンド検索中… 次のターンで結果をお知らせします。",
            True,
        )

    async def _read_page(self, url: str) -> str:
        """抜粋に答えが無かったときに読むページ（知-bm）。一覧に継ぐ文。読めなければ、人に頼むよう添えた文だけ（知-ck）。"""
        try:
            r = await self._search_fn("fetch", {"url": url, "max_length": FETCH_ALL})
        except Exception:  # noqa: BLE001
            logger.warning("deferred search ページを読めなかった", exc_info=True)
            return f"\n\n[読んだページ] {url}{unread_note(url, 0)}"
        if not r.ok:
            logger.warning("deferred search ページを読めなかった（%s）", chars(r.text))
            return f"\n\n[読んだページ] {url}{unread_note(url, 0)}"
        page, seen = fit_page(r.text)
        # URL は出さない（固有名詞が入る・2026-11-02）
        logger.info(
            "deferred search ページを読んだ（%d 字・見える字 %d 字 → %d 字）",
            len(r.text),
            seen,
            len(page),
        )
        return f"\n\n[読んだページ] {url}\n{page}{unread_note(url, seen)}"

    def drop(self, intent_ids: "list[str]") -> None:
        """返りを待つのをやめる。似た問いを「進行中」と断らず、同時に走れる数も空ける（出-eo 第 30 段）。

        検索そのものは止めずに終わらせ（長くて 30 秒）、返りはループの台帳が捨てる。止めると、道具の起動やつなぎ直しを待っていたとき、それごと止まる。
        """
        for intent_id in intent_ids:
            self._dropped.add(intent_id)
            query = self._live.pop(intent_id, None)
            if query is not None:
                self._running -= 1
                self._running_queries.discard(query)

    async def _run(
        self,
        query: str,
        mcp_tool: str,
        source: str,
        user_initiated: bool = False,
        period: "tuple[date, date] | None" = None,
        told: "tuple[date, date] | None" = None,
        intent_id: str = "",
    ) -> None:
        logger.debug("deferred search _run started (query=%r mcp_tool=%r)", query, mcp_tool)
        try:
            # 検索の道具は 2 つ（Brave／Tavily）。指定された側が使えなければ、もう片方で
            # 続ける（出-o）。同じ道具を叩き直す再試行はしない——失敗の中身（鍵・上限・
            # 型）は対処できる情報でなく、代わりがあるならそれで続けるのが正しい。
            today = self._today()

            def args(tool: str) -> dict:
                return _args_for(tool, query, period, today=today, margin_days=self._margin_days)

            r = await self._search_fn(mcp_tool, args(mcp_tool))
            if not r.ok:
                other = next((t for t in _SOURCE_TO_TOOL.values() if t != mcp_tool), None)
                logger.warning(
                    "deferred search %s が使えなかった（%s）→ %s", mcp_tool, chars(r.text), other
                )
                if other is not None:
                    r = await self._search_fn(other, args(other))
                    mcp_tool = other
            if r.ok and self._judge is not None:
                # 3 択か 2 択かは、頼んだ担い手でなく実際に返した道具で決める（知-bm）
                checked = await self._judge(asked_with_period(query, told), r.text, mcp_tool)
                if checked is None:
                    # 全部外れた（知-an）。もう一方の検索で 1 回だけ調べ直す。外れた返りは届けない——届けると
                    # ループの調べものが済みになり、つなぎも止まる。
                    other = next((t for t in _SOURCE_TO_TOOL.values() if t != mcp_tool), None)
                    logger.info(
                        "deferred search %s の返りが問いに合わない → %s で調べ直す", mcp_tool, other
                    )
                    r2 = await self._search_fn(other, args(other)) if other else None
                    checked = (
                        await self._judge(asked_with_period(query, told), r2.text, other)
                        if other is not None and r2 is not None and r2.ok
                        else None
                    )
                if checked is None:
                    _msg = f"「{query}」は関係のある結果が見つからなかった"
                    if (
                        not self._deliver(query, _msg, failed=True, intent_id=intent_id)
                        and len(self._pending) < _MAX_PENDING
                    ):
                        self._pending.append(
                            {
                                "query": query,
                                "result": _msg,
                                "source": source,
                                "user_initiated": user_initiated,
                            }
                        )
                    return
                r_text = checked.text
                if checked.read:
                    r_text += await self._read_page(checked.read)
            else:
                r_text = r.text
            if not r.ok:
                logger.warning("deferred search 両方の道具が使えなかった（%s）", chars(r.text))
                _msg = f"「{query}」は検索の道具が使えず失敗した"
                if (
                    not self._deliver(query, _msg, failed=True, intent_id=intent_id)
                    and len(self._pending) < _MAX_PENDING
                ):
                    self._pending.append(
                        {
                            "query": query,
                            "result": _msg,
                            "source": source,
                            "user_initiated": user_initiated,
                        }
                    )
                return
            result = r_text
            logger.debug(
                "deferred search _run completed (query=%r result_len=%d)", query, len(result)
            )
            if (
                not self._deliver(query, result, intent_id=intent_id)
                and len(self._pending) < _MAX_PENDING
            ):
                self._pending.append(
                    {
                        "query": query,
                        "result": result,
                        "source": source,
                        "user_initiated": user_initiated,
                    }
                )
        except asyncio.CancelledError:
            logger.warning(
                "deferred search timed out after %ds (query=%s)", _SEARCH_TIMEOUT_SEC, chars(query)
            )
            _msg = f"検索がタイムアウトしました（{_SEARCH_TIMEOUT_SEC}秒）: {query}"
            if (
                not self._deliver(query, _msg, failed=True, intent_id=intent_id)
                and len(self._pending) < _MAX_PENDING
            ):
                self._pending.append(
                    {
                        "query": query,
                        "result": _msg,
                        "source": source,
                        "user_initiated": user_initiated,
                    }
                )
            # **再送出する。** 締切の見張り（`_cancel_after`）だけでなく、終了時のキャンセルも
            # ここを通る。飲み込むと、止めようとしているのに止まらない節ができる。
            raise
        except Exception as exc:
            logger.warning(
                "deferred search failed (query=%s): %s", chars(query), type(exc).__name__
            )
            _msg = f"「{query}」は検索の道具が使えず失敗した"
            if (
                not self._deliver(query, _msg, failed=True, intent_id=intent_id)
                and len(self._pending) < _MAX_PENDING
            ):
                self._pending.append(
                    {
                        "query": query,
                        "result": _msg,
                        "source": source,
                        "user_initiated": user_initiated,
                    }
                )
        finally:
            if intent_id in self._dropped:
                self._dropped.discard(intent_id)  # 数と問いは `drop` が外してある
            else:
                self._live.pop(intent_id, None)
                self._running -= 1
                self._running_queries.discard(query)

    # ── Context injection ─────────────────────────────────────────────

    def pending_summary(self) -> str:
        """Return a comma-joined list of pending query strings (does not clear pending)."""
        return "、".join(item["query"] for item in self._pending)

    def pending_context(self) -> str:
        """Return all completed results as a context block, then clear them.

        The query label is intentionally omitted here — it is embedded in the
        inner_voice directive instead, so the LLM never echoes it as output text.
        """
        if not self._pending:
            return ""
        parts = [item["result"][:2000] for item in self._pending]
        self._pending.clear()
        return "\n\n".join(parts)

    @property
    def has_pending(self) -> bool:
        return bool(self._pending)

    @property
    def has_user_initiated_pending(self) -> bool:
        return any(item.get("user_initiated") for item in self._pending)

    @property
    def is_running(self) -> bool:
        return self._running > 0
