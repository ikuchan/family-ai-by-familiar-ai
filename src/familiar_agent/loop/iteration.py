"""1 反復（環-ab E・2026-09-29）。取込 → 想起 → 調停 → 出力（発話 or ツール投げ）で終わる。

`InformationProcessing._iterate` の本体をメソッドオブジェクトにした。局所変数を属性にし、段ごとの
メソッドに分ける（`run` が上から順に呼ぶ）。道具（調停・発話・記録）は `InformationProcessing` のものを
呼ぶので、試験が差し替えた道具はそのまま効く。挙動は変えていない。
"""

from __future__ import annotations

import asyncio
import functools
import logging
import time

from ..config import MemoryConfig
from . import reply_budget, workspace
from .generator import _companion_ctx, _iter_ctx, _present_ctx

logger = logging.getLogger(
    "familiar_agent.loop.event_loop"
)  # ログの名前はループのまま（読み手の検索を変えない）


def _log_recall_weights(trigger, base, used, memories) -> None:
    """採用した5軸重みと、その重みで出た上位のスコアを残す（INFO）。記憶の内容は出さない。"""

    def _fmt(w):
        return "(%.2f,%.2f,%.2f,%.2f,%.2f)" % (w.w_r, w.w_t, w.w_e, w.w_g, w.w_p)

    top = "/".join("%.3f" % r.fit for r in memories[:3])
    logger.info(
        "event-loop 想起 trigger=%s w=%s 基底=%s 上位=%s %d件",
        trigger, _fmt(used), _fmt(base), top or "なし", len(memories),
    )  # fmt: skip


def _timed(label: str):
    """反復の段にかかった時間を INFO で 1 行残す飾り（出-bz・2026-10-13）。

    10/12 23:59 に、つなぎの反復のあと完了の想起が W を組むまで 2.35 秒ログが途切れ、取込と想起のどちらが重いか
    分からなかった。例外になっても時間は残し、例外はそのまま投げる。
    """

    def wrap(fn):
        @functools.wraps(fn)
        async def timed(self, *args, **kwargs):
            started = time.monotonic()
            try:
                return await fn(self, *args, **kwargs)
            finally:
                logger.info("event-loop %s %.2f 秒", label, time.monotonic() - started)

        timed._timed_label = label  # type: ignore[attr-defined]
        return timed

    return wrap


def closes_silently(decision, *, trigger_kind: str, returned: "frozenset[str]") -> bool:
    """調停が黙ると決めた反復を、主LLM を呼ばずに沈黙で閉じるか（出-w・出-ay 段 4-2・4-4b）。

    light で文が無いとき。出-ay 段 4-4b から人の言葉への最初の反復でも「黙る」を選ぶ（成立しないもの・文脈に合わない
    言葉）。書けなかったときは調停が full へ倒すので、light で文が無いのは黙ると決めたときだけになった。
    """
    del trigger_kind, returned  # 起点を問わない（呼び手の形は残す）
    return decision.branch == "light" and not decision.text


def may_stay_silent(*, kind: str, round_: int, returned: bool, source: str) -> bool:
    """主LLM に、返しようがなければ黙ってよいと伝えるか（出-db 段 F・本人の決定ウ・ア）。

    人の声と端末の言葉への最初の返事だけ（端末の言葉は 2026-12-12 本人の決定・締めの「了解」に返していた）。調べものの
    結果が返ったあと（頼まれたことの答え）・考え直しや言い直し・内からの求め・機器の知らせ・家のキーボードで打った言葉
    （テレビも崩れた書き起こしも来ない）には伝えない。
    """
    return kind == "発話" and round_ == 1 and not returned and source in ("voice", "device")


def looks_around(req, returned: "frozenset[str]") -> bool:
    """部屋を見回っている求めか。SAFETY の発火と、首を向けた帰りの SEEKING（決定 162 で SEEKING も部屋を見る）。

    SEEKING の調べものの帰りは含めない（調べ直しの深さは、これまでどおり安全弁の上限まで）。
    """
    if req.trigger_kind != "情動":
        return False
    axis = getattr(req, "fired_axis", "")
    return axis == "safety" or (axis == "seeking" and "look" in returned)


def max_chain_now(req, base: int, returned: "frozenset[str]" = frozenset()) -> int:
    """この反復の上限（何が返ったかで変わるので、W を組んだあとで決める）。部屋を見回っている求め（`looks_around`）だけ、そのときの気分で決める（環-bo）。

    見回りの look の帰りに、調停はほぼ毎回「もう一度見る」を選び、安全弁の上限まで首を動かし続けた（12/01〜18 で
    726 回中 723 回）。ほかの求めは安全弁の上限（`base`）のまま。気分は DB の錠が空いているときだけ読み、読めなければ
    平静の気分で決める（錠を待つとループごと止まる・環-be。安全弁の上限に戻すと、その回から見回りがまた長くなる）。
    """
    base = max(1, base)
    if not looks_around(req, returned):
        return base
    from ..core.drive_dynamics import look_around_limit
    from ..db import read_if_free
    from ..mood_register import REST_PAD, load_current_mood

    try:
        read, mood = read_if_free(load_current_mood)
    except Exception:  # noqa: BLE001
        logger.warning("見回りの上限：気分を読めなかったので平静の気分で決める", exc_info=True)
        read, mood = False, None
    return look_around_limit(mood if read and mood is not None else REST_PAD, base)


class Iteration:
    """1 反復の流れと、段どうしで渡す状態。`ip` は `InformationProcessing`。"""

    def __init__(self, ip) -> None:
        self.ip = ip
        self.agent = ip._agent
        self.utterance = ip._req.utterance
        # この反復が属する世代。打ち切られたら（世代が進んだら）、フルLLM の返りを待って
        # いる最中でも、出力せずに畳む。実機で、打ち切った直後に走っていた反復が
        # fetch_deferred を投げ、返事も1つ余計に出た。
        self.gen = ip._request_generation

    async def run(self) -> str:
        decided = await self._intake()
        if decided is not None:
            # **出す反復。** 想起も調停も回さない——回すと軽量LLM が主LLM の決定を覆せて
            # しまい、「そのまま出す」と矛盾する（`設計方針_主LLMを投げっぱなしにする`）。
            return await self.ip._act_on_decision(decided, utterance=self.utterance, gen=self.gen)
        self._count()
        await self._recall()
        self._cap()
        await self._decide()
        closed = await self._close_early()
        return closed if closed is not None else await self._throw_main_llm()

    @_timed("取込")
    async def _intake(self):
        """1. 取込：駆動体が受けた完了を O に書き、open 意図を解決する。"""
        ip = self.ip
        self.drained, decided = await ip._intake()
        if decided is not None:
            # **出す反復は数えない。** 数えるのは軽量LLM が司る反復だけである。さらに
            # **主LLM の返りで 0 へ戻す**——主LLM が調査結果を見て「足りない」と判断した
            # なら、それは新しい一巡である。上限は暴走防止の安全弁であって、材料を見た
            # うえで再度調べることを止めるためのものではない
            # （`設計方針_主LLMを投げっぱなしにする` ⑤）。
            ip._req.iterations = 0
            ip._req.iterations_capped = False
        return decided

    def _count(self) -> None:
        # ここから先は**決める反復**である。数えるのはここだけ。
        ip = self.ip
        ip._req.iterations += 1
        self.chain = ip._req.iterations
        if self.drained:
            logger.debug("event-loop iter=%d QC取込=%d件", self.chain, self.drained)

    @_timed("想起")
    async def _recall(self) -> None:
        """2. REC（想起）：O（＋現入力）→ W。W は派生なので反復末に捨てる。

        手がかりは「取り込んだもの」＝鎖の先頭（反復1なら人の発話、反復2以降なら完了 O）。最初の発話で
        探し続けると、いま届いた完了とは無関係な検索になる（④ の想起クエリ）。**取込 O を候補から外さない**：
        いま届いた結果を全文で見せる必要があるので、1位に来るのが正しい順位である（[D-想起起動] の1本の流れ）。
        """
        ip, agent = self.ip, self.agent
        # **誰の面から引くか。** この求めと、続いている窓の会話で話した人全員（記-ao）。話者が居なければパジュ自身。想起は口を通すので、面は `View.viewpoint`
        # で言う（環-e-い）。申告も同じ面へ当てる。`situated_memories` は人ごとなので、ずれると 0 行に
        # 当たる（出-h-ろ ③）。以前は `_active_memory()` の選び方で、話者の指定が切れた直後にずれていた（環-ab）。端末の求めは端末の話者。
        self.viewpoint = ip._recall_faces()
        self.verdict_view = self.viewpoint
        self.cue = ip._req.cue or self.utterance
        _mcfg = MemoryConfig()
        # 5軸の重みは trigger 種別で決める（`課題5_パラメータ仮案` §280）。基準は「この反復を何を手がかりに
        # 動くか」。`ip._req.trigger_kind` を書き換えないのは、出口の門（窓と在席・`_speak`・
        # `_delivery_block_reason`）が使っており、人に話しかけられて始まった求めを止めてしまうためである。
        trigger = "完了" if self.drained else ip._req.trigger_kind
        w_base = _mcfg.recall_weights(trigger)
        self.weights = _mcfg.jitter_weights(w_base)
        self.ws = await workspace.recall(
            agent._oif, self.cue, viewpoint=self.viewpoint, weights=self.weights, req=ip._req,
            **ip._recall_kind(trigger, self.chain),  # 人の言葉への最初の想起は、想起の型を聞く（記-ak）
        )  # fmt: skip
        _log_recall_weights(trigger, w_base, self.weights, self.ws.memories)
        ip._returned_now = self.ws.returned_actions  # 声の選び方が読む（環-u）
        ip._req.just_returned.clear()  # 「いま道具から返った」はこの反復の W にだけ載せる
        # 継起は反復ごとには判定しない。最終版を閉じた後に最終版どうしで結ぶ（記-t 段 3・`finals.link_succession`）。

    def _cap(self) -> None:
        ip = self.ip
        # 誰と話していると思って喋ったかを残す（口調がおかしいとき、話者が渡っていないのか従って
        # いないのかを切り分ける）。**この求めで何回目に考えるか**は1度だけ数え、ログ・調停・主LLM へ
        # 同じ値を渡す（別々に数えると食い違う）。
        self.present_ctx = _present_ctx(self.agent)
        self.round_ = ip._thinking_round
        self.max_chain = max_chain_now(
            ip._req, self.agent.config.event_max_iterations, self.ws.returned_actions
        )
        logger.debug(
            "event-loop iter=%d/%d 考え=%d回目 顔ぶれ=%s",
            self.chain, self.max_chain, self.round_, self.present_ctx,
        )  # fmt: skip
        # **上限は2つ。** 反復（1回の一巡の長さ）と、考えた回数（求め全体で主LLM を呼んだ数）。
        # 反復は主LLM の返りで 0 へ戻るので、輪が閉じたときは考えた回数だけが効く。
        self.capped = self.chain >= self.max_chain or ip._thinking_capped
        if self.capped:
            # 上限で打ち切ったことは、後からログだけで判別できる必要がある。
            what, now, cap = (
                ("考えた回数", self.round_, self.agent.config.max_thinking_rounds)
                if ip._thinking_capped
                else ("反復", self.chain, self.max_chain)
            )
            logger.info("event-loop %s %d/%d 上限に達したため探索を打ち切る", what, now, cap)
            ip._req.iterations_capped = True

    async def _decide(self) -> None:
        ip, said = self.ip, self.utterance or self.ip._req.cue
        self.decision = await ip._decide(
            utterance=said,
            ws=self.ws,
            present_ctx=self.present_ctx,
            capped=self.capped,
            round_=self.round_,
        )
        # 「いまは話しかけないで」と読めたら、その人が居るあいだ黙る（次の反復から）。解くのも同じ口。
        self.decision = await ip._apply_requests(self.decision, utterance=said)
        # 調停が時期を指した（「去年の夏の話」）なら、その基準で想起し直して W を組み直す。
        self.ws = await ip._recall_at(
            self.decision, self.ws, cue=self.cue, viewpoint=self.viewpoint, weights=self.weights
        )

    async def _close_early(self) -> "str | None":
        """主LLM を起こさずに閉じる道。閉じたら出したものを、続けるなら None を返す。"""
        ip, decision, memories = self.ip, self.decision, self.ws.memories
        if self.gen != ip._request_generation:
            logger.info("event-loop 打ち切られた求めの反復なので畳む（調停後）")
            return ""
        # (a') 調停が「黙る」（light・text 空）と決めた：沈黙で閉じる。情動の求め（出-w）と、結果が届いた反復
        # （出-ay 段 4-2：音楽をかけた・次の曲などは黙る）。
        if closes_silently(
            decision, trigger_kind=ip._req.trigger_kind, returned=self.ws.returned_actions
        ):
            logger.info("event-loop 調停が黙ると決めたので沈黙で閉じる（%s）", ip._req.trigger_kind)
            if decision.judged_silent or ip._req.hai:
                ip._play_silent_cue("軽量LLM の判定")  # 合図の後で黙った（出-dc）
            await ip._finish("", memories, "沈黙", gen=self.gen)
            return ""
        # (a) 軽量で閉じる。**記憶が育つ経路は申告1本しかない。** 主LLM を起こさない反復もそこを通す
        # （出-h-ろ）。聞くのは背景で、閉じるのは待たない。
        if decision.branch == "light" and decision.text:
            spoken, outcome = await ip._speak(decision.text, branch="light")
            ip._declare_light_memory_use(
                utterance=self.utterance or ip._req.cue,
                reply=spoken or decision.text,
                workspace_ctx=self.ws.for_main,
                w_id_map=self.ws.verdict_map,
                verdict_view=self.verdict_view,
                memories=memories,
                spoken=outcome == "発話",
            )
            await ip._finish(spoken, memories, outcome, gen=self.gen)
            return spoken
        # (c) 定型：探すと決まっている反復も、フルLLM を起こさず投げて閉じる。
        if decision.branch == "action" and decision.query and not self.capped:
            await ip._dispatch_arbiter_action(decision, utterance=self.utterance or ip._req.cue)
            logger.info(
                "event-loop 反復 %d/%d 出力=%s（調停・続きは完了で起きる）",
                self.chain, self.max_chain, decision.action,
            )  # fmt: skip
            return ""
        # (d) SAFETY の発火の上限の回は主LLM を呼ばない（情-r）
        if self.capped and ip._quiet_at_cap():
            await ip._finish("", memories, "沈黙", gen=self.gen)
            return ""
        return None

    async def _throw_main_llm(self) -> str:
        """(b) 主LLM を投げる。前につなぎは挟まない——待たせたら待ちの知らせが言う（出-aq 段 7）。"""
        ip, agent, decision, ws = self.ip, self.agent, self.decision, self.ws
        memories, workspace_ctx = ws.memories, ws.sent_to_main()
        mood = asyncio.ensure_future(
            ip._judge_companion(self.utterance or "")
        )  # 相手の気分（出-av）
        companion = _companion_ctx(await mood, ip._current_speaker_name())
        # 返事の予算（出-k-ろ）：長さは数字で渡し、`max_tokens` はそこから固定する。
        budget = reply_budget.decide(
            effort=decision.effort,
            researched=ip._researched() or ip._mood_asked(),  # 気分もくわしく話す（出-fn）
            w_count=len(memories),
            origin=ip._req.trigger_kind,
            talking=ip._talking(),
            relayed=None if ip._req.relay is None else ip._req.relay.whole,
        )
        skills_text = await ip._skills_text()
        system = ip._build_system(
            present_ctx="\n".join(p for p in (self.present_ctx, companion) if p),
            workspace_ctx=workspace_ctx,
            iter_ctx=_iter_ctx(
                chain=self.chain,
                max_chain=self.max_chain,
                thinking_round=self.round_,
                capped=self.capped,
                budget=budget,
                missing=ip._missing_tools(),
                tone=ip._tone_note(),
                may_stay_silent=may_stay_silent(
                    kind=ip._req.trigger_kind,
                    round_=self.round_,
                    returned=bool(ws.returned_lookups),
                    source=ip._req.source,
                ),
            ),
            music=await ip._music_now(),
            window=ws.window_blocks,  # 窓の会話の見出しと行（環-ar 段 D）
            skills=skills_text,  # 載せているスキル（環-au）
        )
        said = self.utterance or ip._asked_in_full()
        # 起点が人の発話ならそのまま、情動・機器なら内的な出来事として渡す（空文字は API が受けない）。
        user_msg = agent.backend.make_user_message(ip._user_content(said, memories))
        # **投げて終わる。** 返りは QC を通り、次の反復（出す反復）が実行する。
        ip._dispatch_main_llm(
            messages=[user_msg],
            system=system,
            effort=decision.effort,
            capped=self.capped,
            memories=memories,
            w_id_map=dict(ws.verdict_map),  # 申告の母数は過去の列だけ（出-n 4）
            verdict_view=self.verdict_view,
            # 発話前の検査も、主LLM が見た窓の会話を見る（環-ar 段 D：窓の古い行を踏まえた返事を作り話と読まない）。
            # 検査にもスキルの決まりを渡す（環-au：決まりどおりの返事を、変だと差し戻さない）。
            recent_frame="\n\n".join(p for p in (ws.recent_for_checker(), skills_text) if p),
            max_tokens=budget.max_tokens,
        )
        ip._write_version_later()  # 投げたあとの版は裏で書く（出-bz-ろ）
        logger.info(
            "event-loop 反復 %d/%d 考え=%d回目 出力=主LLM（続きは返りで起きる）",
            self.chain, self.max_chain, self.round_,
        )  # fmt: skip
        return ""
