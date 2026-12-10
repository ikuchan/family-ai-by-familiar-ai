"""会話の窓が、設計文書の約束を守るか（出-eo・`設計方針_守るべき振る舞いの検証` §4）。

law は設計文書の文だけから起こし、文書どおりに動く小さな模型を作って、生成した操作の列を本物（`WakeWindow`）と模型の
両方に流して比べる。起こした文は次のとおり。

- 窓は 10 秒。名前や入力で開き、窓の中の入力で 10 秒へ延ばす（`設計方針_判定の段` §2.1）。預けた時刻から 10 秒ちょうどは
  外（`設計方針_話していいかの決まり`）。
- 延ばすのは開いているときだけ。切れた後の返事で開け直さない（`設計方針_話していいかの決まり`・出-bj）。
- 閉じた窓を開けるたびに新しい窓の会話になる。返事の話し終わりに開け直すときは、同じ会話の続きとして番号を変えない
  （同・環-ar 段 A）。
- 開いている窓の持ち主は変わらず、ほかの口は開け直しも延ばしもできない（課題9 §7.4・端-b 段 1-ろ）。持ち主は、持ち主が
  窓を開けた時刻より前に話し始めた言葉には居なかったものとして見る（課題9 端-b）。
- 名前や入力で開けるときは、そこから 10 秒（縮めない）。閉じる時刻が 10 秒より先に置かれた窓（状態図が保っているとき）を
  縮めない。**状態図が保つ道そのもの（`PajuState._hold_window`）はここでは通さず**、閉じる時刻を先に置いた窓を前提として
  作るだけである。保つ道の law の試験は、まだ無い（`設計方針_守るべき振る舞いの検証` §4.6）。
- 持ち主の変わる開け直しは、話し終わりの開け直しでも新しい会話にする。**文書に無く、コードの注釈から起こした仮の law**
  （`設計方針_守るべき振る舞いの検証` §4.6）。
"""

from __future__ import annotations

from dataclasses import dataclass

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from familiar_agent.core.wake_window import WakeWindow

LAWFUL = settings(
    max_examples=300,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)
#: 文書の窓の長さ（秒）。実装の定数は読まない（文書から起こす）。
SPAN = 10.0
#: 閉じる時刻を先に置いた窓の長さ（秒）。状態図が保つときの上限（`paju_state.HOLD_CAP_SEC`）と同じ値を置くが、保つ道は通さない。
HOLD = 600.0
OWNERS = ["", "端末A"]  # 家は空、端末はその名前

#: 操作：種類、前の操作からの経過（秒）、口、話し終わりの開け直しか。経過は 10 秒ちょうども選ぶ（境目）。
OPS = st.lists(
    st.tuples(
        st.sampled_from(["open", "extend", "close", "hold"]),
        # 先に置いた窓が切れたあとの開け直しも作るため、HOLD を超える経過も選ぶ（見直しの指摘）
        st.one_of(st.sampled_from([0.0, SPAN, 9.5, 10.5, HOLD, HOLD + 1]), st.floats(0.0, 25.0)),
        st.sampled_from(OWNERS),
        st.booleans(),
    ),
    max_size=12,
)


@dataclass
class Model:
    """文書どおりの窓。閉じる時刻、会話の番号、持ち主だけを持つ。"""

    closes: float = 0.0
    talk: int = 0
    owner: str = ""
    since: float = 0.0  # 持ち主が窓を開けた時刻

    def opened(self, now: float) -> bool:
        return now < self.closes  # 10 秒ちょうどは外

    def open(self, now: float, owner: str, resume: bool) -> None:
        if self.opened(now):
            if owner != self.owner:
                return  # ほかの口は開け直せない
        else:
            if not (resume and self.talk and owner == self.owner):
                self.talk += 1  # 閉じた窓を開けると新しい会話
            self.owner = owner
            self.since = now
        self.closes = max(self.closes, now + SPAN)  # 縮めない

    def extend(self, now: float, owner: str) -> None:
        if self.opened(now):  # 延ばすのは開いているときだけ
            self.open(now, owner, False)


@LAWFUL
@given(ops=OPS)
def test_the_window_keeps_its_laws(ops) -> None:
    real, model, now = WakeWindow(), Model(), 1000.0
    for kind, dt, owner, resume in ops:
        now += dt
        if kind == "open":
            real.open(now, resume=resume, owner=owner)
            model.open(now, owner, resume)
        elif kind == "extend":
            real.extend(now, owner=owner)
            model.extend(now, owner)
        elif kind == "hold":
            # 閉じる時刻を先に置いた窓を作る（前提。保つ道そのものは通さない）。開いている窓にだけ置く
            if model.opened(now):
                real.until = now + HOLD
                model.closes = now + HOLD
        else:
            real.close()
            model.closes = 0.0
        for at in (now, now + SPAN - 0.001, now + SPAN):
            assert real.is_open(at) == model.opened(at), (kind, at - now)
        assert real.session == model.talk
        if model.opened(now):
            assert real.owner == model.owner
            assert real.owner_at(now) == model.owner
            # 持ち主が開けた時刻より前に話し始めた言葉には、持ち主は居ない（課題9 端-b・見直しの指摘）
            if model.since > 0:
                assert real.owner_at(model.since - 0.001) is None
                # 開けた時刻からいままでは、持ち主の窓（延ばしても開けた時刻は動かない・見直しの指摘）
                for at in (model.since, (model.since + now) / 2):
                    assert real.owner_at(at) == model.owner
        else:
            assert real.owner_at(now) is None  # 閉じた窓は誰のものでもない
