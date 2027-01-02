"""求め RQ：1つの求めが始まってから閉じるまでの状態（環-e-に・に-5-に）。

`InformationProcessing` は 30 個の可変状態を1つの名前空間へ平らに置いていた。設計の当初案は
**振る舞い**（生成器・動作器・想起）で file を割ることだったが、実測すると 30 個中 14 個が
その境界をまたぐ。**所有を分けるのは振る舞いではなく寿命である**（`モジュール分割設計`
に-2 の結論・Out of the Tar Pit / Statecharts）。

寿命は3つある。

| 寿命 | 中身 | 持ち主 |
|---|---|---|
| 装置 | 起動から終了まで（`_agent`・口・駆動体・キュー） | `InformationProcessing` |
| **求め** | 始まってから閉じるまで | **ここ** |
| 反復 | 1反復（W と、その12桁の対応表） | 引数と返り値で渡す（属性に置かない） |

**`None` にしない。** 求めが無いことは、いまも `request_id is None` が表している。持ち主の
側で `if self._req else` を 40 箇所へ入れれば、寿命を表すどころか読みにくくなる。

**丸ごと作り直すことはしない。** 求めの寿命に見えて、実は求めをまたぐものがある——
`_request_generation` は打ち切りの検出に使う単調増加で、戻せば打ち切りが効かなくなる。
束ごとに、**いまと同じリセット点をそのまま保つ**。
"""

from __future__ import annotations

from ..core.device_place import Where

import time
import uuid
from datetime import datetime

from typing import TYPE_CHECKING, Any
from dataclasses import dataclass, field

if TYPE_CHECKING:
    from .asker_notice import Notice, Relay


@dataclass
class Lookup:
    """1件の調べもの（環-g・段は）。

    以前は「どの動作で」「何という語で」が**6つの入れ物に3通りで**入っていた。
    `_inflight`（数）と `_in_flight_lookups`（列）は名前も意味もほぼ同じで、5箇所で
    別々に動かしていた。1件を1つの器にすれば、**飛行中の数は導出になり**、釣り合いを
    手で守らずに済む。

    `generation` は投げたときの求めの世代。打ち切ったあとに届いた完了を捨てるのに使う。
    """

    index: int
    action: str
    query: str
    generation: int
    result: "str | None" = None
    #: 道具の失敗で終わった（出-o）。結果ではない。文は「道具が使えず失敗した」だけ。
    failed: bool = False
    #: 意図の uuid（出-cc・2026-10-13）。完了はこれで器を引く（語で引くと、前の求めの同じ語の結果が当たった）。
    intent_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    #: 投げた時刻（`time.time()`・出-ds）。LLM に渡す行に「（3 分前に投げた）」と添えるのに使う。
    sent_at: float = field(default_factory=time.time)
    #: ネットの調べものとして頼まれたか（出-eo 第 29 段）。`action` は、記憶の答えで済ませると `recall` に変わる。
    net: bool = False

    @property
    def in_flight(self) -> bool:
        """まだ結果が届いていないか。"""
        return self.result is None


@dataclass
class Request:
    """1つの求めの寿命だけ生きる状態。

    - `iterations`／`iterations_capped`：**決める反復**を数える（環-h ⑤）。主LLM の返りで
      0 へ戻るので、この数は求めの長さを表さない。長さを表すのは考えた回数のほうである
    - 列（`lookups`・`turn_records`）は
      **`default_factory` で求めごとに別の入れ物にする**。既定値を1つにすると、次の求めへ
      前の一言や前のターンの記録が残る
    """

    # この求めの起点として O に書いた記録の id。版はこれを親に持つ。
    # **`None` は「いま生きている求めが無い」を表す。** 器そのものは常に在る。
    request_id: str | None = None
    # 求めそのものの文面。**どの版にも入れる。** 前の版は畳まれて辿れなくなるので、
    # 各版が単独で「何を聞かれたか」を持たないと、求めの文脈が失われる。
    request_text: str = ""
    # いま生きている版の id。次の版がこれを畳む（1本の鎖）。
    live_version_id: str | None = None
    # この反復の手がかり。**いま生きている記録の内容**である。求めの始まりでは来た事実
    # （発話・情動・機器）で、版が書かれたあとはその版の content になる。想起のクエリ・
    # 調停の入力・user メッセージの3つがこれを読む。
    cue: str = ""
    # 人の言葉そのもの（情動・機器で始まった求めでは空）。
    utterance: str = ""
    # 反復の起点。種別＝発話｜情動｜機器｜完了。情動や機器で起きた反復には人の発話が
    # 無いので、起点の内容を手がかり・調停の入力・user メッセージに使う。
    trigger_kind: str = "発話"
    # 求めが始まった時刻（人が言った瞬間）。タイマー・ストップウォッチの起点に使う（知-n）。
    began_at: "datetime | None" = None
    # 言い始めた時刻（`time.time()`・声は録音の始まり）。待ち行列で待った分だけ `began_at` より前になる。人の言葉でなければ 0。
    said_at: float = 0.0
    # 確かめて掛けたタイマーとアラームが鳴った求めと、音楽の知らせの求め（知-n、知-q、知-aa）。配信ゲートを通り抜ける。
    passes_gate: bool = False
    #: 伝わったかを知らせ返す相手（頼んだ人への答え・環-bw）。閉じるときに 1 度だけ知らせる。
    notice: "Notice | None" = None
    # 主LLM が考えて伝える、遅れた答えの宛先（環-bz）。知らせ（`notice`）を外したあとも、求めを閉じるまで残る。
    relay: "Relay | None" = None
    #: 名前だけ呼んだあとの言葉に添える 1 行（中身を作らせない・環-bw）。
    after_call: str = ""
    # **決める反復**（軽量LLM が司る反復）を数える。上限に達した反復は recall を渡さない。
    # 主LLM の返りを受けた時点で 0 へ戻すので、**この数は求めの長さを表さない**（環-h ⑤）。
    # 長さを表すのは考えた回数（`_thinking_round`）のほうである。
    iterations: int = 0
    iterations_capped: bool = False
    # この求めで投げた調べもの（1件＝1つの `Lookup`）。**飛行中も届いた分も同じ列**に並ぶ
    # （`result` が `None` なら飛行中）。主LLM も `action="主LLM"` としてここへ並ぶ（環-h）。
    #
    # 通し番号は求めの中で1から振る。いま調べものを識別しているのは語だけで、同じ語を2回
    # 投げると区別できない。版の content へ「1番：… 2番：…」と列挙し、届いた完了を番号で
    # 対応づけるために振る。求めをまたいだ突き合わせは要らないので、一意な id ではなく
    # 通し番号で足りる。
    lookups: list[Lookup] = field(default_factory=list)
    #: この求めでいちばん新しく組んだ W の記録（調べる前に記憶の答えを探す候補・出-dv）。`workspace.recall` が預け、呼ばれる
    #: たびに入れ替わる（反復の想起・時期を移した引き直し・広げる道具）。調べものは背景のタスクで走り、W を持つ反復から
    #: 引数で渡すには口を 5 つ通すことになるので、求めに預ける。
    recalled: list = field(default_factory=list)
    #: いちばん新しく主LLM に渡した W の、家族の予定の枠の文。発話前の検査に、同じ文を答えの材料として渡す（知-ci）。
    #: 検査の時刻で組み直すと「あと N 分」がずれるので、文のまま預ける。
    schedule_block: str = ""
    # 返事で「使った」と申告された言いたかったこと（記録の id と中身・出-as 段 7）。声に出したら畳む。
    told_unsaid: list = field(default_factory=list)
    #: 調べながら話した途中のひとこと（環-bd 段 1）。あれば、合間に届いた反応にすぐ応じる（段 2）。
    said_on_the_way: list[str] = field(default_factory=list)
    # 調べているあいだに名前無しで言い足されたこと（出-au 段 3）。`(obs_id, 本文)` の並び。W の作業状態の枠で
    # 列挙し、この求めの答えに含める。求めが閉じる・打ち切られると捨てる（O には「添え」で残っている）。
    added: list = field(default_factory=list)
    # この求めで見たもの（「見た」の記録の id → 中身・記-t）。最終版の経緯に載せる。書き直したら id を差し替える。
    seen_texts: dict = field(default_factory=dict)
    # 出口の門に止められた理由（記-t）。最終版の「言えなかった（理由）」に書く。
    block_reason: str = ""
    # 考えかけていた返事（出-au 段 5-1）。言い足されたことで考え直すとき、W の作業状態の枠に載せる。
    draft: str = ""
    # 黙っていたあいだに届いたもの（情-h）。明けた瞬間の求めにだけ載り、W の作業状態の枠で
    # 列挙する（想起の列からは除く）。
    heard_while_silent: list = field(default_factory=list)
    # この求めを起こした発話の声の特徴（知-ae・ローカルの書き起こしの 1.5 秒以上の区切りだけ）。名乗りが話者に
    # 付いたとき、その人の登録の声と今日の声に足す（段 5）。キーボード・情動・機器では None。
    voice: Any = None
    # 求めを起こした入力が声か（`voice`）キーボードか（`keyboard`）。情動・機器では空（出-bg：合図は声だけ）。
    source: str = ""
    # 求めを起こした会話入力が届いた口（端-b 段 1-ろ）。家は空、端末はその端末の名前。返事の行き先と、窓の持ち主に使う。
    device: str = ""
    # 端末の求めの話者（端-b 段 1-ろ-3・b3）。（人物 id、呼び名）で、家族に当たらなければ (None, "")。求めの始めに 1 回だけ引き、
    # 求めが閉じたら None に戻す（閉じたあとの家の言葉を端末の話者のものにしない）。家の求めでは None。家の話者の状態には書かない。
    speaker: "tuple[str | None, str] | None" = None
    # 端末が添えた居場所（`core/device_place.Where`・一言と市区町村のコード・2026-12-13 本人の決定）。求めの始めに入れ、
    # 家の求めでは None。一言は話し手の欄に添え（主LLM・調停の書き手・Jev。調停の記録として DB に残る）、コードは天気の道具に
    # 渡す。緯度経度は持たない。ログには出さない。求めが閉じたら None に戻す。
    place: "Where | None" = None
    # 端末へ、この求めが閉じたと知らせたか（出-es 第 5 段）。閉じたを送る 3 つの道（閉じる所・閉じる所に届かなかった
    # `_hear_again`・打ち切り）は、`_closing_device` でこれを見て立てる。端末は閉じたが届くと返事を待つのをやめ、預かった
    # 頼み（音楽）を渡すので、1 つの求めに 2 度送らない。端末の名前と一緒に、求めの始めに戻す。
    closed_told: bool = False
    # 端末へ、主LLM が残高切れか利用額の上限で使えないと知らせたか（環-z・2026-12-21）。1 つの求めに 1 回だけ返す。求めの始めに戻す。
    credit_told: bool = False
    # 求めを言った人の呼び名（出-ef・2026-12-04）。人の言葉の求めの始めに 1 回だけ引く（調べものや閉じる時に引き直すと、
    # そのあいだに話した別の家族になる）。最終版の「誰に聞かれ」と、記憶の答えの前の文脈の推論に使う。分からなければ空。
    asker: str = ""
    # 求めの途中で言い足した人の呼び名（分からなければ空の名前が入る・出-eo 第 32 段）。cl に頼めるかと、誰の記憶を思い出すかを
    # 決めるのに使う。求めの始めに空にする。
    added_askers: "set[str]" = field(default_factory=set)
    # 求めを起こした会話入力が名前で呼ばれたか（出-cx）。返事の話し終わりから窓を開けるのに使う。情動・機器では偽。
    named: bool = False
    # 求めを起こした会話入力で、入口が黙るのを解いた（出-dz）。調停は意味で読み直さず軽く返す。情動・機器では偽。
    lifted: bool = False
    # 求めを起こした会話入力を、前の求めが開いていたので答えのあとまで待たせた（環-aw 第 1 段 項目 9）。W の作業状態の枠に
    # 載せる文。待たせていなければ空。
    waited: str = ""
    # 求めを起こした会話入力が届いたとき、タイマーかアラームの音が鳴っていたか（項目 9）。
    rang: bool = False
    # 添えた言葉（`added` の位置）のうち、届いたときに音が鳴っていたもの（項目 9）。
    added_rang: set = field(default_factory=set)
    # いまタイマーかアラームの音が鳴っているか。反復の初めにループが書く（項目 9）。鳴り終わったかを W に書くのに使う。
    ringing_now: bool = False
    # この求めが始まったときに開いていた窓の会話の番号（環-ar 段 A）。0 なら窓の外で始まった。返事の行と、話し終わりの
    # 開け直しを、この会話に結ぶのに使う。
    window_session: int = 0
    # 相手が受けたパジュの申し出の文と、受けたときの調べものの数（出-dj）。主LLM が調べものを投げるまで system に添える
    # （差し戻しの書き直しにも載せ、やったあとの反復には載せない・`_build_system`）。
    accepted_offer: str = ""
    # 直前にパジュが答えたことの聞き直し（2026-12-21・本人の決定）。主LLM に 1 行添え、前の答えで調べものを済まさない。
    # 求めの始めに戻す。
    re_asked: bool = False
    #: だれでも知っていて変わらないことに答える回か（知-ch）。調停のたびに書き直すので、調べた結果が届いたあとは偽に戻る。
    from_knowledge: bool = False
    # 「もう一度調べてみてもいい？」に「はい」と答えた求めか（2026-12-25）。`request_text` は元の問いに置き換えてある。
    look_again: bool = False
    #: 端末に「まだ答えていません。答えますか？」と確かめ、「はい」と答えた求めの、元の問い（環-br）。
    owed_text: str = ""
    #: 端末に返せていないこととして覚えた、この求めの行の番号（環-br・`core/device_owed`）。
    owed_id: str = ""
    #: この求めの返事を送ったとき、端末がつながっていたか（環-br）。
    device_got: bool = False
    # 聞き直しの印を立てたときの調べものの数。これより増えたら（調べ直しを投げたら）1 行を外す（見直しの指摘）。
    re_asked_lookups: int = 0
    accepted_offer_lookups: int = 0
    # 窓の外の求めで、調停の Jev が「使う」と選んだスキルの名前（環-au）。求めのあいだだけ載せる（窓の中は窓の会話が持つ）。
    skills: list[str] = field(default_factory=list)
    # 話しかけたときの合図（出-bg）。機械音 A を鳴らしたか（求めに 1 回だけ）。
    cue_rang: bool = False
    # 名前を呼ばれて、決める前に「はいっ」と言ったか（出-fo）。言った回は、決まったあとの効果音を鳴らさない。
    hai: bool = False
    # 決まった動作の合図（返事の合図・作り置きの声）が実際に鳴ったか（出-dc）。黙る音は、これが立っているときだけ鳴らす。
    cue_played: bool = False
    # この反復で取込が受けた返り（`lookups` の index）。W の最上部に「いま道具から返った」として
    # 載せ、調停が**記憶でなくいま届いた返り**として読めるようにする（出-x・2026-09-18）。
    # W を組んだら空にする（次の反復には持ち越さない）。
    just_returned: list[int] = field(default_factory=list)
    # 確認待ちの枠（出-y・`agent.confirm_frame`）。求めを始めるときに写し、W の最上部に載せる。
    confirm_frame: str = ""
    # このターンが作った記録と、その役割（観測 id, 役割）。**一つの並びが二つの用を
    # 賄う**：拡散想起の母集合（共起の関係）へ載せる id と、やりとりの関係の項。
    # 役割は 起点・版・見た・つなぎ・答え・独白（`_note_record`）。つなぎは共起に載せない
    # （中身が無く、育てる価値がない）。中断はこの求めで閉じるが、次の求めの共起には
    # 載る（打ち切った調査と言い直した問いの共起は、たどる価値がある）。
    turn_records: list[tuple[str, str]] = field(default_factory=list)
    # 誰が `see` を出したか（`主LLM`／`調停`）。帰りの判断は出した側に返す（`_decide`）。
    see_by: str = ""
    # この求めで最後に撮った写真の在りか。W に載っているかに依らず主LLM・調停へ渡す
    # （W で探すと、VLM の差し替えが検索に載る前の瞬間に「写真なし」になった・2026-09-13）。
    seen_image_path: str | None = None
    # この求めのあいだに**道具が使えなかった**動作（出-o）。候補（主LLM の道具定義・調停の
    # `extra_actions`）から外す——名前で呼べなければ、同じ道具を叩き直す空回りは構造で
    # 起きない。再試行はしない：失敗の中身（`TypeError` など）は対処できる情報でなく、
    # 代わりのある道具（検索の Brave／Tavily）は道具の側で切り替える。求めが閉じれば戻る。
    failed_actions: set[str] = field(default_factory=set)
    # この求めで回数を使い切った動作（出-dg ろ）。調べものは合わせて 2 回で、使い切ったら主LLM の道具と調停の候補から外す。
    spent_actions: set[str] = field(default_factory=set)
    # この求めを起こした欲求の軸（`seeking` など・情動が起点のときだけ・情-f）。内部状態の
    # 言葉で「発火：SEEKING（探索したい）」と明示するために持つ。会話・機器が起点なら空。
    fired_axis: str = ""
    # いまのやりとりが、その並びのどこから始まったか。**やりとりは並びの一区間**である。
    # 母集合への持ち越しは打ち切りでも消さないが、やりとりは打ち切りで区切る。二つの用は、
    # 区切りの規則が違う。
    exchange_start: int = 0
