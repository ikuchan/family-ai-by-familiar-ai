"""生成器 GEN：反復ごとに、主LLM へ渡す材料を組む（環-e-に）。

ここに置くのは**ループの可変状態を1つも触らない部分**だけである。切り出しを始めた時点で
`InformationProcessing` は 38 個の可変状態を持ち、そのうち 20 個は書き手が3つ以上あった
（2026-09-08 の実測）。振る舞いで割ると同じ状態を複数のファイルが書くことになるので、
**状態を触らないところから出す**（`モジュール分割設計` の環-e-に・Functional core /
Imperative shell）。

その後、求めの寿命を `loop/request.py` へ、W を `loop/workspace.py` へ出したので、
いまは **17 個・書き手3つ以上は 5 個**である（2026-09-10）。

**挙動は変えない。** 中身も名前も動かさず、置き場所だけを移した。名前の頭の `_` は
移す前のままである（改名は別の作業として立てる・環-e の守り）。

生成器の本体（主LLM を呼んで出力を決める部分）はまだ `event_loop.py` にある。
"""

from __future__ import annotations

import contextlib
import logging

logger = logging.getLogger(__name__)


def _present_ctx(agent, *, place: bool = True) -> str:
    """いま誰が居るかを渡す。「誰かが居る」ではなく「誰が居るか」を伝える。

    自発発話は誰に向けたものかで内容が変わるので、名前と確信度を添える。誰も認識できて
    いないときも黙らず、その事実を明示する（空文字だと、宛先が分からないまま話すことに
    なる）。

    **暫定である点**：ここで扱えるのは既知の人物だけで、「顔は見えるが誰か分からない
    未知の人」を表せない。PMM の顔ぶれは InsightFace が埋める identity であり、設計が定める
    在席（在/不在）とは別物である。**未知の顔ぶれの扱いは残課題 #8**（顔ぶれの精緻化）。
    """
    ip = agent.__dict__.get("_info_processing")
    device = ip._device_speaker() if ip is not None else None
    if device is not None:
        # 端末の求め（端-b 段 1-ろ-3・b3）。家の顔ぶれは渡さない（家のそばに居る人は、端末の会話の相手ではない）。
        # 端末が添えた居場所（2026-12-13）も添える。主LLM・調停の書き手・Jev が読み、Jev の文は調停の記録として DB に残る
        # （本人「DBに記録したりJevの判断には必要」）。
        # 入口と宛先の判定（届いた言葉を判定する）は `place=False` で呼ぶ（いまの求めの居場所を、家の声に添えない）。
        got = ip._device_place() if ip is not None and place else None
        where = f'\n(place :note "{got.note}")' if got is not None else ""
        if device[1]:
            return (
                f'(present :speaker "{device[1]}" '
                ':note "家の外かもしれない端末から話している。家のそばに居るとは限らない。名前は端末で選んだもの")'
            ) + where
        return (
            '(present :speaker "unconfirmed" :note "端末から話している。誰かは分からない。'
            '名前で呼ばない（直近のやりとりの名前も当てにしない）。知りたければ聞いてよい")'
        ) + where
    pmm = getattr(agent, "_pmm", None)
    rows: list = []
    if pmm is not None:
        try:
            rows = pmm.presence_status()
        except Exception:  # noqa: BLE001
            rows = []

    if not rows:
        # 顔では誰も特定できていない。次は自己申告（`/speaker`・`[名前]`）を見る。カメラの
        # 無い CUI では話者はここにしか現れず、これを読まないと相手が誰でも「分からない」に
        # 倒れ、口調が丁寧語だけに固定される（実機で観測）。顔で確かめた話者とは由来が違う
        # ので、そのことを添えて渡す（#8 で身元と在席を分けるときにこの区別が要る）。
        declared = ""
        with contextlib.suppress(Exception):
            # 分かっているときだけ（`/speaker` から 60 秒・返事から 60 秒・顔照合／知-t）。
            # 切れていれば名前を出さず「誰かは不明」へ——誰か分からない相手を名前で呼ばない。
            if agent._persons.active_is_explicit and agent.speaker_known():
                declared = agent._persons.active_name
        if declared:
            return (
                f'(present :speaker "{declared}" '
                ':note "顔は確認できていない。名前は自己申告による")'
            )
        # 顔でも自己申告でも分からない。**居るか**は在/不在の層（YOLO）が別に知っている
        # （知-h）。人は居るが誰かは不明、として渡す——「誰も確認できていない」と言うと、
        # 目の前の人に向けて話す判断ができない。
        with contextlib.suppress(Exception):
            sensor = getattr(agent, "_occupancy_sensor", None)
            if sensor is not None and sensor.room_occupied() is True:
                return (
                    '(present :speaker "unconfirmed" :note "誰か居るが、誰かは分からない。'
                    '名前で呼ばない（直近のやりとりの名前も当てにしない）。知りたければ聞いてよい")'
                )
        # 直近に話しかけられているなら、相手は居るが誰かは不明。
        recently_spoken = False
        with contextlib.suppress(Exception):
            recently_spoken = agent._occupancy() > 0.0
        if recently_spoken:
            return (
                '(present :speaker "unconfirmed" :note "直近に話しかけられたが、誰かは分からない。'
                '名前で呼ばない。知りたければ聞いてよい")'
            )
        return '(present :none true :note "誰も確認できていない")'

    def _one(row: dict) -> str:
        conf = row.get("confidence")
        conf_s = f" :confidence {float(conf):.2f}" if conf is not None else ""
        return f'"{row.get("name", "unknown")}"{conf_s}'

    speaker = next((r for r in rows if r.get("is_speaker")), None)
    others = [r for r in rows if not r.get("is_speaker")]
    parts = ["(present"]
    parts.append(f" :speaker {_one(speaker)}" if speaker else ' :speaker "unconfirmed"')
    # 相手が大人かを添える（出-ak）。口調は `ME.md` が決めるが、**どちらの行を当てるか**は
    # ここが分かっていないと決まらない。書いていない人には添えない（決めつけない）。
    if speaker:
        from ..core.tone import is_adult

        with contextlib.suppress(Exception):
            if is_adult(
                str(speaker.get("name") or ""), str(getattr(agent, "_family_md", "") or "")
            ):
                parts.append(' :note "この相手は大人"')
    if others:
        parts.append(" :others " + " ".join(_one(r) for r in others))
    # 名前の分からない顔ぶれしか居ないなら、注記は顔ぶれ表が空のときと同じものが要る
    # （出-ae(1)）。注記はもともと**顔ぶれ表が空**の経路にしか無かったので、名前の無い
    # 顔ぶれを持てるようにしたとたん、表が空でなくなって注記が落ちる（出-ae-は）。
    if all(r.get("person_id") is None for r in rows):
        parts.append(
            ' :note "誰か居るが、誰かは分からない。名前で呼ばない'
            '（直近のやりとりの名前も当てにしない）。知りたければ聞いてよい"'
        )
    return "".join(parts) + ")"


#: 主LLM が黙るときに書く印（出-db 段 F）。`event_loop` がこれだけの文を見つけたら、声にせずに閉じる。
SILENCE_MARK = "（黙る）"
#: 人の声への最初の返事で、黙ってよいと伝える行（実験：テレビと崩れた声 5 件を全部黙らせた・claude-sonnet-5-5）。
SILENCE_NOTE = (
    "[黙ってよい] いま届いた言葉は音声の書き起こしで、テレビや動画の声、家族どうしの話、聞き間違いで崩れた文も届く。"
    "返しようがない（意味が取れない、あなたに向けた言葉とは思えない、返す中身が思いつかない）ときは、"
    f"say を呼ばず「{SILENCE_MARK}」とだけ書く。迷って聞き返すより、黙る方を選ぶ。"
)


def _iter_ctx(
    *,
    chain: int,
    max_chain: int,
    thinking_round: int,
    capped: bool,
    budget=None,
    missing: "list[str] | None" = None,
    tone: str = "",
    may_stay_silent: bool = False,
) -> str:
    """この反復がどこに居るかを、主LLM へ渡す1行に組む。

    材料は数と真偽だけで、**ループの可変状態を1つも読まない**（に-5-は）。

    - `chain`／`max_chain`：**決める反復**の何回目か（環-h ⑤）。主LLM の返りで 0 へ戻るので、
      この数は求めの長さを表さない
    - `thinking_round`：この求めで主LLM を呼ぶのが何回目か。**求めの長さを表すのはこちら**
      である（環-h ⑥-2）。反復のリセットで手がかりが消えたので、回数そのものを渡す
    - `capped`：上限では、黙って手持ちで繕わず「調べきれなかった」と断ってから答えさせる。
      断りが無いと、材料不足のまま答えたことが相手に伝わらない。あわせて**「した」と言える基準**
      を渡す（出-z・実機 2026-09-18 18:31）：上限で答えさせた主LLM が、W に「まだ掛けていない」
      と並ぶ中で「1 分のタイマーかけたよ」と言った。嘘のつもりは無く、文脈から補った。
      「嘘をつかない」は基準を与えないので、道具の返りだけを根拠にさせる
    - `budget`：返事の予算（`reply_budget.ReplyBudget`）。長さは規則の文言でなく**数字で**
      渡す（出-k-ろ）。無ければ行を足さない
    - `may_stay_silent`：人の声への最初の返事。返しようがなければ say を呼ばずに黙ってよいと伝える
      （出-db 段 F・本人の決定ウ）。system 文の固定部分に書くとキャッシュが崩れるので、ここに置く
    """
    text = f"[反復] {chain}/{max_chain}（この件を考えるのは {thinking_round} 回目）"
    if budget is not None:
        # 口調（出-ak）。**`ME.md` の行をそのまま**足す——機械は写しを持たない。
        # 字数だけの行に付けるのは、`[返事]` が「いまのこの返事」についての指示だからで、
        # 規則の側（`personality-from-me`）に書いても効かなかった（実測 0/12）。
        text = budget.line() + (f"（{tone}）" if tone else "") + "\n" + text
    if missing:
        # いま使えない道具（出-al）。**繋がっていない道具は候補から黙って消える**ので、
        # 無いという事実がどこにも残らず、「調べたけど出てこない」を繰り返していた。
        # 1 行置くだけで伝わる（実機の場面で 8 回中 0 回 → 8 回・2026-09-22）。言い聞かせる
        # 文は足さない——足しても 8 回のままだった。
        text = "[いま使えない] " + "・".join(missing) + "\n" + text
    if may_stay_silent:
        text += "\n" + SILENCE_NOTE
    if capped:
        text += (
            "（これ以上は調べられない。調べきりたかったが上限に達したことを述べ、"
            "そのうえで現時点で分かることを返す。「した」と言えるのは、道具の返りにそう書いてあるときだけ。"
            "返りに無いことは、していない。できていないなら、できていないと言う）"
        )
    return text


def _pi_ctx(req, *, record: bool = True) -> str:
    """mood/drive を PI として渡す（情-f）。気分は数字と家のふだんの幅、欲求は言葉（`core/inner_state`）。

    ふだんの幅は REST が晩に測り直して `agent_state` に置いたもの（記-al 決定 128〜130、133）。欲求の境目は
    `InnerStateConfig`（層 3 の設定値・DB > 既定）。数値は計測ログにも書く（ふだんの幅の材料）。DB 失敗は空で degrade。
    調停へ渡すとき（決定 164）は `record=False`：同じ反復の気分を二重に書くと、ふだんの幅の材料が偏る。
    """
    try:
        from ..config import InnerStateConfig
        from ..core import inner_state, measure
        from ..drive_register import load_current_drives
        from ..mood_register import load_current_mood, load_current_usual_range

        mood = load_current_mood()
        drives = load_current_drives()
        usual = load_current_usual_range()
        cfg = InnerStateConfig()
        p70 = inner_state.DriveP70(
            seeking=cfg.drive_p70_seeking,
            rest=cfg.drive_p70_rest,
            bond=cfg.drive_p70_bond,
            safety=cfg.drive_p70_safety,
            esteem=cfg.drive_p70_esteem,
        )
        fired = getattr(req, "fired_axis", "") or ""
        # 数値は計測ログにも（REST が気分のふだんの幅を測り直す材料・欲求の p70 を合わせ直す材料・記-i）。
        if record and mood is not None:
            measure.record(
                "気分",
                P=f"{mood.p:.2f}",
                Pn=f"{mood.pn:.2f}",
                A=f"{mood.a:.2f}",
                Dom=f"{mood.dom:.2f}",
            )
        if record:
            measure.record(
                "欲求",
                SEEKING=f"{drives.seeking:.2f}",
                REST=f"{drives.rest:.2f}",
                BOND=f"{drives.bond:.2f}",
                SAFETY=f"{drives.safety:.2f}",
                ESTEEM=f"{drives.esteem:.2f}",
                発火=fired or "-",
            )
        return inner_state.pi_line(mood, drives, fired=fired, usual=usual, p70=p70)
    except Exception as e:  # noqa: BLE001
        logger.debug("PI ctx unavailable: %s", e)
        return ""


#: 相手の気分の見立て（`jev_judges.COMPANION_MOODS`）を、主LLM へ渡す言葉にする（出-av）。数字は渡さない。
#: `absent`（分からない・Jev が使えない）は無い——何も置かない。
_COMPANION_WORDS = {
    "engaged": "乗り気で話している",
    "happy": "うれしそう・楽しそう",
    "tired": "疲れていそう",
    "frustrated": "苛立っているか、困っていそう",
}


def _companion_ctx(mood: str, who: str) -> str:
    """`[相手の様子]` の一行（出-av・本人の決定ア）。返事の調子を相手に合わせるために、顔ぶれの隣へ置く。

    話者が分かればその名前で、分からなければ「相手」と書く。見立てが分からなければ空。
    """
    words = _COMPANION_WORDS.get(mood)
    if not words:
        return ""
    return f"[相手の様子] {who or '相手'}は{words}"
