"""Configuration management."""

from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from ._i18n import _t

# テストは印を立てて本物の `.env` を読まない（環-aj・`tests/conftest.py`）。アプリは起動時に `bootstrap` も読み直す。
if not os.environ.get("FAMILIAR_SKIP_DOTENV"):
    load_dotenv()


def _resolve_setting(field: str, default: float) -> float:
    """層 3 の設定値：**DB（内省の調整）> 既定**。`.env` は読まない（4 層の外形・2026-09-14）。

    同名の環境変数があれば WARNING を 1 行出して使わない（黙って無視しない）。
    `config_overrides` は `db` を使い、`db` は `config` を読むので、import は関数の中で行う。
    """
    env_name = field.replace("Config.", "_").replace(".", "_").upper()
    if os.environ.get(env_name) is not None:
        logging.getLogger(__name__).warning(
            "設定値 %s は .env を読まない（DB > 既定）。環境変数 %s は使われない", field, env_name
        )
    try:
        from .config_overrides import load_overrides

        value = load_overrides().get(field)
        return default if value is None else float(value)
    except Exception:  # noqa: BLE001
        return default


MAIN_LLM_CACHE_FIELD = "AgentConfig.main_llm_cache"
MAIN_LLM_CACHE_DEFAULT = 1.0


def main_llm_cache_on() -> bool:
    """主LLM の反復でプロンプトキャッシュを使うか（出-bs 段 2）。呼ぶたびに読む——層 3 が切り替えたら次の反復から効く。"""
    return _resolve_setting(MAIN_LLM_CACHE_FIELD, MAIN_LLM_CACHE_DEFAULT) >= 0.5


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except ValueError:
        return default


def _opt_float_env(name: str) -> "float | None":
    """値があれば float、無い・読めなければ None（未設定なら効かない設定に使う）。"""
    raw = os.environ.get(name, "").strip()
    try:
        return float(raw) if raw else None
    except ValueError:
        return None


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


def _env_value(*names: str, default: str = "") -> str:
    """Return the first present env var, preserving explicit empty strings."""
    for name in names:
        value = os.environ.get(name)
        if value is not None:
            return value
    return default


def _optional_int_env(*names: str) -> int | None:
    value = _env_value(*names, default="")
    if not value:
        return None
    return int(value)


def _word_groups_env(name: str) -> "tuple[tuple[str, tuple[str, ...]], ...]":
    """env の 1 行を語の組へ（`core.stt_rules.parse_word_groups`）。無ければ空。"""
    from .core.stt_rules import parse_word_groups

    return parse_word_groups(os.environ.get(name, ""))


def _bool_env(*names: str, default: bool = False) -> bool:
    value = _env_value(*names, default="")
    if not value:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class CameraConfig:
    host: str = field(
        default_factory=lambda: _env_value("CAMERA_HOST", "TAPO_CAMERA_HOST", default="")
    )
    username: str = field(
        default_factory=lambda: _env_value("CAMERA_USERNAME", "TAPO_USERNAME", default="admin")
    )
    password: str = field(
        default_factory=lambda: _env_value("CAMERA_PASSWORD", "TAPO_PASSWORD", default="")
    )
    # 撮った画像（`~/.familiar_ai/captures`）を残す日数（環-bc・2026-11-21・本人の決定）。在席の見回りが 3 秒おきに書き、
    # 消す仕組みが無かったので、約 108 万枚、125 GB 溜まった。いまは見回りの画像は `patrol.jpg` 1 つに書き直すので、
    # 時刻つきで残るのは見る道具（`look`・`see`）の画像だけ。消すのは撮って 7 日より古い画像だけ。
    capture_keep_days: float = 7.0
    # 古い画像を消す間隔（秒・仮・2026-11-21）。撮る仕事の裏で、1 時間に 1 回だけ消す。
    capture_prune_interval_sec: float = 3600.0
    port: int = field(
        default_factory=lambda: int(
            _env_value("CAMERA_ONVIF_PORT", "TAPO_ONVIF_PORT", default="2020")
        )
    )
    preview: bool = field(
        default_factory=lambda: os.environ.get("CAMERA_PREVIEW", "false").lower() == "true"
    )
    ptz_host_override: str = field(
        default_factory=lambda: _env_value("CAMERA_PTZ_HOST", default="")
    )
    ptz_username_override: str = field(
        default_factory=lambda: _env_value("CAMERA_PTZ_USERNAME", default="")
    )
    ptz_password_override: str = field(
        default_factory=lambda: _env_value("CAMERA_PTZ_PASSWORD", default="")
    )
    ptz_port_override: int | None = field(
        default_factory=lambda: _optional_int_env("CAMERA_PTZ_PORT")
    )
    # 定点（見回り・在席マップ・norm が共有する向き）。`名前:pan,tilt;…` の一行。
    # 値は ONVIF の正規化座標 [-1,1] で角度ではない。カメラのプリセットと合わせて使う。
    poses: str = field(default_factory=lambda: _env_value("CAMERA_POSES", default=""))
    # 同じ定点とみなす距離。pan 換算の角度で測るので 0.02 ＝ 3.4°（`poses.py`）。厳密一致を
    # 求めると絶対移動の誤差で毎回「移動中」になり定点ごとの「普通」が育たないが、実測の
    # 誤差は 1e-6 未満なので、この値でも到着は取りこぼさない。
    pose_tolerance: float = field(default_factory=lambda: _float_env("CAMERA_POSE_TOLERANCE", 0.02))
    # 「右向いて」「左向いて」で横に回る角度（度・仮・知-m・2027-01-02 本人「決まった角度だけ右へ回る」）。
    turn_degrees: float = 45.0
    # ふだん向いている定点と、そこを離れてから黙って戻るまでの秒数（知-m・2027-01-02 本人「基本は正面を見ていて…5分でもとに
    # 戻してほしい」）。秒数は、最後に首を動かした時から数える。その名前の定点が無ければ戻さない。
    home_pose: str = "正面"
    home_return_sec: float = 300.0
    # 在席を確かめる間隔。30 → 3 秒（知-ai・2026-10-05・本人の決定・仮）：居なくなったことに早く気づく。
    # 動体イベントでも起きる（下の間引きつき）。
    occupancy_interval_sec: float = field(
        default_factory=lambda: _float_env("CAMERA_OCCUPANCY_INTERVAL", 3.0)
    )
    # 動体イベントで起こされたときの下限間隔。動いているあいだイベントは毎秒何件も飛ぶので、
    # 素直に従うと 0.15 秒ごとに撮って YOLO を回すことになる（実機で観測）。動き始めの1件は
    # 待たせず、続けて飛んでくるぶんだけ間引く。
    occupancy_min_gap_sec: float = field(
        default_factory=lambda: _float_env("CAMERA_OCCUPANCY_MIN_GAP", 3.0)
    )
    # 滞留窓（`課題5` §I の在席 timeout）。静止している人は毎回検出されないので、
    # この時間の内側は居るものとして扱う。180 → 60（知-x・2026-09-19）：1 フレームの誤検出が
    # 窓をまるごと延ばし、無人でも「居る」が 3 分続いて声が出た。見落とし側の余裕を削り、
    # 誤検出の延びを最大 60 秒に。60 → 30（知-ai・2026-10-05・本人の決定・仮）：確かめる間隔を 3 秒にしたので、
    # 見落としを埋める余裕は 10 回ぶんある。誰がいるかは顔ぶれの持ち時間が別に持つ。
    # 30 → 10（知-bg・2026-10-19・本人の決定）：居るかどうかをいまに近づける。名前で起こす判定は在席を見なくなった（ア）。
    occupancy_dwell_sec: float = field(
        default_factory=lambda: _float_env("CAMERA_OCCUPANCY_DWELL", 10.0)
    )
    # 静止物を人と数えない（知-v・2026-09-18）：人の枠が前回と重なり `static_iou` 以上のまま
    # `static_sec` 動かなければ物とみなす（出入口の暗い塊を 7 分間「1 人」と読んだ）。〔仮〕
    occupancy_static_sec: float = field(
        default_factory=lambda: _float_env("OCCUPANCY_STATIC_SEC", 300.0)
    )
    occupancy_static_iou: float = field(
        default_factory=lambda: _float_env("OCCUPANCY_STATIC_IOU", 0.9)
    )
    # 枠が抜けても積算を持ち越す時間（知-v-ろ・2026-10-06）。実機 2026-10-06 の夜、レンズ前の物の
    # 読みは 2 枚に 1 枚ほど抜け、抜けは 97.9% が 30 秒以内・最長 80 秒だった。それを越える 90 秒。〔仮〕
    occupancy_static_grace_sec: float = field(
        default_factory=lambda: _float_env("OCCUPANCY_STATIC_GRACE_SEC", 90.0)
    )
    # 前の見えと見比べる（知-i 段 2・`設計詳細_活性_O書込_知覚在席` §4・下の 3 つの値は 2026-12-08 本人の決定）。
    # 前の見えからの距離がこれ以上なら見比べに回す（足切り。枠 0 個の見えの移動平均からの隔たりは 99% で 0.005〜0.385）。
    view_change_threshold: float = 0.15
    # 移動平均からの隔たりがこれ以下なら「落ち着いた見え」とする（枠 0 個の中央は 0.001〜0.013）。
    view_change_settled: float = 0.02
    # 同じ定点を見比べ直すまで空ける秒（明るさだけの違いで繰り返し呼ばない）。
    view_change_cooldown_sec: float = 6 * 3600.0

    def stream_url(self, stream: str = "stream1") -> str | int:
        """Build the RTSP or USB source URL — the single authoritative place.

        - host is a digit string or int → USB index (returns int)
        - host is empty → USB index 0
        - host contains '://' → pass through as-is
        - otherwise → rtsp://[user:pass@]host:554/{stream}
        """
        if isinstance(self.host, int) or (isinstance(self.host, str) and self.host.isdigit()):
            return int(self.host)
        if not self.host:
            return 0
        if "://" in self.host:
            return self.host
        auth = f"{self.username}:{self.password}@" if self.username and self.password else ""
        return f"rtsp://{auth}{self.host}:554/{stream}"

    def is_rtsp(self) -> bool:
        """True when the camera is an RTSP source (not USB/index)."""
        return bool(self.host) and not (isinstance(self.host, str) and self.host.isdigit())

    @property
    def ptz_host(self) -> str:
        return self.ptz_host_override or self.host

    @property
    def ptz_username(self) -> str:
        return self.ptz_username_override or self.username

    @property
    def ptz_password(self) -> str:
        return self.ptz_password_override or self.password

    @property
    def ptz_port(self) -> int:
        return self.ptz_port_override if self.ptz_port_override is not None else self.port


@dataclass
class TTSConfig:
    elevenlabs_api_key: str = field(
        default_factory=lambda: os.environ.get("ELEVENLABS_API_KEY", "")
    )
    # 声の鳴り終わりを待つ上限の余裕（秒）。上限は声の長さ＋これ。越えたら再生を止めて先へ進む（知-ak-ろ・
    # 2026-10-07 実機で鳴り終わりの待ちが戻らず固まった）。〔仮・本人〕
    play_margin_sec: float = field(default_factory=lambda: _float_env("TTS_PLAY_MARGIN_SEC", 5.0))
    # 合成モデル。既定は flash（73 字で 0.7 秒・2026-09-16 実測）。`eleven_v3` は表情豊かで
    # 角括弧タグを解するが 5.4 秒待たせる。必要なら `.env` で v3 へ戻す。
    elevenlabs_model: str = field(
        default_factory=lambda: os.environ.get("ELEVENLABS_MODEL", "eleven_flash_v2_5")
    )
    # じっくり読む声（環-u・2026-09-21）。主LLM が話し、外へ問い合わせた返りから起きた反復の
    # ときだけ使う。漢字を読めるのでひらがな化を通さないが、合成に 3.4 秒かかる。
    careful_model: str = field(
        default_factory=lambda: os.environ.get("ELEVENLABS_CAREFUL_MODEL", "eleven_v3")
    )
    # 読み上げの速さ（環-u・2026-09-21）。既定の 1.0 は速すぎた（本人が 0.9／0.8／0.7 を聴いて
    # 0.9 を選んだ）。ElevenLabs の `voice_settings.speed` は 0.7〜1.2。
    speed: float = field(default_factory=lambda: _float_env("TTS_SPEED", 0.9))
    voice_id: str = field(
        default_factory=lambda: os.environ.get("ELEVENLABS_VOICE_ID", "cgSgspJ2msm6clMCkdW9")
    )
    go2rtc_url: str = field(
        default_factory=lambda: os.environ.get("GO2RTC_URL", "http://localhost:1984")
    )
    go2rtc_stream: str = field(default_factory=lambda: os.environ.get("GO2RTC_STREAM", "tapo_cam"))
    # Audio output routing: "local" = PC speaker only, "remote" = camera speaker only,
    # "both" = camera speaker + PC speaker simultaneously, "silent" = 出力しない（実機テスト用）。
    output: str = field(default_factory=lambda: os.environ.get("TTS_OUTPUT", "local"))
    # 合成をどこでやるか。`gemini`＝Gemini TTS（外部 API・既定）／`sbv2`＝Style-Bert-VITS2
    # （ローカル）／`elevenlabs`＝外部 API。実機で詰まった 5 文を 12 とおりに読ませて選んだ
    # （環-v・`根拠台帳` §45）。**戻せるようにしてある**（`.env` の `TTS_ENGINE`）。
    engine: str = field(default_factory=lambda: os.environ.get("TTS_ENGINE", "gemini"))
    # 主が話せなかったときの控え（環-v）。起動時からは置かず、主が回数切れで断られたときに起こす（環-by・本人の決定
    # 2027-01-02）。起動時から置くと、使わないまま RAM 2.2 GB と GPU 1.4 GB を使い、メモリの圧で本体ごと止められた
    # （2026-11-10 22:19）。空にすると控えを置かない。断られたときに起こす道は Gemini にしか無いので、既定で置くのは
    # 主が Gemini のときだけ。
    fallback_engine: str = field(
        default_factory=lambda: os.environ.get(
            "TTS_FALLBACK", "sbv2" if os.environ.get("TTS_ENGINE", "gemini") == "gemini" else ""
        )
    )
    # Gemini TTS（環-v・2026-09-24）。`gemini-3.8-flash-lite-tts` × `Charon` は、実機で
    # 詰まった 5 文を漢字のまま 5/5 で読み、感情も 3 つとも聞き分けられた。同じモデルでも
    # 声で変わる（`Puck` は感情が △△△ だった）ので、声もここで持つ。
    # 既定の声は日本語専用の `ja-jp-commercial-3`（出-cs・2026-10-17・本人の聞き比べで 1 位・`根拠台帳` §45）。
    # 10/12 に選んだ Laomedeia は、10/17 に聞き直して「男の子の声」とされた。`.env` の `GEMINI_TTS_VOICE` で替えられ
    # （2 位は `ja-jp-csagent-8`。Laomedeia・Puck も残してある）、作り置きの声も `sounds/voices/<声>/` から一緒に切り替わる。
    gemini_model: str = field(
        default_factory=lambda: os.environ.get("GEMINI_TTS_MODEL", "gemini-3.8-flash-lite-tts")
    )
    gemini_voice: str = field(
        default_factory=lambda: os.environ.get("GEMINI_TTS_VOICE", "ja-jp-commercial-3")
    )
    # 鍵は `GEMINI_TTS_API_KEY`、無ければ `UTILITY_API_KEY`。軽量LLM は 2026-11-14 から Anthropic の鍵を使うので、
    # `UTILITY_API_KEY` はいまこの声の合成のためだけに読まれる。
    gemini_api_key: str = field(
        default_factory=lambda: (
            os.environ.get("GEMINI_TTS_API_KEY", "") or os.environ.get("UTILITY_API_KEY", "")
        )
    )
    # SBV2 は別プロセスの HTTP サーバーとして動かす。本体は Python 3.11・torch 2.10 だが
    # SBV2 は Python 3.12・torch 2.5・numpy 1.26.4 固定で、同じプロセスには載らない。
    sbv2_url: str = field(
        default_factory=lambda: os.environ.get("SBV2_URL", "http://127.0.0.1:5001")
    )
    sbv2_model: str = field(default_factory=lambda: os.environ.get("SBV2_MODEL", "jvnv-M2-jp"))
    # style は当面固定。PAD→(style, style_weight) の写像は次段（台帳 §9 が「別途設計」）。
    sbv2_style: str = field(default_factory=lambda: os.environ.get("SBV2_STYLE", "Neutral"))
    sbv2_weight: float = field(default_factory=lambda: _float_env("SBV2_WEIGHT", 1.0))
    sbv2_python: str = field(
        default_factory=lambda: os.environ.get("SBV2_PYTHON", "~/tts_eval/sbv2_env/bin/python")
    )
    sbv2_model_dir: str = field(
        default_factory=lambda: os.environ.get("SBV2_MODEL_DIR", "~/tts_eval/sbv2_models")
    )


@dataclass(frozen=True)
class TurnEmotionConfig:
    """やり取りの感情の見立ての重さ（情-t・2026-12-20・`設計方針_感情の見立て`）。

    値は家族の発話 53 件で試した仮の値で、本人が「このままで」とした（家で気分の振れを見て直す）。
    """

    #: いまの文の読み（Jev が快と不快を答える）が平静からどれだけベースを動かすか（決定 (8)）。
    text: float = 0.5
    #: その人の記憶の平均から遠いとき（期待との差）の効き（決定 (2)）。
    dist: float = 0.3
    #: Seeking の効き（質問された、新しいことを知った・決定 (5)）。
    seek: float = 0.3
    #: Seeking が「高い」と「低い」の境。平静で 2.5 分溜まった高さ（平静の間隔を 5 分から 2 時間に延ばしたときに
    #: 0.5 から合わせた・記-al 決定 166・仮）。間隔（`DriveConfig.bias_seeking`）を変えたら、ここも合わせる。
    seek_line: float = 1 / 48
    #: Safety の高さをこの乗数で読む。平静の間隔を 20 分から 2 時間に延ばして、家族が話しかけたときの高さの平均が
    #: 0.31 から 0.55 に上がるぶんを戻す（0 と 1 は動かない・記-al 決定 163・仮）。間隔を変えたら、ここも合わせる。
    safety_power: float = 2.0
    #: Rest の効き（一定を超えて家族から話しかけられた・決定 (6)）と、その一定。
    rest: float = 0.4
    rest_gate: float = 0.5
    #: Bond の効き（会話をした・決定 (7)）。
    bond: float = 0.3
    #: Bond の効きの S 字（ロジスティック関数）の中心と傾き（決定 (7)・2026-12-21 本人「堺ではなくでロジスティクス写像的な動きに
    #: してほしい」）。中心で半分、低いうちはほとんど足さない。値は仮。
    bond_center: float = 0.5
    bond_steep: float = 10.0
    #: その人の記憶の量の目安。この件数で効きが半分になる（決定 (3)）。
    person_n0: float = 300.0
    #: 自尊の倍率は `esteem_gain_at_zero − 自尊`（自尊 0 で 1.5 倍、1 で 0.5 倍・決定 (9)）。
    esteem_gain_at_zero: float = 1.5


@dataclass(frozen=True)
class RecallWeights:
    """想起の5軸重み1組。`w_r` は関連ゲートの指数、残りは加算部 M の加重平均係数。"""

    w_r: float
    w_t: float
    w_e: float
    w_g: float
    w_p: float


# trigger 別の重みプロファイル（`課題5_パラメータ仮案` §280・値は仮値で実挙動で調整）。
# 順は (w_r, w_t, w_e, w_g, w_p)。env 名の接尾辞は下の対応表による。
#
# 手がかりの性質が trigger ごとに違うので、同じ選び方はできない。発話は人の問いという
# 信頼できる手がかりがあるので関連を厳しく要求し、誰に向けた話かが効くので w_p を上げる。
# 機器は主題が「誰が入ってきたか」なので w_p が最も高い。情動は**手がかりが中身を持たない**
# ため、関連を厳しくすると何も浮かばない（だから w_r を下げる）。完了は手がかりが結果本文で
# 関連が信頼できるので厳しくし、調べた結果の選別に気分を効かせる理由がないので w_e を下げる。
_TRIGGER_WEIGHT_DEFAULTS: dict[str, tuple[float, float, float, float, float]] = {
    "発話": (1.5, 1.0, 0.8, 1.5, 1.5),
    "機器": (1.2, 1.2, 0.8, 1.5, 2.0),
    "情動": (0.5, 1.5, 1.5, 1.5, 1.0),
    "完了": (1.5, 1.5, 0.5, 1.5, 1.0),
}
# env 名に日本語を使わないための対応。例：情動の w_r は `RECALL_W_R_AFFECT`。
_TRIGGER_ENV_SUFFIX: dict[str, str] = {
    "発話": "UTTERANCE",
    "機器": "DEVICE",
    "情動": "AFFECT",
    "完了": "COMPLETION",
}


@dataclass
class MemoryConfig:
    db_path: str = field(
        default_factory=lambda: os.environ.get(
            "MEMORY_DB_PATH",
            str(Path.home() / ".claude" / "memories"),
        )
    )
    # 拡散想起（[D-WR拡散想起]・(A)共起＋(B)エンティティ）。既定 on（DIFFUSE_RECALL=0 で無効化）。
    diffuse_recall: bool = field(default_factory=lambda: _bool_env("DIFFUSE_RECALL", default=True))
    diffuse_max_add: int = field(default_factory=lambda: _int_env("DIFFUSE_MAX_ADD", 4))
    diffuse_max_depth: int = field(default_factory=lambda: _int_env("DIFFUSE_MAX_DEPTH", 2))
    # 関連想起の 2 つの並び（遠い順・思い出していない順）のうち、遠い順から取る割合
    # （記-a-ろ-い・2026-09-14）。0.5 なら 4 枠を 2／2。層 3 の設定値（DB > 既定）。
    diffuse_far_share: float = field(
        default_factory=lambda: _resolve_setting("MemoryConfig.diffuse_far_share", 0.5)
    )

    # 想起スコアのつまみ。既定値は課題5 v0.24（D 節＝合成／F 節＝新しさ）に一致させる。
    # 観測の半減期 HL（日）。**層 3 の設定値**（DB > 既定・`.env` を読まない・記-a-ろ-い）。
    # 10 日は「昨日のことは必ず思い出す・10 日前はあまり思い出さない」（`出来事を畳む` v0.1）。
    # 2026-09-14 まで 3 日。
    recall_half_life_days: float = field(
        default_factory=lambda: _resolve_setting("MemoryConfig.recall_half_life_days", 10.0)
    )
    # 層 1 の定常値 I*（bit）。使われる情報量 I がこれを超えた晩、参照されなかった核の根づきを
    # Δ=⌈log2(I/I*)⌉ 減らす（`出来事を畳む` §4・記-a-ろ-ろ）。**層 3 の設定値**（DB > 既定）。
    # 2^17 ≈ 150 kbit〔仮〕。
    info_target_bits: float = field(
        default_factory=lambda: _resolve_setting("MemoryConfig.info_target_bits", 131072.0)
    )
    # ②核の固め（`出来事を畳む` §3c・記-a-ろ-に）。**層 3 の設定値**（DB > 既定）。本番の核の
    # 総当たりコサインは二山（p50 0.09・p90 0.69）で、0.5 が谷・0.98 以上は同文（2026-09-15 実測）。
    core_same_cos: float = field(
        default_factory=lambda: _resolve_setting("MemoryConfig.core_same_cos", 0.98)
    )
    core_bundle_cos: float = field(
        default_factory=lambda: _resolve_setting("MemoryConfig.core_bundle_cos", 0.5)
    )
    core_bundle_min: float = field(
        default_factory=lambda: _resolve_setting("MemoryConfig.core_bundle_min", 3.0)
    )
    core_bundles_per_night: float = field(
        default_factory=lambda: _resolve_setting("MemoryConfig.core_bundles_per_night", 6.0)
    )
    recall_time_floor: float = field(  # t_floor
        default_factory=lambda: _float_env("RECALL_TIME_FLOOR", 0.001)
    )
    # W 載せ上限 K。min_score を超えた候補の上位・最大 K 件を W へ載せる（pinned は別枠）。
    # **フルLLM へ渡す記憶数＝トークン量に直結**する。既定 7 は人間の作業記憶に倣った値で、
    # 範囲 3〜20・K ≤ N（`課題5_パラメータ仮案` §92・確定）。枠が少ないと、自己モデル文など
    # が混じったとき本命が押し出される（3 件で実機観測・根拠台帳 §14）。
    # 候補をいくつ集めるかは下の `recall_primary_n`（N）が別に決める。
    recall_k: int = field(default_factory=lambda: _int_env("RECALL_K", 7))
    # 最終版どうしの継起の候補の幅（秒・記-t 段 2・2026-10-14 本人の決定・5 分〔仮〕）。いま閉じた求めの開始時刻から
    # さかのぼってこの幅のうちに閉じた最終版だけを、続き先の候補にする。`.env` を読まない。
    succession_window_sec: int = 300
    # 記憶の答えの「いまから出来事まで」（Jev が選ぶ・`jev_judges.REMAIN_CRITERIA`）→ その下限（時間・仮〔本人の確認待ち〕）。
    # 予報・予定は、調べてからの経過がこの下限より短いときだけ記憶で答える（2026-11-23・本人の決め方「調べた時から出来事までの
    # 半分を過ぎたら調べ直す」＝経過 < 残り）。下限なので調べ直しは早めに倒れる。過去の結果は残りを問わず使う。
    answer_remain_hours: "dict[str, float]" = field(
        default_factory=lambda: {
            "passed": 0,
            "lt1h": 0,
            "lt1d": 1,
            "lt3d": 24,
            "lt1w": 72,
            "lt1m": 168,
            "later": 720,
        }
    )
    # 調べる前の候補にする直近の最終版の範囲（時間）と、候補の上限（件・仮）。続けて聞いたときに前の答えを必ず見るため。
    # 直近と W に載った最終版を 1 件ずつ交互に並べ、使えない記録を落としてから上限で切る（`finals.recent_answer`）。
    answer_recent_hours: float = 6.0
    answer_candidates_max: int = 8
    # 無関係排除の主たる足切り＝合成 final score の soft 床（生コサインではない）。
    # 0.05 起点（根拠台帳 §4・確定は5軸スコア分布の計測後）。
    recall_min_score: float = field(default_factory=lambda: _float_env("RECALL_MIN_SCORE", 0.05))
    # 蒸留（記-a-ろ）の材料から外す新規性の下限。a0 が低い O は「既にある記憶と似ている
    # もの」で、実測でも同じ内容の繰り返しだった（`計測・設定値 根拠台帳`）。既定 0.47 は
    # 実測分布の p10。**内省が範囲内（0.20〜0.70）で調整できる**（`config_overrides`）。
    distill_min_a0: float = field(
        default_factory=lambda: _resolve_setting("MemoryConfig.distill_min_a0", 0.47)
    )
    # 一次絞り件数 N（軸あたり）。索引を持つ各軸が `ORDER BY … LIMIT N` で集める件数で、
    # **フルLLM には渡らず再スコア用**なのでトークン量に関係しない。W に載る量は上の
    # `recall_k`（正本の K）だけが決める。N ≥ K（`課題5_パラメータ仮案` §93・確定）。
    # 床（min_score）を課すかどうかは採点後の話で、いくつ集めるかとは別の決定なので、
    # 床の有無で N を増減させない。
    recall_primary_n: int = field(default_factory=lambda: _int_env("RECALL_PRIMARY_N", 50))
    # 直近のやりとりの窓 n（記-h・`課題5` D 章）。W の枠の一つで、時系列の最新 n 往復
    # （無条件）＋継起の鎖。**軽量LLM と主LLM で別々に持つ**——作り方は同じで窓の大きさ
    # だけが違う（記憶に関する両者の差はこれだけ）。既定 3／6 は 2026-09-13 決定。
    # REST 内省で統計的に見直す予定（記-a-に・未実装）。
    recent_exchanges_arbiter: int = field(
        default_factory=lambda: int(_resolve_setting("MemoryConfig.recent_exchanges_arbiter", 3))
    )
    recent_exchanges_main: int = field(
        default_factory=lambda: int(_resolve_setting("MemoryConfig.recent_exchanges_main", 6))
    )
    # 直近のやりとりの窓の**時間**の上限（秒・0 で無し）。往復数だけで切ると、再起動をまたいで
    # 1 時間半前の「パパ、…」が最上部に居続け、調停がそこから相手の名前を埋めた（出-ae(2)・
    # 2026-09-19 実機 13:14）。これより古い行は直近には載せない（想起の列には残る）。
    # 既定 300（5 分）は本人の決定。層 3 は動かさない。
    recent_exchanges_max_sec: int = field(
        default_factory=lambda: int(_resolve_setting("MemoryConfig.recent_exchanges_max_sec", 300))
    )
    # 窓が開く前のやりとり（記-ar・2027-01-02 本人の決定 A）。口（家・端末）と人で分けず、この往復数と時間（秒）まで、
    # 窓の会話の前に置く。Jev・軽量LLM・主LLM・発話前の検査が同じ文を読む。
    before_window_turns: int = 3
    before_window_max_sec: int = 1800
    # W の日付を「3日後」のように、いまから見た言い方にする上限（日・0 で書き換えない）。これより離れた日付はもとのまま
    # （出-ek・2026-12-07 本人の決定ア。31 は仮）。
    relative_date_max_days: int = 31
    # 同じ内容の観測を続けて書かないための窓（秒）。0 で無効。
    dedup_window_secs: int = field(default_factory=lambda: _int_env("MEMORY_DEDUP_WINDOW_SECS", 30))
    # r 軸の min-max 伸長係数。現行値では恒等（根拠台帳 v0.7 §3 の計測で決定）。
    recall_c_lo: float = field(  # c_lo
        default_factory=lambda: _float_env("RECALL_C_LO", 0.0)
    )
    recall_c_hi: float = field(  # c_hi
        default_factory=lambda: _float_env("RECALL_C_HI", 1.0)
    )
    # 2 つめの頭 Ruri（記-y・2026-11-03）。記録の本文から作る数値で、平均は引かない。
    ruri_model: str = "cl-nagoya/ruri-v3-310m"
    # Ruri の近さを 0〜1 へ伸ばす係数。隠されていない記録 3,070 件・問い 200 件の近さの散らばりで、
    # 中央値と上位 0.1% を bge-m3（平均を引く）の目盛りに重ねた値（本人の決定ア・2026-11-03）。
    ruri_c_lo: float = 0.782
    ruri_c_hi: float = 0.995
    # Ruri の軸で一次に拾う件数（bge-m3 の軸の `recall_primary_n` と同じ 50）。
    ruri_primary_n: int = 50
    # 鍵の文の軸（記-ad・2026-11-20）で一次に拾う件数。Ruri の軸と同じ 50（測った形・課題8 記-ad）。
    fact_keys_primary_n: int = 50
    # REST 内省が 1 晩に事実を抜く本文の種類の上限と、軽量LLM へ 1 回に渡す本文の数。
    # 1 種あたり入力 約 400、出力 約 90 トークン（3,392 種で測った値）なので、400 種で 1 晩 0.04 ドルほど。
    fact_extract_per_night: int = 400
    fact_extract_batch: int = 8
    # 同時に聞く束の数（3,392 種を 4 つ並べて 5 分で抜けた）と、1 回の呼び出しの締切（秒）。
    fact_extract_workers: int = 4
    fact_extract_timeout_sec: float = 120.0
    # 事実の置き換えの判定（記-ah 段 2・2026-11-25）。その晩に抜いた話題の鍵の文 1 本につき、意味の近い古い鍵を何件まで
    # 候補にするか、近さ（Ruri のコサイン）の境目、軽量LLM に 1 回で渡す組の数。どれも開発側の決定。
    fact_replace_per_key: int = 3
    fact_replace_min_cos: float = 0.9
    fact_replace_batch: int = 10
    # 1 晩に聞く組（本文の違う組）の上限〔仮〕。初めの晩に溜まった分で何百回も聞かないように。
    fact_replace_per_night: int = 300
    # REST 内省が about の面（話題にされた人の面）を足すか Jev に聞く（記-ae 段 2・2026-11-22）。はいの確率の境目と、1 晩に
    # 聞く問いの上限。境目は jev-1.14.0 に 14 文 × 2 で聞いた値（話している 0.77〜0.94・呼びかけ・頼み 0.10〜0.59）から
    # 開発側の決定。11/15〜11/21 は 1 晩 17〜54 問だった。
    about_min_p: float = 0.7
    # 窓の外で聞こえた家族どうしの話（向き 聞こえた）の境目（2026-12-05 本人の選択ア・値は仮）。書き起こしの崩れた本物の
    # 聞こえた話 10 件では、Jev のはいが 0.11〜0.68 で、0.7 では 11/29〜12/04 に 1 件も付かなかった。参照のモデルが
    # 「その人の話」とした側は 0.23〜0.68、「違う」とした側は 0.11〜0.41。1 週間ほど付いた数をログで見て決め直す。
    about_heard_min_p: float = 0.45
    about_per_night: int = 200
    # 毎晩見る発話の古さ（日）。調べた印は持たないので、2 晩ぶん見る（REST が 1 晩休んでも拾い、Jev が「いいえ」と答えた
    # 発話を、もう 1 晩だけ聞き直す）。それより古いものは埋める道具（段 3）。開発側の決定。
    about_lookback_days: float = 2.0
    # 期待との差（`設計方針_自尊と期待` の第 1 段）。夜に見せるふだんの 1 行は、その反応の日の前の日までの何日の判定で数えるか
    # と、その件数が何件に満たなければ夜の差を測らないか。試しの 1 行（20 回中 n 回、この 2 週間）に合わせた仮の値（本人には
    # 伺っていない）。分子と分母を表に残すので、あとで長さを変えて読み直せる。
    gap_usual_days: int = 14
    gap_usual_min: int = 20
    # 夜の問いで Jev を待つ秒。話す前の検査の `jev_timeout_sec`（2 秒）より長くする（夜は急がず、1 行と会話の終わりを見せて
    # 3 つの問いを 1 回で聞く）。埋める道具の `about_backfill_timeout_sec` に合わせた仮の値。
    gap_night_timeout_sec: float = 20.0
    # 一度に読む発話の上限（問いの上限 `about_per_night` とは別）。2 晩ぶんは多くて 700 件ほど（11/15 は 378 件）。
    about_rows_max: int = 100_000
    # 埋める道具（`scripts/backfill_about.py`）が Jev を待つ秒。アプリの `jev_timeout_sec`（2 秒・話す前の検査）より長くする
    # （急がないので、時間切れで答えなしにしない）。
    about_backfill_timeout_sec: float = 20.0
    # 基底の重みプロファイル（正本の (1,1,1,1.5,1.0)）。trigger を指定しない呼び出し
    # （連想想起など）と、知らない trigger の落とし先に使う。trigger 別の値は下の
    # `recall_weights()` が返す。
    #
    # **2種類の重みが混ざっている。** `w_r` は関連ゲートの**指数**で、式は
    # `score = r^(w_r) × M`、`M = (w_t·t + w_e·e + w_g·a + w_p·p) / (w_t+w_e+w_g+w_p)`。
    # r は [0,1] なので、**w_r を上げると関連の薄い候補がより強く罰される**（ゲートが
    # 鋭くなる）。w_r=0 なら r^0=1 で関連を完全に無視する。残る4つは加重平均の係数で、
    # 分母で正規化されるため**比だけが意味を持つ**（全部を2倍しても結果は変わらない）。
    # 向きを取り違えると、関連を厳しくしたつもりが緩める側へ働く。
    recall_w_r: float = field(default_factory=lambda: _float_env("RECALL_W_R", 1.0))
    recall_w_t: float = field(default_factory=lambda: _float_env("RECALL_W_T", 1.0))
    recall_w_e: float = field(default_factory=lambda: _float_env("RECALL_W_E", 1.0))
    recall_w_g: float = field(default_factory=lambda: _float_env("RECALL_W_G", 1.5))
    recall_w_p: float = field(default_factory=lambda: _float_env("RECALL_W_P", 1.0))
    # 揺らぎの幅（軸ごと・絶対値・trigger 共通）。プロファイルの値に ±この幅の一様乱数を
    # 足したものを採用値にする。**0 にすればその軸は揺れない**（テストと再現確認で止める）。
    # 幅を広く取りすぎると trigger 別にした意味が消える。`w_r` はプロファイル間の差が 1.0
    # （情動 0.5 と発話 1.5）なので、±0.3 はその性格が混ざらない範囲に収まる。`w_e` を
    # 他より狭くしてあるのは、実測で e の値の幅が最も広く（0.037〜0.999）、同じ幅でも
    # 順位への効きが大きいためである。
    recall_w_r_jitter: float = field(default_factory=lambda: _float_env("RECALL_W_R_JITTER", 0.3))
    recall_w_t_jitter: float = field(default_factory=lambda: _float_env("RECALL_W_T_JITTER", 0.1))
    recall_w_e_jitter: float = field(default_factory=lambda: _float_env("RECALL_W_E_JITTER", 0.2))
    recall_w_g_jitter: float = field(default_factory=lambda: _float_env("RECALL_W_G_JITTER", 0.3))
    recall_w_p_jitter: float = field(default_factory=lambda: _float_env("RECALL_W_P_JITTER", 0.1))
    # open な記録の活性下限（`課題5_パラメータ仮案` §184・確定）。open の間だけ導出値に
    # 下限を課す（a = max(導出, a_open)）。置き換えではないので、導出が下限より高い記録は
    # 下がらない。既定 1.0 は「取込の既定より上、pinned より下」。範囲 0.5〜2.0。
    # w_g=1.5 が加算部で最も重い係数なので、下限を課せば確実に W へ浮く。
    recall_g_open: float = field(default_factory=lambda: _float_env("RECALL_G_OPEN", 1.0))
    # W 全体の字数枠。**1件の途中では切らず、超えたら適合度の低い件から丸ごと落とす。**
    # 切ると調べた結果の枕だけが残って中身が消える（実機で `「目の前を見る」を see で
    # 調べた結果が届いた：` だけが W に載った）。
    # 40000 は、1つの求めで届きうる完了 O が全部同時に全文で載る大きさから決めた。反復上限
    # 5 で5反復目は調べられないので完了は最大4件、1件の上限が 8192 字（`completion_content_max`）
    # で 32768 字。これに余裕を見た値である。**この帯は未実測**（調停プロンプトの実測は
    # 合計 8619 字まで）なので、実機で長さと秒数を測って確かめる。
    workspace_max_chars: int = field(default_factory=lambda: _int_env("WORKSPACE_MAX_CHARS", 40000))
    # 黙っていたあいだに届いたものの列挙（作業状態の枠・情-h）の字数上限〔仮・2026-09-16〕。
    silent_heard_max_chars: int = field(
        default_factory=lambda: _int_env("SILENT_HEARD_MAX_CHARS", 4000)
    )
    # 顔ぶれ相関 p の候補集合拡張（slice-2）。顔ぶれの他者視点でも候補を取り union する退避弁。
    recall_presence_expand: bool = field(
        default_factory=lambda: _bool_env("RECALL_PRESENCE_EXPAND", default=True)
    )
    # 感情一致 e のスケール σ（小=シビア／大=近縁も仲間）。λ_i は _emotion_match の既定。
    recall_emotion_sigma: float = field(
        default_factory=lambda: _float_env("RECALL_EMOTION_SIGMA", 1.0)
    )
    # 取込 novelty（内容の新規性）→ a0/A。AGENT_SELF 視点・内省除外・situated 近傍
    # K 件の平均コサインの裏返し（課題5 v0.26）。a0 = clip(w_n·novelty, 0, a0_cap)。
    novelty_k: int = field(default_factory=lambda: _int_env("NOVELTY_K", 7))
    novelty_w_n: float = field(default_factory=lambda: _float_env("NOVELTY_W_N", 1.5))
    novelty_default: float = field(default_factory=lambda: _float_env("NOVELTY_DEFAULT", 0.5))
    novelty_a0_cap: float = field(default_factory=lambda: _float_env("NOVELTY_A0_CAP", 1.5))
    # 自己認識 MI（W が空のときのデフォルト感情・外部 MI が入れば一員として参加）の重み。
    # 旧・根づき上限 C=2.0 の流用をやめ、支配しない薄い錨へ（emotion は REST が育てる）。
    self_mi_weight: float = field(default_factory=lambda: _float_env("SELF_MI_WEIGHT", 0.5))
    # 気分を寄せる先のうち、その回の感情が占める割合（情-t・2026-11-24・本人「嬉しい話のあとははっきり明るく、
    # 悲しい話のあとは沈むくらい」・仮〔本人の確認待ち〕）。残りは思い出した記憶と自己認識の加重平均。0〜1 で、快と不快に
    # だけ効く。重み 1.0 の 1 件としての取り分のほうが大きい回（記憶が少ない回）は、そちらを使う（弱めない）。
    turn_emotion_share: float = 0.5
    # 想起の型（記-ak・2026-12-13 本人の決定・`core/recall_kind`）。人の言葉への最初の想起で Jev が選んだ型の値で、
    # 採点の重みの軸と半減期（日）を上書きする。書かない軸は trigger の重みのまま。ふだんは上書きしない。値は家の言葉で
    # 比べた試し（10 日の 67 件・jev-1.14.0）から選んだ。上書きした軸は揺らさない〔仮・本人の確認待ち〕。
    recall_kinds: dict = field(
        default_factory=lambda: {
            "会話中": {"w_r": 0.2, "w_t": 3.0, "half_life_days": 0.04},
            "情報収集": {"w_r": 0.5, "w_e": 2.0},
        }
    )
    # 採点の段で Jev の答えを待つ上限（秒）。Jev は候補を集めるあいだ（0.4〜1.25 秒）に答える（中央 0.17 秒）ので、ふつうは
    # 待たない。過ぎたらふだんで採点する〔仮〕。
    recall_kind_wait_sec: float = 0.5

    def recall_weights(self, trigger: str) -> RecallWeights:
        """trigger 種別の5軸重みを返す（`課題5_パラメータ仮案` §280）。

        知らない trigger は基底（このクラスの `recall_w_*`）へ落とす。trigger を増やす
        たびに例外で落ちるより、基底で動いて挙動が読めるほうがよい。
        """
        base = (self.recall_w_r, self.recall_w_t, self.recall_w_e, self.recall_w_g, self.recall_w_p)
        defaults = _TRIGGER_WEIGHT_DEFAULTS.get(trigger)
        suffix = _TRIGGER_ENV_SUFFIX.get(trigger)
        if defaults is None or suffix is None:
            return RecallWeights(*base)
        values = [
            _float_env(f"RECALL_W_{axis}_{suffix}", default)
            for axis, default in zip(("R", "T", "E", "G", "P"), defaults)
        ]
        return RecallWeights(*values)

    def jitter_weights(
        self, base: RecallWeights, rng: "random.Random | None" = None
    ) -> RecallWeights:
        """プロファイルの各軸に ±幅の一様乱数を足した採用値を返す。

        値を仮値のまま固定すると、どの向きへ動かせばよいかが分からない。反復ごとに少し
        振り、採用値と結果を INFO に残して、実挙動から良い値を選べるようにする。

        幅 0 の軸は動かさない（テストと再現確認はこれで止める）。重みが負になると意味が
        反転するので 0 で止める（幅より小さい基底を env で入れたときに起きうる）。
        """
        r = rng or random
        widths = (
            self.recall_w_r_jitter,
            self.recall_w_t_jitter,
            self.recall_w_e_jitter,
            self.recall_w_g_jitter,
            self.recall_w_p_jitter,
        )
        values = [
            max(0.0, w + (r.uniform(-width, width) if width > 0.0 else 0.0))
            for w, width in zip((base.w_r, base.w_t, base.w_e, base.w_g, base.w_p), widths)
        ]
        return RecallWeights(*values)


@dataclass(frozen=True)
class DeviceLinkConfig:
    """端末の口（端-b 段 1-ろ-4・`io/device_link`・課題9 §6.6）。家族の端末の言葉を受け、返事を送り返す待ち受け。"""

    enabled: bool = True
    # Tailscale の番地は機体の Tailscale が上がるまで無いので、どの番地でも待ち受け、受ける相手を機体の中と Tailscale の番地に
    # 絞る（端-d・本人の決定・2026-12-12・`io/device_link.peer_allowed`）。合言葉（`keys`）が 1 つも使えなければ、機体の中
    # （127.0.0.1）だけで待ち受ける。
    host: str = "0.0.0.0"
    # 端末ごとの合言葉（資格情報なので `.env` の `DEVICE_LINK_KEYS`・`端末の名前:合言葉` を `,` で区切る）。端末は自分の
    # 合言葉をアプリの設定に入れ、つなぐたびに送る。落とした端末は組を消して起動し直す（本人の決定・2026-11-26）。
    keys: str = field(
        default_factory=lambda: os.environ.get("DEVICE_LINK_KEYS", "").strip(), repr=False
    )
    port: int = 8765  # 仮・2026-11-25
    # 端末から 1 回に受ける言葉の字数の上限（仮・2026-11-25）。打った字でも話した字でも、ふつうはずっと短い。
    max_chars: int = 2000
    # 新しいアプリの置き場（自動更新・本人の決定・2026-12-26・課題9 §8.14）。`scripts/publish_app.sh` が同じ場所へ置く。
    app_dir: str = "~/.local/share/paju-app"


@dataclass(frozen=True)
class DeviceWatchConfig:
    """機器の見張り（知-bv・`設計方針_機器の見張り`）。スピーカー、マイク、カメラを間をおいて確かめ、使えなければ直す。"""

    # 最初の確かめは起動のこの秒数あと（仮・2026-11-21）。カメラは開くのに 18 秒かかったことがあり、すぐ確かめると
    # 開いている途中を「使えない」と取り違える。
    first_delay_sec: float = 60.0
    # 間隔は最初 5 分、使えていれば倍に広げ、最大 4 時間。直したとき（と直せなかったとき・仮）は 5 分に戻す（本人の決定）。
    base_sec: float = 300.0
    max_sec: float = 14_400.0
    # 最後の映像と最後の音がこの秒数より古ければ「取り込めていない」（仮・2026-11-21）。
    stale_sec: float = 60.0
    # 開き直したあと、新しい映像と音が来るのを待つ秒（仮・2026-11-21）。カメラは開くのに 18 秒かかったことがある。
    settle_sec: float = 30.0


@dataclass
class STTConfig:
    # Reuses ELEVENLABS_API_KEY — no separate key needed
    elevenlabs_api_key: str = field(
        default_factory=lambda: os.environ.get("ELEVENLABS_API_KEY", "")
    )
    language: str = field(default_factory=lambda: os.environ.get("STT_LANGUAGE", "ja"))
    # 書き起こしをどこでやるか。`whisper`＝faster-whisper（ローカル・既定）／
    # `elevenlabs`＝外部 API。設計（[D-知覚]）は faster-whisper を定めており、依存も
    # 入っていた（未使用だった）。**戻せる**（`STT_ENGINE=elevenlabs`）。
    engine: str = field(default_factory=lambda: os.environ.get("STT_ENGINE", "whisper"))
    whisper_model: str = field(default_factory=lambda: os.environ.get("WHISPER_MODEL", "large-v3"))
    # 量子化。`int8_float16` は large-v3 の精度をほぼ保って VRAM を約半分（2.5GB 程度）に
    # する。VRAM の実測は本体 2.6GB＋SBV2 1.4GB＝4.2GB で空き 8.1GB（`根拠台帳` §8）。
    # 精度が足りなければ `float16`（4.7GB）へ。
    whisper_compute_type: str = field(
        default_factory=lambda: os.environ.get("WHISPER_COMPUTE_TYPE", "int8_float16")
    )
    whisper_device: str = field(default_factory=lambda: os.environ.get("WHISPER_DEVICE", "cuda"))
    # 常時集音で「発話が終わった」とみなす無音の長さ（秒）。短くすると息継ぎで切れ、長くすると返事が遅れる。
    # ElevenLabs の 1.0 を引き継いでいたが、家族が話し続けると 8〜10 秒にまとまり、名前の前に前の会話がくっついた
    # （出-bi・2026-10-11・本人の決定 0.6）。短い断片は `min_segment_sec` で次とつなぐ。
    vad_silence_sec: float = field(default_factory=lambda: _float_env("STT_VAD_SILENCE_SEC", 0.6))
    # 書き起こしを「音声でなかった」として捨てる境目（`no_speech_prob` の上限）。
    # Whisper は無音や物音に対して字幕の常套句（「ご視聴ありがとうございました」等）を
    # 当てはめる。実機15件にラベルを付けて測ったところ、幻聴は全件 0.722 以上、本物は
    # 全件 0.709 以下で完全に分かれたので、その直下を既定にする（根拠は計測台帳）。
    # **境目の隙間は 0.013 しかない。** 実機で外れが出たらこの値を動かす。
    no_speech_max: float = field(default_factory=lambda: _float_env("STT_NO_SPEECH_MAX", 0.72))
    # 名前で会話の窓を開ける基準（2026-10-05 実機の聞き違い「パジュー」・本人の決定・仮）。名前だけの書き起こしは
    # 無音らしさ（no_speech_prob）と確かさ（avg_logprob）が届かなければ捨てる。厳しい段は、居ないとき、または誰の声か
    # 分からないとき（`core/wake_strictness`・2026-10-07 に「最後の会話から 10 分」の条件を撤去）。
    wake_name_no_speech: float = field(
        default_factory=lambda: _float_env("WAKE_NAME_NO_SPEECH", 0.10)
    )
    wake_name_logprob: float = field(default_factory=lambda: _float_env("WAKE_NAME_LOGPROB", -0.65))
    wake_strict_name_no_speech: float = field(
        default_factory=lambda: _float_env("WAKE_STRICT_NAME_NO_SPEECH", 0.05)
    )
    wake_strict_name_logprob: float = field(
        default_factory=lambda: _float_env("WAKE_STRICT_NAME_LOGPROB", -0.60)
    )
    # 名前＋言葉・厳しい段の無音らしさの上限（出-ch・2026-10-15 本人の決定・0.30〔仮〕）。0.20 では、名前をつけて
    # 呼んだ本物の声（0.213〜0.247）を捨てていた。厳しい段は在席と声の見張りが外れてほぼいつも効いている。
    wake_strict_no_speech: float = field(
        default_factory=lambda: _float_env("WAKE_STRICT_NO_SPEECH", 0.30)
    )
    wake_strict_logprob: float = field(
        default_factory=lambda: _float_env("WAKE_STRICT_LOGPROB", -0.90)
    )
    # 1つの発話区間の上限（秒）。雑音が続いたときにメモリと GPU を食い続けないための蓋。
    # whisper は 30 秒単位で処理するので、そこを境目にする。
    max_segment_sec: float = field(default_factory=lambda: _float_env("STT_MAX_SEGMENT_SEC", 30.0))
    # これより短い区間は、その場では書き起こさず次の発話まで持ち越して合わせる。実測で、
    # 「今日は／7月30日10時45分／天気は曇りです」が3つに分断され、真ん中の 1.0 秒の区間が
    # 'ジュージュージュー' に崩れた（一括で起こすと正しかった）。**短い断片では文脈が
    # 足りない。** 1.4 秒の区間は正しく起こせていたので、境目はその間にある。
    min_segment_sec: float = field(default_factory=lambda: _float_env("STT_MIN_SEGMENT_SEC", 1.5))
    # 話し始める前の音を区切りの頭に付ける長さ（秒・知-z-は 段 2・2026-10-07）。VAD が「話し始めた」と言った
    # フレームから溜めていたので名前の頭（「パ」）が欠けた。〔仮・本人の決定〕
    preroll_sec: float = field(default_factory=lambda: _float_env("STT_PREROLL_SEC", 0.2))
    # 書き起こした区切りの音を残す（知-z-は・2026-10-07・調べるための道具・既定 off）。名前が書き起こしから落ちる理由を
    # 実際の声で調べるため。家族の声が残るので、調べるときだけ on にする。最新 `save_audio_max` 件まで。
    save_audio: bool = field(default_factory=lambda: _bool_env("STT_SAVE_AUDIO", default=False))
    save_audio_dir: str = field(
        default_factory=lambda: os.environ.get(
            "STT_SAVE_AUDIO_DIR", "~/.cache/familiar-ai/stt_audio"
        )
    )
    # この日まで、save_audio が切れていても録音を残す（環-bi A3・2026-12-17 本人「3 日、最大 500 件残す」。2026-12-19 本人「期限も
    # 延ばして」で 12/27、2026-12-27 本人「A」で 1/3 に延ばした）。集めるのは名前に似た声だけ（`local_stt._sounds_like_name`）。名前を呼んだかを
    # Gemini が録音から見分けられるか、書き起こしと比べるため。`save_audio_dir` の下の a3 に分けて置く。過ぎたら何もしなくても
    # 止まる。集めた録音は自動では消さず、比べ終えたら手で消す（課題8 環-bi）。
    save_audio_until: str = field(
        default_factory=lambda: os.environ.get("STT_SAVE_AUDIO_UNTIL", "2027-01-03")
    )
    save_audio_max: int = 20
    # 期限のあいだに a3 へ残す件数（環-bi A3）。調べるときの save_audio は、ふだんの 20 件のまま。
    save_audio_collect_max: int = 500
    # 呼び名（`ME.md` の「名前：」・起動のときに `realtime_stt_session` が入れる）。名前に似た声を集めるときに読む（環-bi A3）。
    # 語の組の先頭の組は、ME.md に名前が無いと別の語の組になるので、名前としては読まない（見直しの指摘）。
    names: tuple[str, ...] = ()
    # この日まで、名前に似た語がある捨てた声を調停の記録に残す（呼んでも起きなかった声を本人が分けるため・2026-12-06 本人の
    # 選択 3「数日」）。過ぎたら何もしなくても止まる。
    name_like_record_until: str = "2026-12-13"
    # 語の組（2026-09-20）。**(直すべき語, (あり得る語…))** の並びで、STT へ渡す語の列
    # （faster-whisper の `hotwords`）も、書き起こしの直しも、この 1 つの表から導く
    # （`core/stt_rules`）。直すべき語が `-` の組は「消す」。名前は `ME.md` の「名前：」から
    # 集音セッションが先頭の組にする（正本は `ME.md`）。env `STT_WORD_GROUPS` で足せる
    # （`パジュ：はじゅ、パチュ; -：消す語`・組は `;`・直すべき語と配列は `：`・語は読点）。
    word_groups: tuple[tuple[str, tuple[str, ...]], ...] = field(
        default_factory=lambda: _word_groups_env("STT_WORD_GROUPS")
    )
    # 持ち越したまま次が来ないとき、諦めて単独で書き起こすまでの無音（秒）。
    # 「はい」だけの返事が永久に届かないのを避ける。
    hold_give_up_sec: float = field(default_factory=lambda: _float_env("STT_HOLD_GIVE_UP_SEC", 3.0))


@dataclass
class RecognitionConfig:
    # 認識しきい値（cosine）＝「既知の人か」。face=ArcFace / voice=ECAPA。仮置き・実機で調整。
    face_threshold: float = field(default_factory=lambda: _float_env("FACE_THRESHOLD", 0.35))
    voice_threshold: float = field(default_factory=lambda: _float_env("VOICE_THRESHOLD", 0.25))
    # 自動切替しきい値（cosine）＝「話者を切り替えるほど確信あるか」。認識より少し上。
    # cosine 尺度が顔・声で違うため source 別に持つ（仮置き・実機で調整）。
    face_switch_threshold: float = field(
        default_factory=lambda: _float_env("FACE_SWITCH_THRESHOLD", 0.65)
    )
    voice_switch_threshold: float = field(
        default_factory=lambda: _float_env("VOICE_SWITCH_THRESHOLD", 0.35)
    )
    # 声で顔ぶれに入れる・話者を付け替える閾値は状況で変える（知-ai・2026-10-05・本人の決定ア・仮）。
    # 在席ありは上の `voice_switch_threshold`（0.35）。名乗りあり（名乗った本人にだけ）は低く、何もなし（在席も
    # 名乗りも無い）は高くする。いまの話者を続ける `voice_threshold`（0.25）は状況によらない。
    voice_claim_threshold: float = field(
        default_factory=lambda: _float_env("VOICE_CLAIM_THRESHOLD", 0.30)
    )
    voice_alone_threshold: float = field(
        default_factory=lambda: _float_env("VOICE_ALONE_THRESHOLD", 0.45)
    )
    # 窓の外で捨てた声でも、話者を付け替える基準（知-as 段 2・2026-11-21・仮（本人の確認待ち））。返事はしない。
    # 窓の外の声は門を通った声より確かさが低いので、付け替えの基準（0.35・0.45）より高くする。ログの「通していたら
    # 付け替えた」声 3,073 回の点数は、真ん中 0.49・上位 1 割 0.60。
    voice_outside_switch_threshold: float = 0.55
    # 知らない声の基準（知-ar・2026-10-11・本人の決定）。声を登録した誰にもこれに届かない声は、門のいちばん先で捨てる。
    # 値は 4 人の登録と正解付きの点数が揃ってから決める。未設定（None）なら効かない。
    voice_stranger_threshold: "float | None" = field(
        default_factory=lambda: _opt_float_env("VOICE_STRANGER_THRESHOLD")
    )
    # `/voice 名前` のあと、声の登録を受け付ける秒数（知-ai・2026-10-05・本人の決定・仮）。
    voice_enroll_sec: float = field(default_factory=lambda: _float_env("VOICE_ENROLL_SEC", 10.0))
    # 貯める特徴の上限（1 人・種類ごと。超えたら古いものから捨てる・知-ae・本人の決定ア・仮の値）。
    # 登録は日をまたいで残る（声は名乗りで育つ）。今日の声はその日だけ。
    registered_max: int = field(default_factory=lambda: _int_env("RECOGNITION_REGISTERED_MAX", 30))
    today_max: int = field(default_factory=lambda: _int_env("RECOGNITION_TODAY_MAX", 10))
    # 顔ぶれの巡回（CameraPresenceWatcher）の周期（秒）。低頻度で誤確定・負荷を抑える。
    presence_interval_sec: float = field(
        default_factory=lambda: _float_env("PRESENCE_INTERVAL_SEC", 30.0)
    )
    # InsightFace のモデルパックと onnxruntime プロバイダ（CUDA→CPU フォールバック）。
    face_model: str = field(default_factory=lambda: os.environ.get("FACE_MODEL", "buffalo_l"))
    providers: str = field(
        default_factory=lambda: os.environ.get(
            "RECOGNITION_PROVIDERS", "CUDAExecutionProvider,CPUExecutionProvider"
        )
    )

    def provider_list(self) -> list[str]:
        return [p.strip() for p in self.providers.split(",") if p.strip()]


@dataclass
class AgentConfig:
    # Agent display name shown in TUI
    # 名前は `ME.md`（「名前： …」）が持つ。env や設定画面からは与えない（正本を1つにする）。
    agent_name: str = "AI"
    # 印刷のプリンタ（CUPS の名前・知-bo）。家のプリンタ（Brother DCP-J552N）。
    printer_name: str = "Brother_DCP_J552N"
    # 音の機器（マイクとスピーカー）の名前の一部（家の YAMAHA YVC-300）。マイクも声の出口もこれで選ぶ
    # （`tools/audio_devices`・2026-11-23 に `.env` の AUDIO_INPUT_DEVICE・AUDIO_OUTPUT_DEVICE から移した）。
    # 読むのはクラスの既定値だけ（`audio_devices.device_name()` が `AgentConfig.audio_device` を引く・作った設定の
    # 値は見ない）。音の部品は設定の器を受け取らずに呼ばれるため。
    audio_device: str = "YVC-300"
    # マイクを pw-record で読むときの区切り（標本・48 kHz で約 21 ミリ秒・開発側の決定・出-du 段 3）。既定の
    # 100 ミリ秒だと、マイクの口が YAMAHA の時計の取りまとめ役になって刻みが粗く、スピーカーが合わせ直しを
    # くり返して声が割れた。読むのはクラスの既定値だけ（`audio_device` と同じ）。
    mic_latency_samples: int = 1024
    # 名前として使える言葉の一覧（`ME.md` に読点で並べる）。沈黙依頼は、このどれかで
    # 呼ばれたときだけ受ける。表示用の主たる名前は `agent_name`。
    agent_names: list[str] = field(default_factory=list)

    # Name of the companion/user shown in TUI
    # 話者未識別時のデフォルトは中立ラベル「推定話者」（FAMILY.md 先頭メンバーへ derive しない）。
    # 顔/声/明示で確定したら set_active/apply_hint がそちらへ切り替える。
    companion_name: str = field(
        default_factory=lambda: os.environ.get("COMPANION_NAME", _t("gui_estimated_speaker"))
    )

    # 段階1スライス2：完了キュー経由の1反復1ツール連鎖の反復上限（暴走防止の安全弁）。
    # ネットの調べものは search（リンクが返る）→ fetch（本文を読む）→ 答える で最低3手。
    # 3 だと答える手が残らず、読めなかったときの取り直しの余地も無い（実機で観測）。
    event_max_iterations: int = field(default_factory=lambda: _int_env("EVENT_MAX_ITERATIONS", 5))
    # **考えた回数の上限**（1つの求めで主LLM を呼ぶ回数・暴走の歯止め）。反復の上限とは別に
    # 置く——主LLM の返りで反復は 0 へ戻るので（環-h）、反復の上限は輪が閉じたときに効かない。
    # 実機（2026-09-12）でカメラが映像を返さず、主LLM が「目の前を見る」を57回出し続けた。
    # 5回考えて答えが出ないなら、6回目で出る見込みは薄い。仮値。
    max_thinking_rounds: int = field(default_factory=lambda: _int_env("MAX_THINKING_ROUNDS", 5))
    # 発話の前に規則違反を見るか（出-f）。**既定は on。** 判定は軽量LLM で、機械は
    # 見たか・記憶が載ったかという事実を添えるだけである（`loop/speech_check.py`）。
    # 違反が出たら主LLM へ1回だけ差し戻す。切るときは `FAMILIAR_SPEECH_CHECK=0`。
    speech_check: bool = field(
        default_factory=lambda: _bool_env("FAMILIAR_SPEECH_CHECK", default=True)
    )
    # 静穏時間＝**自分から**話しかけない時間帯（人への返事は掛からない）。出所は
    # 環境変数 → ここの既定の2段だけ（旧 schedule.conf・ROUTINES.md は撤去）。
    quiet_hours_start: int = field(default_factory=lambda: _int_env("QUIET_HOURS_START", 23))
    quiet_hours_end: int = field(default_factory=lambda: _int_env("QUIET_HOURS_END", 7))
    # Jev（判断専用モデル）に判定を聞くときの時間切れと、答えを使う確信度の下限（出-au 段 5・`設計方針_判定の段`
    # §2.2.1）。確信度がこれより低い・時間切れなら、判定ごとの倒し先へ倒す。値は本人の決定（2026-09-27・どちらも仮）。
    # 時間切れは実験の秒数（中央 0.21・最大 0.72 秒）から。
    jev_timeout_sec: float = field(default_factory=lambda: _float_env("JEV_TIMEOUT_SEC", 2.0))
    # 判断の口（環-bi）。"gemini" なら Gemini Decision 2 に聞き、聞けなければ Jev に聞く（`backends/judge`・2026-12-17 本人
    # 「全部替える。失敗したら Jev」）。"jev" なら Jev だけ。待つ秒は上の `jev_timeout_sec` を 2 つで分ける。
    # 2026-12-18 本人「1.16にしておいて」で Jev に戻した（同じ場面で Jev 1.16 は 1.14 より外れが減り、速さは Gemini の約半分）。
    # 版は `backends/jev.DEFAULT_MODEL`（パジュと埋める道具で同じ版にするため）。
    judge_model: str = "jev"
    jev_confidence_min: float = field(default_factory=lambda: _float_env("JEV_CONFIDENCE_MIN", 0.6))
    # 黙っているあいだの名前つきの声が、また話してよいと許しているとみる Jev のはいの確率の下限（情-u ウ・2026-11-21・
    # 仮（本人の確認待ち））。作り物の言葉 30 個の試しで、許す言葉は 15 個中 13 個が 0.7 以上、許さない言葉は最大 0.67。
    silence_release_min: float = 0.7
    # 検索で「いつの事実か」を書かなかったときの既定の幅（日・今日まで・出-ef・2026-12-04・値は仮）。日によって変わること
    # （Tavily）だけに効く。書いてあればその期間、「なし」なら絞らない（`tools.deferred_search.period_of`）。
    search_default_days: int = 7
    # 検索の Tavily でページの日付（メタデータ）の下限を、出来事の日より前へ広げる幅（日・出-ef・値は仮）。メタデータの日付は
    # 結果の日を決める手がかりのいちばん下なので、粗い下限にだけ使う（前の日に出た予報・予告も入れる・前の年のページは外れる）。
    search_page_margin_days: int = 7
    # Jev へ送る文（state）の字数の上限（出-bw・本人の決定 2026-10-12・仮）。Jev は state といちばん長い問いで 32k 語
    # まで。問いのぶん約 2,000 語を引き、1 字 0.90 語（実測 0.65〜0.90）で割った約 33,000 字に 1 割の余裕を見た。
    # 送る前に測り、超えたら一度で削る。収まらなければ聞かずに倒し先へ倒す。
    jev_state_max_chars: int = field(
        default_factory=lambda: int(_float_env("JEV_STATE_MAX_CHARS", 28_000))
    )
    # 待ちのあいだの電子音（機械音 A を 1 回ずつ）の間隔（秒・出-bu）。1.0 秒は本人の決定（2026-10-13・0.5 秒は短すぎた）。合図が鳴り終わって
    # から答えの声が始まるまで鳴らす。音楽が鳴っているあいだも鳴らす（出-cl・2026-10-15・本人の決定カ）。
    wait_beep_interval_seconds: float = field(
        default_factory=lambda: _float_env("WAIT_BEEP_INTERVAL_SECONDS", 1.0)
    )
    # 考えているの合計の上限（秒・環-aw 決定ミ・本人の決定 3 分）。答えを言い始めたら、その求めではもう数えない。届いたら
    # 状態図が `limit_reached` を送って耳を聞く側へ戻し、ループが時間切れの答えを言って求めを閉じる（項目 8）。
    thinking_limit_sec: float = 180.0
    # 主LLM を 1 回呼ぶときの時間切れ（秒・環-aw 決定マ・本人の決定。出-dd の 10 分から縮めた）。いままでの最長は約 10 秒。
    # 時間切れなら、時間切れの答えを言って閉じる（項目 8）。
    main_llm_timeout_sec: float = 60.0
    # 時間切れの答えを書く軽量LLM を待つ上限（秒・環-aw 第 1 段 項目 8・2026-11-10 本人の決定）。調停の
    # `arbiter_timeout_sec` とは別にし、内省の調整にも入れない（下書きを渡すので調停の文章より長い）。
    timeout_answer_wait_sec: float = 5.0
    # 調停（軽量LLM）の時間切れ。届かなければフルへ倒す。普通の会話は 0.93〜1.10 秒だが、
    # 「黙って」と頼まれたときは **4.18 秒**かかると実測した（判断が重い）。2.0 秒では
    # 届かず、沈黙依頼が読まれないまま素通りしていた。0.8 秒の余裕を見て 5.0 とする。
    # 倒れたときは応答がこの秒数だけ遅れるので、伸ばしすぎない。
    # 層 3 の設定値（DB > 既定・env を読まない・記-a-に）。範囲 1.0〜10.0 を登録。
    arbiter_timeout_sec: float = field(
        default_factory=lambda: _resolve_setting("AgentConfig.arbiter_timeout_sec", 5.0)
    )
    # 返すか黙るかの判定（軽量LLM）を待つ上限（秒・2026-12-19）。理由を書いてから判定させるので 1.3〜2.6 秒かかる（35 回の試し）。
    # `arbiter_timeout_sec` は内省が調停の書く速さから縮める（12/19 は 1.5 秒）ので、別にする。時間切れは返す。〔仮〕
    silence_judge_timeout_sec: float = 4.0
    # 軽い返事が先のことを約束していると見なす、Jev のはいの確率の境目（出-dl・2026-11-04 本人の決定）。
    # 13 文×3 回の試しで、約束の文は 0.83〜0.97・約束しない文は 0.05〜0.42 に分かれた。そのあいだに置く。
    # 2026-12-20 本人「0.5 に下げる」（環-bi）：Jev 1.16 で作った 15 場面×3 回を試すと、0.6 では約束の文を 24 回中 2 回見逃し、
    # 0.2〜0.5 ではどれも外れが 0 だった。
    arbiter_promise_min: float = 0.5
    # 軽い返事が、できないことを引き受けた・書かれていないことを事実として言ったと見なす、Jev のはいの確率の境目
    # （出-fa・2026-12-28 本人の決定）。作った場面の返事 427 件で、だめな返事 148 件のうち 139 件を止め、まともな返事 279 件の
    # うち 27 件を誤って止めた（誤って止めた回は、主LLM が答え直すぶん 3 秒ほど遅くなる）。
    arbiter_overclaim_min: float = 0.6
    # 沈んで家族の言葉に黙ると見なす、Jev のはいの確率の境目（記-al 決定 139・2026-12-16 本人の決定）。2026-12-20 から問いに
    # 晩ごとの掌握の下側 5％点を基準として渡す（決定 158）。その問いの試しで、境目 0.5 の外れは 72 回中 1 回。
    arbiter_mood_quiet_min: float = 0.5
    # 家族の言葉を、直前にパジュが答えたことの聞き直しと見なす、Jev のはいの確率の境目（2026-12-21 本人「0.5」）。12/21 の
    # 調べずに答えた 3 回は 0.69〜0.99、12/07〜12/21 の「答えられる」12 件は 2 件が 0.8 以上で残りは 0.5 未満だった。
    arbiter_reask_min: float = 0.5
    # だれでも知っていて変わらないことと見なし、調べずに答える線（知-ch・2027-01-01）。作った問いで決め、別の問いで
    # 確かめた（`core/common_knowledge`）。
    arbiter_common_min: float = 0.80
    # 発話前の検査で、事実の中の別のものの数字や名前を聞かれたものの答えとして言っていると見なす、Jev のはいの確率の境目
    # （2026-12-21 本人「0.5」）。12/21 の言い直しは 0.68〜0.71、12/17 以降に通した 7 件は 0.57 以下だった。0.5 では、その 7 件の
    # うち 1 件（0.50〜0.57）も止まる（本人は承知で選んだ）。
    speech_check_mixed_min: float = 0.5
    # 発話前の検査に止められた答えを、言い直させる回数の上限（2026-12-21 本人「言い直し 2 回（合わせて 3 回）」）。止めた 13 回を
    # 主LLM に 2 回ずつ言い直させる試しで、1 回で 26 回中 17 回、2 回で 25 回が片づき、3 回でも増えなかった。
    speech_check_max_retries: int = 2
    # 主LLM の反復でプロンプトキャッシュを使うか（1.0＝使う・0.0＝使わない・出-bs 段 2・2026-10-21 本人の決定）。
    # 層 3 が毎晩、直近 7 日に前の反復から 5 分以内に続いた割合で入り切りする。呼ぶたびに読むのは `main_llm_cache_on()`。
    main_llm_cache: float = field(
        default_factory=lambda: _resolve_setting(MAIN_LLM_CACHE_FIELD, MAIN_LLM_CACHE_DEFAULT)
    )
    # Anthropic の料金表の倍率（通常の入力 1 に対し、キャッシュへの書き込み 1.25・読み込み 0.05）。層 3 には登録しない——
    # 料金が変わったら人が写す。使うかどうかの境目はここから計算する（出-bs 段 2・本人の決定イ）。
    prompt_cache_write_ratio: float = 1.25
    prompt_cache_read_ratio: float = 0.05
    # おすすめが一つに固まったとみなす境目〔仮〕。Jev が選んだ 1 番目の確率がこれ以上なら、2 番目以降から条件付き確率で
    # 引く（お勧めは変わることに意味がある・知-aq・本人の決定 2026-10-22）。
    music_pick_fixed_at: float = 0.5
    # 「黙っていて」と頼まれてから、時間で解けるまでの長さ（分）。もう一つの解除は名前つきの「話していいよ」。
    # 「黙って」と頼まれたが長さを言われなかったときの既定。
    # 既定 30 分（出-as・本人の決まり「黙れと言われたら原則 30 分」・2026-09-26。以前は 60・その前は 15）。
    silence_minutes: int = field(default_factory=lambda: _int_env("SILENCE_MINUTES", 30))
    # 主のスレッドがこの秒数止まったら、止まりの最中の全スレッドの場所を書き出す（環-be・2026-12-07・仮）。
    stall_dump_after_sec: float = 8.0
    # 長さを言われたときの上限。超える指定は弾かずにここへ丸める（黙らないより意図に近い）。
    silence_max_minutes: int = field(default_factory=lambda: _int_env("SILENCE_MAX_MINUTES", 60))
    # タイマーが鳴った知らせを話すときだけ声に掛ける倍率（1.0＝いまと同じ・機器の音量は触らない）。
    timer_voice_gain: float = field(default_factory=lambda: _float_env("TIMER_VOICE_GAIN", 1.0))
    # 普段の声の倍率（環-q-ろ・2026-09-19）。ミキサー（YVC-300 `PCM` 80%）は音（倍率 1.5）を基準に決めたので、
    # 声は下げる。0.25 は聴き比べ（1.0・0.5・0.35・0.25・0.15）で本人が選んだ。知らせの声は `TIMER_VOICE_GAIN`。
    tts_gain: float = field(default_factory=lambda: _float_env("TTS_GAIN", 0.25))
    # タイマーの振る舞い 3 つ（知-o・2026-09-18・`設計方針_タイマー` v0.3）。正本は `.env`、
    # 設定画面の「タイマー」欄で変え、保存した瞬間に効く（`TimerTool.flags()` が呼ぶたびに読む）。
    # 掛けているあいだは黙り、鳴ったら戻す（既定 有効・false でこれまでどおり）。
    timer_silence: bool = field(default_factory=lambda: _bool_env("TIMER_SILENCE", default=True))
    # 掛けているあいだは聞かない（書き起こしはタイマーの操作の言葉だけ通す）。
    timer_mic_close: bool = field(
        default_factory=lambda: _bool_env("TIMER_MIC_CLOSE", default=True)
    )
    # 掛ける前に一度確かめる（「3 分のタイマーね。その間は黙って聞かないよ、いい？」）。
    timer_confirm: bool = field(default_factory=lambda: _bool_env("TIMER_CONFIRM", default=True))
    # 話者の寿命（秒）：話者を付けてから・その人に返事してから「分かっている」とみなす長さ（知-t）。〔仮〕
    speaker_hold_sec: float = field(default_factory=lambda: _float_env("SPEAKER_HOLD_SEC", 60.0))
    # 顔ぶれの持ち時間（秒・知-ai・2026-10-05・本人の決定・仮）。その人だと分かる印（写真・声・名乗り・`/voice`）が
    # 来るたびに数え直し、切れたら顔ぶれから外す。在席（カメラ）が「誰も居ない」でも消さない（以前は在席で消していた）。
    # 60 → 10（知-bg・2026-10-19・本人の決定）。
    presence_hold_sec: float = field(default_factory=lambda: _float_env("PRESENCE_HOLD_SEC", 10.0))
    # 掛ける前の確認（「3 分のタイマーね、いい？」）の預かりの寿命（秒・出-y）。過ぎたら捨て、
    # 「いいよ」が来ても掛けない（何に「いい」と言ったか分からない）。〔仮〕
    confirm_ttl_sec: float = field(default_factory=lambda: _float_env("CONFIRM_TTL_SEC", 300.0))
    # タイマーが鳴ったときに音（`assets/timer_alarm.wav`）を繰り返し鳴らす長さ（秒）。
    # 0 で音を鳴らさず声の知らせだけ（これまでどおり）。〔仮〕
    timer_ring_sec: float = field(default_factory=lambda: _float_env("TIMER_RING_SEC", 30.0))
    # 鳴る音の山谷（2026-09-19・本人が聴いて決めた）：8 秒で倍率 0.1 に、25 秒を過ぎたら元の 1.5 に。タイマーもアラームも。
    ring_soft_after_sec: float = field(
        default_factory=lambda: _float_env("RING_SOFT_AFTER_SEC", 8.0)
    )
    ring_soft_until_sec: float = field(
        default_factory=lambda: _float_env("RING_SOFT_UNTIL_SEC", 25.0)
    )
    ring_soft_gain: float = field(default_factory=lambda: _float_env("RING_SOFT_GAIN", 0.1))
    # ストップウォッチの寿命（秒・知-u・2026-09-18）。これを超えて動いていれば T が止める（2 日間動き続けた）。
    stopwatch_max_sec: float = field(
        default_factory=lambda: _float_env("STOPWATCH_MAX_SEC", 6 * 3600.0)
    )
    # アラームが鳴ったときの音の長さ（秒・知-q・タイマーとは別）。0 で声だけ。〔仮〕
    alarm_ring_sec: float = field(default_factory=lambda: _float_env("ALARM_RING_SEC", 30.0))
    # 完了 MI（調べた結果）の content 上限。取ってきた本文を切ると、表なら見出しだけが
    # 残って中身が消える。上限は埋め込みモデル bge-m3 の入力上限 8192 トークンに合わせる。
    # 1文字＝1トークンになる字もあるので、8192 *文字* なら常に 8192 トークン以下に収まり、
    # 埋め込みが後ろを落とさない。W に載る量は W の枠と溢れで別に制御される。
    completion_content_max: int = field(
        default_factory=lambda: _int_env("COMPLETION_CONTENT_MAX", 8192)
    )

    # 主LLM の会社とモデル。`.env` からは読まない（モデルの選び分けは `config.py` の既定値で替える・開発ルール・2026-11-14
    # 本人の決定 案 B）。会話の 1 回の中央（作った問い 10 問・本物の道具 18 個・2026-11-14）：Opus 5.5 fast 0.85 秒、
    # Sonnet 5.5 1.51〜1.60 秒、ふつうの Opus 5.5 1.65 秒。会社は "anthropic" | "gemini" | "openai" | "kimi" | "glm" | "cli"。
    platform: str = "anthropic"

    # Unified API key (used for whichever platform is selected).
    # Legacy ANTHROPIC_API_KEY is still accepted for backward compatibility.
    api_key: str = field(default_factory=lambda: _env_value("API_KEY", "ANTHROPIC_API_KEY"))

    # 2026-12-22 本人承認：Opus 5.5 fast から Opus 5.6 へ。作った問い 10 問・2 周で、ふつうの速さの Opus 5.6 は中央
    # 1.27 秒、Opus 5.5 fast は 1.31 秒（最大は 2.8 秒と 1.8 秒）。単価は fast の半分（$4 ／ $20）。
    model: str = "claude-opus-5-6"
    # 会話の 1 回（`stream_turn`）を fast mode（`speed: "fast"`）で頼むか。Claude API の Opus 5.6 には fast mode が無く、
    # 送ると誤りになるので切る（2026-12-22 本人承認）。口は残してある：入れると会話の 1 回だけ fast で頼み、上限（429）に
    # 当たったらモデルを替えずに `speed` だけを外して送り直す（本人「ウ」）。入れるのは fast を受けるモデルのときだけ。
    main_llm_fast: bool = False
    # Opus 5 系は考えるのを切れない。`complete` では effort medium（本人の決定）にし、考える分が上限を食うので呼び手の
    # `max_tokens` に足す（作った REST の問い 5 種で、考えた分は最大およそ 450 トークン・2026-11-14 実測。その 4 倍ほど）。
    opus_complete_effort: str = "medium"
    opus_complete_extra_tokens: int = 2000

    # OpenAI-compatible only: base URL and tool-calling mode
    # TOOLS_MODE: "native" = use function-calling API, "prompt" = inject into system prompt
    base_url: str = field(
        default_factory=lambda: os.environ.get("BASE_URL", "http://localhost:11434/v1")
    )
    tools_mode: str = field(default_factory=lambda: os.environ.get("TOOLS_MODE", "prompt"))

    # Thinking mode: "auto" | "adaptive" | "extended" | "disabled"
    # "auto" = adaptive for claude-sonnet-4/opus-4, disabled for others
    thinking_mode: str = "adaptive"  # `.env` からは読まない（2026-11-14）

    # Budget tokens for "extended" thinking mode (ignored in "adaptive" / "disabled")
    thinking_budget: int = field(
        default_factory=lambda: int(os.environ.get("THINKING_BUDGET_TOKENS", "10000"))
    )

    # Effort level for adaptive thinking: "low" | "medium" | "high" | "max"
    # Ignored unless `thinking_mode` is adaptive (or auto on supported models).
    thinking_effort: str = (
        "low"  # `.env` からは読まない（2026-11-14）。会話の 1 回ごとの effort は調停が決めて渡す
    )

    realtime_stt: bool = field(default_factory=lambda: _bool_env("REALTIME_STT", default=False))

    # ── Utility backend (optional) ─────────────────────────────────────
    # Separate backend for non-conversation LLM calls (day summaries, emotion
    # inference, self-model updates, etc.).  Falls back to the main backend
    # when not configured.
    # 軽量LLM の会社とモデル（写真の読み取りも、専用の口が無ければここ）。`.env` からは読まない（2026-11-14）。書き手の形の
    # 測り（10 回）で Haiku 5.5 は中央 0.97 秒・10 回とも素の JSON（3.5-flash-lite は包みと崩れが出た）。Anthropic の口なら
    # 主LLM と同じ鍵を使う（`factory.create_utility_backend`）。`UTILITY_API_KEY` は声の合成（Gemini）の鍵として残る。
    utility_platform: str = "anthropic"
    utility_api_key: str = field(default_factory=lambda: os.environ.get("UTILITY_API_KEY", ""))
    utility_model: str = "claude-haiku-5-5"

    # ── Scene backend (optional) ────────────────────────────────────────
    # Separate backend for scene entity extraction — cheaper/local model.
    # Falls back to utility backend (then main backend) when not configured.
    # For local VLM via Ollama: SCENE_PLATFORM=openai, SCENE_BASE_URL=http://localhost:11434/v1
    scene_platform: str = field(default_factory=lambda: os.environ.get("SCENE_PLATFORM", ""))
    scene_api_key: str = field(default_factory=lambda: os.environ.get("SCENE_API_KEY", ""))
    scene_model: str = field(default_factory=lambda: os.environ.get("SCENE_MODEL", ""))
    scene_base_url: str = field(default_factory=lambda: os.environ.get("SCENE_BASE_URL", ""))

    # ── Autonomous behavior ───────────────────────────────────────
    # Desire-driven idle turns are OFF by default.
    # Set FAMILIAR_AUTO=1 or FAMILIAR_AUTO_DESIRE=1 to enable.
    auto_desire: bool = field(
        default_factory=lambda: (
            os.environ.get("FAMILIAR_AUTO_DESIRE", "").strip().lower() in ("1", "true", "yes")
            or os.environ.get("FAMILIAR_AUTO", "").strip().lower() in ("1", "true", "yes")
        )
    )
    max_tokens: int = 4096
    # 深く調べる別モデル（出-dh・2026-11-02・本人の決定）。「しっかり考えて」と頼まれたら、Web 検索を持たせて 1 回で調べさせ、
    # 答えをそのまま話す。`.env` は読まない（資格情報でも起動に要るものでもない・本人）。モデルを替えるならここを書き換える
    # （例：claude-opus-5-5 と medium）。試し（合成の問い 3 つ）で Fable 5.1・low は平均 24 秒・約 $0.33、Opus 5.5・medium は
    # 平均 32 秒・約 $0.22。
    # 2026-12-22 本人承認で Fable 5.1 から 5.2 へ：同じ問い 3 つを low で、平均 21 秒・約 $0.42（根拠台帳 §84）。
    deep_model: str = "claude-fable-5-2"
    deep_effort: str = "low"
    deep_max_searches: int = 5  # Web 検索の回数の上限（費用をいちばん左右する）
    deep_max_tokens: int = 4096  # 出力（考える分を含む）の上限。主LLM が深く考えるときと同じくらい
    deep_timeout_sec: float = 120.0  # これを過ぎたら打ち切って、失敗の完了にする
    deep_reply_target: int = 400  # 答えの目標字数（この場合だけ長い答えを許す・本人）
    deep_reply_limit: int = 800  # 答えの上限字数（指示で守らせる・機械では切らない・本人の決定イ）
    # spotifyd（Spotify の音をこの機体で鳴らす裏方）。居なければパジュが立ち上げ、立ち上げた直後は機器が
    # Spotify に見えるまで待つ（2026-10-07・本人の決定）。〔仮〕
    spotifyd_config: str = field(
        default_factory=lambda: os.environ.get(
            "SPOTIFYD_CONFIG", "~/.config/spotifyd/spotifyd.conf"
        )
    )
    spotifyd_wait_sec: float = field(
        default_factory=lambda: _float_env("MUSIC_SPOTIFYD_WAIT_SEC", 10.0)
    )
    camera: CameraConfig = field(default_factory=CameraConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    device_link: DeviceLinkConfig = field(default_factory=DeviceLinkConfig)
    stt: STTConfig = field(default_factory=STTConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    recognition: RecognitionConfig = field(default_factory=RecognitionConfig)


@dataclass
class InnerStateConfig:
    """内部状態の言葉の境目（情-f・2026-09-14・層 3 の設定値）。

    欲求 4 軸の p70。初期値は実測（`core/inner_state.py`）。REST 内省が合わせ直す
    （`設計方針_REST内省_設定値を調整する`）。気分の 5 段の境目は撤去した（記-al 決定 128。気分は数字と
    ふだんの幅で見せ、幅は `agent_state` に置く）。
    **`.env` は読まない**（DB > 既定）。
    """

    drive_p70_seeking: float = field(
        default_factory=lambda: _resolve_setting("InnerStateConfig.drive_p70_seeking", 0.66)
    )
    drive_p70_rest: float = field(
        default_factory=lambda: _resolve_setting("InnerStateConfig.drive_p70_rest", 0.95)
    )
    drive_p70_bond: float = field(
        default_factory=lambda: _resolve_setting("InnerStateConfig.drive_p70_bond", 0.03)
    )
    drive_p70_safety: float = field(
        default_factory=lambda: _resolve_setting("InnerStateConfig.drive_p70_safety", 0.75)
    )


@dataclass
class DriveConfig:
    """Drive 起動源の dynamics 定数（発火mood §2・課題5 B 由来）。

    値は設計の確定/仮値をそのまま既定にする（仮値の最終決定は課題8・実機）。
    b_i＝中立発火頻度のバイアス、c_*＝変調行列 C_ij（軸順 P, Pn, A, Dom）。
    """

    rate: float = 1.665e-2  # 全欲求共通の基準レート（/秒・課題5 B〔確定〕）
    p_t: float = 0.5  # T-tick 周期（秒・課題5 A）
    mult: float = 1.0  # 時間帯倍率（課題10・既定1.0）
    # 静穏時間の時間帯倍率は**軸ごとに違う**（設計式 mult_i(t)・#13）。
    #
    # 探索ほか3軸は 0.083。探索を深夜 1 時間に 1 回程度へ抑えるため、当時の平静の間隔 300 秒から 300÷3600 で
    # 出した。いまは平静で 2 時間なので、深夜は約 24 時間になる（記-al 決定 166）。
    #
    # REST だけは抑えず、逆に募らせる。設計（`設計詳細：発火・mood 機構` §82）が「REST の
    # 募りは別途バイアス＋時間帯倍率（夜高い）」と定めるためで、一律に掛けると正反対になる。
    # 3.0 は「深夜8時間（23〜7時）に必ず1回・2回は起きない」から出した。中立 mood での
    # 増分は毎秒 1.499e-5（rate × bias_rest）で、8時間ちょうど1回には 2.315 が要る。3.0 なら
    # 1.295 溜まって閾値を 30% 上回り、2回に必要な 4.63 には届かない。
    #
    # bond・safety は探索と同じ 0.083 のままにしてある。これらに適した値は
    # 検討していない（#13 は探索の頻度だけを見て決めた）。
    mult_quiet: float = 0.083
    mult_quiet_rest: float = 3.0
    # いま効いている REST の倍率（昼は `mult` と同じ 1.0）。静穏時間に
    # `effective_drive_cfg`（T 側）が `mult_quiet_rest` へ差し替える。
    mult_rest: float = 1.0
    learn: float = 1.0  # 学習倍率（課題10・既定1.0）
    epsilon: float = 0.001
    theta_fire: float = 1.0 - 0.001  # 発火閾値 Θ_fire = 1−ε
    discharge_q: float = 1.0 - 0.001  # 放電量 q = 1−ε（全放電）
    # 窓の外で捨てた声で、カメラに誰か居るときに足す量（情-p・2026-10-10・本人の決定）。知っている声なら BOND へ
    # 0.05（声 20 回に 1 回ほど）、知らない声なら SAFETY へ 0.10（10 回に 1 回ほど）。誰も居なければ足さない。
    # 以前は誰も見えないとき SEEKING へ 0.50 足し、家族の会話のあいだ声 2 つごとに検索した。
    voice_bond_nudge: float = field(
        default_factory=lambda: _float_env("DRIVE_VOICE_BOND_NUDGE", 0.05)
    )
    voice_safety_nudge: float = field(
        default_factory=lambda: _float_env("DRIVE_VOICE_SAFETY_NUDGE", 0.10)
    )
    # 家族の声がやんでから、BOND が発火して話しかけるまで待つ秒数（出-ff・2027-01-01・本人の決定 A）。声ひとつごとに BOND が
    # 上がるので、発火の線を越えるのはいつも話の最中だった。値の根拠は根拠台帳。
    talk_pause_sec: float = 30.0
    # 声で名前だけを聞いたときに BOND へ足す量（出-ch 段 3・2026-10-16・本人の決定サ）。返事はしないが、呼ばれたことで
    # 情動は動かす。居るか・声が当たるか・値は見ない。漏れ聞こえた声（`voice_bond_nudge`）と同じ量から始める〔仮〕。
    voice_name_bond_nudge: float = field(
        default_factory=lambda: _float_env("DRIVE_VOICE_NAME_BOND_NUDGE", 0.05)
    )

    # バイアス b_i（中立時 g_{D,i}=b_i・0〜1・仮値）
    bias_seeking: float = 1 / 120  # 平静で 2 時間（記-al 決定 166・2026-12-22 本人。前は 5 分）
    bias_safety: float = 1 / 120  # 平静で 2 時間（記-al 決定 163・2026-12-22 本人。前は 20 分）
    #: 平静の気分で自分から見回るときに見る定点の数（環-bo・2026-12-18・仮（本人の確認待ち）・`look_around_limit`）
    look_around_calm: int = 2
    look_around_most: int = 3  # どんな気分でもここまで（記-al 決定 163）
    bias_bond: float = 0.0028  # 平静で 6 時間（記-al 決定 160・2026-12-22 本人。前は 3 時間）
    bias_rest: float = 0.0009

    # Slice 2b：新Drive発火で自発ターンを起こすか（既定 on。旧 15 欲求の系は環-d で撤去）
    autonomous: bool = field(default_factory=lambda: _bool_env("DRIVE5_AUTONOMOUS", default=True))

    # 案Y：ターン完了時に軽量LLMで満たされた drive を発火時と同じ全放電で沈静化するか（既定 on＝新機能を前提）。
    satisfy_llm: bool = field(default_factory=lambda: _bool_env("DRIVE5_SATISFY_LLM", default=True))
    # 充足判定LLM を回すゲートの PAD 距離しきい値（drive 値でなく E の動きで判定・上下両方向）。
    satisfy_gate_pad_dist: float = field(
        default_factory=lambda: _float_env("DRIVE5_SATISFY_PAD_DIST", 0.2)
    )

    # 発火→自発ターンの内声（[D-行動選択]・行動は指定せず主LLM が O と文脈から選ぶ）。
    # env で上書きして改善できる（VOICE_SEEKING 等）。
    # 内声は「湧いた気持ち」だけを言う（情-e・2026-09-13）。理由の要求（「理由まで結論づけて」）
    # と相手を前提にする語（「結果を踏まえて話す」「相手へ働きかける」）は外した。自発なので
    # 許可も理由も要らない。以前は主LLM が存在しない理由（「誰か来た気配がする」）を作った。
    # 話しかける軸（bond）だけは話しかけ方を含める（出-at・本人の決定ア-2・2026-09-30）。
    # 「話してよいか」は相手への礼儀として尋ねるもので、自分が動くための許可ではない。理由は求めない。
    voice_seeking: str = field(
        default_factory=lambda: os.environ.get(
            "VOICE_SEEKING",
            # 記-ag 段 1（2026-11-25・本人の決定）：何を調べるかは決め打ちせず、記憶から選ぶ。言い回しは開発側の決定。
            # 例は書かない（知-ca・2026-12-20 本人「例を外して試してから入れる」）：「（試合の結果など）」があると、12/19〜20 の
            # 探索の 31 回とも Jev が試合を選んだ（確率 0.95）。外すと ニュース 19・試合 10・調べもの 2 に分かれた（jev-1.16.0）。
            # 外の情報量（まだ知らないこと）を取りに行く（記-al 決定 165・2026-12-22 本人）。
            "探索したい気持ちが湧いている。家族が気にかけていること、または世の中で新しく起きていることのうち、"
            "まだ知らないことを見に行く。したくなければ何もしなくてよい。",
        )
    )
    # 記-ag 段 2・段 3（2026-11-25）：先回りして調べた結果の知らせ待ち（`loop/prefetch`・どれも仮）。
    prefetch_default_hours: float = 12.0  # 古くなるまで（判定が返さなかったとき）
    prefetch_max_hours: float = 24.0  # 古くなるまでの上限
    prefetch_max_items: int = 10  # 知らせ待ちに置く数（古いほうから捨てる）
    prefetch_past_days: int = (
        3  # 出来事の日がこれより前なら置かない（出-ef・前の年の同じ日のページを置いた・仮）
    )
    prefetch_check_sec: float = 30.0  # T の輪が知らせ待ちを見に行く間隔（輪は 0.5 秒ごと）
    voice_rest: str = field(
        default_factory=lambda: os.environ.get(
            "VOICE_REST",
            "休みたい。静かにする。",
        )
    )
    voice_bond: str = field(
        default_factory=lambda: os.environ.get(
            "VOICE_BOND",
            "誰かと居たい、認めてもらいたい気持ちが湧いている。"
            "居れば、驚かせないよう丁寧に、短く話しかける。まず話してよいかを尋ねる一言から。"
            "居なければ何もしなくてよい。",
        )
    )
    voice_safety: str = field(
        default_factory=lambda: os.environ.get(
            "VOICE_SAFETY",
            # 外の不確実性（いまどうなっているか分からないもの）を確かめる（記-al 決定 165・2026-12-22 本人）。
            "確かめたい気持ちが湧いている。家族の身の回り（部屋、天気、気をつけたほうがよい知らせ）のうち、"
            "前に見てから時間がたって、いまどうなっているか分からないものを確かめる。",
        )
    )

    # 変調行列 C_ij（各欲求の [P, Pn, A, Dom]・絶対値≤1.0・仮値）
    c_seeking: tuple[float, float, float, float] = (0.0, -0.5, 1.0, 0.4)
    # 沈むと見に行くのが減り、嬉しいと増える（記-al 決定 75・163）。前は逆の向きだった。
    c_safety: tuple[float, float, float, float] = (0.0, -0.375, 0.0, 0.5)
    # 嬉しいほど話しかけたくなり、嫌なことがあるとためらう（記-al 決定 8・113・160）。前は逆の向きだった。
    c_bond: tuple[float, float, float, float] = (1.0, -0.5, 0.0, 0.25)
    c_rest: tuple[float, float, float, float] = (-0.68, -0.68, -0.68, 0.0)
    # 自尊が低いほど、つながりを求めて BOND が速く溜まる（記-al 決定 18・159・2026-12-22 本人「強い」）。自尊が `esteem_calm`
    # のとき平静の 6 時間になる。`esteem_floor` より下では、それ以上速くしない（0 に近づくと際限なく速くなるため・仮）。
    c_bond_esteem: float = -0.7
    esteem_calm: float = 0.7
    esteem_floor: float = 0.2

    def mult_for(self, axis: str) -> float:
        """その軸に掛ける時間帯倍率を返す。

        時計は見ない。静穏時間かどうかの判定は T が持ち（`loop/tonic.py` の
        `effective_drive_cfg`）、ここは差し替え済みの値を軸名で引くだけにする。
        """
        return self.mult_rest if axis == "rest" else self.mult
