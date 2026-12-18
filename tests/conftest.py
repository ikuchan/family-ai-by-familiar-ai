"""Global pytest configuration for familiar-ai."""

from __future__ import annotations

import os
import time

# Must be set before any familiar_agent imports so Database singleton picks up correct URL.
os.environ.setdefault("FAMILIAR_EMBEDDING_PREWARM", "0")
# 埋め込みのモデルは CPU に載せる（`store/embedding._EmbeddingModel` の説明どおり・2026-11-02）。自動に任せると GPU に
# 載せようとし、GPU の初期化に失敗した worker はゼロのベクトルへ縮退して、埋め込みを確かめるテストが揺れた（機体の
# NVIDIA のドライバとライブラリの版が合わず `nvmlInit` が失敗・`test_the_embedding_is_recomputed`）。
os.environ.setdefault("EMBEDDING_DEVICE", "cpu")

# 並列実行（pytest-xdist）ではワーカーごとに別 DB を使う。autouse の clean_db が
# 共有テーブルを truncate するため、1 DB を並列共有すると互いにデータを消し合う。
# `PYTEST_XDIST_WORKER`（gw0/gw1…）を DB 名に反映し、非並列（未設定/master）は従来の
# `familiar_test` を使う。DATABASE_URL は Database singleton が import 時に拾うので、
# familiar_agent の import より前にここで確定させる。
_PG_HOST = "postgresql://familiar:familiar@localhost:5433"
_BASE_DB = "familiar_test"
_WORKER = os.environ.get("PYTEST_XDIST_WORKER")
_DB_NAME = f"{_BASE_DB}_{_WORKER}" if (_WORKER and _WORKER != "master") else _BASE_DB
os.environ["DATABASE_URL"] = f"{_PG_HOST}/{_DB_NAME}"
# 本物の `.env` を読ませない（環-aj・2026-10-11）。`config.py` の import が読んでいて、`STT_SAVE_AUDIO` が漏れ、
# テストの音が本物の録音の置き場を最新 20 本ぶん押し出していた。`familiar_agent` の import より前に立てる。
os.environ["FAMILIAR_SKIP_DOTENV"] = "1"
# 録音を残す期限（環-bi A3・`STTConfig.save_audio_until`）を試験では切る。残っていると本物の置き場へ書く。
os.environ["STT_SAVE_AUDIO_UNTIL"] = ""

import psycopg2  # noqa: E402
import pytest  # noqa: E402

from tests import _db_guard  # noqa: E402

# 接続の口に番人を置く（環-ae）。テスト DB 以外へは、どの道を通っても接続する前に拒む。
_db_guard.install()

_TEST_DB_URL = os.environ["DATABASE_URL"]


def _ensure_worker_db_and_schema() -> None:
    """ワーカー別 DB を用意し schema を張る（非並列の base DB は作成不要）。

    無ければ `familiar_test` へ管理接続して `CREATE DATABASE`（familiar は CREATEDB 権限）。
    並列起動時は複数ワーカーが同時に template1 を触って `being accessed` になり得るので
    retry する。作成後 apply_migrations で全 schema を張る（直接 psycopg2 で引くテストが
    最初に来ても表があるように、遅延適用でなくここで確定させる）。
    """
    if _DB_NAME != _BASE_DB:
        for attempt in range(10):
            try:
                admin = psycopg2.connect(f"{_PG_HOST}/{_BASE_DB}")
                admin.autocommit = True
                with admin.cursor() as cur:
                    cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (_DB_NAME,))
                    if not cur.fetchone():
                        cur.execute(f'CREATE DATABASE "{_DB_NAME}"')
                admin.close()
                break
            except psycopg2.Error:
                time.sleep(0.3 * (attempt + 1))
        else:
            return  # 作成できなければ諦める（そのワーカーの DB テストは失敗する）
    from familiar_agent.db_migrations import apply_migrations, default_migration_dir

    conn = psycopg2.connect(_TEST_DB_URL)
    apply_migrations(conn, default_migration_dir())
    conn.commit()
    conn.close()


try:
    _ensure_worker_db_and_schema()
except psycopg2.Error:
    # DB が起動していないときは収集ごと落とさない（DB を使わない純テストは走れる）。
    # DB を使うテストは autouse clean_db／各テストの接続で従来どおり失敗する。
    pass

# Reserved person IDs (mirrors migration 010)
_AGENT_SELF_ID = "00000000-0000-0000-0000-000000000000"
_DEFAULT_PERSON_ID = "00000000-0000-0000-0000-000000000001"

_TRUNCATE_TABLES = [
    "arbiter_records",
    "timers",
    "recognition_embeddings",
    "situated_memories",
    "obs_embeddings",
    "memory_jobs",
    "memory_events",
    "observations",
    "persons",
    "mental_state_log",
    "agent_state",
    # 平均中心化の mu。残ると次のテストの問いが中心化されて向きが変わる（環-ag）。
    "embedding_means",
    "geo_places",  # 端末の居場所の市区町村（083）
    "expectation_gaps",  # 反応ごとの期待との差（084・設計方針_自尊と期待 の第 1 段）
    "testdata_ki_an_recall_eval",  # 記-an の想起の評価の試験用データ（086）
    "testdata_de_eh_wake_labels",  # 出-eh の起きなかった声の判定の試験用データ（088）
]


def _reset_db_singleton() -> None:
    """Close and clear the Database singleton so the next test gets a fresh connection."""
    try:
        import familiar_agent.db as db_module

        with db_module._INSTANCE_LOCK:
            if db_module._INSTANCE is not None:
                try:
                    db_module._INSTANCE.close()
                except Exception:
                    pass
                db_module._INSTANCE = None
    except Exception:
        pass


def _truncate_all() -> None:
    """Truncate all test data tables. Silently skips tables that don't exist yet."""
    try:
        conn = psycopg2.connect(_TEST_DB_URL)
        conn.autocommit = True  # each statement is its own transaction
        with conn.cursor() as cur:
            for table in _TRUNCATE_TABLES:
                try:
                    cur.execute(f"TRUNCATE TABLE {table} CASCADE")
                except Exception:
                    pass  # table may not exist yet
            # Re-insert reserved persons removed by TRUNCATE CASCADE
            now = "2026-01-01T00:00:00"
            for pid, name, display in [
                (_AGENT_SELF_ID, "__self__", "Agent self"),
                (_DEFAULT_PERSON_ID, "default", "Default Person"),
            ]:
                try:
                    cur.execute(
                        "INSERT INTO persons (id, name, display_name, created_at, updated_at) "
                        "VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                        (pid, name, display, now, now),
                    )
                except Exception:
                    pass
        conn.close()
    except Exception:
        pass


def assert_database_url_untouched() -> None:
    """`DATABASE_URL` がテスト DB のままか。違えば**その場で落とす**（環-r・2026-09-19）。

    `reload_env()` が本物の `.env` を読み、`DATABASE_URL` が本番（5432）に変わったまま後のテストが走り、
    本番 `familiar_ai` に 168 行の観測が書かれた（00:22〜01:21 JST・片付け済み）。テストは
    `os.environ["DATABASE_URL"]` から直に接続するものが多く、変わった瞬間から本番へ書く。番人は
    各テストの後ろで見て、変えたテストの名前で落とす（次のテストが本番へ書く前に止める）。
    """
    now = os.environ.get("DATABASE_URL")
    if now != _TEST_DB_URL:
        os.environ["DATABASE_URL"] = _TEST_DB_URL  # 後ろのテストを守ってから落とす
        raise RuntimeError(
            f"DATABASE_URL がテスト中に変わった（本番へ書く前に止めた）：{now!r} → テスト DB に戻した。"
            "本物の .env を読み込んだテストを直す（reload_env／load_dotenv に path を渡す・_base_env_path を差し替える）"
        )


@pytest.fixture(autouse=True)
def clean_db():
    """Isolate each test: reset singleton + truncate tables before and after."""
    _reset_db_singleton()
    _truncate_all()
    _forget_credit_cache()
    yield
    assert_database_url_untouched()  # 本番へ書く前に止める（環-r）
    _db_guard.assert_no_blocked_connection()  # テスト DB 以外へつなごうとしたら落とす（環-ae）
    _reset_db_singleton()  # close open transactions before TRUNCATE
    _truncate_all()
    _forget_credit_cache()


def _forget_credit_cache() -> None:
    """残高切れの「知らせたい」のプロセスの写しを捨てる（`agent_state` を空にするのと揃える・環-z）。"""
    from familiar_agent.core import credit

    credit.forget_cache()


@pytest.fixture(autouse=True)
def _fresh_voice_guard(monkeypatch):
    """声の番人（プロセスで 1 つ）を試験ごとに作り直す。前の試験が鳴らした声の、話し終えた時刻（`spoke_until`）が
    次の試験の声の門に効かないように（出-ev・見直しの指摘）。"""
    from familiar_agent import voice_guard

    monkeypatch.setattr(voice_guard, "_SHARED_VOICE_GUARD", None)
    yield


@pytest.fixture(autouse=True)
def _measure_log_in_tmp(tmp_path, monkeypatch):
    """計測ログ（`rest_logs/measure.log`）を試験ごとの一時 dir に向ける。

    層 3（`rest_settings.adjust_settings`）は `measure.read_rows()`／`rotate()` を既定の場所
    （`~/.cache/familiar-ai`）で呼ぶ。向け先を変えないと、全体テストが**実機の計測ログを読んで
    改名する**（2026-09-14・19:53 と 20:33 に 2 回起きた）。`setup(base_dir=…)` を自分で呼ぶ
    試験はそちらが優先される。
    """
    from familiar_agent.core import measure

    monkeypatch.setattr(measure, "default_base_dir", lambda: tmp_path)
    yield


class _HashRuri:
    """Ruri の偽物。文から決まる 768 個の数値（正規化済み）を返す。同じ文には同じ数値。"""

    def encode(self, texts, **_kw):
        import hashlib

        import numpy as np

        out = []
        for t in texts:
            seed = int.from_bytes(hashlib.sha256(t.encode("utf-8")).digest()[:8], "little")
            v = np.random.default_rng(seed).standard_normal(768).astype(np.float32)
            out.append(v / np.linalg.norm(v))
        return np.array(out, dtype=np.float32)


@pytest.fixture(autouse=True)
def _fake_ruri(monkeypatch):
    """全体テストでは本物の Ruri を読み込まない（記-y）。

    記録を書く道と想起が Ruri を呼ぶので、差し替えないと並列のワーカーごとに Ruri（CPU なら fp32 で
    約 1.2 GB）を読み込み、メモリが足りなくなる。読み込みの失敗を見る試験は、自分で `_load` を差し替える。
    """
    from familiar_agent.store.embedding import _RuriModel

    monkeypatch.setattr(_RuriModel, "_load", lambda self: _HashRuri())
    yield


@pytest.fixture(autouse=True)
def _no_real_camera_thread(monkeypatch):
    """`CameraTool` を作っても、本物の裏方スレッド（映像の取り込み）を立てない。

    `CameraTool` は作った瞬間にスレッドを立てて映像の接続を開きに行く。届かないアドレスで作る
    試験が 1 件ごとに 1 本（計 17 本）を残し、30 秒の時間切れがプロセスの終了と重なると、全件通過の
    あとに終了コード 134 で落ちた（2026-09-25・全体テストで 3 回・`test_no_real_camera_thread_in_tests.py`）。
    """
    from familiar_agent.tools.camera import CameraTool

    monkeypatch.setattr(CameraTool, "start", lambda self: None)
    # 古い画像を消す裏の仕事も立てない（環-bc）。試験の中で本物の画像の置き場（`~/.familiar_ai/captures`）を消さない。
    monkeypatch.setattr(CameraTool, "_start_prune", lambda self: None)
    yield


@pytest.fixture(autouse=True)
def _no_real_pw_play(monkeypatch):
    """試験では `pw-play` を「無い」側に倒す（知-ak-ろ 段 4）。

    機体に本物の `pw-play` があると、PortAudio を差し替えた試験も子のプロセスで本当に鳴らしにいく。
    `pw-play` の道を見る試験（`test_play_with_pw_play.py`）は、自分で差し替え直す。

    既定の出口を聞く `wpctl` も呼ばない（知-ak-に）。試験を回す端末が遠隔デスクトップの環境を持つと、
    その口を見にいく。
    """
    from familiar_agent.tools import tts

    monkeypatch.setattr(tts, "_pw_play_binary", lambda: None)
    monkeypatch.setattr(tts, "_sink_state", lambda: "試験の出口")
    # 音の機器の名前は空にする（2026-11-23 に `.env` から config へ移して、既定が "YVC-300" になった）。空でないと、試験が
    # 手元の本物の機器の一覧（PortAudio）を読み、機体ごとに結果が変わる。名前を見る試験は、自分で差し替え直す。
    from familiar_agent.config import AgentConfig

    monkeypatch.setattr(AgentConfig, "audio_device", "")
    yield


@pytest.fixture(autouse=True)
def _no_real_sounddevice_play(monkeypatch):
    """試験では、本物の sounddevice でも鳴らさない（`pw-play` を外したあとの道・環-aw 第 1 段 項目 5）。

    考えているの子に入ると待ちの電子音が立つ。求めを開いたまま終わるループの試験が、機械音 A を本物の機器で
    鳴らしにいった（2026-11-09・ループの試験 186 本で 140 回）。偽の `sounddevice` を差し込む試験は
    `sys.modules` ごと替えるので、この差し替えに触れない。
    """
    try:
        import sounddevice as sd
    except Exception:  # noqa: BLE001  # 入っていない機体では、鳴らす道がもともと無い
        yield
        return
    monkeypatch.setattr(sd, "play", lambda *a, **k: None)
    monkeypatch.setattr(sd, "wait", lambda *a, **k: None)
    yield


@pytest.fixture(autouse=True)
def _tests_open_the_window(request, monkeypatch):
    """ループの仕組みを確かめる試験では、会話入力の窓の判定を「受けて窓を開ける」にする（出-au 段 1-2）。

    出-au で、キーボードも名前（ウェイクワード）が無ければ窓の外として捨てるようにした。ループの試験の多くは
    名前の無い素の文を `push_utterance` に渡しており、以前のキーボードの扱い（いつでも受けて窓を開ける）を
    前提にしている。門そのものを確かめる試験は `@pytest.mark.real_window`（ファイルなら `pytestmark`）を付けて、
    本物の判定を使う。
    """
    if request.node.get_closest_marker("real_window") is not None:
        yield
        return
    from familiar_agent.loop.event_loop import InformationProcessing

    async def _admits(self, trigger):
        await self._paju().open_window(self._arrival(trigger))
        return True

    monkeypatch.setattr(InformationProcessing, "_wake_window_admits", _admits)
    yield


def silence(ip, req) -> None:
    """黙っている依頼を、ループの状態図に置く（環-aw 第 2 段 項目 4・持ち主は状態図）。

    状態図の `hush_with` を通るので、黙っているへ移り、控え（テスト DB の `agent_state`）も書く。期限を過ぎた依頼では
    黙らない。非同期の試験の中からは呼べないので、そこでは `await ip._paju().hush_with(req)` を使う。
    """
    import asyncio

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(ip._paju().hush_with(req))
        return
    raise RuntimeError("非同期の試験では await ip._paju().hush_with(req) を使う")


@pytest.fixture(autouse=True)
def _async_stuck_guard(monkeypatch):
    """`asyncio.run` が終わらなければ、待っていたタスクの場所を載せて失敗させる（環-aa・2026-09-26）。

    全体テストが 14 回中 3 回、`test_event_loop.py` の別々の試験で 120 秒の上限に達して止まった。止まったときに
    生きていたのはメインのスレッドだけで、**どのタスクが何を待っていたかは残らなかった**（再現を狙った 9 回では
    出なかった）。次に止まったとき必ず原因が残るようにする。秒数は `TEST_ASYNC_STUCK_SEC`（既定 90・pytest の
    上限 120 より短く）。pytest-asyncio の試験（`asyncio.run` を使わない）は包まない。
    """
    import asyncio
    import io

    real_run = asyncio.run

    def guarded(main, *args, **kwargs):
        async def guard():
            task = asyncio.ensure_future(main)
            limit = float(os.environ.get("TEST_ASYNC_STUCK_SEC", "90"))
            done, _ = await asyncio.wait({task}, timeout=limit)
            if done:
                return task.result()
            trace = io.StringIO()
            for t in asyncio.all_tasks():
                if t is asyncio.current_task():
                    continue
                trace.write(f"-- {t!r:.200}\n")
                t.print_stack(limit=15, file=trace)
            task.cancel()
            await asyncio.wait({task}, timeout=1.0)
            raise TimeoutError(
                f"asyncio.run が {limit:g} 秒で終わらなかった。待っていたタスク：\n{trace.getvalue()}"
            )

        return real_run(guard(), *args, **kwargs)

    monkeypatch.setattr(asyncio, "run", guarded)
    yield
