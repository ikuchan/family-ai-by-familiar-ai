"""O（観測）の読み出し層。

課題8 v0.6 で「層は生 SQL や WHERE を受けず、取り出しパターンごとの専用メソッドで
構造化値を受ける」と決めた。取り出しのパターンは3つある。

- **軸ごと**       面（situated）を、軸（関連・時間・感情・語）ごとの近い順に読む（`by_vector` など）
- **向き**         向きで読む（記憶の木の要約・畳み込みの材料。記-u で種類の列を落とし、向きだけで見分ける）
- **by_date**      日付・周期で読む（日ごとの一覧、その日の観測、記念日）

**層は採点も想起判断も持たない**（[D-データモデル]）。想起スコアは層の外（W の構築）
で付ける。ここに `min_score` や5軸の採点を持ち込むと、ストアの実体が機構へ漏れる。
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from datetime import date, datetime
from typing import Any

import numpy as np

from ..db import vec_to_sql
from ..emotion_pad import label_from_pad, pad_to_search_vector
from ..mood_register import MoodPAD
from ..person_memory_manager import AGENT_SELF_ID
from ..store import clock
from .context import StoreContext, viewpoint_of
from ..core.dates_from_now import absolutize
from ..core.heard import HEARD_DIRECTION
from .relations import KIND_UNCLASSIFIED, RelationStore, drop_replacements, not_hidden
from .embedding import _decode_vector, _encode_vector

logger = logging.getLogger(__name__)

_THUMB_SIZE = (320, 240)  # 画像は保存前にこの大きさへ縮小する（memory.py からの移動）


def _encode_image(image_path: str) -> str | None:
    try:
        import base64, io
        from PIL import Image

        with Image.open(image_path) as img:
            img.thumbnail(_THUMB_SIZE, Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="JPEG", quality=60)
            return base64.b64encode(buf.getvalue()).decode()
    except Exception as e:
        logger.warning("Failed to encode image %s: %s", image_path, e)
        return None


class ObservationStore:
    """O（観測）の持ち主。読み出しと書き込みの両方を持つ。

    使うものは文脈（`StoreContext`）から受け取り、層をまたぐ依存は引数で受け取る。
    保存の一部として situated の更新と（撤去予定の）意味層への投影を起こすので、
    その2つを渡してもらう。
    """

    def __init__(self, ctx: StoreContext, *, situated: Any, ruri: Any = None) -> None:
        self._ctx = ctx
        self._situated = situated
        # 2 つめの頭 Ruri の符号化器（記-y）。無ければ Ruri の数値を書かない。
        self._ruri = ruri

    def by_vector(
        self,
        query_vector_sql: str,
        n: int,
        *,
        exclude_ids: list[str] | None = None,
    ) -> list[dict]:
        """situated 相関のコサイン順に n 件読む。**採点も足切りもしない**。

        返り行の `score` は**生のコサイン**で、5軸の合成スコアではない。合成と
        その足切りは W の構築（想起）の仕事で、層は持たない（[D-データモデル]）。
        呼び出し側は足切りを課すぶんだけ n を増やして取り、採点後に絞る。

        `query_vector_sql` は pgvector の文字列表現を受け取る。ベクトルの作り方
        （視点合成・平均中心化）は呼び出し側の責任で、層は受け取った表現で引くだけ。
        """
        live = not_hidden("o")
        # 自分が出した検索が自分自身を拾わないようにする（id で狭く除外する）。
        exclude_clause = "AND NOT (o.id = ANY(%s))" if exclude_ids else ""
        # situated を引くのは**視点**（`default` は視点でないので `__self__` へ寄る）。
        params: list = [query_vector_sql, self._ctx.viewpoint]
        if exclude_ids:
            params.append(list(exclude_ids))
        params += [query_vector_sql, n]
        # dumb 層は失敗を握り潰さない。例外は呼び出し側（recall）へ上げ、そこで方針
        # （loud に残す・degrade して []・keyword_fallback へ流さない）を持つ。0件と
        # 失敗を `[]` で混同すると、壊れた埋め込みパイプラインが keyword 検索で動いて
        # 見える masking になるため（棚卸し A1）。
        with self._ctx.lock:
            conn = self._ctx.conn()
            with conn.cursor() as cur:
                # **1観測1候補へ畳む**（047）。同じ記憶に複数の面が立つので、
                # 畳まないと K の枠を1つの記憶が複数食う。代表は**最もコサインの
                # 高い面**＝その問いに最も強く届く関係で代表させる。束ね方を変える
                # なら（noisy-OR 等）ここだけを直す。
                cur.execute(
                    f"""
                    SELECT o.id, o.timestamp,
                           o.direction, o.emotion, o.image_path, o.parent_id,
                           s.id AS facet_id, s.person_id, s.relation_key,
                           COALESCE(s.content, o.content) AS content,
                           COALESCE(o.groundedness_g0, 1.0) AS groundedness_g0,
                           COALESCE(s.groundedness_n, 0) AS groundedness_n,
                           s.last_recalled_at,
                           o.emotion_p, o.emotion_pn, o.emotion_a, o.emotion_dom,
                           1 - (s.vector <=> %s::vector) AS score
                    FROM situated_memories s
                    JOIN observations o ON o.id = s.obs_id
                    WHERE s.person_id = %s
                      AND {live}
                      {exclude_clause}
                    ORDER BY s.vector <=> %s::vector
                    LIMIT %s
                    """,
                    params,
                )
                return list(cur.fetchall())

    def by_words(
        self,
        words: list[str],
        n: int,
        *,
        exclude_ids: list[str] | None = None,
    ) -> list[dict]:
        """**その語を含む**記録を新しい順に n 件読む（記-k・2026-09-21）。採点も足切りもしない。

        ベクトルの列とは**別の列**である。埋め込みは文全体の似かたを見るので、問いの形
        （「覚えてる？」）に引かれ、中身の語（本・キャンプ）では引けない。実機 15:58 に、
        5 分前の自分の発話が 822 位（類似 0.235）で候補にも入らなかった。ここはその取りこぼしを
        拾う口で、並べ方（軸ごとの順位による底上げ）は `core/keyword_rules.rank_boost` が持つ。

        語は**部分一致**で見る（日本語を語に切る仕組みは DB に無い）。「本」が「日本」にも
        当たるが、後段の採点（時間・根づき）で沈む（実測では上位 7 件に雑音 0 件）。
        """
        if not words:
            return []
        live = not_hidden("o")
        like = " OR ".join(["COALESCE(s.content, o.content) LIKE %s"] * len(words))
        exclude_clause = "AND NOT (o.id = ANY(%s))" if exclude_ids else ""
        params: list = [self._ctx.viewpoint, *[f"%{w}%" for w in words]]
        if exclude_ids:
            params.append(list(exclude_ids))
        params.append(n)
        with self._ctx.lock:
            conn = self._ctx.conn()
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT o.id, o.timestamp,
                           o.direction, o.emotion, o.image_path, o.parent_id,
                           s.id AS facet_id, s.person_id, s.relation_key,
                           COALESCE(s.content, o.content) AS content,
                           COALESCE(o.groundedness_g0, 1.0) AS groundedness_g0,
                           COALESCE(s.groundedness_n, 0) AS groundedness_n,
                           s.last_recalled_at,
                           o.emotion_p, o.emotion_pn, o.emotion_a, o.emotion_dom,
                           0.0 AS score
                    FROM situated_memories s
                    JOIN observations o ON o.id = s.obs_id
                    WHERE s.person_id = %s
                      AND {live}
                      AND ({like})
                      {exclude_clause}
                    ORDER BY o.timestamp DESC
                    LIMIT %s
                    """,
                    params,
                )
                return list(cur.fetchall())

    def word_counts(self, words: list[str]) -> "tuple[dict[str, int], int]":
        """語ごとの当たり数と、自分の面の総数を一度に返す（記-k・2026-09-21）。

        ありふれすぎる語を落とすために使う（`core/keyword_rules.drop_common`）。割合で見るので
        母数が要る。**当たり数と母数を別々に数えると、そのあいだに記録が増えて食い違う**ので、
        1 回のクエリで両方を取る。

        数え方は `by_words` と同じ部分一致で、隠れている記録は母数からも外す。
        """
        live = not_hidden("o")
        if not words:
            filters = ""
            params: list = [self._ctx.viewpoint]
        else:
            filters = ", " + ", ".join(
                [
                    f"COUNT(*) FILTER (WHERE COALESCE(s.content, o.content) LIKE %s) AS w{i}"
                    for i in range(len(words))
                ]
            )
            params = [*[f"%{w}%" for w in words], self._ctx.viewpoint]
        with self._ctx.lock:
            conn = self._ctx.conn()
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT COUNT(*) AS total{filters}
                    FROM situated_memories s
                    JOIN observations o ON o.id = s.obs_id
                    WHERE s.person_id = %s
                      AND {live}
                    """,
                    params,
                )
                row = cur.fetchone() or {}
        counts = {w: int(row.get(f"w{i}", 0) or 0) for i, w in enumerate(words)}
        return counts, int(row.get("total", 0) or 0)

    def by_time(
        self,
        reference_epoch: float,
        n: int,
        *,
        exclude_ids: list[str] | None = None,
    ) -> list[dict]:
        """**基準時刻に近い順**に n 件読む（時間軸の一次絞り）。採点も足切りもしない。

        軸が表すのは「新しいこと」ではなく**基準時刻からの隔たり**である。既定では基準が
        「いま」なので結果として新しさになるが、それは特別な場合にすぎない。調停が人の
        言葉から基準を動かせる（「去年の夏の話」）ので、**基準の前後どちらからも取る**。
        片側だけでは、基準より後の記録を取りこぼす。

        並べ替えの鍵は**作られた日（`o.timestamp`）だけ**（2026-09-14・記-a-ろ-い）。時刻の
        役割を分けた——作られた日は「いつ起きたか」で、採点の t・この一次想起・時期の指定に使う。思い出した時（`s.last_recalled_at`）は「いつ思い出したか」で、
        関連想起（拡散）の並びにだけ使い、ここでは見ない。以前は「古いが最近使った記憶」を
        候補に入れるために思い出した時も鍵にしていた（強化B）が、直近は W の「直近のやりとりの
        枠」（記-h）が無条件に載せるので要らない。時期の指定（基準時刻を過去へ動かす）も同じ鍵で「その頃の出来事」を集める。

        どの向きも索引を端から辿るだけなので、全走査にならない。返り行は `by_vector` と
        同じ列に揃える（関連は呼び出し側が `situated_cosines` で補う）。
        """
        keys = ["o.timestamp"]  # 作られた日だけ
        live = not_hidden("o")
        exclude_clause = "AND NOT (o.id = ANY(%s))" if exclude_ids else ""
        columns = """o.id, o.timestamp,
                     o.direction, o.emotion, o.image_path, o.parent_id,
                     s.id AS facet_id, s.person_id, s.relation_key,
                     COALESCE(s.content, o.content) AS content,
                     COALESCE(o.groundedness_g0, 1.0) AS groundedness_g0,
                     COALESCE(s.groundedness_n, 0) AS groundedness_n,
                     s.last_recalled_at,
                     o.emotion_p, o.emotion_pn, o.emotion_a, o.emotion_dom"""

        def _one(key: str, cmp: str, order: str) -> tuple[str, list]:
            params: list = [self._ctx.viewpoint]
            if exclude_ids:
                params.append(list(exclude_ids))
            params += [reference_epoch, n]
            sql = f"""
                SELECT {columns}
                FROM situated_memories s
                JOIN observations o ON o.id = s.obs_id
                WHERE s.person_id = %s
                  AND {live}
                  AND {key} IS NOT NULL
                  {exclude_clause}
                  AND {key} {cmp} to_timestamp(%s)
                ORDER BY {key} {order}
                LIMIT %s
            """
            return sql, params

        rows: dict[str, dict] = {}
        with self._ctx.lock:
            conn = self._ctx.conn()
            with conn.cursor() as cur:
                for key in keys:
                    for cmp, order in (("<=", "DESC"), (">", "ASC")):
                        sql, params = _one(key, cmp, order)
                        cur.execute(sql, params)
                        for r in cur.fetchall():
                            # 畳む鍵は**面**（案3）。同じ出来事の別の面は別の候補である。
                            rows.setdefault(r["facet_id"], dict(r))

        # 基準に近い順へ整え、n 件に絞る（採点はしない）。
        def _distance(row: dict) -> float:
            stamp = row.get("timestamp")
            if stamp is None:
                return float("inf")
            try:
                return abs(reference_epoch - stamp.timestamp())
            except Exception:  # noqa: BLE001
                return float("inf")

        return sorted(rows.values(), key=_distance)[:n]

    def by_ids(self, ids: list[str]) -> list[dict]:
        """記録を id で読む（隠した記録は読まない）。返り行は `by_time` と同じ列（出-es）。

        想起は、いまの求めの開いた記録を、どの軸にも拾われなくても候補に入れるのに使う。
        """
        if not ids:
            return []
        sql = f"""
            SELECT o.id, o.timestamp,
                   o.direction, o.emotion, o.image_path, o.parent_id,
                   s.id AS facet_id, s.person_id, s.relation_key,
                   COALESCE(s.content, o.content) AS content,
                   COALESCE(o.groundedness_g0, 1.0) AS groundedness_g0,
                   COALESCE(s.groundedness_n, 0) AS groundedness_n,
                   s.last_recalled_at,
                   o.emotion_p, o.emotion_pn, o.emotion_a, o.emotion_dom
            FROM situated_memories s
            JOIN observations o ON o.id = s.obs_id
            WHERE s.person_id = %s
              AND {not_hidden("o")}
              AND o.id = ANY(%s)
        """
        with self._ctx.lock:
            conn = self._ctx.conn()
            with conn.cursor() as cur:
                cur.execute(sql, [self._ctx.viewpoint, list(ids)])
                return [dict(r) for r in cur.fetchall()]

    def by_emotion(
        self,
        mood_vector_sql: str,
        n: int,
        *,
        exclude_ids: list[str] | None = None,
    ) -> list[dict]:
        """**いまの気分に近い順**に n 件読む（感情軸の一次絞り）。採点も足切りもしない。

        感情の距離 D²=Σ λ_i (logit(x_obs)-logit(x_mood))² は**ロジット空間の重み付き
        ユークリッド距離**なので、√λ を畳み込んだ4次元の点（`emotion_vec`）を持てば、
        pgvector の L2 距離（`<->`）がそのまま D になる。

        出発点は**そのターンの気分**で、気分が動けば候補も変わる。活性軸を一次絞りから
        外したのは出発点も記録の値も動かないためで、この軸はその点が違う。

        `mood_vector_sql` は pgvector の文字列表現。作り方（ロジット・√λ 畳み込み）は
        呼び出し側の責任で、層は受け取った表現で引くだけ（`by_vector` と同じ約束）。
        返り行は他の軸と同じ列に揃える（関連は呼び出し側が補う）。
        """
        live = not_hidden("o")
        exclude_clause = "AND NOT (o.id = ANY(%s))" if exclude_ids else ""
        # 並べ替えの式を SELECT へ出した（畳み込みのため）ので、気分ベクトルが先頭に来る。
        params: list = [mood_vector_sql, self._ctx.viewpoint]
        if exclude_ids:
            params.append(list(exclude_ids))
        params.append(n)
        with self._ctx.lock:
            conn = self._ctx.conn()
            with conn.cursor() as cur:
                # **面ごとに返す**（案3）。感情の距離は出来事が持つ（`o.emotion_vec`）ので
                # 面ごとに差は無いが、根づきの `n` と時間の起点は面ごとに違う。畳むと、
                # どの面を通って思い出したかが消える。
                cur.execute(
                    f"""
                    SELECT o.id, o.timestamp,
                           o.direction, o.emotion, o.image_path, o.parent_id,
                           s.id AS facet_id, s.person_id, s.relation_key,
                           COALESCE(s.content, o.content) AS content,
                           COALESCE(o.groundedness_g0, 1.0) AS groundedness_g0,
                           COALESCE(s.groundedness_n, 0) AS groundedness_n,
                           s.last_recalled_at,
                           o.emotion_p, o.emotion_pn, o.emotion_a, o.emotion_dom,
                           o.emotion_vec <-> %s::vector AS _d
                    FROM situated_memories s
                    JOIN observations o ON o.id = s.obs_id
                    WHERE s.person_id = %s
                      AND {live}
                      AND o.emotion_vec IS NOT NULL
                      {exclude_clause}
                    ORDER BY _d
                    LIMIT %s
                    """,
                    params,
                )
                return list(cur.fetchall())

    def content_novelty(self, mem_vec, conn, *, k: int, default: float) -> float:
        """内容の新規性 novelty ∈ [0,1]（課題5 v0.26）。

        **視点は常に AGENT_SELF**（g0/A はエージェント自身の根づき・高ぶり・話者ではない）。
        内容を AGENT_SELF 視点で situate し、AGENT_SELF スコープの situated 近傍 K 件の
        コサイン平均の裏返し（1−平均）＝関連 r の鏡。近傍が K 未満なら既定（初期の横並びを避ける）。
        自己認識の記録（向き「内省」）は母集合から除く（記-u 段 4 で種類から向きへ移した）。
        """
        try:
            v_sit = self._situated.situate(mem_vec, conn)
            q_sql = vec_to_sql(v_sit.tolist())
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT 1 - (s.vector <=> %s::vector) AS c "
                    "FROM situated_memories s JOIN observations o ON o.id = s.obs_id "
                    f"WHERE s.person_id = %s AND o.direction <> '内省' AND {not_hidden('o')} "
                    "ORDER BY s.vector <=> %s::vector LIMIT %s",
                    (q_sql, AGENT_SELF_ID, q_sql, k),
                )
                cosines = [float(row["c"]) for row in cur.fetchall()]
        except Exception as e:
            logger.warning("content_novelty failed, using default: %s", e)
            return default
        if len(cosines) < k:
            return default
        return max(0.0, min(1.0, 1.0 - sum(cosines) / len(cosines)))

    #: ふだんの近さを測るのに要る、その人が話した言葉の件数（仮・2026-12-20）。
    USUAL_MIN_SAID = 10

    def person_profile(self, person_id: str, conn) -> "dict | None":
        """その人の面の記憶全体の要約（情-t・`設計方針_感情の見立て` の決定 (2)、(3)）。

        返りは `n`（件数）、`centroid`（意味の平均）、`usual` と `spread`（その人が話した言葉の面ひとつひとつと平均との
        コサインの平均と散らばり）、`pad`（測った記憶の感情の平均・測った記憶が無ければ平静）。2 件未満なら None。件数、
        平均、感情の平均は、自己認識の記録（向き「内省」）と隠した記録を除く（`content_novelty` と同じ母集合の決め方）。
        測っていない回は平静の既定値そのもので書かれていることがある（`agent` の会話の要約。高ぶりは測った値が入る）ので、
        快、不快、掌握が平静そのものの行は感情の平均に入れない。

        ふだんの近さは、届いた言葉と同じ種類のもの（その人が話した言葉・発話の actor の面）で測る（2026-12-20）。記憶の面
        ぜんぶ（要約が多い）で測ると、ふだんが 0.44〜0.49 になり、届いた短い言葉（中央 0.12〜0.24）の遠さが、家族 3 人とも
        その人自身の言葉の 5〜7 割で上限の 1 に貼りついた。言葉は会話の要約に畳まれて隠れるので、隠れた言葉も数える
        （12/20 の家：家族が話した言葉の面 1,079 件のうち 1,066 件が「旧」で隠れ、改訂（版の置き換え）で隠れたものは 0 件。
        改訂で隠れるのは返事の版で、家族の言葉ではない）。
        話した言葉が `USUAL_MIN_SAID` 件に満たなければ、ふだんを測らない（`spread` 0・遠さは 0）。
        """
        import json

        where = f"s.person_id = %s AND o.direction <> '内省' AND {not_hidden('o')}"
        said = "s.person_id = %s AND s.relation_key = 'actor' AND o.direction = '発話'"
        frm = "FROM situated_memories s JOIN observations o ON o.id = s.obs_id"
        calm = MoodPAD()
        with conn.cursor() as cur:
            # ベクトルの平均は並列に分けさせない。pgvector 0.8.6 は、並列に分けた平均を「vector must have at least 1
            # dimension」で落とすことがある（家でいちばん記憶の多い家族で 8 回中 3 回・並列を切ると 8 回とも通った・
            # 2026-12-20）。切るのはこの文だけで、すぐ既定に戻す。
            cur.execute("SET LOCAL max_parallel_workers_per_gather = 0")
            cur.execute(
                f"SELECT count(*) AS n, avg(s.vector)::text AS c {frm} WHERE {where}", (person_id,)
            )
            row = cur.fetchone()
            # 落ちたときは取引ごと戻るので、戻す文は送らない（送ると、落ちた取引への誤りで元の誤りが隠れる）。
            cur.execute("SET LOCAL max_parallel_workers_per_gather TO DEFAULT")
            n = int(row["n"] or 0)
            if n < 2 or not row["c"]:
                return None
            c = row["c"]
            cur.execute(
                "SELECT count(*) AS n, avg(1 - (s.vector <=> %s::vector)) AS usual, "
                f"stddev_pop(1 - (s.vector <=> %s::vector)) AS spread {frm} WHERE {said}",
                (c, c, person_id),
            )
            usual = cur.fetchone()
            if int(usual["n"] or 0) < self.USUAL_MIN_SAID:
                usual = {"usual": 0.0, "spread": 0.0}
            cur.execute(
                "SELECT avg(o.emotion_p) FILTER (WHERE NOT _calm) AS p, "
                "avg(o.emotion_pn) FILTER (WHERE NOT _calm) AS pn, "
                "avg(o.emotion_dom) FILTER (WHERE NOT _calm) AS dom "
                "FROM (SELECT o.emotion_p, o.emotion_pn, o.emotion_dom, COALESCE("
                "o.emotion_p = %s AND o.emotion_pn = %s AND o.emotion_dom = %s, "
                f"false) AS _calm {frm} WHERE {where}) o",
                (calm.p, calm.pn, calm.dom, person_id),
            )
            got = cur.fetchone()
        pad = MoodPAD(
            p=float(got["p"]) if got["p"] is not None else calm.p,
            pn=float(got["pn"]) if got["pn"] is not None else calm.pn,
            dom=float(got["dom"]) if got["dom"] is not None else calm.dom,
        )
        return {
            "n": n,
            "centroid": np.asarray(json.loads(c), dtype=np.float32),
            "usual": float(usual["usual"] or 0.0),
            "spread": float(usual["spread"] or 0.0),
            "pad": pad,
        }

    def closeness(self, mem_vec, centroid, conn) -> float:
        """内容ベクトルを想起と同じ式で situated 化し、`centroid` とのコサインを返す（情-t）。"""
        v = self._situated.situate(mem_vec, conn)
        c = np.asarray(centroid, dtype=np.float32)
        denom = float(np.linalg.norm(v) * np.linalg.norm(c))
        return float(np.dot(v, c) / denom) if denom > 1e-8 else 0.0

    def situated_cosines(
        self,
        query_vector_sql: str,
        obs_ids: list[str],
        person_id: str,
    ) -> dict[str, float]:
        """指定 obs_id 群について、person_id 視点の situated コサインを返す（[D-在席相関]）。

        顔ぶれ相関 p の素点用。ベクトルの作り方（視点合成・平均中心化）は呼び出し側の
        責任で、層は受け取った表現で `situated_memories` を person_id 絞りで引くだけ。
        該当 situated 行が無い obs_id は結果に含めない（呼び出し側で 0 相当に畳む）。
        """
        if not obs_ids:
            return {}
        try:
            with self._ctx.lock:
                conn = self._ctx.conn()
                with conn.cursor() as cur:
                    # **複数の面があるときは max で束ねる**（047）。dict へ素直に
                    # 詰めると最後の行で上書きされ、どの面が採られるかが DB の返す順に
                    # 依存する（非決定的）。最も強く結びつく面で代表させる。
                    cur.execute(
                        "SELECT s.obs_id, MAX(1 - (s.vector <=> %s::vector)) AS c "
                        "FROM situated_memories s JOIN observations o ON o.id = s.obs_id "
                        f"WHERE s.person_id = %s AND {not_hidden('o')} "
                        "  AND s.obs_id = ANY(%s) "
                        "GROUP BY s.obs_id",
                        (query_vector_sql, person_id, list(obs_ids)),
                    )
                    return {row["obs_id"]: float(row["c"]) for row in cur.fetchall()}
        except Exception as e:  # noqa: BLE001
            logger.warning("situated_cosines failed (person=%s): %s", person_id, e)
            return {}

    def by_ruri(
        self,
        ruri_query_sql: str,
        bge_query_sql: str,
        n: int,
        *,
        exclude_ids: list[str] | None = None,
    ) -> list[dict]:
        """Ruri（2 つめの頭・記-y）の近い順に n 件読む。**採点も足切りもしない**。

        絞りは `by_vector` と同じ：隠されていない記録で、**想起の視点の面がある**もの。Ruri の数値は
        記録 1 件に 1 つなので、行の面は記録ごとに 1 つへ畳む。代表の面は `by_vector` と同じ考え方で、
        bge-m3 の問いにいちばん近い視点の面。返り行の列は `by_vector` と同じで、`score` は Ruri の生の
        コサイン（bge-m3 の近さではない）。
        """
        live = not_hidden("o")
        exclude_clause = "AND NOT (o.id = ANY(%(ex)s))" if exclude_ids else ""
        return self._rows_of_candidates(
            "by_ruri",
            f"""
                SELECT r.obs_id, 1 - (r.vector <=> %(rq)s::vector) AS score
                FROM obs_ruri_embeddings r
                JOIN observations o ON o.id = r.obs_id
                WHERE {live}
                  AND EXISTS (SELECT 1 FROM situated_memories s0
                              WHERE s0.obs_id = o.id AND s0.person_id = %(vp)s)
                  {exclude_clause}
                ORDER BY r.vector <=> %(rq)s::vector
                LIMIT %(n)s
            """,
            ruri_query_sql,
            bge_query_sql,
            n,
            exclude_ids,
        )

    def by_fact_keys(
        self,
        ruri_query_sql: str,
        bge_query_sql: str,
        n: int,
        *,
        exclude_ids: list[str] | None = None,
    ) -> list[dict]:
        """鍵の文（記-ad・表 `obs_fact_keys`）の近い順に、記録を n 件読む。**採点も足切りもしない**。

        記録の点は、その記録の鍵の文のうち問いにいちばん近いものの近さ（Ruri の生のコサイン）。
        絞り・行の列・代表の面は `by_ruri` と同じ。鍵の文は全部と比べる（索引を使わない・080 の注記）。
        """
        live = not_hidden("o")
        exclude_clause = "AND NOT (o.id = ANY(%(ex)s))" if exclude_ids else ""
        return self._rows_of_candidates(
            "by_fact_keys",
            f"""
                SELECT k.obs_id, max(1 - (k.vector <=> %(rq)s::vector)) AS score
                FROM obs_fact_keys k
                JOIN observations o ON o.id = k.obs_id
                WHERE {live}
                  AND EXISTS (SELECT 1 FROM situated_memories s0
                              WHERE s0.obs_id = o.id AND s0.person_id = %(vp)s)
                  {exclude_clause}
                GROUP BY k.obs_id
                ORDER BY score DESC
                LIMIT %(n)s
            """,
            ruri_query_sql,
            bge_query_sql,
            n,
            exclude_ids,
        )

    def _rows_of_candidates(
        self,
        what: str,
        cand_sql: str,
        ruri_query_sql: str,
        bge_query_sql: str,
        n: int,
        exclude_ids: "list[str] | None",
    ) -> list[dict]:
        """Ruri の点で選んだ候補（`obs_id`・`score`）を、想起の行の形にする（`by_ruri` と `by_fact_keys`）。

        行の面は記録ごとに 1 つへ畳み、代表は bge-m3 の問いにいちばん近い視点の面。近い順に並べて返す。
        """
        params = {
            "rq": ruri_query_sql,
            "bq": bge_query_sql,
            "vp": self._ctx.viewpoint,
            "n": n,
            "ex": list(exclude_ids or []),
        }
        rows = self._ruri_query(
            what,
            f"""
            WITH cand AS ({cand_sql})
            SELECT DISTINCT ON (o.id)
                   o.id, o.timestamp,
                   o.direction, o.emotion, o.image_path, o.parent_id,
                   s.id AS facet_id, s.person_id, s.relation_key,
                   COALESCE(s.content, o.content) AS content,
                   COALESCE(o.groundedness_g0, 1.0) AS groundedness_g0,
                   COALESCE(s.groundedness_n, 0) AS groundedness_n,
                   s.last_recalled_at,
                   o.emotion_p, o.emotion_pn, o.emotion_a, o.emotion_dom,
                   c.score
            FROM cand c
            JOIN observations o ON o.id = c.obs_id
            JOIN situated_memories s ON s.obs_id = o.id AND s.person_id = %(vp)s
            ORDER BY o.id, s.vector <=> %(bq)s::vector
            """,
            params,
        )
        rows.sort(key=lambda r: -float(r["score"]))
        return rows

    def fact_key_cosines(self, ruri_query_sql: str, obs_ids: list[str]) -> dict[str, float]:
        """指定した記録の、鍵の文のいちばん近い近さ（記-ad）。鍵の文の無い記録は結果に含めない。失敗したら空。"""
        if not obs_ids:
            return {}
        rows = self._ruri_query(
            "fact_key_cosines",
            "SELECT obs_id, max(1 - (vector <=> %(rq)s::vector)) AS c "
            "FROM obs_fact_keys WHERE obs_id = ANY(%(ids)s) GROUP BY obs_id",
            {"rq": ruri_query_sql, "ids": list(obs_ids)},
        )
        return {row["obs_id"]: float(row["c"]) for row in rows}

    def ruri_cosines(self, ruri_query_sql: str, obs_ids: list[str]) -> dict[str, float]:
        """指定した記録の Ruri の近さ（記-y）。Ruri の数値が無い記録は結果に含めない。

        Ruri の数値は記録 1 件に 1 つなので、視点では絞らない。失敗したら空を返す
        （Ruri は縮退の側で、無ければ bge-m3 だけで採点する）。
        """
        if not obs_ids:
            return {}
        rows = self._ruri_query(
            "ruri_cosines",
            "SELECT obs_id, 1 - (vector <=> %(rq)s::vector) AS c "
            "FROM obs_ruri_embeddings WHERE obs_id = ANY(%(ids)s)",
            {"rq": ruri_query_sql, "ids": list(obs_ids)},
        )
        return {row["obs_id"]: float(row["c"]) for row in rows}

    def _ruri_query(self, what: str, sql: str, params: dict) -> list[dict]:
        """Ruri の読み出しを 1 本流す。**失敗したら空を返す**（Ruri は縮退の側・bge-m3 だけで続ける）。

        接続の取り直しの失敗もここで受ける。失敗したトランザクションは、次に接続を取るときに
        `Database.conn()` が巻き戻す（ここでは巻き戻さない）。
        """
        with self._ctx.lock:
            try:
                conn = self._ctx.conn()
                with conn.cursor() as cur:
                    cur.execute(sql, params)
                    return list(cur.fetchall())
            except Exception:  # noqa: BLE001
                logger.warning("%s failed（bge-m3 だけで想起する）", what, exc_info=True)
                return []

    def keyword_fallback(self, query: str, n: int) -> list[dict]:
        keywords = [w for w in query.split() if len(w) > 1][:4]
        if not keywords:
            return self.recency_fallback(n)
        cond = " OR ".join(["o.content LIKE %s"] * len(keywords))
        params: list = [f"%{kw}%" for kw in keywords]
        live = not_hidden("o")
        params.append(n)
        with self._ctx.lock:
            conn = self._ctx.conn()
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT o.id, o.content, o.timestamp,
                           o.direction, o.emotion, o.image_path
                    FROM observations o
                    WHERE ({cond})
                      AND {live}
                    ORDER BY o.timestamp DESC LIMIT %s
                    """,
                    params,
                )
                rows = cur.fetchall()
        return [
            {
                "memory_id": r["id"],
                "timestamp": r["timestamp"],
                "summary": r["content"],
                "date": clock.ts_to_date(r["timestamp"]),
                "time": clock.ts_to_time(r["timestamp"]),
                "direction": r["direction"],
                "emotion": r["emotion"],
                "image_path": r["image_path"],
                "confidence": 0.45,
                "retrieval_method": "keyword",
            }
            for r in rows
        ]

    def recency_fallback(self, n: int) -> list[dict]:
        params: list = [n]
        try:
            with self._ctx.lock:
                conn = self._ctx.conn()
                with conn.cursor() as cur:
                    cur.execute(
                        f"SELECT o.id, o.content, o.timestamp, "
                        f"o.direction, o.emotion, o.image_path "
                        f"FROM observations o "
                        f"WHERE {not_hidden('o')} "
                        f"ORDER BY o.timestamp DESC LIMIT %s",
                        params,
                    )
                    rows = cur.fetchall()
            return [
                {
                    "memory_id": r["id"],
                    "timestamp": r["timestamp"],
                    "summary": r["content"],
                    "date": clock.ts_to_date(r["timestamp"]),
                    "time": clock.ts_to_time(r["timestamp"]),
                    "direction": r["direction"],
                    "emotion": r["emotion"],
                    "image_path": r["image_path"],
                    "confidence": 0.3,
                    "retrieval_method": "recency",
                }
                for r in rows
            ]
        except Exception as e:
            logger.warning("recency_fallback failed: %s", e)
            return []

    def _read_supersede_chain(self, head_id: str, columns: tuple[str, ...]) -> list[dict]:
        """現行版 MI（head_id）を起点に版チェーンを再構成する dumb な読み出し。

        関係の `旧` と `新` を再帰でさかのぼり、head（depth 0）と祖先（旧版）を depth
        昇順（新→旧）で返す。ある記録の一つ前は、それを `新` に持つ関係の `旧` である。
        系統B 畳み込みの改訂履歴の再構成に使う（§7）。採点・想起判断は持たない。
        既存経路からは未接続。失敗時は空リスト。head_id が存在しなければ空リスト。
        """
        col_sql = ", ".join(f"o.{c}" for c in columns)
        try:
            with self._ctx.lock:
                conn = self._ctx.conn()
                with conn.cursor() as cur:
                    cur.execute(
                        "WITH RECURSIVE chain AS ("
                        "  SELECT id, 0 AS depth FROM observations WHERE id=%s"
                        "  UNION ALL"
                        "  SELECT older.obs_id AS id, c.depth+1 FROM chain c "
                        "    JOIN relation_members newer "
                        "      ON newer.obs_id = c.id AND newer.role = '新' "
                        "    JOIN relation_members older "
                        "      ON older.relation_id = newer.relation_id "
                        "     AND older.role = '旧'"
                        ") "
                        f"SELECT {col_sql} FROM chain c JOIN observations o ON o.id = c.id "
                        "ORDER BY c.depth",
                        (head_id,),
                    )
                    return list(cur.fetchall())
        except Exception as e:
            logger.warning("_read_supersede_chain failed: %s", e)
            return []

    def recall_on_this_day(self, month: int, day: int, n: int = 5) -> list[dict]:
        """Return observations from past years on the same month/day (anniversary recall)."""
        try:
            today = clock.today_local()
            with self._ctx.lock:
                conn = self._ctx.conn()
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT id, content, timestamp, direction, emotion FROM observations "
                        "WHERE EXTRACT(MONTH FROM timestamp) = %s "
                        "  AND EXTRACT(DAY FROM timestamp) = %s "
                        "  AND timestamp::date < %s "
                        f"  AND {not_hidden('observations')} "
                        "ORDER BY timestamp DESC LIMIT %s",
                        (month, day, today, n),
                    )
                    return [
                        {
                            **dict(r),
                            "date": clock.ts_to_date(r["timestamp"]),
                            "time": clock.ts_to_time(r["timestamp"]),
                        }
                        for r in cur.fetchall()
                    ]
        except Exception as e:
            logger.warning("recall_on_this_day failed: %s", e)
            return []

    async def recall_on_this_day_async(self, month: int, day: int, n: int = 5) -> list[dict]:
        return await asyncio.to_thread(self.recall_on_this_day, month, day, n)

    def get_earliest_date(self) -> str | None:
        """Return the earliest observation date string (YYYY-MM-DD), or None if no records."""
        try:
            with self._ctx.lock:
                conn = self._ctx.conn()
                with conn.cursor() as cur:
                    cur.execute(
                        f"SELECT MIN(timestamp::date) AS earliest FROM observations "
                        f"WHERE {not_hidden('observations')}",
                    )
                    row = cur.fetchone()
                if row is None:
                    return None
                val = row["earliest"]
                return str(val) if val is not None else None
        except Exception as e:
            logger.warning("get_earliest_date failed: %s", e)
            return None

    async def get_earliest_date_async(self) -> str | None:
        return await asyncio.to_thread(self.get_earliest_date)

    def materialize_save_event(
        self,
        event_id: str,
        payload: dict,
        *,
        dedup_window_secs: int = 30,
        writer_id: str | None = None,
        participants: list[str] | None = None,
        novelty_k: int = 7,
        novelty_w_n: float = 1.5,
        novelty_default: float = 0.5,
        novelty_a0_cap: float = 1.5,
    ) -> str | None:
        """この内容を保持する行の id を返す（重複スキップなら既存行の id）。失敗は None。

        書かれていない id を返すと、それを宛先にした supersede が「どこも指さない」壊れた
        記録になるため、重複時は必ず既にある行の id を返す。
        """
        content = str(payload.get("content", "")).strip()
        direction = str(payload.get("direction", "unknown"))
        emotion = str(payload.get("emotion", "neutral"))
        image_path = payload.get("image_path")
        override_date = payload.get("override_date")
        # PAD は payload 経由（to_json_dict/from_json_dict）。未指定は中立（列既定と同値）。
        # 呼び出し側の PAD 引き渡しは W2b-2。
        # PAD は**未測定でありうる**（050）。測れなかったものを中立で埋めると、
        # 「測ったのか埋めたのか」が後から見分けられず、感情軸の母集合が一点に潰れる
        # （実データで 6433 行中 2941 行がそうなっていた）。A（高ぶり）は機械値なので
        # 常に入る。
        pad_dict = payload.get("emotion_pad")
        emotion_pad = MoodPAD.from_json_dict(pad_dict) if pad_dict else None

        if not content:
            return None

        # どの時計を使うかは store/clock.py に集約してある。
        now = clock.now_utc()
        # 日付だけの記録はその日の終わりに置く。ただし、その終わりがまだ来ていなければ、いまの時刻にする
        # （記-aa・2026-11-16）。当日のうちに作ったまとめが先の時刻を持ち、W の日時の欄に出ていた。
        save_ts = min(clock.end_of_day_utc(override_date), now) if override_date else now
        if payload.get("at"):
            # 呼び手が時刻を決めた記録（記-t：最終版は閉じた時刻で書く。要約を待つぶん書くのが遅れる）。
            save_ts = datetime.fromisoformat(str(payload["at"]))
        # 記録に「明日」「今夜」を残さない。記録の日（家の暦）から見た日付に置き換えてから、埋め込みも作る
        # （出-ek の 3・2026-12-07 本人「相対日付による記録を許さない」→ 決定ア）。
        # 書いた日：時刻が決まった記録（`at`・日次の要約）はその日、ほかは言葉を受け取った日（後で書かれても動かない）。
        written = save_ts.astimezone(clock.local_tz()).date()
        if payload.get("written_on") and not (override_date or payload.get("at")):
            written = date.fromisoformat(str(payload["written_on"]))
        content = absolutize(content, written)

        image_data = _encode_image(image_path) if image_path else None
        vec = self._ctx.embedder.encode_document([content])[0]
        blob = _encode_vector(vec)
        # Ruri の数値も本文から作る（記-y）。bge-m3 と同じくロックの外で計算する。
        ruri_sql = self._ruri_sql(content)

        # 042：重複とは「同じ**書き手**が同じ内容を同じ向きで窓の内に」であって、
        # 家族の二人が同じ挨拶をしたものは重複ではない。段5 で列は落ちたが、書き手は
        # `actor` の面が引き取った。`subject_id` は誰も読んでいなかったので落とした
        # （実在の 397 件は全件がその人の面を既に持っていた）。
        writer = writer_id or self._ctx.person_id

        with self._ctx.lock:
            conn = self._ctx.conn()
            with conn.cursor() as cur:
                cur.execute("SELECT 1 FROM observations WHERE id=%s", (event_id,))
                if cur.fetchone():
                    return event_id
                if dedup_window_secs > 0:
                    # 書き手は `actor` の面が持つ（段5）。列を落としたので面へ問う。
                    # 判定は INSERT の前なので、既にある行の面はもう立っている。
                    # 048 と同じく、話者が解決できなかった記録の `actor` は `__self__`。
                    from ..person_memory_manager import AGENT_SELF_ID, DEFAULT_PERSON_ID

                    _writer_facet = AGENT_SELF_ID if writer == DEFAULT_PERSON_ID else writer
                    cur.execute(
                        "SELECT o.id FROM observations o "
                        "JOIN situated_memories s ON s.obs_id = o.id "
                        "  AND s.relation_key = 'actor' AND s.person_id = %s "
                        "WHERE o.content = %s AND o.direction = %s "
                        "  AND o.timestamp >= now() - (%s * INTERVAL '1 second') "
                        f"  AND {not_hidden('o')} "
                        "ORDER BY o.timestamp DESC LIMIT 1",
                        (_writer_facet, content, direction, dedup_window_secs),
                    )
                    _dup = cur.fetchone()
                    if _dup:
                        logger.debug(
                            "content dedup skip: (writer_id=%.8s direction=%s content=%.40r) "
                            "within %ds window → 既存 %.8s を返す",
                            writer,
                            direction,
                            content,
                            dedup_window_secs,
                            _dup["id"],
                        )
                        return str(_dup["id"])
                # 取込 novelty（内容の新規性）→ a0。挿入前に測るので新観測は母集合に
                # 居ない（=自分は含まれない）。視点は AGENT_SELF。
                novelty = self.content_novelty(
                    np.asarray(vec, dtype=np.float32),
                    conn,
                    k=novelty_k,
                    default=novelty_default,
                )
                groundedness_g0 = max(0.0, min(novelty_a0_cap, novelty_w_n * novelty))
                # A（高ぶり）は機械値で、a0 と同じく内容の新規性から作る（`感情ループ全体像`）。
                # 呼び出し側が測って渡していればそれを使い、無ければここで測った novelty を
                # 使う（同じ量を二度測らない）。**PAD が未測定でも A は入る**（050）。
                _arousal = payload.get("arousal")
                if _arousal is None:
                    _arousal = emotion_pad.a if emotion_pad is not None else novelty
                emotion_a = min(1.0, max(0.0, float(_arousal)))
                cur.execute(
                    "INSERT INTO observations "
                    "(id,content,timestamp,direction,emotion,"
                    " image_path,image_data,groundedness_g0,parent_id,"
                    " emotion_p,emotion_pn,emotion_a,emotion_dom,emotion_vec) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                    (
                        event_id,
                        content,
                        save_ts,
                        direction,
                        emotion,
                        image_path,
                        image_data,
                        groundedness_g0,
                        payload.get("parent_id"),
                        None if emotion_pad is None else emotion_pad.p,
                        None if emotion_pad is None else emotion_pad.pn,
                        emotion_a,
                        None if emotion_pad is None else emotion_pad.dom,
                        # 感情軸の一次絞り用（PAD から導けるが、pgvector の索引には vector 型の
                        # 列が要る）。λ を畳み込んでいるので λ 変更時は要再計算。**PAD が
                        # 揃わなければ作らない**（050）。`by_emotion` は
                        # `emotion_vec IS NOT NULL` で絞るので、未測定は感情軸から自然に外れる。
                        None
                        if emotion_pad is None
                        else "["
                        + ",".join(
                            f"{v:.6f}"
                            for v in pad_to_search_vector(
                                (emotion_pad.p, emotion_pad.pn, emotion_pad.a, emotion_pad.dom)
                            )
                        )
                        + "]",
                    ),
                )
                cur.execute(
                    "INSERT INTO obs_embeddings (obs_id, vector) VALUES (%s, %s) "
                    "ON CONFLICT DO NOTHING",
                    (event_id, blob),
                )
                self._write_ruri(cur, event_id, ruri_sql)
            # 面を立てる。材料（誰がしたこと・誰が居たか）は引数で渡す（段5）。
            mem_vec = np.array(vec, dtype=np.float32)
            self._situated.refresh_situated_memories(
                conn,
                event_id,
                mem_vec,
                body=content,
                writer_id=writer,
                participants=list(participants or []),
            )
            conn.commit()

        # 人ごとの視点を育てる背景更新は 045 で落とした。ベクトルの差は人でなく
        # 関係が作る（047 の関係項）ので、視点を学習する先が無い。
        return event_id

    def fold_materials(self, directions: "tuple[str, ...]", *, before) -> list[dict]:
        """日次の畳み込みの材料（記-a-ろ-は・記-l）。

        指定の `direction` で、**まだ畳まれておらず**（役割 `旧` が無い）、核でない（この面の根づき
        n < 1）、`before`（この内省が始まった時刻）より前の出来事を古い順に。前回の内省の時刻には
        依らない——1 晩の上限で持ち越した分が、次の晩に消えないため（初回の 2,677 件・記-l）。
        **対象は機械が決める**（まとめ方は LLM）。
        """
        if not directions:
            return []
        live = not_hidden("o")
        with self._ctx.lock:
            conn = self._ctx.conn()
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT o.id, o.content, o.timestamp, o.direction, o.emotion,
                           COALESCE(o.groundedness_g0, 1.0) AS groundedness_g0,
                           COALESCE(s.groundedness_n, 0) AS groundedness_n
                    FROM observations o
                    LEFT JOIN situated_memories s ON s.obs_id = o.id AND s.person_id = %s
                    WHERE o.direction = ANY(%s)
                      AND {live}
                      AND COALESCE(s.groundedness_n, 0) < 1
                      AND o.timestamp < %s
                    ORDER BY o.timestamp ASC
                    """,
                    (self._ctx.viewpoint, list(directions), before),
                )
                return [dict(r) for r in cur.fetchall()]

    def touch_recalled(self, obs_ids: "list[str]") -> int:
        """想起で W に載った記録の**思い出した時**（`last_recalled_at`）を今にする（記-a-ろ-い）。

        更新するのは出来事でなく**面**（044）。いま引いている person の面だけを動かす。
        作られた日（`o.timestamp`）は触らない——それは「いつ起きたか」で、採点の t と一次想起の鍵。
        """
        ids = [i for i in obs_ids if i]
        if not ids:
            return 0
        with self._ctx.lock:
            conn = self._ctx.conn()
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE situated_memories SET last_recalled_at = now() "
                    "WHERE person_id = %s AND obs_id = ANY(%s)",
                    (self._ctx.viewpoint, ids),
                )
                n = cur.rowcount
            conn.commit()
        return int(n or 0)

    def apply_verdicts(self, verdicts: dict[str, str]) -> int:
        """想起した記憶の扱いをフルLLM が申告したとおりに反映する（課題5 E節 段2）。

        `verdicts`＝{完全な id: 判定}。判定は次の4つ。

        - `important`（大事）　　　 `groundedness_n += 1`
        - `useless`（不要）　　　　 `groundedness_n -= 1`
        - `referred`（参照）　　　　何も動かさない（思い出した時は想起の側が記す）
        - `unused`（使わなかった）　何もしない

        申告が動かすのは根づきの $n$ だけ（記-a-ろ-い・2026-09-14）。思い出した時
        （`last_recalled_at`）は `touch_recalled` が W に載った時点で記す。以前はここで
        時間の起点も若返らせていた（強化B）。

        返り値＝申告として受け取った件数（important／useless／referred）。
        """
        touched = {i: v for i, v in verdicts.items() if v in ("important", "useless", "referred")}
        if not touched:
            return 0
        up = [i for i, v in touched.items() if v == "important"]
        down = [i for i, v in touched.items() if v == "useless"]
        with self._ctx.lock:
            conn = self._ctx.conn()
            with conn.cursor() as cur:
                # 申告が動かすのは根づきの n だけ（記-a-ろ-い・2026-09-14）。思い出した時
                # （`last_recalled_at`）は想起の側（`touch_recalled`）が W に載った時点で記す。
                # 更新するのは面（044）。いま引いている person の面だけを動かす。
                pid = self._ctx.viewpoint
                if up:
                    cur.execute(
                        "UPDATE situated_memories SET groundedness_n = groundedness_n + 1 "
                        "WHERE person_id = %s AND obs_id = ANY(%s)",
                        (pid, up),
                    )
                if down:
                    cur.execute(
                        "UPDATE situated_memories SET groundedness_n = groundedness_n - 1 "
                        "WHERE person_id = %s AND obs_id = ANY(%s)",
                        (pid, down),
                    )
                # 参照された時（062・記-a-ろ-ろ）。important と referred が「使った」。
                # 層 1 が「前回の内省以降に参照されなかった核」を選ぶ鍵。
                referred = up + [i for i, v in touched.items() if v == "referred"]
                if referred:
                    cur.execute(
                        "UPDATE situated_memories SET last_referred_at = now() "
                        "WHERE person_id = %s AND obs_id = ANY(%s)",
                        (pid, referred),
                    )
            conn.commit()
        return len(touched)

    # ── 層 1 の計測と減り（記-a-ろ-ろ・`出来事を畳む` §4） ──────────────────────

    _FACE_COLS = (
        "s.obs_id, s.person_id, length(o.content) AS chars, o.timestamp, "
        "COALESCE(o.groundedness_g0, 1.0) AS groundedness_g0, s.groundedness_n, "
        "s.last_referred_at"
    )
    _LAST_REST = (
        "COALESCE((SELECT MAX(timestamp) FROM observations WHERE direction = '内省'), "
        "to_timestamp(0))"
    )

    def core_faces(self) -> list[dict]:
        """核＝根づき n ≥ 1 の面（**全ての視点**・現行の記録だけ）。$I$ を測る材料。

        同じ出来事でも面が違えば別に数える——想起されうる分はそれぞれの面にあるから。
        """
        live = not_hidden("o")
        with self._ctx.lock:
            conn = self._ctx.conn()
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT {self._FACE_COLS} FROM situated_memories s "
                    f"JOIN observations o ON o.id = s.obs_id "
                    f"WHERE s.groundedness_n >= 1 AND {live}"
                )
                return [dict(r) for r in cur.fetchall()]

    def tree_summaries(
        self,
        directions: "tuple[str, ...]",
        start,
        end,
        *,
        person_id: "str | None" = None,
    ) -> list[dict]:
        """記憶の木の節の要約（記-m）：向きが `directions` で、時刻が [start, end) のもの。古い順。

        **畳まれた記録も返す**（`not_hidden` を掛けない）。日ごとの要約は核の固めで隠れることがあるが、
        木は暦で決まる索引で、意味で束ねる核の固めとは別の仕組みである。人を指せばその人の面から引く。
        失敗時は空リスト。
        """
        params: list = [list(directions), start, end]
        if person_id is None:
            sql = (
                "SELECT o.id, o.content, o.timestamp, o.direction FROM observations o "
                "WHERE o.direction = ANY(%s) AND o.timestamp >= %s AND o.timestamp < %s "
                "ORDER BY o.timestamp, o.id"
            )
        else:
            params.append(viewpoint_of(person_id))
            sql = (
                "SELECT DISTINCT o.id, o.content, o.timestamp, o.direction FROM observations o "
                "JOIN situated_memories s ON s.obs_id = o.id "
                "WHERE o.direction = ANY(%s) AND o.timestamp >= %s AND o.timestamp < %s "
                "AND s.person_id = %s ORDER BY o.timestamp, o.id"
            )
        try:
            with self._ctx.lock:
                conn = self._ctx.conn()
                with conn.cursor() as cur:
                    cur.execute(sql, tuple(params))
                    return list(cur.fetchall())
        except Exception as e:
            logger.warning("tree_summaries failed: %s", e)
            return []

    def tree_months(self, direction: str, *, person_id: "str | None" = None) -> list[str]:
        """その向きの要約がある月（YYYY-MM・ローカルの暦）の一覧（記-m・暦のまとめが何を書くかを決める）。

        畳まれた記録も数える（木は暦で決まる索引）。人を指せばその人の面のものだけ。失敗時は空リスト。
        """
        # 月はセッションの TimeZone（ローカル・`db.py`）で切る。記憶の木の節と同じ暦（記-aa）。
        month = "to_char(o.timestamp, 'YYYY-MM')"
        if person_id is None:
            sql = f"SELECT DISTINCT {month} AS m FROM observations o WHERE o.direction = %s ORDER BY m"
            params: tuple = (direction,)
        else:
            sql = (
                f"SELECT DISTINCT {month} AS m FROM observations o "
                "JOIN situated_memories s ON s.obs_id = o.id "
                "WHERE o.direction = %s AND s.person_id = %s ORDER BY m"
            )
            params = (direction, viewpoint_of(person_id))
        try:
            with self._ctx.lock:
                conn = self._ctx.conn()
                with conn.cursor() as cur:
                    cur.execute(sql, params)
                    return [str(r["m"]) for r in cur.fetchall()]
        except Exception as e:
            logger.warning("tree_months failed: %s", e)
            return []

    def core_records(self) -> list[dict]:
        """②核の固めの材料：核の**出来事**ごとに 1 行（記-a-ろ-に）。

        `内省`・`保留` は除く。`groundedness_n` は面の最大、`person_ids` は面を持つ人、`vector` は
        n が最大の面のもの（束ねに使う・list[float]）。現行の記録だけ。
        """
        live = not_hidden("o")
        with self._ctx.lock:
            conn = self._ctx.conn()
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT o.id AS obs_id, o.content, o.direction, o.timestamp,
                           COALESCE(o.groundedness_g0, 1.0) AS groundedness_g0,
                           length(o.content) AS chars,
                           MAX(s.groundedness_n) AS groundedness_n,
                           array_agg(s.person_id ORDER BY s.groundedness_n DESC) AS person_ids,
                           (array_agg(s.vector::text ORDER BY s.groundedness_n DESC))[1] AS vector
                    FROM observations o
                    JOIN situated_memories s ON s.obs_id = o.id
                    WHERE s.groundedness_n >= 1 AND {live}
                      AND o.direction NOT IN ('内省', '保留')
                    GROUP BY o.id, o.content, o.direction, o.timestamp, o.groundedness_g0
                    ORDER BY o.timestamp ASC
                    """
                )
                out = []
                for r in cur.fetchall():
                    d = dict(r)
                    raw = str(d.get("vector") or "[]").strip("[]")
                    d["vector"] = [float(x) for x in raw.split(",") if x.strip()]
                    d["person_ids"] = list(d.get("person_ids") or [])
                    out.append(d)
                return out

    def set_groundedness(
        self, obs_id: str, n: int, *, lower: bool = False, by: bool = False
    ) -> int:
        """その出来事の全ての面の根づき n を決める。動いた面の数。

        `lower=False`（既定）は**上げるだけ**（少なくとも n まで・下げない）——固めた産物が出典の根づきを引き継ぐ
        （最大値）ため・同一の代表が群の最大を引き継ぐため（記-a-ろ-に）。`lower=True` は n にそろえる（下げてもよい）
        ——言いたかったことを伝えたら普通の重さ（0）へ戻すため（出-as 段 7・2026-09-26）。`by=True` は全ての面を n だけ
        動かす（記-al 段 2・2026-12-13）。以前は上げる口
        `raise_groundedness` と戻す口に分かれていたが、記憶の層の口の数（番人 59 種）の中に収めるため 1 つにした。
        """
        if by:
            # 全ての面を n だけ動かす（±1・記-al 段 2：反応を見た Jev の値打ちの判定から）。口を増やさず、ここにまとめた。
            with self._ctx.lock:
                conn = self._ctx.conn()
                with conn.cursor() as cur:
                    cur.execute(
                        "UPDATE situated_memories SET groundedness_n = groundedness_n + %s "
                        "WHERE obs_id = %s",
                        (int(n), obs_id),
                    )
                    got = cur.rowcount
                conn.commit()
            return int(got or 0)
        cond = "groundedness_n <> %s" if lower else "groundedness_n < %s"
        with self._ctx.lock:
            conn = self._ctx.conn()
            with conn.cursor() as cur:
                cur.execute(
                    f"UPDATE situated_memories SET groundedness_n = %s WHERE obs_id = %s AND {cond}",
                    (int(n), obs_id, int(n)),
                )
                got = cur.rowcount
            conn.commit()
        return int(got or 0)

    def set_emotion(self, obs_id: str, p: float, pn: float, dom: float) -> "MoodPAD | None":
        """測った快・不快・掌握を書き、感情軸の列（`emotion_vec`）と札（`emotion`）も作り直す（記-al 段 2）。高ぶりは機械値のまま残す。

        返りは書いた感情（高ぶりは行の値）。行が無ければ書かず None。
        """
        with self._ctx.lock:
            conn = self._ctx.conn()
            with conn.cursor() as cur:
                cur.execute("SELECT emotion_a FROM observations WHERE id = %s", (obs_id,))
                row = cur.fetchone()
                if row is None:
                    conn.commit()
                    return None
                pad = MoodPAD(p=p, pn=pn, a=float(row["emotion_a"] or 0.0), dom=dom)
                vec = (
                    "["
                    + ",".join(
                        f"{v:.6f}" for v in pad_to_search_vector((pad.p, pad.pn, pad.a, pad.dom))
                    )
                    + "]"
                )
                # 札（`emotion`）も PAD から作り直す。W は札を「 [札]」として載せるので、残すと感情が見えない。
                cur.execute(
                    "UPDATE observations SET emotion_p = %s, emotion_pn = %s, emotion_dom = %s, "
                    "emotion_vec = %s, emotion = %s WHERE id = %s",
                    (pad.p, pad.pn, pad.dom, vec, label_from_pad(pad), obs_id),
                )
            conn.commit()
        return pad

    def fresh_since_last_rest(self) -> list[dict]:
        """前回の内省以降に書かれた現行の記録（この視点の面を添える・無ければ n=0）。今日の分の $I$。"""
        live = not_hidden("o")
        with self._ctx.lock:
            conn = self._ctx.conn()
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT o.id AS obs_id, %s AS person_id, length(o.content) AS chars,
                           o.timestamp, COALESCE(o.groundedness_g0, 1.0) AS groundedness_g0,
                           COALESCE(s.groundedness_n, 0) AS groundedness_n, s.last_referred_at
                    FROM observations o
                    LEFT JOIN situated_memories s ON s.obs_id = o.id AND s.person_id = %s
                    WHERE {live} AND o.direction <> '内省'
                      AND o.timestamp > {self._LAST_REST}
                    """,
                    (self._ctx.viewpoint, self._ctx.viewpoint),
                )
                return [dict(r) for r in cur.fetchall()]

    def about_pending(
        self,
        limit: int,
        *,
        since: datetime,
        until: "datetime | None" = None,
        obs_id: "str | None" = None,
    ) -> "list[dict]":
        """about の面を足すか調べる記録（記-ae 段 2・段 4）。`since` より後（`until` があればそれより前）を新しい順に `limit` 件。

        **会話は、面を最終版に立て、判定は起点の言葉でする。** 人の言葉（起点・向き `発話`）は、その晩の畳み込みで隠れ、想起に
        上がらない。会話の記録で見え続けるのは最終版（起点を親に持つ・`core/final_version`）なので、面はそこに立てる。
        判定は起点の言葉でする（最終版は経緯まで入って長く、Jev の境目も人の言葉で測った・`根拠台帳` §74）。
        **窓の外で聞こえた家族の話**（向き `聞こえた`・記-ae 段 4）は、その記録に立て、その言葉で判定する（その晩の畳み込みより先に読む）。

        `obs_id` は面を立てる記録、`content` は判定する言葉、`actor` は話した人（解決できなければ自分の印）、`done` は
        about の面がもう立っている人（その人には聞き直さない）、`heard` は聞こえた話か（パジュ宛てではない）。
        会話を先に並べる（1 晩の問いの上限を、名前の出やすい聞こえた話が先に使い切らないように）。
        `obs_id` を渡すと、その記録だけ（書いたその場で聞く・`loop/rest_about.add_about_now`）。
        """
        live_f = not_hidden("f")
        done = (
            "COALESCE((SELECT array_agg(b.person_id) FROM situated_memories b "
            "WHERE b.obs_id = f.id AND b.relation_key = 'about'), '{}')"
        )
        with self._ctx.lock:
            conn = self._ctx.conn()
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT * FROM (
                        SELECT f.id AS obs_id, p.content, a.person_id AS actor, {done} AS done,
                               false AS heard, f.timestamp AS at
                        FROM observations f
                        JOIN observations p ON p.id = f.parent_id AND p.direction = '発話'
                        LEFT JOIN situated_memories a ON a.obs_id = p.id AND a.relation_key = 'actor'
                        WHERE {live_f} AND f.direction = '最終版'
                          AND (%s::text IS NULL OR f.id = %s)
                        UNION ALL
                        SELECT f.id, f.content, a.person_id, {done}, true, f.timestamp
                        FROM observations f
                        LEFT JOIN situated_memories a ON a.obs_id = f.id AND a.relation_key = 'actor'
                        WHERE {live_f} AND f.direction = %s
                          AND (%s::text IS NULL OR f.id = %s)
                    ) x
                    WHERE x.at > %s AND (%s::timestamptz IS NULL OR x.at < %s)
                    ORDER BY x.heard, x.at DESC
                    LIMIT %s
                    """,
                    (
                        obs_id,
                        obs_id,
                        HEARD_DIRECTION,
                        obs_id,
                        obs_id,
                        since,
                        until,
                        until,
                        int(limit),
                    ),
                )
                return [
                    {k: v for k, v in dict(r).items() if k != "at"}
                    | {"done": list(r["done"] or [])}
                    for r in cur.fetchall()
                ]

    def about_persons(self, obs_id: str) -> "list[str]":
        """その記録に about の面が立っている人（窓の最終版を書き直すとき、前の最終版から引き継ぐ）。"""
        with self._ctx.lock:
            conn = self._ctx.conn()
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT person_id FROM situated_memories "
                    "WHERE obs_id = %s AND relation_key = 'about' ORDER BY person_id",
                    (obs_id,),
                )
                return [str(r["person_id"]) for r in cur.fetchall()]

    def add_about(self, obs_id: str, person_id: str, *, tag: str) -> bool:
        """その記録に、`person_id` の about の面を立てる（記-ae 段 2）。言葉は `tag` ＋本文、ベクトルは記録の埋め込み。

        埋め込みの無い記録は書かない（偽を返す）。同じ面がもうあれば言葉とベクトルを書き直す。
        """
        with self._ctx.lock:
            conn = self._ctx.conn()
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT o.content, e.vector FROM observations o "
                    "JOIN obs_embeddings e ON e.obs_id = o.id WHERE o.id = %s",
                    (obs_id,),
                )
                row = cur.fetchone()
            if row is None:
                return False
            vec = _decode_vector(bytes(row["vector"]))
            self._situated._upsert_situated_embedding(
                conn, obs_id, person_id, vec, relation_key="about", content=f"{tag}{row['content']}"
            )
            conn.commit()
        return True

    def embeddings(self, obs_ids: "list[str]") -> "dict[str, tuple[datetime, np.ndarray]]":
        """記録の id → (時刻, 埋め込み)。埋め込みの無い記録は返さない（経験繋がりの選び出し・出-bq）。"""
        if not obs_ids:
            return {}
        with self._ctx.lock:
            conn = self._ctx.conn()
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT o.id, o.timestamp, e.vector FROM observations o "
                    "JOIN obs_embeddings e ON e.obs_id = o.id WHERE o.id = ANY(%s)",
                    (list(obs_ids),),
                )
                return {
                    str(r["id"]): (
                        r["timestamp"],
                        _decode_vector(bytes(r["vector"])),
                    )
                    for r in cur.fetchall()
                }

    def decay_groundedness(self, delta: int) -> int:
        """前回の内省以降に参照されなかった核（n ≥ 1・全ての視点）の $n$ を Δ 減らす。

        **1 未満にしない**（核から出すのは減りでなく固め）。Δ ≤ 0 なら何もしない。
        動かした面の数を返す。
        """
        if delta <= 0:
            return 0
        with self._ctx.lock:
            conn = self._ctx.conn()
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    UPDATE situated_memories SET groundedness_n = GREATEST(1, groundedness_n - %s)
                    WHERE groundedness_n > 1
                      AND (last_referred_at IS NULL OR last_referred_at <= {self._LAST_REST})
                    """,
                    (int(delta),),
                )
                n = cur.rowcount
            conn.commit()
        return int(n or 0)

    def _ruri_sql(self, content: str) -> "str | None":
        """本文の Ruri の数値（pgvector の文字列）。Ruri が無い・数値にできなければ None。"""
        ruri = self._ruri
        if ruri is None:
            return None
        vecs = ruri.encode_document([content])
        return vec_to_sql(vecs[0]) if vecs else None

    @staticmethod
    def _write_ruri(cur, obs_id: str, ruri_sql: "str | None", *, drop_stale: bool = False) -> None:
        """Ruri の数値を書く（あれば書き直す）。**None なら行を書かない**——0 を書くと
        「近さ 0」と区別できない値が残る。行が無い記録は、想起で bge-m3 だけで採点される。

        `drop_stale`：本文を書き換えたのに数値にできなかったときは、古い本文の行を消す
        （「行が無い＝いまの本文の数値が無い」を保つ）。

        **書けなくても記録は残す。** Ruri は縮退の側なので、記録と同じトランザクションの中でも
        セーブポイントで包み、失敗したらそこまで戻して続ける（記録・面は巻き戻さない）。
        """
        if ruri_sql is None and not drop_stale:
            return
        try:
            cur.execute("SAVEPOINT ruri_write")
            if ruri_sql is None:
                cur.execute("DELETE FROM obs_ruri_embeddings WHERE obs_id = %s", (obs_id,))
            else:
                cur.execute(
                    "INSERT INTO obs_ruri_embeddings (obs_id, vector) VALUES (%s, %s::vector) "
                    "ON CONFLICT (obs_id) DO UPDATE SET vector = EXCLUDED.vector",
                    (obs_id, ruri_sql),
                )
            cur.execute("RELEASE SAVEPOINT ruri_write")
        except Exception:  # noqa: BLE001
            logger.warning("Ruri の数値を書けなかった（記録は書く）: %.8s", obs_id, exc_info=True)
            with contextlib.suppress(Exception):
                cur.execute("ROLLBACK TO SAVEPOINT ruri_write")

    def append_and_reembed(self, obs_id: str, note: str) -> bool:
        """content の末尾へ note を足し、埋め込みを作り直す。既にあれば何もしない。

        **作り直しが要る。** 埋め込みは書き込み時に content から作られるので、あとから
        足すだけだと content と situated ベクトルが食い違う。想起はベクトルで探すので、
        足した文言は検索に効かず、W へ出る文面だけが変わってしまう。

        実測で「500字の埋め込みと挿入」は 26ms（根拠台帳 §15）。LLM 呼び出しが1ターン
        10.5 秒のうち 10.2 秒を占めることに比べれば誤差である。

        足したときだけ True を返す。記録が無い場合は False（落とさない）。
        """
        import numpy as np

        with self._ctx.lock:
            conn = self._ctx.conn()
            with conn.cursor() as cur:
                cur.execute("SELECT content FROM observations WHERE id = %s", (obs_id,))
                row = cur.fetchone()
            if not row:
                logger.warning("append_and_reembed: 記録が見つからない: %.8s", obs_id)
                return False
            content = str(row["content"] if isinstance(row, dict) else row[0])
            # 足す文にも「明日」「今夜」を残さない（足した日から見た日付にする・出-ek の 3）。
            raw, note = note, absolutize(note, clock.today_local())
            if (
                note in content or raw in content
            ):  # 前の日に足した同じ文も、変える前の文も同じとみなす
                return False
            content = f"{content}\n{note}"

            vec = self._ctx.embedder.encode_document([content])[0]
            blob = np.array(vec, dtype=np.float32).tobytes()
            ruri_sql = self._ruri_sql(content)
            with conn.cursor() as cur:
                cur.execute("UPDATE observations SET content = %s WHERE id = %s", (content, obs_id))
                self._write_ruri(cur, obs_id, ruri_sql, drop_stale=True)
                # 古い本文から抜いた鍵の文と抜き済みの印を消す（記-ad）。次の REST が足した本文ごと抜き直す。
                drop_replacements(cur, obs_id)  # 消す鍵を指す置き換えも消す（記-ah）
                cur.execute("DELETE FROM obs_fact_keys WHERE obs_id = %s", (obs_id,))
                cur.execute("DELETE FROM obs_fact_runs WHERE obs_id = %s", (obs_id,))
                cur.execute(
                    "INSERT INTO obs_embeddings (obs_id, vector) VALUES (%s, %s) "
                    "ON CONFLICT (obs_id) DO UPDATE SET vector = EXCLUDED.vector",
                    (obs_id, blob),
                )
            # 面を作り直さず、いま立っている面をなぞる（段5）。誰との関係かは面が
            # 持っており、観測の側にはもう残っていない。
            self._situated.reembed_facets(conn, obs_id, np.array(vec, dtype=np.float32), content)
            conn.commit()
        return True

    def mark_superseded(self, old_id: str, new_id: str, kind: str = KIND_UNCLASSIFIED) -> bool:
        """`old_id` を現行から外し、`new_id` を新しい側として関係で結ぶ。

        先着が勝つのは変わらない。守っているのが列の `WHERE ... IS NULL` から部分一意
        索引へ移っただけである。二度目は何もせず `False` を返す。

        `kind` は理由を言うだけで、隠すかどうかには効かない（役割 `旧` が決める）。
        """
        return RelationStore(self._ctx).hide(old_id, new_id, kind)
