package jp.paju.core

/**
 * 人が話している途中に届いた、遅れた答え（cl に頼んだことの答えなど）の声を、話し終えるまで預かる（課題9 §8.6・出-fd）。声を鳴らすには
 * 耳を止めるので、すぐ鳴らすと、話している言葉が途中で切れる。預かるのは声だけで、字と `closed` は届いたときに扱う。
 */
class Later {
    private var kept: MutableList<Play>? = null

    /** 預かり始める（遅れた答えの字が届いた）。 */
    fun start() {
        if (kept == null) kept = mutableListOf()
    }

    /** 届いた声を預かったら真。預かっていなければ偽（すぐ鳴らす）。 */
    fun keep(p: Play): Boolean = kept?.add(p) ?: false

    /** 新しい言葉を送った。機体は続きの声をやめるので、`cut`（最後の声が途中までしか届いていない）なら、その声を捨てる。 */
    fun sent(cut: Boolean) {
        if (cut) kept = kept?.let { k -> k.subList(0, maxOf(0, k.indexOfLast { it is Play.Begin })).toMutableList() }
        if (kept?.isEmpty() == true) kept = null
    }

    /** 話し終えた。預かった声を渡す（まだ届いていなければ空）。預かっていなければ null。 */
    fun release(): List<Play>? = kept.also { kept = null }

    fun drop() {
        kept = null
    }
}
