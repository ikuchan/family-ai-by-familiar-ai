package jp.paju.core

/**
 * 耳が、音を取れない・認識が忙しいなどで失敗したときの聞き直し方（課題9 §8.6・出-fi）。ほかのアプリがマイクや認識を使っている
 * あいだは失敗が続くが、空けば戻るので、聞くのはやめない。続けて [MANY] 回失敗したら、知らせて、間をあけて聞き直す。
 */
class Retry {
    private var fails = 0

    /** 続けて失敗していて、いまは聞けていない。 */
    val stuck: Boolean get() = fails >= MANY

    /** いまの失敗で、聞けないと知らせるか（続いているあいだは 1 度だけ）。 */
    val telling: Boolean get() = fails == MANY

    /** 失敗した。次に聞き直すまでの間を返す。 */
    fun failed(): Long {
        fails++
        return if (stuck) SLOW_MS else SOON_MS
    }

    /** 聞けた。聞けないと知らせたあとなら真（戻ったと知らせる）。 */
    fun ok(): Boolean = stuck.also { fails = 0 }

    companion object {
        const val MANY = 5
        const val SOON_MS = 1_000L
        const val SLOW_MS = 5_000L // 仮
    }
}
