package jp.paju.core

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class RetryTest {
    @Test
    fun `続けて失敗しても聞き直し続け、5 回目からは間をあける`() {
        val r = Retry()
        assertEquals(List(4) { Retry.SOON_MS } + List(50) { Retry.SLOW_MS }, List(54) { r.failed() })
    }

    @Test
    fun `聞けないと知らせるのは、続けて失敗した 1 度だけ`() {
        val r = Retry()
        assertEquals(1, (1..20).count { r.failed(); r.telling })
        assertTrue(r.stuck)
    }

    @Test
    fun `聞けたら元に戻り、戻ったことが分かる`() {
        val r = Retry()
        r.failed()
        assertFalse(r.ok()) // 少し失敗しただけなら、戻ったとは言わない
        repeat(7) { r.failed() }
        assertTrue(r.ok())
        assertFalse(r.stuck)
        assertEquals(Retry.SOON_MS, r.failed())
    }
}
