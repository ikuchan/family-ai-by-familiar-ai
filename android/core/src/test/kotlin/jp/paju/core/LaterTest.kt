package jp.paju.core

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** 人が話している途中に届いた、遅れた答えの声を預かる（出-fd）。 */
class LaterTest {
    private val begin = Play.Begin(Wire.PCM, 24_000)

    @Test
    fun theVoiceWaitsUntilThePersonHasFinished() {
        val later = Later()
        assertFalse(later.keep(begin)) // ふつうの返事の声は、すぐ鳴らす
        later.start()
        assertTrue(later.keep(begin))
        assertTrue(later.keep(Play.End))
        assertEquals(listOf(begin, Play.End), later.release())
        assertNull(later.release()) // 2 度は渡さない
        assertFalse(later.keep(begin)) // 話し終えたあとに届く続きは、すぐ鳴らす
    }

    @Test
    fun aWholeVoiceIsKeptWhenTheWordsAreSentButACutOneIsNot() {
        val later = Later()
        later.start()
        later.keep(begin)
        later.keep(Play.End)
        later.sent(cut = false) // 話していた言葉（周りの話かもしれない）を送っても、答えの声は鳴らす
        assertEquals(listOf(begin, Play.End), later.release())
        later.start()
        later.keep(begin)
        later.sent(cut = true) // 途中までの声は鳴らさない
        assertNull(later.release())
        later.start()
        listOf(begin, Play.End, begin).forEach(later::keep) // 遅れた答えが 2 つ。後ろは途中まで
        later.sent(cut = true)
        assertEquals(listOf(begin, Play.End), later.release()) // 届き終えた前の答えは鳴らす
        later.start()
        later.sent(cut = false) // まだ始まっていない声は、機体がやめる
        assertNull(later.release())
    }
}
