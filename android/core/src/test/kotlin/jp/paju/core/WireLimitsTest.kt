package jp.paju.core

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull

/** 機体の端末の口が捨てる言葉は、アプリが送らない（空・2000 字を超える言葉・32 字を超える話者）。 */
class WireLimitsTest {
    @Test
    fun doesNotSendWhatTheMachineWouldDrop() {
        assertNull(Wire.encodeSay("   ", "ママ"))
        assertNull(Wire.encodeSay("あ".repeat(2001), "ママ"))
        assertNull(Wire.encodeSay("おはよう", "あ".repeat(33)))
    }

    @Test
    fun countsLettersAsTheMachineDoes() {
        // 機体（Python の len）は絵文字を 1 字と数える
        val emoji = "😀"
        assertNotNull(Wire.encodeSay(emoji.repeat(2000), ""))
        assertNull(Wire.encodeSay(emoji.repeat(2001), ""))
        assertNotNull(Wire.encodeSay("はい", emoji.repeat(32)))
        assertNull(Wire.encodeSay("はい", emoji.repeat(33)))
    }

    @Test
    fun sendsTrimmedWordsAtTheLimit() {
        assertEquals("""{"type":"say","text":"${"あ".repeat(2000)}","speaker":"ママ"}""", Wire.encodeSay(" ${"あ".repeat(2000)} ", " ママ "))
    }

    @Test
    fun dropsAPositionOutOfRangeOrHalfGiven() {
        // 緯度経度が範囲の外・片方だけ・数でなければ位置を落とす。車の中でもなければ居場所ごと添えない（2026-12-13）
        val plain = """{"type":"say","text":"x","speaker":""}"""
        assertEquals(plain, Wire.encodeSay("x", "", place = Place()))
        assertEquals(plain, Wire.encodeSay("x", "", place = Place(lat = 35.681)))
        assertEquals(plain, Wire.encodeSay("x", "", place = Place(91.0, 139.767)))
        assertEquals(plain, Wire.encodeSay("x", "", place = Place(Double.NaN, 139.767)))
        assertEquals(
            """{"type":"say","text":"x","speaker":"","place":{"in_car":true}}""",
            Wire.encodeSay("x", "", place = Place(35.681, 181.0, inCar = true)),
        )
        assertEquals(
            """{"type":"say","text":"x","speaker":"","place":{"in_car":false,"lat":-90.0,"lon":180.0}}""",
            Wire.encodeSay("x", "", place = Place(-90.0, 180.0)),
        )
    }
}
