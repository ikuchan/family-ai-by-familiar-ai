package jp.paju.core

import java.io.File
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertTrue

/**
 * 返事の声（課題9 端-c c5・案 A・§8.12）。機体が家と同じ合成で作った声を、端末が頼んだときだけ送る。
 * 機体の試験（tests/test_device_wire_is_shared.py の reply_voice）と同じ見本を読む。
 */
class ReplyVoiceTest {
    @Suppress("UNCHECKED_CAST")
    private val rv = (Json.parse(File(System.getProperty("paju.wire")).readText()) as Map<String, Any?>)["reply_voice"] as Map<String, Any?>

    @Test
    fun asksForTheVoiceAsTheSampleSays() {
        @Suppress("UNCHECKED_CAST")
        for (s in rv["to_machine"] as List<Map<String, String>>) {
            val voice = ReplyVoice.entries.single { it.wire == s["reply_voice"] }
            assertEquals(s["wire"], Wire.encodeSay(s["text"]!!, s["speaker"]!!, voice))
        }
        // 頼まなければ、いままでと 1 字も違わない（いままでの機体も読める）
        assertEquals("""{"type":"say","text":"天気は？","speaker":""}""", Wire.encodeSay("天気は？", "", ReplyVoice.OFF))
        @Suppress("UNCHECKED_CAST")
        assertEquals(rv["kinds"] as List<String>, ReplyVoice.entries.mapNotNull { it.wire })
    }

    @Test
    fun readsTheVoiceAsTheSampleSays() {
        @Suppress("UNCHECKED_CAST")
        val fm = rv["from_machine"] as Map<String, String>
        assertEquals(FromMachine.Voice(format = "pcm_s16le", rate = 24000), Wire.decode(fm["raw"]!!))
        assertEquals(FromMachine.Voice(format = "webm_opus", rate = 0), Wire.decode(fm["small"]!!))
        assertEquals(FromMachine.VoiceEnd(seconds = 1.5), Wire.decode(fm["end"]!!))
        @Suppress("UNCHECKED_CAST")
        assertEquals(24000.0, (rv["pcm"] as Map<String, Any?>)["rate"])
    }

    @Test
    fun dropsVoicesItCannotPlay() {
        assertNull(Wire.decode("""{"type": "voice", "format": "mp3"}"""))
        assertNull(Wire.decode("""{"type": "voice", "format": "pcm_s16le"}""")) // 速さが無い
        assertNull(Wire.decode("""{"type": "voice", "format": "pcm_s16le", "rate": 0}"""))
        assertNull(Wire.decode("""{"type": "voice_end", "seconds": -1}"""))
        assertNull(Wire.decode("""{"type": "voice_end"}"""))
    }

    private val raw = FromMachine.Voice("pcm_s16le", 24000)
    private val small = FromMachine.Voice("webm_opus", 0)

    @Test
    fun putsTheVoiceTogetherInOrder() {
        val v = VoiceIn()
        assertEquals(listOf<Play>(Play.Begin("pcm_s16le", 24000)), v.on(raw))
        val got = v.bytes(byteArrayOf(1, 2))
        assertEquals(1, got.size)
        assertContentEquals(byteArrayOf(1, 2), (got[0] as Play.Sound).bytes)
        assertEquals(listOf<Play>(Play.End), v.on(FromMachine.VoiceEnd(1.0)))
        assertTrue(v.bytes(byteArrayOf(3)).isEmpty()) // 終わったあとの音は捨てる
    }

    @Test
    fun dropsSoundWithoutABeginning() {
        assertTrue(VoiceIn().bytes(byteArrayOf(1)).isEmpty())
        assertTrue(VoiceIn().on(FromMachine.VoiceEnd(1.0)).isEmpty())
    }

    @Test
    fun endsTheOldVoiceWhenANewOneBegins() {
        val v = VoiceIn()
        v.on(raw)
        assertEquals(listOf(Play.End, Play.Begin("webm_opus", 0)), v.on(small))
    }

    @Test
    fun endsTheVoiceWhenTheLinkIsCut() {
        val v = VoiceIn()
        v.on(raw)
        assertEquals(listOf<Play>(Play.End), v.cut())
        assertTrue(v.cut().isEmpty())
        assertTrue(v.bytes(byteArrayOf(1)).isEmpty())
    }

    @Test
    fun otherWordsDoNotTouchTheVoice() {
        val v = VoiceIn()
        v.on(raw)
        assertTrue(v.on(FromMachine.Closed).isEmpty()) // 声のあとに届く closed で、鳴らしている声を切らない
        assertEquals(1, v.bytes(byteArrayOf(1)).size)
    }

    @Test
    fun dropsTheOldVoiceThatComesAfterNewWords() {
        val v = VoiceIn()
        v.sent() // 新しい言葉を送った。前の返事の声の始めが、まだ途中にあった
        assertTrue(v.on(raw).isEmpty())
        assertTrue(v.bytes(byteArrayOf(1)).isEmpty())
        assertTrue(v.on(FromMachine.VoiceEnd(1.0)).isEmpty())
        v.on(FromMachine.Say("[cheerful] はい", "はい")) // 新しい言葉への返事
        assertEquals(listOf<Play>(Play.Begin("pcm_s16le", 24000)), v.on(raw))
    }

    @Test
    fun sendingNewWordsEndsTheVoiceBeingPut() {
        val v = VoiceIn()
        v.on(raw)
        assertEquals(listOf<Play>(Play.End), v.sent())
        assertTrue(v.bytes(byteArrayOf(1)).isEmpty())
    }

    @Test
    fun dropsTheVoiceOfWordsAskedBeforeTheNewOnes() {
        val v = VoiceIn()
        v.sent() // A を送った
        v.sent() // A の返事が届く前に B を送った
        v.on(FromMachine.Say("A の返事", "A の返事"))
        assertTrue(v.on(raw).isEmpty()) // A の声は捨てる
        v.on(FromMachine.Closed) // A の求めが閉じた
        v.on(FromMachine.Say("B の返事", "B の返事"))
        assertEquals(listOf<Play>(Play.Begin("pcm_s16le", 24000)), v.on(raw))
    }

    @Test
    fun aRefusedWordDoesNotHideTheVoiceOfTheOneBefore() {
        val v = VoiceIn()
        v.sent()
        v.sent()
        v.on(FromMachine.Refused) // B は断られた。A の返事がいまの返事
        v.on(FromMachine.Say("A の返事", "A の返事"))
        assertEquals(listOf<Play>(Play.Begin("pcm_s16le", 24000)), v.on(raw))
    }

    @Test
    fun aCutLinkForgetsTheWordsWaitingForReplies() {
        val v = VoiceIn()
        v.sent()
        v.sent()
        v.cut()
        assertEquals(listOf<Play>(Play.Begin("pcm_s16le", 24000)), v.on(raw))
    }

    @Test
    fun aWordAddedToTheRequestBeforeDoesNotStopLaterVoices() {
        // 機体が B を A の求めに足した（closed は A と B で 1 つ）。そのあとの言葉の声は鳴らす
        val v = VoiceIn()
        v.sent()
        v.sent()
        v.on(FromMachine.Say("A と B の返事", "A と B の返事"))
        v.on(FromMachine.Closed)
        v.sent()
        v.on(FromMachine.Say("C の返事", "C の返事"))
        assertEquals(listOf<Play>(Play.Begin("pcm_s16le", 24000)), v.on(raw))
    }
}
