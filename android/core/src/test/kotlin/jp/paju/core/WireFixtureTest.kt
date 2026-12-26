package jp.paju.core

import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull

/** 機体の試験（tests/test_device_wire_is_shared.py）と同じ見本を読み、口の形と名前の合図が機体とずれていないかを見る。 */
class WireFixtureTest {
    @Suppress("UNCHECKED_CAST")
    private val wire = Json.parse(File(System.getProperty("paju.wire")).readText()) as Map<String, Any?>

    @Test
    fun readsWhatTheMachineSends() {
        val fm = (wire["from_machine"] as List<String>).map { Wire.decode(it) }
        assertEquals(
            listOf(
                FromMachine.Hello(model = "m", voice = "v", names = listOf("パジュ"), speakers = listOf("ママ", "パパ"), busy = false),
                FromMachine.Hello(model = "m", voice = "v", names = listOf("パジュ"), speakers = listOf("ママ", "パパ"), busy = true),
                FromMachine.Say(text = "[cheerful] おはよう！", display = "おはよう！"),
                FromMachine.Cue(kind = "recalling"),
                FromMachine.Closed,
                FromMachine.Refused,
                FromMachine.Window(busy = true),
                FromMachine.Window(busy = false),
                FromMachine.Timer(seconds = 180, label = "パスタ"),
                FromMachine.Alarm(hour = 7, minute = 30, label = "起こす"),
                FromMachine.Music(uri = "spotify:playlist:0000000000000000000000"),
                FromMachine.Music(uri = ""),
                FromMachine.Destination(name = "羽田空港"),
                FromMachine.Destination(name = ""),
            ),
            fm,
        )
    }

    @Test
    fun writesWhatTheMachineTakes() {
        @Suppress("UNCHECKED_CAST")
        for (s in wire["to_machine"] as List<Map<String, Any?>>) {
            // 居場所（2026-12-13）があれば添える。機体は市区町村を引いて一言（見本の note）にする
            val place = (s["place"] as? Map<*, *>)?.let {
                Place((it["lat"] as? Number)?.toDouble(), (it["lon"] as? Number)?.toDouble(), it["in_car"] == true)
            }
            assertEquals(s["wire"], Wire.encodeSay(s["typed"] as String, s["speaker"] as String, place = place))
        }
    }

    @Test
    fun hearsTheNameByTheMachineRule() {
        @Suppress("UNCHECKED_CAST")
        val names = wire["names"] as List<String>
        @Suppress("UNCHECKED_CAST")
        for (c in wire["wake"] as List<Map<String, String>>) {
            assertEquals(Heard.valueOf(c["heard"]!!.uppercase()), Wake.hear(c["text"]!!, names), c["text"])
        }
    }

    @Test
    fun dropsWhatItCannotRead() {
        assertNull(Wire.decode("not json"))
        assertNull(Wire.decode("""{"type": "unknown"}"""))
        assertNull(Wire.decode("""["say"]"""))
        assertNull(Wire.decode("""{"type": "say", "text": 3}"""))
        assertNull(Wire.decode("[".repeat(100_000)))  // 深すぎる入れ子でも落ちずに捨てる
        assertNull(Wire.decode("""{"type": "cue", "kind": "\u+041"}"""))
    }

    @Test
    fun opensOnlyASpotifyAddress() {
        // Spotify の URI か空（Spotify を開くだけ）だけを受ける。ほかのアプリやページを開かせない
        assertEquals(FromMachine.Music("spotify:track:abc"), Wire.decode("""{"type": "music", "uri": "spotify:track:abc"}"""))
        assertNull(Wire.decode("""{"type": "music", "uri": "https://example.com/"}"""))
        assertNull(Wire.decode("""{"type": "music", "uri": "intent:#Intent;end"}"""))
        assertNull(Wire.decode("""{"type": "music", "uri": "spotify:track:a b"}"""))
        assertNull(Wire.decode("""{"type": "music", "uri": "spotify:"}"""))
        assertNull(Wire.decode("""{"type": "music", "uri": "spotify:track:\u0085"}"""))
        assertNull(Wire.decode("""{"type": "music"}"""))
    }

    @Test
    fun dropsADestinationWithoutAName() {
        // 名前の無い頼みを「行き先を消す」（空の名前）と読まない
        assertNull(Wire.decode("""{"type": "destination"}"""))
        assertNull(Wire.decode("""{"type": "destination", "name": 3}"""))
    }

    @Test
    fun dropsWhatTheClockCannotTake() {
        // 時計アプリが受ける範囲（Android の AlarmClock）の外と、整数でない数は捨てる
        assertEquals(FromMachine.Timer(86_400, "x"), Wire.decode("""{"type": "timer", "seconds": 86400, "label": "x"}"""))
        assertNull(Wire.decode("""{"type": "timer", "seconds": 0, "label": "x"}"""))
        assertNull(Wire.decode("""{"type": "timer", "seconds": 86401, "label": "x"}"""))
        assertNull(Wire.decode("""{"type": "timer", "seconds": 1.5, "label": "x"}"""))
        assertNull(Wire.decode("""{"type": "timer", "seconds": 60}"""))
        assertEquals(FromMachine.Alarm(23, 59, "x"), Wire.decode("""{"type": "alarm", "hour": 23, "minute": 59, "label": "x"}"""))
        assertNull(Wire.decode("""{"type": "alarm", "hour": 24, "minute": 0, "label": "x"}"""))
        assertNull(Wire.decode("""{"type": "alarm", "hour": 7, "minute": 60, "label": "x"}"""))
        assertNull(Wire.decode("""{"type": "alarm", "hour": -1, "minute": 0, "label": "x"}"""))
        assertNull(Wire.decode("""{"type": "alarm", "hour": 7, "label": "x"}"""))
    }
}
