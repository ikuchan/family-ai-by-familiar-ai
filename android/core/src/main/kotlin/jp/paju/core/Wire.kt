package jp.paju.core

/** 機体から届く字（課題9 §6.6）。 */
sealed interface FromMachine {
    /** つないだすぐあと。返事の声の設定、パジュの呼び名（名前を呼ぶ合図）、話者のボタンに並べる家族の呼び名、いま話せないか。 */
    data class Hello(
        val model: String,
        val voice: String,
        val names: List<String>,
        val speakers: List<String>,
        val busy: Boolean,
    ) : FromMachine

    /** 返事。`text` は声にする字（声のタグを残す）、`display` は画面の字。 */
    data class Say(val text: String, val display: String) : FromMachine

    /** 考え中の合図の種類が変わった（b1）。 */
    data class Cue(val kind: String) : FromMachine

    /** 求めが閉じた（返事の無いまま閉じても届く）。 */
    data object Closed : FromMachine

    /** 送った言葉を断った（窓が家かほかの端末のもの）。 */
    data object Refused : FromMachine

    /** この端末が話せないかが変わった。 */
    data class Window(val busy: Boolean) : FromMachine

    /** 端末の時計アプリでタイマーを掛ける（端-c c6a・b2）。`seconds` は 1〜86400。 */
    data class Timer(val seconds: Int, val label: String) : FromMachine

    /** 端末の時計アプリでアラームを掛ける（端-c c6a・b2）。時と分は端末の時刻（過ぎていれば翌日に鳴るのは時計アプリ）。 */
    data class Alarm(val hour: Int, val minute: Int, val label: String) : FromMachine

    /** 端末の Spotify を開いて示す（端-c c6b 段 1）。`uri` は Spotify の URI で、空なら Spotify を開くだけ。 */
    data class Music(val uri: String) : FromMachine

    /** 車の端末の画面に出す行き先（課題9 §8.15）。`name` は言われた名前のままで、空なら行き先を消す。車の中だと添えた端末にだけ届く。 */
    data class Destination(val name: String) : FromMachine

    /**
     * 返事の声が始まる（端-c c5・§8.12）。続く音（バイナリ）の形式。`pcm_s16le`（生のまま・`rate` Hz・16 bit・1 ch）か
     * `webm_opus`（縮めた・`rate` は 0）。
     */
    data class Voice(val format: String, val rate: Int) : FromMachine

    /** 返事の声が終わった。`seconds` は声の長さ。 */
    data class VoiceEnd(val seconds: Double) : FromMachine
}

/** 返事の声の頼み方（端-c c5・本人の決定 2026-12-12・画面のトグル）。`wire` は機体へ送る `reply_voice`（無ければ字だけ）。 */
enum class ReplyVoice(val wire: String?) {
    OFF(null),

    /** 生のまま、届いたそばから流す。 */
    RAW("raw"),

    /** 全部そろってから縮めて送る（通信量が少ない）。 */
    SMALL("small"),
}

/**
 * 聞いている人の居場所（2026-12-13 本人「端末から緯度経度だけ送らせて、必要なら市町村名を取り出せばいい」・g-bowl の依頼）。
 * 使い手が持たせると、送る言葉に添える。`lat`・`lon` は緯度経度（GPS が古ければ null）、`inCar` は車の中か。地名にするのは
 * 機体（市区町村の名前を引き、「聞いている人はいま「…」にいる」として、その言葉の求めのあいだだけ答えの参考にし、天気もその
 * 市区町村で引く）。
 */
data class Place(val lat: Double? = null, val lon: Double? = null, val inCar: Boolean = false) {
    companion object {
        /** 端末の位置をいまの居場所として使う古さの上限（10 分・仮）。パジュのアプリ（車の中ではない）が使う。 */
        const val FRESH_MS = 10 * 60_000L

        /** 端末の位置（`ageMs` はその古さ）から居場所を作る。古すぎるか、古さを測れなければ null（前の場所を言わない）。 */
        fun of(lat: Double, lon: Double, ageMs: Long): Place? = if (ageMs in 0..FRESH_MS) Place(lat, lon) else null
    }
}

/** 端末の口の字の読み書き。上限は機体の `io/device_link.py` と同じ。 */
object Wire {
    const val TEXT_MAX = 2000
    const val NAME_MAX = 32

    /** 機体の字を読む。読めない字・知らない種類は null（機体と同じく捨てる）。 */
    fun decode(raw: String): FromMachine? {
        val m = try {
            Json.parse(raw) as? Map<*, *>
        } catch (e: IllegalArgumentException) {
            null
        } ?: return null
        return when (m["type"]) {
            "hello" -> {
                val v = m["voice"] as? Map<*, *> ?: return null
                FromMachine.Hello(
                    model = v["model"] as? String ?: return null,
                    voice = v["voice"] as? String ?: return null,
                    names = strings(m["names"]) ?: return null,
                    speakers = strings(m["speakers"]) ?: return null,
                    busy = m["busy"] as? Boolean ?: return null,
                )
            }
            "say" -> FromMachine.Say(
                text = m["text"] as? String ?: return null,
                display = m["display"] as? String ?: return null,
            )
            "cue" -> FromMachine.Cue(m["kind"] as? String ?: return null)
            "closed" -> FromMachine.Closed
            "refused" -> FromMachine.Refused
            "window" -> FromMachine.Window(m["busy"] as? Boolean ?: return null)
            "timer" -> FromMachine.Timer(
                seconds = whole(m["seconds"], 1..86_400) ?: return null,
                label = m["label"] as? String ?: return null,
            )
            "alarm" -> FromMachine.Alarm(
                hour = whole(m["hour"], 0..23) ?: return null,
                minute = whole(m["minute"], 0..59) ?: return null,
                label = m["label"] as? String ?: return null,
            )
            "music" -> FromMachine.Music((m["uri"] as? String)?.takeIf(::isSpotify) ?: return null)
            "destination" -> FromMachine.Destination(m["name"] as? String ?: return null)
            "voice" -> when (m["format"]) {
                PCM -> FromMachine.Voice(PCM, whole(m["rate"], 8_000..48_000) ?: return null)
                OPUS -> FromMachine.Voice(OPUS, 0)
                else -> null // 鳴らせない形式
            }
            "voice_end" -> FromMachine.VoiceEnd((m["seconds"] as? Double)?.takeIf { it >= 0 } ?: return null)
            else -> null
        }
    }

    /** Spotify の URI（`spotify:` のあとに空白の無い ASCII の字が 1 字以上・機体の `_device_music` と同じ）か空だけを受ける。
     * 機体の字でほかのアプリやページを開かせない。 */
    private fun isSpotify(uri: String): Boolean =
        uri.isEmpty() || (uri.length > PREFIX.length && uri.startsWith(PREFIX) && uri.all { it in '!'..'~' })

    private const val PREFIX = "spotify:"
    const val PCM = "pcm_s16le"
    const val OPUS = "webm_opus"

    /**
     * 言葉と押した話者を、機体へ送る字にする。機体が捨てる言葉（空・長すぎる）は null。返事の声を頼むなら `reply_voice` を
     * 添える（頼まなければ、いままでと同じ字）。居場所（[Place]）があれば `place` を添える。緯度経度が範囲の外か片方だけ
     * なら位置を落とし、車の中でもなければ `place` ごと添えない（機体も同じく検める）。
     */
    fun encodeSay(text: String, speaker: String, voice: ReplyVoice = ReplyVoice.OFF, place: Place? = null): String? {
        val t = text.trim(::isPySpace)
        val p = speaker.trim(::isPySpace)
        if (t.isEmpty() || letters(t) > TEXT_MAX || letters(p) > NAME_MAX) return null
        val asked = voice.wire?.let { ""","reply_voice":${Json.quote(it)}""" } ?: ""
        return """{"type":"say","text":${Json.quote(t)},"speaker":${Json.quote(p)}$asked${placeOf(place)}}"""
    }

    private fun placeOf(place: Place?): String {
        if (place == null) return ""
        val lat = place.lat?.takeIf { it.isFinite() && it in -90.0..90.0 }
        val lon = place.lon?.takeIf { it.isFinite() && it in -180.0..180.0 }
        val at = if (lat != null && lon != null) ""","lat":$lat,"lon":$lon""" else ""
        if (at.isEmpty() && !place.inCar) return ""
        return ""","place":{"in_car":${place.inCar}$at}"""
    }

    /** 範囲の中の整数（Json の数は Double で届く）。時計アプリが受ける範囲（Android の AlarmClock）の外は null。 */
    private fun whole(v: Any?, range: IntRange): Int? {
        val d = v as? Double ?: return null
        return d.toInt().takeIf { it.toDouble() == d && it in range }
    }

    private fun strings(v: Any?): List<String>? =
        (v as? List<*>)?.map { it as? String ?: return null }

    /** 機体（Python の `len`）と同じ数え方。絵文字も 1 字。 */
    private fun letters(s: String): Int = s.codePointCount(0, s.length)

    /** 機体（Python の `str.strip`）が落とす空白と同じ字。 */
    private fun isPySpace(c: Char): Boolean =
        c in '\u0009'..'\u000d' || c in '\u001c'..'\u0020' || c == '\u0085' || c == '\u00a0' || c == '\u1680' ||
            c in '\u2000'..'\u200a' || c == '\u2028' || c == '\u2029' || c == '\u202f' || c == '\u205f' || c == '\u3000'
}
