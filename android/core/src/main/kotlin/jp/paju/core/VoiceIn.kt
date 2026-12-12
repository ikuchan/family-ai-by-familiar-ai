package jp.paju.core

/** 鳴らす側への知らせ（[VoiceIn] が返す）。 */
sealed interface Play {
    /** 声が始まる。`format` と `rate` は [FromMachine.Voice] と同じ。 */
    data class Begin(val format: String, val rate: Int) : Play

    /** 続きの音。 */
    class Sound(val bytes: ByteArray) : Play

    /** 声の音が終わった（鳴らし終わりは、鳴らす側が知らせる）。 */
    data object End : Play
}

/**
 * 機体から届く返事の声（端-c c5・§8.12）を組み立てる：`voice`（始め）→ 音（バイナリ）→ `voice_end`（終わり）。
 *
 * 始めの無い音と、終わったあとの音は捨てる。終わる前に次の始めが届いたら、前の声を終えてから始める。つながりが切れたら
 * 終える（[cut]）。声のあとに届く `closed` などでは、鳴らしている声を切らない。
 *
 * 新しい言葉を送ったら（[sent]）、いまの声を終え、その言葉の返事（`say`）が届くまでに始まる声は捨てる。機体は前の声を
 * やめるが、もう送り出した声の始めと、前の言葉の返事がまだならその声は届く（声はいつも、その返事の字のあとに届く）。
 * 前の言葉の返事か新しい言葉の返事かは、閉じていない言葉の数で分ける。`closed` か `refused` が届いたら 0 に戻す（機体は、
 * 言葉を前の求めに足したときなどは `closed` を送らないので、1 つずつ減らすと数がずれたまま残り、声がずっと鳴らなくなる）。
 */
class VoiceIn {
    private var open = false
    private var stale = false
    private var asked = 0 // 送って、まだ閉じていない（断られてもいない）言葉の数

    fun on(msg: FromMachine): List<Play> = when (msg) {
        is FromMachine.Voice -> end() + (if (stale) emptyList() else listOf(Play.Begin(msg.format, msg.rate).also { open = true }))
        is FromMachine.VoiceEnd -> end()
        is FromMachine.Say -> { if (asked <= 1) stale = false; emptyList() }
        FromMachine.Closed, FromMachine.Refused -> { asked = 0; emptyList() }
        is FromMachine.Hello -> { asked = 0; stale = false; emptyList() }
        else -> emptyList()
    }

    /** 新しい言葉を送った。 */
    fun sent(): List<Play> {
        stale = true
        asked++
        return end()
    }

    fun bytes(b: ByteArray): List<Play> = if (open) listOf(Play.Sound(b)) else emptyList()

    /** つながりが切れた（送った言葉の返事は、もう届かない）。 */
    fun cut(): List<Play> {
        asked = 0
        stale = false
        return end()
    }

    private fun end(): List<Play> = if (open) listOf<Play>(Play.End).also { open = false } else emptyList()
}
