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
 * 新しい言葉を送ったら（[sent]）、いまの声を終え、次の返事の字（`say`）が届くまでに始まる声は捨てる。機体は前の声を
 * やめるが、もう送り出した声の始めは届く（声はいつも、その返事の字のあとに届く）。前の言葉の返事がまだのうちに新しい言葉を
 * 送ると、前の言葉の声は鳴る（どの言葉の返事かは字から分からない。閉じていない言葉を数えると、機体が言葉を調べもの中の求めに
 * 足したとき `closed` が 1 つ足りず、いまの返事の声まで捨ててしまう）。
 */
class VoiceIn {
    private var open = false
    private var stale = false

    fun on(msg: FromMachine): List<Play> = when (msg) {
        is FromMachine.Voice -> end() + (if (stale) emptyList() else listOf(Play.Begin(msg.format, msg.rate).also { open = true }))
        is FromMachine.VoiceEnd -> end()
        is FromMachine.Say -> { stale = false; emptyList() }
        else -> emptyList()
    }

    /** 新しい言葉を送った。 */
    fun sent(): List<Play> {
        stale = true
        return end()
    }

    fun bytes(b: ByteArray): List<Play> = if (open) listOf(Play.Sound(b)) else emptyList()

    /** つながりが切れた（送った言葉の返事は、もう届かない）。 */
    fun cut(): List<Play> {
        stale = false
        return end()
    }

    private fun end(): List<Play> = if (open) listOf<Play>(Play.End).also { open = false } else emptyList()
}
