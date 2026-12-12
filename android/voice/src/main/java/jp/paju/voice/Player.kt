package jp.paju.voice

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioTrack
import android.media.MediaDataSource
import android.media.MediaPlayer
import android.os.Handler
import android.os.Looper
import android.util.Log
import jp.paju.core.Play
import jp.paju.core.Wire
import java.io.ByteArrayOutputStream
import java.util.concurrent.Executors

/**
 * 機体から届いた返事の声を鳴らす（課題9 端-c c5・§8.12）。[Play] を画面の糸で受ける。
 *
 * 生のまま（`pcm_s16le`）は、届いたそばから AudioTrack に流す。0.3 秒ぶん書いてから鳴らし始める（最初のかたまりと次の
 * あいだで音が切れない）。書き込みは別の糸 1 本で順に行い（画面の糸を止めない）、
 * 奇数の字（16 bit の片割れ）は次の音へ持ち越す。縮めた（`webm_opus`）は、終わりまで貯めてから MediaPlayer で鳴らす。
 * 鳴らし始めに [onStart]、鳴り終わり（止めたときも）に [onDone] を、画面の糸で 1 度ずつ呼ぶ。`End` は音が届き終わった
 * だけで、鳴り終わりではない（生のままは、書いた量を鳴らし終えるまで待つ。短い声は口の溜めが満ちるまで鳴り始めないので、
 * 終わりに無音を足して押し出す）。前の声が鳴り終わる前に次の声が始まったら（返事が何行かあるとき）、後ろに並べて待たせ、
 * あいだでは [onDone] を呼ばない。並べた声も含めてやめるのは [stop] だけ。
 *
 * 声の助け手の音（USAGE_ASSISTANT）で鳴らし、鳴らすあいだは音の主役を一時だけ借りる（ほかのアプリの音楽は小さくなる）。
 */
class Player(
    context: Context,
    private val onStart: () -> Unit,
    private val onDone: () -> Unit,
) {
    private val main = Handler(Looper.getMainLooper())
    private val writer = Executors.newSingleThreadExecutor()
    private val audio = context.getSystemService(AudioManager::class.java)
    private val attrs = AudioAttributes.Builder()
        .setUsage(AudioAttributes.USAGE_ASSISTANT)
        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
        .build()
    private val focus = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK).setAudioAttributes(attrs).build()

    @Volatile private var generation = 0 // 止めるたびに進める。古い声の書き手と鳴り終わりの知らせを捨てる
    private var playing = false
    private var track: AudioTrack? = null
    private var odd: Byte? = null
    private var frames = 0L
    private var rolling = false // 生のままの声を鳴らし始めた
    private var kept: ByteArrayOutputStream? = null
    private var media: MediaPlayer? = null
    private var queue: ArrayDeque<Play>? = null // 前の声が鳴り終わるのを待つ、次の声

    fun on(p: Play) {
        queue?.let { it.addLast(p); return }
        if (p is Play.Begin && (track != null || media != null || kept != null)) {
            queue = ArrayDeque(listOf(p))
            return
        }
        when (p) {
            is Play.Begin -> begin(p)
            is Play.Sound -> sound(p.bytes)
            Play.End -> end()
        }
    }

    /** いま鳴らしている声をやめる（新しい言葉を送る・切れた・画面を閉じた）。鳴らしていれば [onDone] を呼ぶ。 */
    fun stop() {
        queue = null
        drop()
        done()
    }

    /** 1 つの声が鳴り終わった。並べた次の声があれば鳴らし、無ければ [onDone]。 */
    private fun finished() {
        drop()
        val next = queue ?: return done()
        queue = null
        next.forEach(::on)
    }

    /** いまの声の口を放す（知らせはしない）。 */
    private fun drop() {
        generation++
        val t = track
        track = null
        if (t != null) {
            runCatching { t.pause(); t.flush() }
            writer.execute { t.release() } // 書き手の糸で放す（書いている途中で放さない）
        }
        kept = null
        media?.release()
        media = null
        odd = null
    }

    fun release() {
        stop()
        writer.shutdown()
    }

    private fun begin(p: Play.Begin) {
        drop()
        if (!playing) {
            audio.requestAudioFocus(focus)
            playing = true
            onStart()
        }
        if (p.format == Wire.OPUS) {
            kept = ByteArrayOutputStream()
            return
        }
        val format = AudioFormat.Builder()
            .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
            .setSampleRate(p.rate)
            .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
            .build()
        val min = AudioTrack.getMinBufferSize(p.rate, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT)
        val t = try {
            AudioTrack.Builder()
                .setAudioAttributes(attrs)
                .setAudioFormat(format)
                .setBufferSizeInBytes(maxOf(min, p.rate)) // 0.5 秒ぶん（16 bit・1 ch）
                .setTransferMode(AudioTrack.MODE_STREAM)
                .build()
        } catch (e: Exception) {
            Log.w(TAG, "返事の声を鳴らす口を作れなかった", e)
            finished()
            return
        }
        frames = 0
        rolling = false
        track = t
    }

    /** 書き手の糸で、ここまでの書き込みのあとに鳴らし始める。 */
    private fun roll(t: AudioTrack) {
        if (rolling) return
        rolling = true
        val gen = generation
        writer.execute { if (gen == generation) runCatching { t.play() } }
    }

    private fun sound(bytes: ByteArray) {
        kept?.let { it.write(bytes); return }
        val t = track ?: return
        val carried = odd
        val all = if (carried != null) byteArrayOf(carried) + bytes else bytes
        val even = all.size - all.size % 2
        odd = if (even < all.size) all[even] else null
        if (even == 0) return
        frames += even / 2
        val gen = generation
        writer.execute { write(t, all, even, gen) }
        if (frames >= t.sampleRate * LEAD_MS / 1000) roll(t)
    }

    /**
     * 書き手の糸で、詰まっていれば少し待ちながら書く。止められたら（世代が変わったら）やめる。[TAIL_MAX_MS] のあいだ 1 字も
     * 書けなければやめる（頭の位置が進まない端末で、書き手が回り続けない）。
     */
    private fun write(t: AudioTrack, data: ByteArray, size: Int, gen: Int) {
        var at = 0
        var stuck = 0L
        while (at < size && gen == generation && stuck < TAIL_MAX_MS) {
            val n = t.write(data, at, size - at, AudioTrack.WRITE_NON_BLOCKING)
            if (n < 0) return
            if (n == 0) {
                // 溜めが満ちた。まだ鳴らしていなければ鳴らし始める（鳴らす頼みは、この書き込みの後ろで待っている）
                if (gen == generation && t.playState != AudioTrack.PLAYSTATE_PLAYING) runCatching { t.play() }
                Thread.sleep(WAIT_MS)
                stuck += WAIT_MS
            } else {
                at += n
                stuck = 0
            }
        }
    }

    private fun end() {
        kept?.let { playKept(it.toByteArray()); kept = null; return }
        val t = track ?: return
        val total = frames
        val gen = generation
        roll(t) // 0.3 秒より短い声
        writer.execute {
            // 書き終えた。溜めのぶんの無音を足して押し出し、書いた量を鳴らし終えるまで待つ（止められたらやめる）。stop は頭の
            // 位置を 0 に戻すので呼ばない
            val silence = ByteArray(runCatching { t.bufferSizeInFrames }.getOrDefault(0) * 2)
            write(t, silence, silence.size, gen)
            var waited = 0L
            while (gen == generation && runCatching { t.playbackHeadPosition.toLong() and 0xffffffffL }.getOrDefault(total) < total &&
                waited < TAIL_MAX_MS + total * 1000 / maxOf(1, t.sampleRate)
            ) {
                Thread.sleep(WAIT_MS)
                waited += WAIT_MS
            }
            main.post { if (gen == generation) finished() }
        }
    }

    private fun playKept(bytes: ByteArray) {
        if (bytes.isEmpty()) { finished(); return }
        val gen = generation
        val m = MediaPlayer()
        media = m
        // 鳴り終わりの知らせが来ない端末でも止まる。長さは 24 kbps から見積もり、2 倍に 5 秒を足す
        main.postDelayed({ if (gen == generation) finished() }, TAIL_MAX_MS + bytes.size * 8L * 1000 / OPUS_BPS * 2)
        try {
            m.setAudioAttributes(attrs)
            m.setDataSource(Bytes(bytes))
            m.setOnPreparedListener { if (gen == generation) it.start() }
            m.setOnCompletionListener { if (gen == generation) finished() }
            m.setOnErrorListener { _, what, extra ->
                Log.w(TAG, "縮めた返事の声を鳴らせなかった（$what/$extra）")
                if (gen == generation) finished()
                true
            }
            m.prepareAsync()
        } catch (e: Exception) {
            Log.w(TAG, "縮めた返事の声を鳴らせなかった", e)
            finished()
        }
    }

    private fun done() {
        if (!playing) return
        playing = false
        audio.abandonAudioFocusRequest(focus)
        onDone()
    }

    private class Bytes(private val b: ByteArray) : MediaDataSource() {
        override fun readAt(position: Long, buffer: ByteArray, offset: Int, size: Int): Int {
            if (position >= b.size) return -1
            val n = minOf(size.toLong(), b.size - position).toInt()
            System.arraycopy(b, position.toInt(), buffer, offset, n)
            return n
        }

        override fun getSize(): Long = b.size.toLong()
        override fun close() = Unit
    }

    private companion object {
        const val TAG = "paju"
        const val WAIT_MS = 20L
        const val LEAD_MS = 300 // 生のままの声は、これだけ書いてから鳴らし始める（仮・§8.12）
        const val OPUS_BPS = 24_000L // 機体が縮める速さ（§8.12）
        // 鳴り終わりを待つ上限は、声の長さにこれを足したもの（頭の位置が進まない端末でも止まる）。家の TTS_PLAY_MARGIN_SEC と同じ
        const val TAIL_MAX_MS = 5_000L
    }
}
