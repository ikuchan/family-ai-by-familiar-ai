package jp.paju.voice

import android.content.Context
import android.media.AudioAttributes
import android.media.SoundPool
import android.os.Handler
import android.util.Log
import jp.paju.core.Beeps

/**
 * 考え中の合図を鳴らす（課題9 端-c c4）。機体から `cue` が届いたら、その種類の電子音を、返事か閉じるまで 1 秒ごとに鳴らす
 * （[jp.paju.core.Talk.beep]・[Beeps.INTERVAL_MS]）。家のパジュと同じく、名前だけで呼ばれたときは鳴らさない。
 *
 * 部品が鳴らし、使い手（パジュのアプリ・g-bowl）は鳴らし方を変えられない（2026-12-13 本人「パジュとアプリと同じに揃えて。
 * 変えられない形にして」）。音は組み立てのときに機体の `sounds/` から部品の `beeps/` へ写す（`voice/build.gradle.kts`）。
 */
internal class Beeper(context: Context, private val main: Handler) {
    private val pool = SoundPool.Builder()
        .setMaxStreams(1)
        .setAudioAttributes(
            AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_MEDIA) // 音楽と同じ音（返事の声と同じ流れ・同じ音量のつまみ）
                .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                .build(),
        )
        .build()
    private val sounds = mutableMapOf<String, Int>()
    private var ringing: String? = null // いま鳴らしている合図（Talk.beep を写す。変わったら鳴らし直す）
    private val tick = object : Runnable {
        override fun run() {
            val file = ringing ?: return
            sounds[file]?.let { pool.play(it, 1f, 1f, 1, 0, 1f) }
            main.postDelayed(this, Beeps.INTERVAL_MS)
        }
    }

    init {
        for (file in Beeps.FILES.values.toSet()) {
            runCatching { context.assets.openFd("beeps/$file").use { sounds[file] = pool.load(it, 1) } }
                .onFailure { Log.w("paju", "合図の音を読めなかった（$file）", it) }
        }
    }

    /** いま鳴らす合図（[jp.paju.core.Talk.beep]）に合わせる。新しい合図はすぐ鳴らし、null なら止める。 */
    fun sync(beep: String?) {
        if (beep == ringing) return
        ringing = beep
        main.removeCallbacks(tick)
        tick.run()
    }

    fun release() {
        main.removeCallbacks(tick)
        ringing = null
        pool.release()
    }
}
