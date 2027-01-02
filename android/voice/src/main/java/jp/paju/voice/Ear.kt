package jp.paju.voice

import android.content.Context
import android.content.Intent
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import jp.paju.core.Retry

/**
 * 端末の中の音声認識で聞き続ける耳（課題9 端-c c3・§4 の 4）。書き起こしを、話し始めた時刻と一緒に 1 つずつ渡し、聞き終えるたび
 * （話し終えた・何も聞こえなかった）に聞き直す。音は端末の外へ出さない：端末の中で書き起こせる認識（Android 12 から）だけを使い、
 * 無い端末では声で話せない（字は打てる）。認識は画面の糸でだけ動かす。認識の働き手が落ちたら作り直す。
 * ほかのアプリがマイクを使っているなどで失敗が続いても、聞くのはやめず、間をあけて聞き直す（[Retry]・出-fi）。聞けないことと、
 * 戻ったことは [onTrouble] で知らせる。
 *
 * マイクがいま音を取っているか（認識が聞く用意ができてから、聞き終える・誤る・止めるまで）を [onMic] で知らせる。聞き直しの
 * すき間は取っていない（そのあいだの声は届かない）。聞き終えて書き起こしを渡したあと（何も聞こえなかったときも）に [onQuiet] を呼ぶ。
 */
class Ear(
    private val context: Context,
    private val onWords: (text: String, startedAt: Long) -> Unit,
    private val onLost: (String) -> Unit,
    private val onTrouble: (String) -> Unit = {},
    private val onMic: (Boolean) -> Unit = {},
    private val onQuiet: () -> Unit = {},
) {
    private val main = Handler(Looper.getMainLooper())
    private var recognizer: SpeechRecognizer? = null
    private var startedAt = 0L
    private val retry = Retry()
    private var mic = false

    /** 誰かが話している途中か（話し始めから、書き起こしを渡し終えるまで）。 */
    var hearing = false
        private set

    val listening: Boolean get() = recognizer != null

    /** 失敗が続いていて、いまは聞けていない（聞き直している）。 */
    val stuck: Boolean get() = retry.stuck

    /** 聞き始める。端末の中で書き起こせなければ false。 */
    fun start(): Boolean {
        if (recognizer != null) return true
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S || !SpeechRecognizer.isOnDeviceRecognitionAvailable(context)) return false
        recognizer = SpeechRecognizer.createOnDeviceSpeechRecognizer(context).apply { setRecognitionListener(listener) }
        listen()
        return true
    }

    fun stop() {
        main.removeCallbacksAndMessages(null)
        recognizer?.destroy()
        recognizer = null
        hearing = false
        micOn(false)
    }

    /** 聞けていなければ、次の間を待たずにすぐ聞き直す。 */
    fun retryNow() {
        if (!stuck) return
        main.removeCallbacksAndMessages(null)
        if (recognizer != null) listen() else if (!start()) onLost(CANNOT) // 作り直しを待っているところなら、いま作る
    }

    private fun heard() {
        if (retry.ok()) onTrouble(BACK)
    }

    private fun micOn(on: Boolean) {
        if (mic == on) return
        mic = on
        onMic(on)
    }

    private fun listen() {
        startedAt = SystemClock.elapsedRealtime()
        recognizer?.startListening(
            Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH)
                .putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
                .putExtra(RecognizerIntent.EXTRA_LANGUAGE, "ja-JP"),
        )
    }

    /** 聞き終えた（結果か誤り）あとに聞き直す。終えた回なので取り消しはしない。 */
    private fun again(delayMs: Long) {
        main.removeCallbacksAndMessages(null)
        main.postDelayed({ listen() }, delayMs)
    }

    /** 働き手が落ちた・おかしくなった：作り直して聞き直す。 */
    private fun rebuild(delayMs: Long) {
        stop()
        main.postDelayed({ if (!start()) onLost(CANNOT) }, delayMs)
    }

    private val listener = object : RecognitionListener {
        override fun onResults(results: Bundle?) {
            micOn(false)
            heard()
            results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull()?.let { onWords(it, startedAt) }
            hearing = false
            again(RESTART_MS)
            onQuiet()
        }

        override fun onError(error: Int) {
            hearing = false
            micOn(false)
            when (error) {
                SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> lose("（マイクを使えないので、字で話してください）")
                SpeechRecognizer.ERROR_LANGUAGE_NOT_SUPPORTED, SpeechRecognizer.ERROR_LANGUAGE_UNAVAILABLE ->
                    lose("（この端末の中に日本語の書き起こしが入っていません。字で話してください）")
                SpeechRecognizer.ERROR_NO_MATCH, SpeechRecognizer.ERROR_SPEECH_TIMEOUT -> { heard(); again(RESTART_MS) }
                else -> {
                    // 認識が忙しい・音が取れない・働き手が落ちたなど
                    val delay = retry.failed()
                    if (retry.telling) onTrouble(trouble(error))
                    if (error == SpeechRecognizer.ERROR_SERVER_DISCONNECTED || error == SpeechRecognizer.ERROR_CLIENT) rebuild(delay)
                    else again(delay)
                }
            }
            onQuiet()
        }

        override fun onBeginningOfSpeech() {
            hearing = true
            startedAt = SystemClock.elapsedRealtime() // 会話が続くあいだは、言い終えた時刻でなく話し始めた時刻で見る
        }

        override fun onReadyForSpeech(params: Bundle?) = micOn(true)
        override fun onRmsChanged(rmsdB: Float) = Unit
        override fun onBufferReceived(buffer: ByteArray?) = Unit
        override fun onEndOfSpeech() = micOn(false) // 話し終えた。書き起こしているあいだは音を取らない
        override fun onPartialResults(partialResults: Bundle?) = Unit
        override fun onEvent(eventType: Int, params: Bundle?) = Unit
    }

    private fun lose(why: String) {
        stop()
        onLost(why)
    }

    companion object {
        private const val RESTART_MS = 200L
        const val CANNOT = "（この端末の中では声を書き起こせません。字で話してください）"
        private const val BACK = "（声を聞けるようになりました）"

        /** 番号は Android の認識の誤り（3＝音を取れない・8＝認識が忙しい など）。写真で送ってもらえば訳が分かるように出す。 */
        private fun trouble(error: Int) =
            "（いま声を聞けません。ほかのアプリがマイクを使っているかもしれません。空けば自動で戻ります。番号 $error）"
    }
}
