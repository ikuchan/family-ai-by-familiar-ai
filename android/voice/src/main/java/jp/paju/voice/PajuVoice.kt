package jp.paju.voice

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import jp.paju.core.FromMachine
import jp.paju.core.Listen
import jp.paju.core.ReplyVoice
import jp.paju.core.Talk
import jp.paju.core.VoiceIn
import jp.paju.core.Wire

/**
 * 機体のパジュと声で話す部品（課題9 端-c c3・c5）。パジュのアプリと g-bowl が同じものを使う。画面は持たない。
 *
 * つなぐ（[open]）、聞く（[listen]）、言葉を送る（[say]）、返事の声を鳴らす、をまとめる。決まりは `core` にあり
 * （[Talk]：話せるか・考え中の合図・頼み、[Listen]：送る言葉と会話が続くあいだ、[VoiceIn]：返事の声の組み立て）、ここは
 * Android の口（[Link]・[Ear]・[Player]）とつなぐだけ。呼ぶのは画面の糸から。
 *
 * 返事の声（c5）：[replyVoice] が OFF でなければ、送る言葉に頼み方を添え、届いた声を鳴らす。鳴らすあいだは耳を止め
 * （自分の声を言葉として送らない）、会話が続くあいだは鳴り終わりから数える。新しい言葉を送るときは、鳴らしている声をやめる。
 *
 * 知らせは [Host] へ渡す。画面の無い使い手（g-bowl）は、要るものだけ受ければよい。
 */
class PajuVoice(context: Context, private val host: Host) {
    /** 使い手への知らせ。どれも画面の糸で呼ぶ。 */
    interface Host {
        /** 話せるか・考え中の合図・聞いているか・話者が変わった（[talk] を見て描き直す）。 */
        fun changed() = Unit

        /** 画面に出す一行（話した言葉・パジュの返事の字・断りや誤りの知らせ）。 */
        fun line(text: String) = Unit

        /** つないだ。機体の家族の呼び名（話者のボタンに並べる）。 */
        fun hello(speakers: List<String>) = Unit

        /** 機体から届いた頼み（タイマー・アラーム・Spotify）。渡すのは [Talk.on] が返したとき。 */
        fun order(order: FromMachine) = Unit

        /** 聞けなくなった（マイクの許しが無い・書き起こせない）。訳の一行。 */
        fun earLost(why: String) = Unit

        /** マイクがいま音を取っているかが変わった（聞き直しのすき間と、声を鳴らすあいだは取っていない）。 */
        fun mic(on: Boolean) = Unit
    }

    private val main = Handler(Looper.getMainLooper())

    /** 話す画面の状態（[Talk.screen]・[Talk.beep]・[Talk.speaker]）。 */
    val talk = Talk()
    private val listen = Listen()
    private val voiceIn = VoiceIn()
    private val link = Link(::onMessage, ::onBytes, ::onDown) {
        host.line("合言葉が違うので、機体につなげません。設定の合言葉を直してください")
    }
    private val ear = Ear(
        context,
        ::onHeard,
        onLost = { why -> wantEar = false; host.earLost(why); host.changed() },
        onMic = { host.mic(it) },
    )
    private val player = Player(context, onStart = ::onSpeaking, onDone = ::onSpoke)
    private var names: List<String> = emptyList()
    private var wantEar = false // 使い手が聞いてほしいか（声を鳴らすあいだ耳を止めても、鳴り終われば戻す）
    private var speaking = false

    /** 返事の声の頼み方（画面のトグル）。次に送る言葉から効く。 */
    var replyVoice = ReplyVoice.OFF

    /** 耳が聞いているか（声を鳴らすあいだは止めている）。 */
    val listening: Boolean get() = ear.listening

    /** つなぐ。つなぎ先か合言葉が読めなければ偽（つながない）。 */
    fun open(url: String, secret: String): Boolean {
        onDown() // つなぎ直す前に、前のつながりの声を止める（前のつながりの voice_end はもう届かない）
        if (link.open(url, secret)) return true
        close()
        return false
    }

    /** つながりを切り、耳と声も止める。 */
    fun close() {
        link.close()
        onDown()
    }

    /** 聞き始める。端末の中で書き起こせなければ偽。マイクの許しは使い手が先に取る。 */
    fun listen(): Boolean {
        wantEar = true
        if (speaking) return true // 鳴り終われば聞き始める
        val ok = ear.start()
        if (!ok) wantEar = false
        host.changed()
        return ok
    }

    fun stopListening() {
        wantEar = false
        ear.stop()
        listen.cut()
        host.changed()
    }

    /** 使い終えた（画面を壊した）。 */
    fun release() {
        stopListening()
        close()
        player.release()
        main.removeCallbacksAndMessages(null)
    }

    /** 打った字か、聞いた言葉を送る。送れたら真。 */
    fun say(text: String): Boolean {
        val raw = Wire.encodeSay(text, talk.speaker, replyVoice)
        if (raw == null) {
            host.line("（送れない言葉です。空か、長すぎます）")
            return false
        }
        if (!link.send(raw)) {
            host.line("（機体につながっていません）")
            return false
        }
        voiceIn.sent().forEach(player::on) // 前の返事の声はやめ、まだ届く前の声の始めも捨てる（機体もやめる）
        player.stop()
        host.line("${talk.speaker.ifEmpty { "わたし" }}：${text.trim()}")
        val serial = talk.sent()
        listen.sent(SystemClock.elapsedRealtime())
        main.postDelayed({ talk.timedOut(serial); host.changed() }, WAIT_MS)
        host.changed()
        return true
    }

    private fun onHeard(text: String, startedAt: Long) {
        val words = listen.heard(text, names, talk.screen, startedAt) ?: return
        say(words)
    }

    private fun onMessage(msg: FromMachine) {
        val orders = talk.on(msg) // 求めが閉じたら、預かった頼みが返る
        voiceIn.on(msg).forEach(player::on)
        when (msg) {
            is FromMachine.Hello -> { names = msg.names; host.hello(msg.speakers) }
            is FromMachine.Say -> { host.line("パジュ：${msg.display}"); listen.replied(SystemClock.elapsedRealtime()) }
            FromMachine.Closed -> listen.replied(SystemClock.elapsedRealtime())
            is FromMachine.Window -> if (msg.busy) listen.cut()
            FromMachine.Refused -> host.line("（いまは話せません）")
            else -> Unit
        }
        host.changed()
        orders.forEach(host::order)
    }

    private fun onBytes(bytes: ByteArray) {
        voiceIn.bytes(bytes).forEach(player::on)
    }

    private fun onDown() {
        voiceIn.cut()
        listen.cut()
        player.stop()
        talk.disconnected()
        host.changed()
    }

    private fun onSpeaking() {
        main.removeCallbacks(earBack)
        speaking = true
        listen.speaking()
        ear.stop() // 自分の声を聞かない
        host.changed()
    }

    private fun onSpoke() {
        speaking = false
        listen.spoke(SystemClock.elapsedRealtime())
        main.postDelayed(earBack, EAR_BACK_MS) // 声の尻尾（ブルートゥースの遅れなど）を聞かないように、少し待ってから聞き直す
        host.changed()
    }

    private val earBack = Runnable {
        if (wantEar && !speaking && !ear.start()) wantEar = false
        host.changed()
    }

    private companion object {
        const val WAIT_MS = 180_000L // 返事を待つのは 3 分まで（仮・§8.5）
        const val EAR_BACK_MS = 500L // 鳴り終わりから聞き直すまで（仮・§8.12）
    }
}
