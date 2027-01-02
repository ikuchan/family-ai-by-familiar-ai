package jp.paju.voice

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import jp.paju.core.FromMachine
import jp.paju.core.Heard
import jp.paju.core.Later
import jp.paju.core.Listen
import jp.paju.core.Place
import jp.paju.core.Play
import jp.paju.core.ReplyVoice
import jp.paju.core.Screen
import jp.paju.core.Talk
import jp.paju.core.VoiceIn
import jp.paju.core.Wake
import jp.paju.core.Wire

/**
 * 機体のパジュと声で話す部品（課題9 端-c c3・c5）。パジュのアプリと g-bowl が同じものを使う。画面は持たない。
 *
 * つなぐ（[open]）、聞く（[listen]）、言葉を送る（[say]）、返事の声を鳴らす、をまとめる。決まりは `core` にあり
 * （[Talk]：話せるか・考え中の合図・頼み、[Listen]：送る言葉と会話が続くあいだ、[VoiceIn]：返事の声の組み立て）、ここは
 * Android の口（[Link]・[Ear]・[Player]）とつなぐだけ。呼ぶのは画面の糸から。
 *
 * 返事の声（c5）：[replyVoice] が OFF でなければ、送る言葉に頼み方を添え、届いた声を鳴らす。返事の字が届いたら、声より
 * 先に耳を止め（音声認識を止めた直後に鳴らし始めると、出だしが途切れる疑いがある・§8.12）、鳴り終わるまで止めておく（自分の
 * 声を言葉として送らない）。声が来ないまま求めが閉じたか、字から [NO_VOICE_MS]（縮めて送るなら [NO_VOICE_SMALL_MS]）たっても声が始まらなければ、
 * 耳を戻す。返事が何行かあるときは、行と行のあいだで耳を戻さない。
 * 会話が続くあいだは鳴り終わりから数える。新しい言葉を送るときは、鳴らしている声をやめる。
 *
 * 人が話している途中に遅れた答え（待っている返事の無い `say`）が届いたら、字はすぐ出し、声は話し終えるまで待つ（[Later]・出-fd。
 * すぐ耳を止めると、話している言葉が切れる）。
 *
 * 考え中の合図（c4）は部品が鳴らす（[Beeper]・家と同じく名前だけでは鳴らさない）。使い手は鳴らし方を変えられない
 * （2026-12-13 本人「パジュとアプリと同じに揃えて。変えられない形にして」）。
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

        /** 機体から届いた頼み（タイマー・アラーム・行き先・Spotify）。渡すのは [Talk.on] が返したとき。 */
        fun order(order: FromMachine) = Unit

        /** 聞けなくなった（マイクの許しが無い・書き起こせない）。訳の一行。 */
        fun earLost(why: String) = Unit

        /** マイクがいま音を取っているかが変わった（聞き直しのすき間と、声を鳴らすあいだは取っていない）。 */
        fun mic(on: Boolean) = Unit

        /** いま話しかけるのに要ることが変わった（[Hearing]・背景の色に使う・§8.6）。 */
        fun hearing(now: Hearing) = Unit
    }

    /** いま話しかけるのに要ること。 */
    enum class Hearing {
        /** マイクが音を取っていないか、機体とつながっていない・窓がほかの口のもの（話しても届かない）。 */
        OFF,

        /** 「パジュ」と呼びかけてから話す。 */
        NAME,

        /** 会話が続いていて、名前なしで話せる。 */
        OPEN,
    }

    private val main = Handler(Looper.getMainLooper())
    private val beeper = Beeper(context, main) // 考え中の合図は部品が鳴らす（使い手は変えられない・2026-12-13 本人）

    /** 話す画面の状態（[Talk.screen]・[Talk.beep]・[Talk.speaker]）。 */
    val talk = Talk()
    private val listen = Listen()
    private val voiceIn = VoiceIn()
    private val later = Later()
    private val link = Link(::onMessage, ::onBytes, ::onDown) {
        host.line("合言葉が違うので、機体につなげません。設定の合言葉を直してください")
    }
    private val ear = Ear(
        context,
        ::onHeard,
        onLost = { why -> wantEar = false; host.earLost(why); changed() },
        onTrouble = { host.line(it); changed() },
        onMic = { mic = it; host.mic(it); changed() },
        onQuiet = ::playLater,
    )
    private val player: Player = Player(
        context,
        onStart = { voiceDue(false); onSpeaking() },
        onDone = { if (!due) onSpoke() }, // 次の行の声がまだ来るなら、耳は止めたまま
    )
    private var due = false // 返事の字が届き、その声がまだ始まっていない
    private var names: List<String> = emptyList()
    private var wantEar = false // 使い手が聞いてほしいか（声を鳴らすあいだ耳を止めても、鳴り終われば戻す）
    private var speaking = false
    private var mic = false // マイクがいま音を取っているか
    private var hearing = Hearing.OFF // 使い手へ最後に知らせたもの

    /** 話の途中か（話している・考え中・返事の声を待つか鳴らすあいだ・名前なしで話せるあいだ）。アプリの入れ替えが待つ（課題9 §8.14）。 */
    val talking: Boolean
        get() = ear.hearing || talk.waiting || due || speaking || listen.openFor(SystemClock.elapsedRealtime()) > 0

    /** 返事の声の頼み方（画面のトグル）。次に送る言葉から効く。 */
    var replyVoice = ReplyVoice.OFF

    /**
     * 聞いている人の居場所（緯度経度と車の中・2026-12-13）。使い手が持たせると、送る言葉ごとに添える。null なら添えない
     * （パジュのアプリは持たせないので、いままでと同じ）。古くなった位置は、使い手が緯度経度を外して持たせ直す。
     */
    var place: Place? = null
    private var asked = ReplyVoice.OFF // 最後に送った言葉に添えた頼み方（いま届く返事の声は、これで決まる）

    /** 耳が聞いているか（声を鳴らすあいだは止めている）。 */
    val listening: Boolean get() = ear.listening

    /** 耳が失敗続きで、いまは聞けていない（間をあけて聞き直している・出-fi）。 */
    val stuck: Boolean get() = ear.stuck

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
        changed()
        return ok
    }

    fun stopListening() {
        wantEar = false
        ear.stop()
        playLater()
        listen.cut()
        changed()
    }

    /** 使い終えた（画面を壊した）。 */
    fun release() {
        stopListening()
        close()
        player.release()
        beeper.release()
        main.removeCallbacksAndMessages(null)
    }

    /** 「パジュ」とだけ言ったのと同じにする（画面の「話す」ボタン・§8.6）。そこから名前なしで話せる。 */
    fun call() {
        if (wantEar && !speaking) ear.retryNow()
        listen.called(SystemClock.elapsedRealtime())
        changed()
    }

    /** 打った字か、聞いた言葉を送る。送れたら真。 */
    fun say(text: String): Boolean {
        val voice = replyVoice
        val raw = Wire.encodeSay(text, talk.speaker, voice, place)
        if (raw == null) {
            host.line("（送れない言葉です。空か、長すぎます）")
            return false
        }
        if (!link.send(raw)) {
            host.line("（機体につながっていません）")
            return false
        }
        val cut = voiceIn.sent()
        later.sent(cut = cut.isNotEmpty())
        cut.forEach(player::on) // 前の返事の声はやめ、まだ届く前の声の始めも捨てる（機体もやめる）
        voiceDue(false) // 前の返事の声は、もう待たない
        asked = voice
        player.stop()
        onSpoke()
        host.line("${talk.speaker.ifEmpty { "わたし" }}：${text.trim()}")
        val serial = talk.sent()
        listen.sent(SystemClock.elapsedRealtime(), named = Wake.hear(text.trim(), names) != Heard.NONE)
        main.postDelayed({ talk.timedOut(serial); changed() }, WAIT_MS)
        changed()
        return true
    }

    private fun onHeard(text: String, startedAt: Long) {
        val words = listen.heard(text, names, talk.screen, startedAt)
        if (words == null) changed() else say(words) // 名前だけなら、そこから名前なしで話せる
    }

    private fun onMessage(msg: FromMachine) {
        val orders = talk.on(msg) // 求めが閉じたら、預かった頼みが返る
        val plays = voiceIn.on(msg)
        if (plays.any { it is Play.Begin }) voiceDue(false) // 声が始まった（前の声の後ろに並んでも）
        plays.forEach(::play)
        when (msg) {
            is FromMachine.Hello -> { names = msg.names; host.hello(msg.speakers) }
            is FromMachine.Say -> {
                host.line("パジュ：${msg.display}")
                val voiced = asked != ReplyVoice.OFF && msg.text.isNotBlank() // 機体は字が空なら声を作らない
                val wait = voiced && !talk.waiting && ear.hearing
                if (voiced) {
                    if (wait) {
                        later.start()
                        main.removeCallbacks(laterUp)
                        main.postDelayed(laterUp, LATER_MS)
                    } else {
                        playLater() // 待たせた声があれば、先に鳴らす（耳を止めると、話し終えた知らせが来ない）
                        onSpeaking() // 声が続く。先に耳を止める
                        voiceDue(true)
                    }
                }
                // 声を待たせるあいだは会話を開かない（いま続いている周りの話を送らない）。鳴り終わりから開く
                if (!wait) listen.replied(SystemClock.elapsedRealtime())
            }
            FromMachine.Closed -> {
                listen.closed(SystemClock.elapsedRealtime())
                later.sent(cut = false) // 声が来ないまま閉じたなら、もう待たない
                voiceDue(false)
                if (!player.playing) onSpoke() // 声が来ないまま閉じた
            }
            is FromMachine.Window -> if (msg.busy) listen.cut()
            FromMachine.Refused -> { listen.refused(); host.line("（いまは話せません）") }
            else -> Unit
        }
        changed()
        orders.forEach(host::order)
    }

    private fun onBytes(bytes: ByteArray) {
        voiceIn.bytes(bytes).forEach(::play)
    }

    private fun play(p: Play) {
        if (!later.keep(p)) player.on(p)
    }

    /** 預かった答えの声を鳴らす（話し終えた・聞くのをやめた・[LATER_MS] たった）。声がまだ届いていなければ、耳を止めて待つ。 */
    private fun playLater() {
        val plays = later.release() ?: return
        main.removeCallbacks(laterUp)
        onSpeaking()
        if (plays.isEmpty()) voiceDue(true) else plays.forEach(player::on)
    }

    private val laterUp = Runnable { playLater() }

    private fun onDown() {
        voiceIn.cut()
        later.drop()
        listen.cut()
        player.stop()
        voiceDue(false)
        onSpoke() // 声を待っていたなら、耳を戻す（会話は切ったまま）
        talk.disconnected()
        changed()
    }

    private fun onSpeaking() {
        main.removeCallbacks(earBack)
        listen.speaking() // 会話を切られていても、声を鳴らすあいだは送らず、鳴り終わりから数える
        if (speaking) return
        speaking = true
        ear.stop() // 自分の声を聞かない
        changed()
    }

    private fun onSpoke() {
        if (!speaking) return
        speaking = false
        listen.spoke(SystemClock.elapsedRealtime())
        main.postDelayed(earBack, EAR_BACK_MS) // 声の尻尾（ブルートゥースの遅れなど）を聞かないように、少し待ってから聞き直す
        changed()
    }

    /** 使い手へ、描き直しと、話しかけるのに要ることの変わり目を知らせる。会話が切れる時刻に、もう一度見る。 */
    private fun changed() {
        main.removeCallbacks(recheck)
        val left = listen.openFor(SystemClock.elapsedRealtime())
        val heard = mic && talk.screen != Screen.OFFLINE && talk.screen != Screen.BUSY // 話せない画面では、名前つきでも届かない
        val now = if (!heard) Hearing.OFF else if (left > 0) Hearing.OPEN else Hearing.NAME
        if (left > 0) main.postDelayed(recheck, left)
        if (now != hearing) {
            hearing = now
            host.hearing(now)
        }
        beeper.sync(if (speaking) null else talk.beep) // 待たせた答えの声に、次の言葉の合図を重ねない
        host.changed()
    }

    private val recheck = Runnable { changed() }

    /** 返事の字が届いて声を待つ（真）・声が始まったか、待つのをやめた（偽）。待つのは [NO_VOICE_MS] まで。 */
    private fun voiceDue(on: Boolean) {
        due = on
        main.removeCallbacks(noVoice)
        if (on) main.postDelayed(noVoice, if (asked == ReplyVoice.SMALL) NO_VOICE_SMALL_MS else NO_VOICE_MS)
    }

    /** 字から待っても声が始まらない（合成できなかったなど）。鳴り終わったときと同じく、耳を戻して会話を続ける。 */
    private val noVoice: Runnable = Runnable {
        due = false
        if (!player.playing) onSpoke()
    }

    private val earBack = Runnable {
        if (wantEar && !speaking && !ear.start()) {
            wantEar = false
            host.earLost(Ear.CANNOT)
        }
        changed()
    }

    private companion object {
        const val WAIT_MS = 180_000L // 返事を待つのは 3 分まで（仮・§8.5）
        const val LATER_MS = 30_000L // 話している途中に届いた答えの声を待たせる上限（仮・§8.6）
        const val EAR_BACK_MS = 500L // 鳴り終わりから聞き直すまで（仮・§8.12）
        const val NO_VOICE_MS = 10_000L // 返事の字から声が始まるのを待つ上限（生のまま・仮・§8.12）
        const val NO_VOICE_SMALL_MS = 30_000L // 縮めて送るときは、全部作って縮めてから届く（仮・§8.12）
    }
}
