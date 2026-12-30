package jp.paju.core

/**
 * 声の書き起こしから、機体へ送る言葉を選ぶ（課題9 端-c c3）。
 *
 * 名前で始まる言葉は送る。名前だけなら送らず、続く言葉を名前なしで受ける。返事のあとも、会話が続くあいだ（§7.4・家なら名前で
 * 開いた窓、端末なら返事から同じ長さ）は名前なしの言葉を送る。機体は端末に、その端末の窓が開いているかを送らないので、窓の長さ
 * （[WINDOW_MS]・機体の `WAKE_WINDOW_SEC` と見本で揃える）をアプリが自分で数える。返事を待つあいだも、名前なしの言葉は送った言葉
 * から同じ長さだけ受ける（そばの話し声を送り続けない）。話せなくなったら（つながっていない・グレー・[cut]）会話を切る。
 * 時刻は呼ぶ側が渡す（ミリ秒・話し始めた時刻）。会話を延ばすのは、送れた言葉（[sent]）と返事（[replied]）だけ。名前の無い言葉で
 * 延ばしたぶんは、パジュが返事をせずに閉じたら（黙ることにした・[closed]）か断ったら（[refused]）取り消す。周りの話を拾い続けない（出-fd・2026-12-30
 * 本人「A：黙った言葉では延ばさない」）。
 *
 * 端末がパジュの返事の声を鳴らすあいだ（[speaking] から [spoke] まで・端-c c5）は、何も送らない（自分の声を言葉として送らない）。
 * そのあいだの返事（声の送り終わりに届く closed）では延ばさず、鳴り終わり（[spoke]）から会話が続く。
 */
class Listen {
    private var until = Long.MIN_VALUE
    private var sure = Long.MIN_VALUE // 名前の無い言葉で延ばしたぶんを除いた [until]
    private var answered = false // いまの求めで返事が届いた
    private var speaking = false
    private var fresh = false // 呼ばれてから、まだ言葉を送っていない（最初の言葉に名前を付ける）

    fun heard(text: String, names: List<String>, screen: Screen, now: Long): String? {
        if (screen == Screen.OFFLINE || screen == Screen.BUSY) {
            cut()
            return null
        }
        if (speaking) return null
        val words = text.trim()
        if (words.isEmpty()) return null
        return when (Wake.hear(words, names)) {
            Heard.NAMED -> words
            Heard.NAME_ONLY -> null.also { called(now) }
            Heard.NONE -> when {
                now >= until || Wake.repeats(words, names) -> null
                // 呼ばれた（名前だけ・「話す」ボタン）あとの最初の言葉は、名前を付けて送る。機体は名前の無い端末の言葉を、
                // 返すか黙るかを判定し、前の会話の続きにもするので、名前で呼んだ新しい話しかけと分かるようにする
                fresh && names.isNotEmpty() -> "${names[0]}、$words".also { fresh = false }
                else -> words
            }
        }
    }

    /** 名前なしの言葉を、あと何ミリ秒送るか（0 なら「パジュ」と呼びかけが要る）。背景の色に使う（§8.6）。 */
    fun openFor(now: Long): Long = if (speaking || now >= until) 0 else until - now

    /** 名前だけで呼ばれた・「話す」ボタンを押された（§8.6）。そこから名前なしの言葉を送る。 */
    fun called(now: Long) {
        open(now)
        fresh = true
    }

    /** 言葉を機体へ送れた。そこから会話が続く。`named` は名前で始まる言葉か（パジュが黙っても、会話は続く）。 */
    fun sent(now: Long, named: Boolean) {
        if (named) open(now) else until = now + WINDOW_MS
        answered = false // 前の返事を、この言葉の返事と数えない
        fresh = false // 打った字を含め、呼んだあとの言葉はもう届いた
    }

    /** 返事が届いた。そこから会話が続く（声を鳴らしているあいだは、鳴り終わりから）。 */
    fun replied(now: Long) {
        answered = true
        fresh = false // 返事のあとは会話の続き（呼んだ最初の言葉ではない）
        if (!speaking) open(now)
    }

    /** 求めが閉じた。返事があったなら、そこから会話が続く。無かったなら、名前の無い言葉で延ばしたぶんを取り消す。 */
    fun closed(now: Long) {
        if (answered) replied(now) else until = sure
        answered = false
    }

    /** 送った言葉を断られた。名前の無い言葉で延ばしたぶんを取り消す。 */
    fun refused() {
        until = sure
    }

    private fun open(now: Long) {
        until = now + WINDOW_MS
        sure = until
    }

    /** 返事の声を鳴らし始めた。 */
    fun speaking() {
        speaking = true
    }

    /** 返事の声が鳴り終わった（止めたときも）。そこから会話が続く。鳴らしていなければ何もしない。 */
    fun spoke(now: Long) {
        if (!speaking) return
        speaking = false
        fresh = false
        open(now)
    }

    /** 話せなくなった（切れた・窓がほかの口のものになった・画面を閉じた）。会話を切る。 */
    fun cut() {
        until = Long.MIN_VALUE
        sure = Long.MIN_VALUE
        answered = false
        fresh = false
        speaking = false
    }

    companion object {
        /** 会話が続くあいだ（機体の窓 `core/wake_window.WAKE_WINDOW_SEC` と同じ・見本の `window_sec`）。 */
        const val WINDOW_MS = 10_000L
    }
}
