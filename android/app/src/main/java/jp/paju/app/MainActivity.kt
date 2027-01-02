package jp.paju.app

import android.app.Activity
import android.Manifest
import android.app.AlertDialog
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.location.Location
import android.location.LocationListener
import android.location.LocationManager
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.text.InputType
import android.util.Log
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.widget.Button
import android.widget.EditText
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.Switch
import android.widget.TextView
import jp.paju.core.Address
import jp.paju.core.Place
import jp.paju.core.FromMachine
import jp.paju.core.ReplyVoice
import jp.paju.core.Screen
import jp.paju.core.Wire
import jp.paju.voice.Ear
import jp.paju.voice.PajuVoice
import java.util.concurrent.FutureTask
import java.util.concurrent.TimeUnit

/**
 * 話す画面（課題9 端-c 段 c2）：話者のボタン、返事の字、字の入力。窓が家かほかの端末のものならグレーにする（§7.4）。
 *
 * スマホは 1 列（話者のボタンを上に横へ並べる）、タブレットは話者のボタンを左にいつも見える所へ縦に並べる（§4 の 7 の続き）。
 * 機体の番地・この端末の名前・いまの話者は、この端末にだけ残す（端末の設定）。話者のボタンに並べる名前は、つないだときに
 * 機体から受ける（アプリに家族の名前を書かない）。
 *
 * 声（c3）：画面を開いているあいだ、端末の中の音声認識で聞き、名前を呼ぶ合図のあとの言葉を送る（[PajuVoice]）。アプリを
 * 開いているあいだは画面を消さない（画面が消えると、つなぎ・耳・声が止まり、話が途中で切れる・本人の決定 2026-12-12）。
 *
 * 返事の声（c5）：画面のトグル「声で返す」をオンにすると、機体が家と同じ声で作った返事を鳴らす。「縮めて送る」をオンにすると、
 * 全部そろってから縮めて届く（通信量が少ない）。オフなら、届いたそばから生のまま鳴らす（本人の決定・2026-12-12）。
 *
 * 背景の色で、いま話しかけるのに要ることを見せる（本人の頼み・2026-12-12・[PajuVoice.Hearing]）。マイクが音を取っていなければ
 * グレー（聞き直しのすき間と、声を鳴らすあいだも）、「パジュ」と呼びかけが要るなら青、会話が続いていて名前なしで話せるなら緑。
 *
 * 「話す（パジュを呼ぶ）」の大きなボタンを押すと、「パジュ」とだけ言ったのと同じに、10 秒は名前なしで話せる（本人の頼み・
 * 2026-12-12「アプリに大きなボタンを用意して、パジュ、って言わなくていいようにできますか？」・[PajuVoice.call]）。
 *
 * 考え中の合図（c4）は部品が鳴らす（`PajuVoice` の `Beeper`・アプリでは変えない・2026-12-13 本人）。
 */
class MainActivity : Activity() {
    private val prefs by lazy { getSharedPreferences("paju", Context.MODE_PRIVATE) }
    private val main = Handler(Looper.getMainLooper())
    private val voice by lazy {
        PajuVoice(this, object : PajuVoice.Host {
            override fun changed() = render()
            override fun line(text: String) = this@MainActivity.line(text)
            override fun hello(speakers: List<String>) {
                showSpeakers(speakers)
                update() // つながるたび（開いたとき・機体が起動し直したあと）に、新しい版を見る
            }
            override fun order(order: FromMachine) = this@MainActivity.order(order)
            override fun earLost(why: String) = onEarLost(why)
            override fun hearing(now: PajuVoice.Hearing) {
                root.setBackgroundColor(
                    when (now) {
                        PajuVoice.Hearing.OFF -> MIC_OFF
                        PajuVoice.Hearing.NAME -> CALL_NAME
                        PajuVoice.Hearing.OPEN -> TALK_ON
                    },
                )
            }
        }).apply { talk.speaker = prefs.getString(KEY_SPEAKER, "") ?: "" }
    }
    private val talk get() = voice.talk
    private var started = false
    private val locations by lazy { getSystemService(LocationManager::class.java) }
    /** 届いた位置を、送る言葉の居場所にする（古ければ添えない・[Place.of]）。 */
    // 4 つとも書く（Android 10 までは残りの 3 つに中身が無く、位置を切り入れしたときに落ちる）
    private val located = object : LocationListener {
        override fun onLocationChanged(fix: Location) = place(fix)
        override fun onProviderEnabled(provider: String) = Unit
        override fun onProviderDisabled(provider: String) = Unit
        @Deprecated("Android 10 まで呼ばれる")
        override fun onStatusChanged(provider: String?, status: Int, extras: Bundle?) = Unit
    }
    private val placeStale = Runnable { voice.place = null } // 位置が届かないまま古くなったら、前の場所を言わない

    private var settings: AlertDialog? = null
    private lateinit var status: TextView
    private lateinit var log: TextView
    private lateinit var logScroll: ScrollView
    private lateinit var input: EditText
    private lateinit var send: Button
    private lateinit var call: Button
    private lateinit var speakerBox: LinearLayout
    private lateinit var root: LinearLayout
    private lateinit var speak: Switch
    private lateinit var small: Switch

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if (savedInstanceState == null) Updater.retry() // 開き直したら、断られた版ももう一度勧める
        val tablet = resources.configuration.smallestScreenWidthDp >= 600
        speakerBox = LinearLayout(this).apply { orientation = if (tablet) LinearLayout.VERTICAL else LinearLayout.HORIZONTAL }
        status = TextView(this).apply { textSize = 16f; setPadding(dp(12), dp(8), dp(12), dp(8)) }
        val settings = Button(this).apply { text = "設定"; setOnClickListener { askSettings() } }
        val top = LinearLayout(this).apply {
            gravity = Gravity.CENTER_VERTICAL
            addView(status, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
            addView(settings)
        }
        speak = Switch(this).apply {
            text = "声で返す"
            isChecked = prefs.getBoolean(KEY_SPEAK, false)
            setOnCheckedChangeListener { _, on -> prefs.edit().putBoolean(KEY_SPEAK, on).apply(); replyVoice() }
        }
        small = Switch(this).apply {
            text = "縮めて送る"
            isChecked = prefs.getBoolean(KEY_SMALL, false)
            setOnCheckedChangeListener { _, on -> prefs.edit().putBoolean(KEY_SMALL, on).apply(); replyVoice() }
        }
        val toggles = LinearLayout(this).apply {
            setPadding(dp(12), 0, dp(12), 0)
            addView(speak, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
            addView(small, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
        }
        log = TextView(this).apply { textSize = 18f; setPadding(dp(12), dp(8), dp(12), dp(8)) }
        logScroll = ScrollView(this).apply { addView(log) }
        input = EditText(this).apply { hint = "パジュに話す"; maxLines = 4 }
        send = Button(this).apply { text = "送る"; setOnClickListener { sendTyped() } }
        call = Button(this).apply {
            text = "話す（パジュを呼ぶ）"
            textSize = 22f
            setOnClickListener {
                if (earLost) again()
                voice.call()
            }
        }
        val bottom = LinearLayout(this).apply {
            addView(input, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
            addView(send)
        }
        val talkColumn = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(top)
            addView(toggles)
            addView(logScroll, LinearLayout.LayoutParams(MATCH_PARENT, 0, 1f))
            addView(call, LinearLayout.LayoutParams(MATCH_PARENT, dp(88)))
            addView(bottom)
        }
        root = if (tablet) {
            LinearLayout(this).apply {
                addView(ScrollView(context).apply { addView(speakerBox) }, LinearLayout.LayoutParams(dp(180), MATCH_PARENT))
                addView(talkColumn, LinearLayout.LayoutParams(0, MATCH_PARENT, 1f))
            }
        } else {
            LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                addView(HorizontalScrollView(context).apply { addView(speakerBox) })
                addView(talkColumn, LinearLayout.LayoutParams(MATCH_PARENT, 0, 1f))
            }
        }
        root.fitsSystemWindows = true
        root.setBackgroundColor(MIC_OFF)
        setContentView(root)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON) // 開いているあいだは画面を消さない
        replyVoice()
        render()
    }

    override fun onStart() {
        super.onStart()
        started = true
        connect()
        askOnce()
        again()
        startPlace()
    }

    override fun onDestroy() {
        super.onDestroy()
        if (Updater.host === updates) Updater.host = null
        main.removeCallbacksAndMessages(null) // 合図の音の仕事が古い画面を掴まないように
        voice.release()
    }

    override fun onStop() {
        super.onStop()
        started = false
        voice.stopListening()
        stopPlace()
        voice.close() // 画面を開いているあいだだけつなぐ・聞く・鳴らす（開いているあいだは画面を消さない）
    }

    private val updates = object : Updater.Host {
        // 話の途中、字を打っている途中、設定の途中、画面を閉じたあとは入れ替えない（アプリが一度終わるため）。画面の糸で見る
        override fun free(): Boolean {
            val look = FutureTask { started && !voice.talking && input.text.isEmpty() && settings?.isShowing != true }
            main.post(look)
            return look.get(5, TimeUnit.SECONDS)
        }
        override fun line(text: String) { main.post { this@MainActivity.line(text) } }
        override fun ask(intent: Intent): Boolean {
            if (started) startActivity(intent)
            return started
        }
    }

    private fun update() {
        val url = url() ?: return
        Updater.host = updates
        Updater.check(this, url, prefs.getString(KEY_SECRET, "") ?: "")
    }

    private fun url(): String? = Address.url(prefs.getString(KEY_ADDRESS, "") ?: "", deviceName())

    private fun connect() {
        val url = url()
        if (url == null || !voice.open(url, prefs.getString(KEY_SECRET, "") ?: "")) voice.close()
        render()
    }

    /**
     * 聞き始める。マイクの許しが無ければ 1 度だけ求める（端末に残す・断られても字は打てる）。聞けなくなったら訳を出し、
     * 画面を開き直すか「話す」を押すまで聞き直さない（[again]・出-fi）。
     */
    private fun startEar() {
        if (earLost) return
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) return
        if (!voice.listen()) onEarLost(Ear.CANNOT)
    }

    private fun again() {
        earLost = false
        startEar()
        render()
    }

    /** マイクと大まかな位置の許しを、それぞれ 1 度だけまとめて求める（端末に残す・断られても字は打てる、位置は添えない）。 */
    private fun askOnce() {
        val ask = listOf(
            Manifest.permission.RECORD_AUDIO to KEY_ASKED_MIC,
            Manifest.permission.ACCESS_COARSE_LOCATION to KEY_ASKED_PLACE,
        ).filter { (perm, key) -> checkSelfPermission(perm) != PackageManager.PERMISSION_GRANTED && !prefs.getBoolean(key, false) }
        if (ask.isEmpty()) return
        prefs.edit().apply { ask.forEach { (_, key) -> putBoolean(key, true) } }.apply()
        requestPermissions(ask.map { it.first }.toTypedArray(), REQ_PERMS)
    }

    /**
     * 大まかな位置を受け始める（許しがあれば・画面を開いているあいだだけ・[PLACE_EVERY_MS] ごと）。届いた位置は、送る言葉に
     * 居場所として添える。家のタブレットは車の中ではない。位置は画面にもログにも出さない。
     */
    private fun startPlace() {
        if (checkSelfPermission(Manifest.permission.ACCESS_COARSE_LOCATION) != PackageManager.PERMISSION_GRANTED) return
        val lm = locations ?: return
        // 位置が切れていても登録しておく（あとで入れれば届き始める）。他のアプリ頼みの passive は使わない（ほとんど届かない）
        val provider = listOf("fused", LocationManager.NETWORK_PROVIDER).firstOrNull { it in lm.allProviders } ?: return
        try {
            lm.getLastKnownLocation(provider)?.let { place(it) }
            lm.requestLocationUpdates(provider, PLACE_EVERY_MS, 0f, located, Looper.getMainLooper())
        } catch (e: SecurityException) {
            Log.w("paju", "位置を受けられない（${e.javaClass.simpleName}）")
        } catch (e: IllegalArgumentException) {
            Log.w("paju", "位置を受けられない（${e.javaClass.simpleName}）")
        }
    }

    private fun stopPlace() {
        locations?.removeUpdates(located)
        main.removeCallbacks(placeStale)
        voice.place = null
    }

    private fun place(fix: Location) {
        val age = (SystemClock.elapsedRealtimeNanos() - fix.elapsedRealtimeNanos) / 1_000_000
        voice.place = Place.of(fix.latitude, fix.longitude, age)
        main.removeCallbacks(placeStale)
        if (voice.place != null) main.postDelayed(placeStale, Place.FRESH_MS - age)
    }

    private fun onEarLost(why: String) {
        earLost = true
        line(why)
        render()
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode != REQ_PERMS) return
        permissions.forEachIndexed { i, perm ->
            val ok = grantResults.getOrNull(i) == PackageManager.PERMISSION_GRANTED
            when (perm) {
                Manifest.permission.RECORD_AUDIO ->
                    if (!ok) line("（マイクを使えないので、字で話してください）")
                    else if (started) startEar() // 画面を閉じていれば、次に開いたときに聞き始める
                Manifest.permission.ACCESS_COARSE_LOCATION -> if (ok && started) startPlace()
            }
        }
    }

    /** 画面のトグルを、送る言葉の頼み方にする。 */
    private fun replyVoice() {
        voice.replyVoice = when {
            !speak.isChecked -> ReplyVoice.OFF
            small.isChecked -> ReplyVoice.SMALL
            else -> ReplyVoice.RAW
        }
        small.isEnabled = speak.isChecked
    }

    private fun deviceName(): String =
        prefs.getString(KEY_DEVICE, null)?.takeIf { it.isNotBlank() } ?: Build.MODEL.take(Wire.NAME_MAX)

    private fun order(o: FromMachine) {
        when (o) {
            is FromMachine.Timer -> line(Clock.set(this, o))
            is FromMachine.Alarm -> line(Clock.set(this, o))
            is FromMachine.Music -> line(Clock.open(this, o))
            else -> Unit
        }
    }

    private fun sendTyped() {
        if (voice.say(input.text.toString())) input.setText("") // 打って送った言葉のあとも、声で続けられる
    }

    private fun showSpeakers(names: List<String>) {
        if (talk.speaker.isNotEmpty() && talk.speaker !in names) {
            talk.speaker = "" // 家族から外れた人は、いまの話者にしない
            prefs.edit().remove(KEY_SPEAKER).apply()
        }
        speakerBox.removeAllViews()
        for (name in names) {
            speakerBox.addView(Button(this).apply {
                text = name
                setOnClickListener {
                    talk.speaker = name
                    prefs.edit().putString(KEY_SPEAKER, name).apply()
                    render()
                }
            })
        }
    }

    private fun render() {
        val screen = talk.screen
        status.text = when (screen) {
            Screen.OFFLINE -> if (url() == null) "設定で機体の番地とこの端末の名前を入れてください" else "機体につながっていません"
            Screen.FREE -> "話せます"
            Screen.BUSY -> "いまはほかの人と話しています"
            Screen.WAITING -> "考えています…"
        } + (if (talk.speaker.isNotEmpty()) "（${talk.speaker}）" else "") + when {
            voice.stuck -> "・声を聞けません（聞き直しています）"
            voice.listening -> "・聞いています"
            else -> ""
        }
        val open = screen == Screen.FREE || screen == Screen.WAITING
        input.isEnabled = open
        send.isEnabled = open
        val alpha = if (open) 1f else 0.4f // 話せないときはグレー（§7.4）
        input.alpha = alpha
        send.alpha = alpha
        // 耳を止めている・話せない画面では、呼んでも届かない。聞き直しのすき間（一瞬グレー）では押せる（次に聞いた言葉から送る）
        // 考え中も押せない（呼んでも、届いた返事で会話の続きになる）
        val canCall = screen == Screen.FREE && (voice.listening || voice.stuck || earLost) // 聞けていなければ、押すと聞き直す
        call.isEnabled = canCall
        call.alpha = if (canCall) 1f else 0.4f
        for (i in 0 until speakerBox.childCount) {
            val b = speakerBox.getChildAt(i) as Button
            b.setTextColor(if (b.text == talk.speaker) Color.rgb(0, 102, 204) else Color.DKGRAY)
        }
    }

    private fun line(text: String) {
        log.append(if (log.text.isEmpty()) text else "\n$text")
        logScroll.post { logScroll.fullScroll(View.FOCUS_DOWN) }
    }

    private fun askSettings() {
        val address = EditText(this).apply { hint = "機体の番地（例 100.64.0.1）"; setText(prefs.getString(KEY_ADDRESS, "")) }
        val device = EditText(this).apply { hint = "この端末の名前"; setText(deviceName()) }
        val secret = EditText(this).apply {
            hint = "合言葉（機体の .env の DEVICE_LINK_KEYS の、この端末の名前の組）"
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD
            setText(prefs.getString(KEY_SECRET, ""))
        }
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(8), dp(16), 0)
            addView(address)
            addView(device)
            addView(secret)
        }
        fun save() = prefs.edit()
            .putString(KEY_ADDRESS, address.text.toString().trim())
            .putString(KEY_DEVICE, device.text.toString().trim())
            .putString(KEY_SECRET, secret.text.toString().trim())
            .apply()
        settings = AlertDialog.Builder(this)
            .setTitle("設定")
            .setView(box)
            .setPositiveButton("つなぐ") { _, _ ->
                save()
                connect()
            }
            .setNegativeButton("やめる", null)
            .apply { if (!Updater.allowed(this@MainActivity)) setNeutralButton("自動更新を許可する") { _, _ -> save(); startActivity(Updater.permission(this@MainActivity)) } }
            .show()
    }

    private fun dp(v: Int): Int = (v * resources.displayMetrics.density).toInt()

    private companion object {
        const val KEY_ADDRESS = "address"
        const val KEY_DEVICE = "device"
        const val KEY_SECRET = "secret"
        const val KEY_SPEAKER = "speaker"
        const val KEY_ASKED_MIC = "asked_mic"
        const val KEY_ASKED_PLACE = "asked_place"
        const val KEY_SPEAK = "speak" // 声で返す（仮の既定はオフ・字だけ）
        const val KEY_SMALL = "small" // 縮めて送る（仮の既定はオフ・生のまま）
        const val REQ_PERMS = 1
        const val PLACE_EVERY_MS = 60_000L // 位置を受け直す間隔（1 分・仮）

        /** 聞けなくなった（許しが無い・書き起こせない）。画面を開き直すか「話す」を押すまで覚える。 */
        var earLost = false
        val TALK_ON = Color.rgb(0x8B, 0xD6, 0x8F) // 会話が続いていて、名前なしで話せる（はっきりした緑・仮）
        val CALL_NAME = Color.rgb(0x9E, 0xC9, 0xF2) // マイクは聞いているが、「パジュ」と呼びかけが要る（青・仮）
        val MIC_OFF = Color.rgb(0xD0, 0xD0, 0xD0) // マイクが音を取っていない（グレー・仮）
    }
}
