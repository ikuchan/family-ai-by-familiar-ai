package jp.paju.app

import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.pm.PackageInstaller
import android.net.Uri
import android.os.Build
import android.provider.Settings
import jp.paju.core.Address
import org.json.JSONObject
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest

/**
 * 自分で新しい版に入れ替わる（本人の決定・2026-12-26・課題9 §8.14・手本は g-bowl の Updater）。機体につながるたびに、端末の口の隣の
 * 置き場を同じ合言葉で見て、新しければ取って入れる。話の途中には入れ替えない。署名が違うものは Android が断る。
 */
object Updater {
    interface Host {
        /** いま入れ替えてよいか（取りに行く糸から呼ぶ）。 */
        fun free(): Boolean
        fun line(text: String)
        /** Android の確認画面を出す（画面の糸から呼ぶ）。出せなければ偽。 */
        fun ask(intent: Intent): Boolean
    }

    @Volatile var host: Host? = null
    @Volatile private var busy = false
    @Volatile private var tried = 0L // 入れようとしている版か、断られた・入れられない版（つなぎ直すたびに出さない）
    private var told = false // 許可の案内は、アプリを動かしているあいだ 1 度だけ

    fun allowed(c: Context) = c.packageManager.canRequestPackageInstalls()

    /** 次につないだときにやり直す（一時の失敗と、アプリを開き直したとき）。 */
    fun retry() { tried = 0L }

    fun permission(c: Context) = Intent(Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES, Uri.parse("package:${c.packageName}"))

    /** `link` は話すつなぎ先（[Address.url]）。 */
    fun check(context: Context, link: String, secret: String) {
        val c = context.applicationContext
        if (busy) return
        if (!allowed(c)) {
            if (!told) host?.line("（「設定」の「自動更新を許可する」を押すと、新しい版に自分で入れ替わります）")
            told = true
            return
        }
        busy = true
        Thread {
            try {
                update(c, link, secret)
            } catch (e: Exception) {
                host?.line("（新しい版を入れられなかった：${e.javaClass.simpleName}。次につないだときにやり直します）")
            } finally {
                busy = false
            }
        }.start()
    }

    private fun update(c: Context, link: String, secret: String) {
        val seen = open(link, "version.json", secret) ?: return // まだ何も置いていない
        val news = JSONObject(seen.use { it.inputStream.bufferedReader().readText() })
        val code = news.getLong("code")
        if (code <= BuildConfig.VERSION_CODE || code == tried || host?.free() != true) return
        val installer = c.packageManager.packageInstaller
        installer.mySessions.forEach { installer.abandonSession(it.sessionId) } // 前に途中で終わったもの
        val params = PackageInstaller.SessionParams(PackageInstaller.SessionParams.MODE_FULL_INSTALL).apply {
            setAppPackageName(c.packageName)
            if (Build.VERSION.SDK_INT >= 31) setRequireUserAction(PackageInstaller.SessionParams.USER_ACTION_NOT_REQUIRED)
        }
        val id = installer.createSession(params)
        var committed = false
        try {
            installer.openSession(id).use { s ->
                val sha = MessageDigest.getInstance("SHA-256")
                (open(link, "paju.apk", secret) ?: throw IOException("APK が無い")).use { apk ->
                    s.openWrite("apk", 0, apk.http.contentLengthLong).use { out ->
                        val buf = ByteArray(65536)
                        while (true) {
                            val n = apk.inputStream.read(buf)
                            if (n < 0) break
                            sha.update(buf, 0, n)
                            out.write(buf, 0, n)
                        }
                        s.fsync(out)
                    }
                }
                if (sha.digest().joinToString("") { "%02x".format(it) } != news.getString("sha256")) throw IOException("中身が合わない")
                val h = host
                if (h?.free() != true) return // 取っているあいだに話し始めたか、画面を閉じた。次につないだときに入れる
                tried = code
                h.line("（新しい版 ${news.getString("name")} に入れ替えます。画面が閉じたら、開き直してください）")
                // 結果を書き込んでもらうので、変えられる形にする
                val flags = PendingIntent.FLAG_UPDATE_CURRENT or if (Build.VERSION.SDK_INT >= 31) PendingIntent.FLAG_MUTABLE else 0
                s.commit(PendingIntent.getBroadcast(c, id, Intent(c, UpdateReceiver::class.java), flags).intentSender)
                committed = true
            }
        } finally {
            if (!committed) { retry(); installer.abandonSession(id) }
        }
    }

    private class Got(val http: HttpURLConnection) : java.io.Closeable {
        val inputStream get() = http.inputStream
        override fun close() = http.disconnect()
    }

    /** 置き場の `file`。無ければ（404）null。 */
    private fun open(link: String, file: String, secret: String): Got? {
        val http = URL(Address.app(link, file)).openConnection() as HttpURLConnection
        http.connectTimeout = 8000
        http.readTimeout = 15000
        http.useCaches = false
        http.instanceFollowRedirects = false // 合言葉をほかの所へ送らない
        if (secret.isNotEmpty()) http.setRequestProperty("Authorization", "Bearer $secret")
        val status = http.responseCode
        if (status == 200) return Got(http)
        http.disconnect()
        if (status == 404) return null
        throw IOException("HTTP $status")
    }
}

/** 入れ替えの結果を受ける。確認が要ると言われたら、確認画面を出す。 */
class UpdateReceiver : BroadcastReceiver() {
    override fun onReceive(c: Context, i: Intent) {
        when (val status = i.getIntExtra(PackageInstaller.EXTRA_STATUS, PackageInstaller.STATUS_FAILURE)) {
            PackageInstaller.STATUS_PENDING_USER_ACTION -> {
                @Suppress("DEPRECATION")
                val ask = i.getParcelableExtra<Intent>(Intent.EXTRA_INTENT) ?: return
                if (Updater.host?.ask(ask) != true) Updater.retry() // 画面を閉じていた
            }
            PackageInstaller.STATUS_SUCCESS -> Unit
            // 断られた・置き場が足りない・署名が違うなど。つなぎ直すたびに取り直さない
            else -> Updater.host?.line("（新しい版を入れられなかった：$status。アプリを開き直すとやり直します）")
        }
    }
}
