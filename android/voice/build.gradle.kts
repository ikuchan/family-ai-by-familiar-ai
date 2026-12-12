// 機体と声で話す部品（課題9 端-c c5）。パジュのアプリと g-bowl が同じものを使う。g-bowl は組み立てを取り込んで
// （includeBuild）`jp.paju:voice` で使う。
plugins { id("com.android.library") }

group = "jp.paju"

android {
    namespace = "jp.paju.voice"
    compileSdk = 36
    defaultConfig { minSdk = 26 }
}
dependencies {
    api(project(":core"))
    implementation("com.squareup.okhttp3:okhttp:4.12.0") // 機体の端末の口へ WebSocket でつなぐ（2026-11-25 本人の承認）。Origin は付けない
}
