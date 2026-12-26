// パジュの端末のアプリ（課題9 端-c）。スマホとタブレットで 1 つ（§4 の 7 の続き）。
plugins { id("com.android.application") }

android {
    namespace = "jp.paju.app"
    compileSdk = 36
    defaultConfig { applicationId = "jp.paju.app"; minSdk = 26; targetSdk = 36; versionCode = 2; versionName = "0.2" }
    buildFeatures { buildConfig = true } // 自動更新で、いまの版と比べる
}
dependencies {
    implementation(project(":voice")) // 機体と声で話す部品（g-bowl も使う・端-c c5）
}
