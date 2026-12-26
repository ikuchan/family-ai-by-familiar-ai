#!/usr/bin/env bash
# パジュの Android アプリを組み、端末が自分で取りに来る置き場に出す（課題9 §8.14）。渡すのは動いているパジュの端末の口。
# 先に android/app/build.gradle.kts の versionCode を上げてコミットしておく。上げていなければ、端末は取らないので止める。
set -euo pipefail
cd "$(dirname "$0")/../android"
if [ -n "$(git status --porcelain -- . ../tests/data/device_wire.json ../src/familiar_agent/sounds)" ]; then
  echo "コミットしていない変更がある。先にコミットする" >&2; exit 1
fi
source env.sh
dir=${PAJU_APP_DIR:-$HOME/.local/share/paju-app} # DeviceLinkConfig.app_dir と同じ
gradle -q --offline :core:test :app:assembleDebug
apk=app/build/outputs/apk/debug/app-debug.apk
info=$("$(printf '%s\n' "$ANDROID_HOME"/build-tools/*/aapt2 | sort -V | tail -n 1)" dump badging "$apk" | sed -n 1p) # head は先に閉じて止まることがある
code=$(sed -E "s/.*versionCode='([0-9]+)'.*/\1/" <<<"$info"); name=$(sed -E "s/.*versionName='([^']+)'.*/\1/" <<<"$info")
mkdir -p "$dir"
old=$(sed -E 's/.*"code":([0-9]+).*/\1/' "$dir/version.json" 2>/dev/null || echo 0)
if [ "$code" -le "$old" ]; then echo "versionCode $code は、いま出ている $old より新しくない" >&2; exit 1; fi
cp "$apk" "$dir/.new.apk"; sha=$(sha256sum "$dir/.new.apk" | cut -d' ' -f1)
mv "$dir/.new.apk" "$dir/paju.apk" # APK が先、版の知らせが後。途中で見られても、中身が合わずに入らないだけ
printf '{"code":%s,"name":"%s","sha256":"%s"}\n' "$code" "$name" "$sha" >"$dir/.new.json"; mv "$dir/.new.json" "$dir/version.json"
cat "$dir/version.json"
