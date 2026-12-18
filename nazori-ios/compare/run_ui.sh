#!/bin/zsh
# 測定用のシミュレータで、UI テストを 1 つ動かす： run_ui.sh <テスト名> <入力の JSON> <出力の名前>
# 環境変数 DEVICE にシミュレータの UDID を入れておく。BUILD=1 なら先にビルドする。
cd "${0:A:h}/LineHarness" || exit 1
[[ "$BUILD" == 1 ]] && { xcodebuild -project LineHarness.xcodeproj -scheme LineHarness -destination "platform=iOS Simulator,id=$DEVICE" build-for-testing 2>&1 | grep -E "error:|TEST BUILD" }
env TEST_RUNNER_LINES="$2" TEST_RUNNER_OUT="$3" xcodebuild -project LineHarness.xcodeproj -scheme LineHarness \
  -destination "platform=iOS Simulator,id=$DEVICE" -parallel-testing-enabled NO -only-testing:LineUITests/LineTests/$1 test-without-building 2>&1 | grep -E "error:|Test Case|TEST "
