#!/bin/zsh
# 測定用のシミュレータを消去して、ローマ字キーボードだけにする（DEVICE＝UDID。測定用に作ったものだけに使う）
set -e
K='ja_JP-Romaji@sw=QWERTY-Japanese;hw=Automatic'
xcrun simctl shutdown $DEVICE 2>/dev/null || true
xcrun simctl erase $DEVICE; xcrun simctl boot $DEVICE; xcrun simctl bootstatus $DEVICE -b > /dev/null 2>&1
s() { xcrun simctl spawn $DEVICE defaults write "$@" }
s -g AppleLanguages -array ja-JP; s -g AppleLocale ja_JP; s -g AppleKeyboardsExpanded -int 1; s -g AppleKeyboards -array "$K"
s com.apple.keyboard.preferences DidShowContinuousPathIntroduction -bool true
s com.apple.keyboard.preferences KeyboardsCurrentAndNext -array "$K" "$K"; s com.apple.keyboard.preferences KeyboardLastUsed "$K"
xcrun simctl shutdown $DEVICE; xcrun simctl boot $DEVICE; xcrun simctl bootstatus $DEVICE -b > /dev/null 2>&1
