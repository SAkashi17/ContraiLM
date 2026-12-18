#!/bin/bash
# つないだ iPhone に、組み立てて入れる。無料の Apple ID では 7 日で切れるので、切れたらもう一度動かす。
#   bash 実機に入れる.sh [端末の ID]      準備：USB でつなぐ、「このコンピュータを信頼」、デベロッパモードを入れる
set -uo pipefail; cd "$(dirname "$0")"
D=${1:-$(xcrun devicectl list devices 2>/dev/null | grep -i iphone | grep -vi simulated | grep -oE '[0-9A-F]{8}-[0-9A-F]{16}' | head -1)}; [ -n "$D" ] || { echo "iPhone が見つかりません"; exit 1; }
TEAM=${TEAM:-$(security find-certificate -c "Apple Development" -p | openssl x509 -noout -subject | grep -oE 'OU ?= ?[A-Z0-9]{10}' | grep -oE '[A-Z0-9]{10}$')}
xcodebuild -project NazoriInput.xcodeproj -scheme NazoriInput -configuration Debug -destination "id=$D" -allowProvisioningUpdates -derivedDataPath build_device DEVELOPMENT_TEAM="$TEAM" build > build_device.log 2>&1 || { echo "組み立てに失敗しました（build_device.log）"; grep -E "error:" build_device.log | sort -u | head -8 | cut -c1-400; exit 1; }
xcrun devicectl device install app --device "$D" build_device/Build/Products/Debug-iphoneos/NazoriInput.app 2>&1 | grep -E "installed|bundleID|rror" ; exit "${PIPESTATUS[0]}"
