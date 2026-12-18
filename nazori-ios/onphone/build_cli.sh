#!/bin/bash
# Mac で答え合わせをする道具を作る
set -e; cd "$(dirname "$0")"; F=xcframework/build-apple/llama.xcframework/macos-arm64_x86_64
for t in ${T:-check:cli tune:cli_tune trim:cli_trim}; do swiftc -O -swift-version 5 -F $F -framework llama -framework Accelerate -Xlinker -rpath -Xlinker "$PWD/$F" $(ls ../OnDevice/*.swift | grep -v DeviceReader) ${t#*:}/main.swift -o work/${t%:*}; done
