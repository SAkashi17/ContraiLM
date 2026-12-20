#!/bin/bash
# 保存先は開発用の work/ambiguity だけ。追加学習済みの比較用モデルは別途必要。
set -euo pipefail
cd "$(dirname "$0")/.."
D=work/ambiguity
for group in short_all pairs; do
    run() {
        "$D/measure" "$2" "work/$group.json" "$D/${group}_$1.json" "$3" "$4"
    }
    run full ../Model 0.25 time
    run noctc ../Model 0 time
    run input_notime ../Model 0.25 notime
    for model in time notime time_s6 notime_s6; do
        run "$model" "work/models/AB_$model" 0.25 "${model%_s6}"
    done
done
