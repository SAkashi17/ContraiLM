#!/bin/bash
# VM → Mac：学習の結果（つなぎ部と LoRA の重み、記録、評価）を回収する（Mac で実行）。
#   bash vm_fetch.sh
# LLM 本体の重みは回収しない（Mac で評価し直すときは、Hugging Face から同じものをダウンロードする）。
set -eu
cd "$(dirname "$0")"
HOST=${HOST:-aiexp}
rsync -avz --include='llm_s[23]_*' --include='bench_*' --include='vm.out' --exclude='*' "$HOST:nazori/llm/results/" results/
echo "回収しました。忘れずに Azure Portal で VM を「停止済み（割り当て解除）」にしてください。"
