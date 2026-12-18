#!/bin/bash
# VM → Mac：言語モデルの大きさの比較（run_vm_size.sh）の結果を回収する（Mac で実行）。2026-12-14
#   bash vm_fetch_os.sh
# 回収するもの：学習した重み（つなぎ部と LoRA だけ。各 数十 MB）と記録、評価の結果、速さの測定、実行の記録（vm_size.out）。
# 回収先は results/vm/ と results/vm/onestroke/（Mac の結果と混ぜない。名前も _vm・_vmfix・sz_ が付く）。
# LLM 本体の重み（zenz）は回収しない。
set -eu
cd "$(dirname "$0")"
HOST=${HOST:-aiexp}
mkdir -p results/vm/onestroke
rsync -avz --include='llm_s[23]_*_vm*' --include='bench_*' --include='vm_size.out' --exclude='*' "$HOST:nazori/llm/results/" results/vm/
rsync -avz --include='os1_eval_sz_*' --include='os1_pilot_P01ab_size_*' --include='os1_compare_size_*' --include='os1_eval_access.log' \
  --exclude='*' "$HOST:nazori/llm/results/onestroke/" results/vm/onestroke/
# 2026-12-15 追加：文節をまとめてなぞる形の学習（run_merge.sh）。Mac の results/merge/ に入れる（同じ名前の重みがあれば、新しい方だけ）
if ssh "$HOST" '[ -d nazori/llm/results/merge ]'; then
  mkdir -p results/merge
  rsync -avzu "$HOST:nazori/llm/results/merge/" results/merge/
  rsync -avzu --include='llm_s3_small_r2*_decode.*' --include='merge.out' --exclude='*' "$HOST:nazori/llm/results/" results/
fi
for d in nazori nazori_lm; do                                              # 2026-12-15 追加：継ぎ合わせの線での言語モデル（run_stitch_lm.sh。初回は ~/nazori_lm で回した）
  if ssh "$HOST" "[ -d $d/llm/results/stitch_lm ]"; then
    mkdir -p results/stitch_lm
    rsync -avzu "$HOST:$d/llm/results/stitch_lm/" results/stitch_lm/
    rsync -avzu --include='llm_s3_small_*_encC_*_decode.*' --include='stitch_lm*.out' --exclude='*' "$HOST:$d/llm/results/" results/
  fi
done
if ssh "$HOST" '[ -d nazori_enc/llm/results ]'; then                       # 2026-12-15 追加：読み取り部の試し（run_enc_vm.sh）
  mkdir -p results/doubles results/cap
  rsync -avzu --include='dw_enc_*' --exclude='*' "$HOST:nazori_enc/llm/results/doubles/" results/doubles/
  rsync -avzu --include='cap_enc_*' --exclude='*' "$HOST:nazori_enc/llm/results/cap/" results/cap/
  rsync -avzu --include='dw_enc_*_rw*' --include='cap_enc_*_rw*' --include='enc_vm.out' --exclude='*' "$HOST:nazori_enc/llm/results/" results/
fi
echo "回収しました（results/vm/）。忘れずに Azure Portal で VM を「停止済み（割り当て解除）」にしてください。"
