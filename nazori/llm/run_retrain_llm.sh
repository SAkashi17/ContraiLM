#!/usr/bin/env bash
# 英語の実データで事前学習した読み取り部で、なぞり→文モデルを学習し直す（手順は事前検証と同じ）。
#   nohup bash run_retrain_llm.sh > results/retrain_llm.out 2>&1 &
#   enmix : 読み取り部 enc_en_mix（英語 → 英語＋日本語の合成 半々）
#   enft  : 読み取り部 enc_en_ft （英語 → 日本語の合成だけ）
# 1つあたり 学習 約100分（段階② 20分・段階③ 50分・長い文 30分）＋評価 約30分。
set -u
cd "$(dirname "$0")"
source ~/venvs/nazori/bin/activate
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
log() { echo "[$(date '+%H:%M:%S')] $*"; }

for pair in ${VARIANTS:-enmix:enc_en_mix enft:enc_en_ft}; do
  t=${pair%%:*}; e="$PWD/results/${pair##*:}.pt"
  log "[$t] 段階② つなぎ部だけ（読み取り部 ${pair##*:}）"
  python train_llm.py --stage 2 --size small --steps 1500 --encoder "$e" --name llm_s2_small_$t
  log "[$t] 段階③ つなぎ部＋LoRA"
  python train_llm.py --stage 3 --size small --steps 4000 --encoder "$e" --init results/llm_s2_small_$t.pt --name llm_s3_small_$t
  log "[$t] 段階③の続き：長い文も含めて学習"
  python train_llm.py --stage 3 --size small --steps 2500 --batch 8 --lr 2e-4 --warmup 50 --max_sent_frames 800 \
    --encoder "$e" --init results/llm_s3_small_$t.pt --name llm_s3_small_${t}_long
  log "[$t] 評価（P01 の単語・文章モード、合成の文）"
  python eval_llm.py --ckpt results/llm_s3_small_${t}_long.pt
  log "[$t] 辞書の候補をなぞり→文モデルで採点"
  python eval_rescore.py --ckpt results/llm_s3_small_${t}_long.pt
  log "[$t] 終了"
done
log "すべて終了"
