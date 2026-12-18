#!/usr/bin/env bash
# 事前検証（研究計画書 15.8）を順に実行する。読み取り部の学習（train_encoder.py）が終わるのを待ってから始める。
#   nohup bash run_precheck.sh > results/precheck.out 2>&1 &
# 2026-12-11：zenz-small をバッチ 32 で学習すると GPU のメモリ（上限 5.9GB）が足りなかったので、
# バッチ 12・勾配チェックポイント・1文 440 フレームまでにし、上限を 0.6 に上げた。
set -u
cd "$(dirname "$0")"
source ~/venvs/nazori/bin/activate
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
log() { echo "[$(date '+%H:%M:%S')] $*"; }

while pgrep -f "train_encoder.py" > /dev/null; do sleep 30; done
log "読み取り部の学習が終了"

if [ ! -f results/encoder_real.json ]; then
  log "読み取り部だけの評価（辞書つき、P01）"
  python eval_encoder.py
fi

log "段階② zenz-v2.5-small（つなぎ部だけ）"
python train_llm.py --stage 2 --size small --steps 1500
log "段階② の評価（P01 だけ）"
python eval_llm.py --ckpt results/llm_s2_small.pt --skip_synth

log "段階③ zenz-v2.5-small（つなぎ部＋LoRA）"
python train_llm.py --stage 3 --size small --steps 4000 --init results/llm_s2_small.pt
log "段階③ の評価（P01 と合成）"
python eval_llm.py --ckpt results/llm_s3_small.pt
python report_precheck.py > /dev/null

log "大きさの比較：zenz-v2.5-xsmall"
python train_llm.py --stage 2 --size xsmall --steps 1500
python train_llm.py --stage 3 --size xsmall --steps 4000 --init results/llm_s2_xsmall.pt
python eval_llm.py --ckpt results/llm_s3_xsmall.pt
python report_precheck.py > /dev/null
log "すべて終了"
