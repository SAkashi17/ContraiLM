#!/usr/bin/env bash
# 一体型（エンドツーエンド型）の復号の改良を測る。約35分。
#   1. run_night2.sh でメモリ不足になった分をやり直す（候補は保存済みなので、採点だけ）
#   2. 読みを先に決める復号（decode2.py）を、これまでのビーム探索＋CTC と比べる
#   3. その候補を、大きい日本語 LLM で選び直す
#   nohup bash run_decode2.sh > results/decode2.out 2>&1 &
set -u
cd "$(dirname "$0")"
source ~/venvs/nazori/bin/activate
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}   # 保存済みのモデルだけを使う（通信待ちで止まらないように）
log() { echo "[$(date '+%H:%M:%S')] $*"; }
BASE=${BASE:-llm_s3_small_en_mix_rw_fix}
for m in $BASE llm_s3_small_en_mix_rw_long; do
  if [ ! -f results/${m}_decode_biglm.json ]; then
    log "[$m] エンドツーエンド型の候補を、大きい LLM で選び直す（やり直し）"
    python eval_decode_biglm.py --ckpt results/$m.pt
  fi
done
log "[$BASE] 読みを先に決める復号"
python eval_decode2.py --ckpt results/$BASE.pt
if [ -f results/${BASE}_e2e2_cands.pkl ]; then
  log "[$BASE] 読みを先に決める復号の候補を、大きい LLM で選び直す"
  python eval_decode_biglm.py --ckpt results/$BASE.pt --cands results/${BASE}_e2e2_cands.pkl
fi
log "すべて終了"
