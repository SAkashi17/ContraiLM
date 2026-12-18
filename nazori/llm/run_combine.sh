#!/bin/bash
# 組み合わせ（カスケード型の候補を、一体型で採点する）を、合成の文と文章モードの実データで測る。約30分。
#   nohup bash run_combine.sh > results/combine.out 2>&1 &
cd "$(dirname "$0")"
source ~/venvs/nazori/bin/activate
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
log() { echo "[$(date +%H:%M:%S)] $*"; }
log "P01 の単語モードで追加学習した読み取り部（一体型は、その読み取り部で学習し直したもの）"
python eval_combine.py --ckpt results/llm_s3_small_en_mix_rw_long.pt \
  --cascade results/enc_en_mix_rw_cascade.json --e2e results/llm_s3_small_en_mix_rw_long_decode.json
log "追加学習なしの読み取り部"
python eval_combine.py --ckpt results/llm_s3_small_enmix_long.pt \
  --cascade results/enc_en_mix_cascade.json --e2e results/llm_s3_small_enmix_long_decode.json
log "すべて終了"
