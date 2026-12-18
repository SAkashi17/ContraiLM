#!/bin/bash
# 大きい日本語 LLM（llm-jp-3 の 150m・440m・980m。学習なし）に、カスケード型の候補を採点させる。約40分。
#   nohup bash run_biglm.sh > results/biglm.out 2>&1 &
# モデルは Hugging Face から事前にダウンロードしておく（合計 約 3.2GB、Apache-2.0）。
cd "$(dirname "$0")"
source ~/venvs/nazori/bin/activate
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
log() { echo "[$(date +%H:%M:%S)] $*"; }
while [ -f results/download_llmjp.out ] && ! grep -q '^done' results/download_llmjp.out && pgrep -f snapshot_download > /dev/null; do sleep 10; done
log "P01 の単語モードで追加学習した読み取り部"
python eval_biglm.py --ckpt results/llm_s3_small_en_mix_rw_long.pt
log "追加学習なしの読み取り部"
python eval_biglm.py --ckpt results/llm_s3_small_enmix_long.pt
log "すべて終了"
