#!/bin/bash
# 復号のしかた（貪欲法／ビーム探索／ビーム探索＋CTC）を、合成の文と文章モードの実データで比べる。
#   nohup bash run_decode.sh > results/decode.out 2>&1 &   （約50分）
cd "$(dirname "$0")"
source ~/venvs/nazori/bin/activate
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
log() { echo "[$(date +%H:%M:%S)] $*"; }
log "P01 の単語モードで追加学習した読み取り部を差し込んだモデル（いちばん成績が良い組み合わせ）"
python eval_decode.py --ckpt results/llm_s3_small_enmix_long.pt --encoder results/enc_en_mix_rw.pt
log "追加学習なしの読み取り部（その人のデータがない場合）"
python eval_decode.py --ckpt results/llm_s3_small_enmix_long.pt --n_test 100
log "すべて終了"
