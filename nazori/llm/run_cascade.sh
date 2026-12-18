#!/bin/bash
# カスケード型（読み取り部＋文節の辞書＋文節の 2-gram＋LLM の並べ直し）を文で測り、一体型と比べる。CPU で約30分。
#   nohup bash run_cascade.sh > results/cascade.out 2>&1 &
cd "$(dirname "$0")"
source ~/venvs/nazori/bin/activate
log() { echo "[$(date +%H:%M:%S)] $*"; }
log "P01 の単語モードで追加学習した読み取り部"
python eval_cascade.py --encoder results/enc_en_mix_rw.pt --compare results/llm_s3_small_enmix_long__enc_en_mix_rw_decode.json
log "追加学習なしの読み取り部"
python eval_cascade.py --encoder results/enc_en_mix.pt --compare results/llm_s3_small_enmix_long_decode.json
log "すべて終了"
