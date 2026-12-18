#!/usr/bin/env bash
# run_night.sh のあとに続けて回す：エンドツーエンド型が自分で出した候補を、大きい日本語 LLM で選び直す。約40分。
#   nohup bash run_night2.sh > results/night2.out 2>&1 &
set -u
cd "$(dirname "$0")"
source ~/venvs/nazori/bin/activate
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
log() { echo "[$(date '+%H:%M:%S')] $*"; }
while pgrep -f 'run_biglm.sh|run_retrain_fix.sh|run_night.sh' > /dev/null; do sleep 20; done
BASE=${BASE:-llm_s3_small_en_mix_rw_fix}
for m in ${BASE}_real $BASE llm_s3_small_en_mix_rw_long; do
  if [ -f results/$m.pt ] && [ -f results/${m}_decode.json ]; then
    log "[$m] エンドツーエンド型の候補を、大きい LLM で選び直す"
    python eval_decode_biglm.py --ckpt results/$m.pt
  else
    log "[$m] モデルか復号の結果がないので飛ばす"
  fi
done
log "すべて終了"
