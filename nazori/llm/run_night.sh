#!/usr/bin/env bash
# 学習し直し（run_retrain_fix.sh）のあとに続けて回す：LLM の側（つなぎ部と LoRA）に、本物のなぞり（P01 の単語モード）を見せる。約45分。
#   nohup bash run_night.sh > results/night.out 2>&1 &
# 文章モードの 40 文は、学習にもステップ数の決定にも使わない（測るためだけに使う）。
set -u
cd "$(dirname "$0")"
source ~/venvs/nazori/bin/activate
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
log() { echo "[$(date '+%H:%M:%S')] $*"; }
while pgrep -f 'run_biglm.sh|run_retrain_fix.sh' > /dev/null; do sleep 20; done
BASE=${BASE:-llm_s3_small_en_mix_rw_fix}
[ -f results/$BASE.pt ] || { log "もとのモデル results/$BASE.pt がないので中止"; exit 1; }
log "[$BASE] 本物の単語を混ぜて、つなぎ部と LoRA を追加学習"
python finetune_llm_real.py --init results/$BASE.pt --name ${BASE}_real
log "[${BASE}_real] 復号の比較（貪欲法／ビーム探索／ビーム探索＋CTC）"
python eval_decode.py --ckpt results/${BASE}_real.pt
log "[${BASE}_real] 組み合わせ（カスケード型の候補を、このモデルで採点する）"
python eval_combine.py --ckpt results/${BASE}_real.pt --cascade results/enc_en_mix_rw_cascade.json --e2e results/${BASE}_real_decode.json
log "すべて終了"
