#!/usr/bin/env bash
# P01 の単語モードで追加学習した読み取り部（enc_en_mix_rw）で、なぞり→文モデル（small）を学習し直す。
#   nohup bash run_retrain_rw.sh > results/retrain_rw.out 2>&1 &   （約2時間半）
# 手順は run_retrain_llm.sh と同じ（段階② → ③ → 長い文）。文章モードの 40 文は学習に使っていないので、測るために使える。
# 学習のあと、復号の比較（ビーム探索＋CTC）を先に行い、そのあとで従来の評価を行う。
set -u
cd "$(dirname "$0")"
source ~/venvs/nazori/bin/activate
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
log() { echo "[$(date '+%H:%M:%S')] $*"; }
ENC=${ENC:-enc_en_mix_rw}
t=small_${ENC#enc_}
e="$PWD/results/$ENC.pt"
log "[$t] 段階② つなぎ部だけ（読み取り部 $ENC）"
python train_llm.py --stage 2 --size small --steps 1500 --encoder "$e" --name llm_s2_$t
log "[$t] 段階③ つなぎ部＋LoRA"
python train_llm.py --stage 3 --size small --steps 4000 --encoder "$e" --init results/llm_s2_$t.pt --name llm_s3_$t
log "[$t] 段階③の続き：長い文も含めて学習"
python train_llm.py --stage 3 --size small --steps 2500 --batch 8 --lr 2e-4 --warmup 50 --max_sent_frames 800 \
  --encoder "$e" --init results/llm_s3_$t.pt --name llm_s3_${t}_long
log "[$t] 復号の比較（貪欲法／ビーム探索／ビーム探索＋CTC）"
python eval_decode.py --ckpt results/llm_s3_${t}_long.pt
log "[$t] 評価（文章モード、合成の文）"
# 注意：この読み取り部は P01 の単語モードで追加学習しているので、ここで出る単語モードの値（P01 dwell …）は
# 学習に使ったデータでの値になり、成績としては使えない。使えるのは文章モードと合成の文の値だけ。
# 同じ理由で、単語モードの並べ直し（eval_rescore.py）は行わない。
python eval_llm.py --ckpt results/llm_s3_${t}_long.pt
log "すべて終了"
