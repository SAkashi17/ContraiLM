#!/bin/bash
# アブレーション「滞在時間の情報を除いたモデル」の読み取り部（2026-12-20）。決め方は results/ablation/決め方.md。
#   bash run_ablation_enc.sh > results/ablation/run_enc.out 2>&1
# 2 本とも、今の読み取り部 EC1（本人の単語で仕上げる前）から、同じ回数・同じ種・同じ合成で学習を続ける。
#   notime：特徴量から止まりの情報を消す（NAZORI_NO_DWELL=1。止まりの特徴を 0、止まった点の複製なし）
#   time  ：今まで通り（比べる相手。学習を続けたことの効果を差し引くため）
# そのあと、EC1 と同じく本人の単語の線で 50 回だけ仕上げる（_rw）。
set -uo pipefail; cd "$(dirname "$0")"; export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore; PY=~/venvs/nazori/bin/python
O=results/ablation; mkdir -p $O; STEPS=${STEPS:-4800}
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
for arm in ${ARMS:-notime time}; do
  n=ab_enc_$arm${SUF:-}; env=(); [ $arm = notime ] && env=(NAZORI_NO_DWELL=1)
  log "① $n 学習 $STEPS 回"
  [ -e $O/$n.pt ] || env ${env[@]+"${env[@]}"} nice -n 10 $PY train_encoder_os.py --init results/enc_long/cv_enc_EC1.pt --name $n --steps $STEPS --lr 2e-4 --warmup 100 \
    --ja_mix short:0.4,span:0.2,whole:0.3,piece:0.1 --max_frames 1024 --seed ${SEED:-5} --workers 3 --synth stitcho --out_dir $O --eval_every $STEPS || { log "$n 失敗"; continue; }
  log "② $n 本人の単語で仕上げ"
  [ -e results/${n}_rw.pt ] || env ${env[@]+"${env[@]}"} nice -n 10 $PY finetune_real.py --init $O/$n.pt --train words --replay mix --steps 50 --workers 3 --name ${n}_rw || log "$n 仕上げ 失敗"
done
log "すべて終了"
