#!/bin/bash
# Mac で EC2 を学習する（results/personal/決め方.md）。 bash run_mac_ec2.sh > results/enc_long/run_EC2_mac.out 2>&1
set -uo pipefail; cd "$(dirname "$0")"; export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore; PY=~/venvs/nazori/bin/python; n=cv_enc_EC2
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
log "① EC2"; [ -e results/enc_long/$n.pt ] || nice -n 10 $PY train_enc_corpus.py c50e --init results/enc_long/cv_enc_EC1.pt --name $n --steps ${ES:-38400} --lr 2e-4 --warmup 100 --ja_mix short:0.4,span:0.2,whole:0.3,piece:0.1 --max_frames 1024 --seed 3 --workers 3 --synth stitcho --out_dir results/enc_long --eval_every 9600 --overwrite || { log "EC2 失敗"; exit 1; }
log "② 本人の単語で仕上げ"; [ -e results/${n}_rw.pt ] || nice -n 10 $PY finetune_real.py --init results/enc_long/$n.pt --train words --replay mix --steps 50 --workers 3 --name ${n}_rw || { log "仕上げ 失敗"; exit 1; }
log "③ 281 本"; OUT=results/enc_long nice -n 10 $PY eval_stitch.py EC1=results/cv_enc_EC1_rw.pt EC2=results/${n}_rw.pt 2>&1 | grep "^全部\|^文章\|^続けて\|^一筆"
log "すべて終了"
