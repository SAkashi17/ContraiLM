#!/bin/bash
# 12-17 の夜の計算。①読み取り部を 76,800 回（約 6 時間。results/enc_long/決め方.md の続き） ②後回しにした試し（run_night5.sh：T_L の種 1、文の数、G_L の種 1。約 4 時間）
#   VM：tmux new-session -d -s night7 "WAIT='night5 night6' bash run_night7.sh 2>&1 | tee -a results/distill_q/run7.out"
set -uo pipefail; cd "$(dirname "$0")"; source "$HOME/venvs/nazori/bin/activate"; ulimit -n 65535 2>/dev/null || true; export PYTHONDONTWRITEBYTECODE=1 USE_HUB_KERNELS=NO PYTHONWARNINGS=ignore
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
for w in ${WAIT:-}; do log "$w が終わるのを待つ"; while tmux has-session -t "=$w" 2>/dev/null; do sleep 30; done; done
log "① LLL1"; ( cd "$HOME/nazori_enc/llm" && export OMP_NUM_THREADS=2 && n=lg_enc_LLL1 && { [ -e results/enc_long/$n.pt ] || python train_encoder_os.py --init results/onestroke/os1_enc.pt --name $n --steps 76800 --lr 2e-4 --warmup 100 --ja_mix short:0.4,span:0.2,whole:0.3,piece:0.1 --max_frames 1024 --seed 1 --workers 3 --synth stitcho --out_dir results/enc_long --eval_every 19200 --overwrite; } && { [ -e results/${n}_rw.pt ] || python finetune_real.py --init results/enc_long/$n.pt --train words --replay mix --steps 50 --workers 3 --name ${n}_rw; } ) || log "① 失敗"
log "② 後回しの試し"; WAIT= PART="1 2 3 4" bash run_night5.sh
log "すべて終了"
