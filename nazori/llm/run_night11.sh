#!/bin/bash
# LLL1（読み取り部を 76,800 回。決め方は results/enc_long/決め方.md の続き）を、ほかの学習と並べて動かす。2026-12-17。run_night7.sh の①と同じ命令。
#   VM：tmux new-session -d -s night11 "bash run_night11.sh 2>&1 | tee -a results/enc_long/run_LLL1.out"
set -uo pipefail; source "$HOME/venvs/nazori/bin/activate"; ulimit -n 65535 2>/dev/null || true; export PYTHONDONTWRITEBYTECODE=1 USE_HUB_KERNELS=NO PYTHONWARNINGS=ignore OMP_NUM_THREADS=2
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
cd "$HOME/nazori_enc/llm"; n=lg_enc_LLL1; log "① LLL1"
{ { [ -e results/enc_long/$n.pt ] || python train_encoder_os.py --init results/onestroke/os1_enc.pt --name $n --steps 76800 --lr 2e-4 --warmup 100 --ja_mix short:0.4,span:0.2,whole:0.3,piece:0.1 --max_frames 1024 --seed 1 --workers 3 --synth stitcho --out_dir results/enc_long --eval_every 19200 --overwrite; } && { [ -e results/${n}_rw.pt ] || python finetune_real.py --init results/enc_long/$n.pt --train words --replay mix --steps 50 --workers 3 --name ${n}_rw; }; } || log "① 失敗"
log "すべて終了"
