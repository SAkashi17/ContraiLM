#!/bin/bash
# D1：日常の文を混ぜた学習 1 本。決め方は results/day/決め方.md。命令は nazori-ios/daily/学習の案.md のまま。2026-12-16
#   先に回っている tmux の distill が終わるのを待ってから始める。VM で：tmux new-session -d -s day "bash run_day.sh 2>&1 | tee -a results/day/run.out"
set -euo pipefail
cd "$(dirname "$0")"; source "$HOME/venvs/nazori/bin/activate"; ulimit -n 65535 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 USE_HUB_KERNELS=NO PYTHONWARNINGS=ignore OMP_NUM_THREADS=1
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
(cd data && shasum -a 256 -c ../results/day/文の印.txt)
log "先の学習（distill）が終わるのを待つ"; while tmux has-session -t distill 2>/dev/null; do sleep 30; done
N=llm_s3_small_merge_encC_stitcho_d50
log "D1 の学習"; [ -e results/day/$N.pt ] || python train_llm.py --stage 3 --size small --steps 7500 --batch 8 --lr 3e-4 --warmup 100 --max_stroke_frames 1024 --max_sent_frames 1024 --encoder "$PWD/results/st_enc_stitcho_rw.pt" --init results/projfix/llm_s2_small_os1encrw_leadctx_mac.pt --lead ctx --forms merge:0.6,chunk:0.2,one:0.2 --merge_p 0.1,0.9 --p_iphone 0.5 --corpus d50 --synth stitcho --dev_sent 100 --dev_word 100 --save last --amp off --workers 3 --name $N --out_dir results/day
ln -sf ../day/$N.pt results/distill/D1.pt
log "合成の 400 文を読む"; python distill.py synth --name D1
log "D1 すべて終了"
