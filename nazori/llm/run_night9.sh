#!/bin/bash
# 4 周目（2026-12-17 午後）。決め方は results/distill4/決め方.md。 tmux new-session -d -s night9 "WAIT=… bash run_night9.sh 2>&1 | tee -a results/distill4/run.out"
#   ①候補（約 70 分） ②R4_G（約 60 分） ③合成 400 文（相手の R3_G の分は results/distill3 にある）
set -uo pipefail
cd "$(dirname "$0")"; source "$HOME/venvs/nazori/bin/activate"; ulimit -n 65535 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 USE_HUB_KERNELS=NO PYTHONWARNINGS=ignore OMP_NUM_THREADS=1
N=${N:-2500}; NW=${NW:-500}; PARTS=${PARTS:-4}; STEPS=${STEPS:-3000}; L=(${LIMIT:+--n $LIMIT}); O=${O:-results/distill4}; mkdir -p $O
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
for w in ${WAIT:-}; do log "$w が終わるのを待つ"; while tmux has-session -t "=$w" 2>/dev/null; do sleep 30; done; done
x() { python distill_x2.py --enc results/lg_enc_LL1_rw.pt --base results/distill3/R3_G.pt --dir $O --wgold 0 --seed0 10000 -- "$@"; }
log "① R3_G の候補"; for m in "0 $N" "1 $NW"; do set -- $m; pids=(); for i in $(seq 0 $((PARTS - 1))); do x cands --words $1 --part "$i" --n "$2" --threads 1 & pids+=($!); done; for p in "${pids[@]}"; do wait "$p" || log "候補 失敗"; done; done
x dev ${L[@]+"${L[@]}"}; x teacher; x stats | tee $O/stats.txt
log "② R4_G"; x train --arm G --n_word 4 --lam 1.0 --steps $STEPS --name R4_G && x synth --name R4_G ${L[@]+"${L[@]}"} || log "R4_G 失敗"
log "すべて終了"
