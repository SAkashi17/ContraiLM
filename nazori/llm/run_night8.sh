#!/bin/bash
# 3 周目（2026-12-17 午前）。決め方は results/distill3/決め方.md。 tmux new-session -d -s night8 "WAIT=… bash run_night8.sh 2>&1 | tee -a results/distill3/run.out"
#   ①候補（約 80 分） ②R3_G（約 60 分） ③ R2_G に LL1 を差し込んだものの合成 400 文（比べる相手）
set -uo pipefail
cd "$(dirname "$0")"; source "$HOME/venvs/nazori/bin/activate"; ulimit -n 65535 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 USE_HUB_KERNELS=NO PYTHONWARNINGS=ignore OMP_NUM_THREADS=1
N=${N:-2500}; NW=${NW:-500}; PARTS=${PARTS:-4}; STEPS=${STEPS:-3000}; L=(${LIMIT:+--n $LIMIT}); O=${O:-results/distill3}; mkdir -p $O
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
for w in ${WAIT:-}; do log "$w が終わるのを待つ"; while tmux has-session -t "=$w" 2>/dev/null; do sleep 30; done; done
x() { python distill_x2.py --enc results/lg_enc_LL1_rw.pt --base results/distill2/R2_G.pt --dir $O --wgold 0 --seed0 8000 -- "$@"; }
log "① R2_G の候補"; for m in "0 $N" "1 $NW"; do set -- $m; pids=(); for i in $(seq 0 $((PARTS - 1))); do x cands --words $1 --part "$i" --n "$2" --threads 1 & pids+=($!); done; for p in "${pids[@]}"; do wait "$p" || log "候補 失敗"; done; done
x dev ${L[@]+"${L[@]}"}; x teacher; x stats | tee $O/stats.txt
log "② R3_G"; x train --arm G --n_word 4 --lam 1.0 --steps $STEPS --name R3_G && x synth --name R3_G ${L[@]+"${L[@]}"} || log "R3_G 失敗"
log "③ R2_G ＋ LL1"; [ -e $O/R2_G.pt ] || cp results/distill2/R2_G.pt $O/R2_G.pt; x synth --name R2_G ${L[@]+"${L[@]}"}
log "すべて終了"
