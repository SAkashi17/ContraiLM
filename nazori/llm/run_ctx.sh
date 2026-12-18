#!/bin/bash
# 前の文を手がかりにする学習（2026-12-18）。決め方は results/ctx/決め方.md。1 つずつ順番に。約 1 時間 50 分。
#   VM：tmux new-session -d -s ctx "WAIT=night12 bash run_ctx.sh 2>&1 | tee -a results/ctx/run.out"
set -uo pipefail; cd "$(dirname "$0")"; source "$HOME/venvs/nazori/bin/activate"; ulimit -n 65535 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 USE_HUB_KERNELS=NO PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
N=${N:-2500}; NW=${NW:-500}; STEPS=${STEPS:-3000}; O=${O:-results/ctx}; K=${K:-k50}; X=${X:-kx}; B=results/distill3/R3_G.pt; E=results/lg_enc_LL1_rw.pt; DEV=(${DEVICE:+--device $DEVICE}); T=(${TRAIN:-}); L=(${LIMIT:+--n $LIMIT}); mkdir -p $O
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
for w in ${WAIT:-}; do log "$w が終わるのを待つ"; while tmux has-session -t "=$w" 2>/dev/null; do sleep 30; done; done
k() { local t=$1; shift; python distill_x4.py --corpus $t --enc $E --base $B --dir $O --wgold 0 --seed0 12000 -- "$@"; }
log "① 候補"; for f in part00.pkl part01.pkl dev.pkl big.json; do [ -e $O/$f ] || ln -s "$PWD/results/distill4/$f" $O/$f; done
pids=(); for i in 20 21; do k $X cands --part $i --n $N --threads 1 ${DEV[@]+"${DEV[@]}"} & pids+=($!); done; for i in 20 21 22 23; do k $X cands --words 1 --part $i --n $NW --threads 1 ${DEV[@]+"${DEV[@]}"} & pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || log "候補 失敗"; done
log "② K1"; k $K train --arm G --n_word 4 --lam 1.0 --steps $STEPS --name K1 ${DEV[@]+"${DEV[@]}"} ${T[@]+"${T[@]}"} && k $K synth --name K1 ${DEV[@]+"${DEV[@]}"} ${L[@]+"${L[@]}"} || log "K1 失敗"
log "③ 物差し"; python ctx_eval.py R3_G=$B=$E C1=results/conv/C1.pt=$E K1=$O/K1.pt=$E; [ -n "${TRAIN:-}" ] || python conv_eval.py K1=$O/K1.pt=$E
log "すべて終了"
