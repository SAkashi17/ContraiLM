#!/bin/bash
# R4_G のやり直しと、会話の文を混ぜた学習（2026-12-17 夜）。決め方は results/conv/決め方.md。GPU は 1 つの学習でほぼいっぱいなので、並べずに順番に。
#   VM：tmux new-session -d -s night12 "WAIT=night7 bash run_night12.sh 2>&1 | tee -a results/conv/run.out"
set -uo pipefail; cd "$(dirname "$0")"; source "$HOME/venvs/nazori/bin/activate"; ulimit -n 65535 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 USE_HUB_KERNELS=NO PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
N=${N:-2500}; NW=${NW:-500}; STEPS=${STEPS:-3000}; O=${O:-results/conv}; B=results/distill3/R3_G.pt; E=results/lg_enc_LL1_rw.pt; DEV=(${DEVICE:+--device $DEVICE}); T=(${TRAIN:-}); L=(${LIMIT:+--n $LIMIT}); mkdir -p $O
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
for w in ${WAIT:-}; do log "$w が終わるのを待つ"; while tmux has-session -t "=$w" 2>/dev/null; do sleep 30; done; done
r4() { python distill_x2.py --enc $E --base $B --dir results/distill4 --wgold 0 --seed0 10000 -- "$@"; }
c() { local t=$1 w=$2; shift 2; python distill_x3.py --corpus $t --enc $E --base $B --dir $O --wgold $w --seed0 11000 -- "$@"; }
if [ -z "${SKIP4:-}" ]; then log "① R4_G のやり直し"; r4 train --arm G --n_word 4 --lam 1.0 --steps $STEPS --name R4_G && r4 synth --name R4_G || log "R4_G 失敗"; fi
log "② 会話の文の候補"; for f in part00.pkl part01.pkl dev.pkl big.json; do [ -e $O/$f ] || ln -s "$PWD/results/distill4/$f" $O/$f; done
pids=(); for i in 10 11; do c cv 0 cands --part $i --n $N --threads 1 ${DEV[@]+"${DEV[@]}"} & pids+=($!); done; for i in 10 11 12 13; do c cv 0 cands --words 1 --part $i --n $NW --threads 1 ${DEV[@]+"${DEV[@]}"} & pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || log "候補 失敗"; done
log "③ C1"; c c50 0 train --arm G --n_word 4 --lam 1.0 --steps $STEPS --name C1 ${DEV[@]+"${DEV[@]}"} ${T[@]+"${T[@]}"} && c c50 0 synth --name C1 ${DEV[@]+"${DEV[@]}"} ${L[@]+"${L[@]}"} || log "C1 失敗"
log "④ C1w"; c c50 1 train --arm G --n_word 4 --lam 1.0 --steps $STEPS --name C1w ${DEV[@]+"${DEV[@]}"} ${T[@]+"${T[@]}"} && c c50 1 synth --name C1w ${DEV[@]+"${DEV[@]}"} ${L[@]+"${L[@]}"} || log "C1w 失敗"
log "⑤ 物差し"; python conv_eval.py R3_G=$B=$E R4_G=results/distill4/R4_G.pt=$E C1=$O/C1.pt=$E C1w=$O/C1w.pt=$E J2=results/joint/J2.pt=results/joint/J2_enc.pt || log "物差し 失敗"
log "⑥ 読み取り部 LLL1 と、候補の幅"; python conv_eval.py R3_G_LLL1=$B=results/lg_enc_LLL1_rw.pt; for b in 24 32; do BEAMS=$b python conv_eval.py R3_G_b$b=$B=$E; done
log "すべて終了"
