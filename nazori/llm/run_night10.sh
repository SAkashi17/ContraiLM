#!/bin/bash
# J2（2026-12-17）。決め方は results/joint/決め方_J2.md。 tmux new-session -d -s night10 "WAIT=night9 bash run_night10.sh 2>&1 | tee -a results/joint/run_J2.out"
set -uo pipefail; cd "$(dirname "$0")"; source "$HOME/venvs/nazori/bin/activate"; ulimit -n 65535 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 USE_HUB_KERNELS=NO PYTHONWARNINGS=ignore OMP_NUM_THREADS=1
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
C=${C:-results/distill4}; O=${O:-results/joint}; N=${N:-J2}; B=${B:-results/distill3/R3_G.pt}
for w in ${WAIT:-}; do log "$w が終わるのを待つ"; while tmux has-session -t "=$w" 2>/dev/null; do sleep 30; done; done
log "① $N"; python joint_x.py --enc results/lg_enc_LL1_rw.pt --base $B --cands $C --dir $O --name $N --steps ${STEPS:-3000} --n_dev ${ND:-0} && python distill_x.py --enc $O/${N}_enc.pt --base $B --dir $O -- synth --name $N ${LIMIT:+--n $LIMIT} || log "① 失敗"
log "すべて終了"
