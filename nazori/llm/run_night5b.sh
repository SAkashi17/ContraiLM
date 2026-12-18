#!/bin/bash
# 朝からの計算（順番を入れ替えた版。2026-12-17）。決め方は results/distill2w/決め方.md・results/distill_q/決め方.md。
#   VM：tmux new-session -d -s night5 "WAIT=night4 bash run_night5b.sh 2>&1 | tee -a results/distill2w/run.out"
#   ①R2_Gw（約 65 分） ②T_L の候補（約 80 分） ③R2L_G（約 60 分） ④残り：run_night5.sh（T_L 種 1、T 2,500 文、G_L 種 1、T 5,000 文）
set -uo pipefail
cd "$(dirname "$0")"; [ -f "$HOME/venvs/nazori/bin/activate" ] && source "$HOME/venvs/nazori/bin/activate"; ulimit -n 65535 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 USE_HUB_KERNELS=NO PYTHONWARNINGS=ignore OMP_NUM_THREADS=1
N=${N:-2500}; NW=${NW:-500}; PARTS=${PARTS:-4}; STEPS=${STEPS:-3000}; X=(${DEVICE:+--device $DEVICE}); L=(${LIMIT:+--n $LIMIT}); PART=${PART:-"1 2 3 4"}; Q=results/distill_L
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
for w in ${WAIT:-}; do log "$w が終わるのを待つ"; while tmux has-session -t "=$w" 2>/dev/null; do sleep 30; done; done
a() { python distill_x2.py --enc results/st_enc_stitcho_rw.pt --base results/distill/S_T.pt --dir results/distill2w --wgold 1 --seed0 7000 -- "$@"; }
b() { python distill_x2.py --enc "$(cat $Q/enc.txt)" --base $Q/T_L.pt --dir results/distill_L2 --wgold 1 --seed0 7000 -- "$@"; }
cands() { local f=$1 w=$2 n=$3 pids=(); for i in $(seq 0 $((PARTS - 1))); do $f cands --words $w --part "$i" --n "$n" --threads 1 ${X[@]+"${X[@]}"} & pids+=($!); done; for p in "${pids[@]}"; do wait "$p" || log "候補 失敗"; done; }
go() { $1 train --arm G --n_word 4 --lam 1.0 --steps $STEPS --name $2 ${X[@]+"${X[@]}"} && $1 synth --name $2 ${L[@]+"${L[@]}"} ${X[@]+"${X[@]}"} || log "$2 失敗"; }
for k in $PART; do case $k in
1) log "① R2_Gw"; for f in results/distill2/part*.pkl results/distill2/dev.pkl results/distill2/big.json; do ln -sf "../distill2/$(basename $f)" results/distill2w/; done; cands a 1 $NW; go a R2_Gw ;;
2) log "② T_L の候補"; cands b 0 $N; cands b 1 $NW; b dev ${L[@]+"${L[@]}"} ${X[@]+"${X[@]}"}; b teacher ${X[@]+"${X[@]}"}; b stats | tee results/distill_L2/stats.txt ;;
3) log "③ R2L_G"; go b R2L_G ;;
4) log "④ 残り"; WAIT= PART="1 2 3 4" bash run_night5.sh ;;
esac; done
log "すべて終了"
