#!/bin/bash
# 朝 10 時過ぎまでの計算（2026-12-17 朝）。決め方は results/distill_q/決め方.md。どこで止めても終わった段は残る。
#   VM：tmux new-session -d -s night5 "WAIT=night4 bash run_night5.sh 2>&1 | tee -a results/distill_q/run.out"
#   ①T_L の種 1（約 60 分） ②T を 2,500 文だけで（約 60 分） ③G_L の種 1（約 60 分） ④T を 5,000 文だけで（約 60 分）
set -uo pipefail
cd "$(dirname "$0")"; [ -f "$HOME/venvs/nazori/bin/activate" ] && source "$HOME/venvs/nazori/bin/activate"; ulimit -n 65535 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 USE_HUB_KERNELS=NO PYTHONWARNINGS=ignore OMP_NUM_THREADS=1
STEPS=${STEPS:-3000}; X=(${DEVICE:+--device $DEVICE}); L=(${LIMIT:+--n $LIMIT}); PART=${PART:-"1 2 3 4"}; D=results/distill; Q=results/distill_L
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
for w in ${WAIT:-}; do log "$w が終わるのを待つ"; while tmux has-session -t "=$w" 2>/dev/null; do sleep 30; done; done
xl() { python distill_x.py --enc "$(cat $Q/enc.txt)" --base $Q/S_L.pt --dir $Q -- "$@"; }
go() { local f=$1 n=$2; shift 2; $f train "$@" --n_word 4 --lam 1.0 --steps $STEPS --name $n ${X[@]+"${X[@]}"} && $f synth --name $n ${L[@]+"${L[@]}"} ${X[@]+"${X[@]}"} || log "$n 失敗"; }
small() { local d=results/distill_q/$1; shift; mkdir -p $d; for f in "$@" word00.pkl word01.pkl word02.pkl word03.pkl dev.pkl big.json; do [ -e $D/$f ] && ln -sf "../../distill/$f" $d/$f; done; }
xs() { python distill_x.py --enc results/st_enc_stitcho_rw.pt --base results/stitch_lm/llm_s3_small_merge_encC_stitcho.pt --dir $DIR -- "$@"; }
for k in $PART; do case $k in
1) log "① T_L 種 1"; go xl T_L_s1 --arm T --seed 1 ;;
2) log "② T を 2,500 文で"; small n2500 part00.pkl; DIR=results/distill_q/n2500; go xs T_2500 --arm T ;;
3) log "③ G_L 種 1"; go xl G_L_s1 --arm G --seed 1 ;;
4) log "④ T を 5,000 文で"; small n5000 part00.pkl part01.pkl; DIR=results/distill_q/n5000; go xs T_5000 --arm T ;;
esac; done
log "すべて終了"
