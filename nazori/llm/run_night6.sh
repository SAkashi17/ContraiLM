#!/bin/bash
# 読み取り部を良くする試し（2026-12-17）。決め方は results/joint/決め方.md。どこで止めても終わった段は残る。
#   VM：tmux new-session -d -s night6 "WAIT='night3 night4 night5' bash run_night6.sh 2>&1 | tee -a results/joint/run.out"
set -uo pipefail
cd "$(dirname "$0")"; [ -f "$HOME/venvs/nazori/bin/activate" ] && source "$HOME/venvs/nazori/bin/activate"; ulimit -n 65535 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 USE_HUB_KERNELS=NO PYTHONWARNINGS=ignore
STEPS=${STEPS:-3000}; AS=${AS:-4800}; BS=${BS:-24000}; ENCDIR=${ENCDIR:-$HOME/nazori_enc/llm}; X=(${DEVICE:+--device $DEVICE}); L=(${LIMIT:+--n $LIMIT}); PART=${PART:-"1 2 3"}; EX=${EX:-}; NORW=${NORW:-}
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
for w in ${WAIT:-}; do log "$w が終わるのを待つ"; while tmux has-session -t "=$w" 2>/dev/null; do sleep 30; done; done
# 読み取り部の学習：名前 出発点 回数 学習率 慣らし 種
enc() { ( cd "$ENCDIR" && export OMP_NUM_THREADS=2 && mkdir -p results/enc_more && { [ -e results/enc_more/$1.pt ] || python train_enc_more.py train --init $2 --name $1 --steps $3 --lr $4 --warmup $5 --ja_mix short:0.4,span:0.2,whole:0.3,piece:0.1 --max_frames 1024 --seed $6 --workers 3 --synth stitcho --out_dir results/enc_more --eval_every $(( ($3 + 3) / 4 )) --overwrite $EX; } && { [ -n "$NORW" ] || [ -e results/$1_rw.pt ] || python finetune_real.py --init results/enc_more/$1.pt --train words --replay mix --steps 50 --workers 3 --name $1_rw; } ) || log "$1 失敗"; }
for k in $PART; do case $k in
1) log "① J1"; export OMP_NUM_THREADS=1; python train_joint.py --enc results/st_enc_stitcho_rw.pt --base results/distill/S_T.pt --cands results/distill --dir results/joint --name J1 --steps $STEPS ${X[@]+"${X[@]}"} && python distill_x.py --enc results/joint/J1_enc.pt --base results/distill/S_T.pt --dir results/joint -- synth --name J1 ${L[@]+"${L[@]}"} ${X[@]+"${X[@]}"} || log "① 失敗" ;;
2) for s in 1 2; do log "② A$s"; NAZORI_AUG=wide enc mo_enc_A$s results/onestroke/os1_enc.pt $AS 2e-4 100 $s; done ;;
3) log "③ B1"; ( cd "$ENCDIR" && mkdir -p results/enc_more && { [ -e results/enc_more/big_init.pt ] || python train_enc_more.py init results/enc_more/big_init.pt d=384 layers=8 heads=6 ff=1536; } ); enc mo_enc_B1 results/enc_more/big_init.pt $BS 5e-4 1000 1 ;;
esac; done
log "すべて終了"
