#!/bin/bash
# 追加の計算（2026-12-16 夜）。大事な順。どこで VM を止めても、終わった段の結果は残る。もう一度同じ命令で、残りから再開する。
#   VM：tmux new-session -d -s night3 "WAIT=distill2 bash run_night3.sh 2>&1 | tee -a results/distill2/run.out"
#   ①読み取り部を長く（約 45 分） ②2 周目の候補作り（約 75 分） ③R2_G（約 55 分） ④R2_T（約 55 分） ⑤T_cont（約 55 分） ⑥S の種 1（約 40 分）
set -uo pipefail
cd "$(dirname "$0")"; [ -f "$HOME/venvs/nazori/bin/activate" ] && source "$HOME/venvs/nazori/bin/activate"; ulimit -n 65535 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 USE_HUB_KERNELS=NO PYTHONWARNINGS=ignore
N=${N:-2500}; PARTS=${PARTS:-4}; STEPS=${STEPS:-3000}; ES=${ES:-4800}; SS=${SS:-7500}; ENCDIR=${ENCDIR:-$HOME/nazori_enc/llm}; X=(${DEVICE:+--device $DEVICE}); L=(${LIMIT:+--n $LIMIT}); PART=${PART:-"1 2 3 4 5 6"}
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }; B=results/distill/S_T.pt; O=results/distill2
r2() { python distill_r2.py --base $B --dir $O --seed0 7000 "$@"; }
for w in ${WAIT:-}; do log "$w が終わるのを待つ"; while tmux has-session -t "=$w" 2>/dev/null; do sleep 30; done; done
[ -e $B ] || { log "T がない。止める"; exit 2; }
for k in $PART; do case $k in
1) log "① 読み取り部 L"; ( cd "$ENCDIR" && export OMP_NUM_THREADS=2 && mkdir -p results/enc_long && for s in 1 2; do n=lg_enc_L$s
     [ -e results/enc_long/$n.pt ] || python train_encoder_os.py --init results/onestroke/os1_enc.pt --name $n --steps $ES --lr 2e-4 --warmup 100 --ja_mix short:0.4,span:0.2,whole:0.3,piece:0.1 --max_frames 1024 --seed $s --workers 3 --synth stitcho --out_dir results/enc_long --eval_every $((ES / 4)) --overwrite || exit 1
     [ -e results/${n}_rw.pt ] || python finetune_real.py --init results/enc_long/$n.pt --train words --replay mix --steps 50 --workers 3 --name ${n}_rw || exit 1; done ) || log "① 失敗" ;;
2) log "② 2 周目の候補"; export OMP_NUM_THREADS=1; mkdir -p $O; cp -n results/distill/word*.pkl $O/ 2>/dev/null; pids=()
     for i in $(seq 0 $((PARTS - 1))); do r2 -- cands --part "$i" --n "$N" --threads 1 ${X[@]+"${X[@]}"} & pids+=($!); done; for p in "${pids[@]}"; do wait "$p" || log "② 失敗"; done
     r2 -- dev ${L[@]+"${L[@]}"} ${X[@]+"${X[@]}"}; r2 -- teacher ${X[@]+"${X[@]}"}; r2 -- choose_u; r2 -- stats | tee $O/stats.txt ;;
3) log "③ R2_G"; r2 --u "$(cat $O/u.txt)" -- train --arm G --n_word 4 --lam 1.0 --steps $STEPS --name R2_G ${X[@]+"${X[@]}"} && r2 -- synth --name R2_G ${L[@]+"${L[@]}"} ${X[@]+"${X[@]}"} || log "③ 失敗" ;;
4) log "④ R2_T"; r2 --u "$(cat $O/u.txt)" -- train --arm T --n_word 4 --lam 1.0 --steps $STEPS --name R2_T ${X[@]+"${X[@]}"} && r2 -- synth --name R2_T ${L[@]+"${L[@]}"} ${X[@]+"${X[@]}"} || log "④ 失敗" ;;
5) log "⑤ T_cont"; python distill_r2.py --base $B --dir results/distill -- train --arm T --n_word 4 --lam 1.0 --steps $STEPS --name T_cont ${X[@]+"${X[@]}"} && python distill_r2.py --base $B --dir results/distill -- synth --name T_cont ${L[@]+"${L[@]}"} ${X[@]+"${X[@]}"} || log "⑤ 失敗" ;;
6) log "⑥ S の種 1"; n=S_seed1; [ -e results/seeds/$n.pt ] || python train_llm.py --stage 3 --size small --steps $SS --batch 8 --lr 3e-4 --warmup 100 --max_stroke_frames 1024 --max_sent_frames 1024 --encoder "$PWD/results/st_enc_stitcho_rw.pt" --init results/projfix/llm_s2_small_os1encrw_leadctx_mac.pt --lead ctx --forms merge:0.6,chunk:0.2,one:0.2 --merge_p 0.1,0.9 --p_iphone 0.5 --corpus r2 --synth stitcho --dev_sent 100 --dev_word 100 --save last --amp off --workers 3 --seed 1 --name $n --out_dir results/seeds --overwrite ${X[@]+"${X[@]}"} || log "⑥ 失敗"
     python distill_r2.py --base $B --dir results/seeds -- synth --name $n ${L[@]+"${L[@]}"} ${X[@]+"${X[@]}"} ;;
esac; done
log "追加の計算はすべて終了"
