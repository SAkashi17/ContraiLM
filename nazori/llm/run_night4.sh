#!/bin/bash
# 朝までの計算（2026-12-16 夜）。決め方は results/distill_L/決め方.md。どこで止めても終わった段は残る。同じ命令で残りから再開する。
#   VM：tmux new-session -d -s night4 "WAIT=night3 bash run_night4.sh 2>&1 | tee -a results/distill_L/run.out"
#   ①LL1（約 95 分） ②読み取り部を選ぶ ③S_L（約 40 分） ④候補作り（約 75 分） ⑤T_L（約 60 分） ⑥G_L（約 60 分） ⑦LL2（約 95 分）
set -uo pipefail
cd "$(dirname "$0")"; [ -f "$HOME/venvs/nazori/bin/activate" ] && source "$HOME/venvs/nazori/bin/activate"; ulimit -n 65535 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 USE_HUB_KERNELS=NO PYTHONWARNINGS=ignore
N=${N:-2500}; NW=${NW:-500}; PARTS=${PARTS:-4}; STEPS=${STEPS:-3000}; ES=${ES:-19200}; SS=${SS:-7500}; ENCDIR=${ENCDIR:-$HOME/nazori_enc/llm}; X=(${DEVICE:+--device $DEVICE}); L=(${LIMIT:+--n $LIMIT}); PART=${PART:-"1 2 3 4 5 6 7"}
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }; O=results/distill_L
for w in ${WAIT:-}; do log "$w が終わるのを待つ"; while tmux has-session -t "=$w" 2>/dev/null; do sleep 30; done; done
enc() { ( cd "$ENCDIR" && export OMP_NUM_THREADS=2 && mkdir -p results/enc_long && n=lg_enc_LL$1 && { [ -e results/enc_long/$n.pt ] || python train_encoder_os.py --init results/onestroke/os1_enc.pt --name $n --steps $ES --lr 2e-4 --warmup 100 --ja_mix short:0.4,span:0.2,whole:0.3,piece:0.1 --max_frames 1024 --seed $1 --workers 3 --synth stitcho --out_dir results/enc_long --eval_every $((ES / 4)) --overwrite; } && { [ -e results/${n}_rw.pt ] || python finetune_real.py --init results/enc_long/$n.pt --train words --replay mix --steps 50 --workers 3 --name ${n}_rw; } ) || log "LL$1 失敗"; }
x() { python distill_x.py --enc "$(cat $O/enc.txt)" --base $O/S_L.pt --dir $O "$@"; }
for k in $PART; do case $k in
1) log "① LL1"; enc 1 ;;
2) log "② 読み取り部を選ぶ"; [ -e $O/enc.txt ] || python - "$ENCDIR" "$O" <<'P'
import json, shutil, sys
from pathlib import Path
d, o = Path(sys.argv[1]) / "results", Path(sys.argv[2]); cer = {}
for n in ("lg_enc_L1", "lg_enc_LL1"):
    if (d / f"{n}_rw.pt").exists() and (d / f"{n}_rw_finetune.json").exists(): cer[n] = json.loads((d / f"{n}_rw_finetune.json").read_text())["greedy"]["after"]["cer"]
best = "lg_enc_LL1" if cer.get("lg_enc_LL1", 9) < cer["lg_enc_L1"] else "lg_enc_L1"
shutil.copy(d / f"{best}_rw.pt", Path("results") / f"{best}_rw.pt"); (o / "enc.txt").write_text(f"results/{best}_rw.pt\n"); print("文章モードの誤り", cer, "→", best)
P
     ;;
3) log "③ S_L（$(cat $O/enc.txt)）"; export OMP_NUM_THREADS=1; [ -e $O/S_L.pt ] || python train_llm.py --stage 3 --size small --steps $SS --batch 8 --lr 3e-4 --warmup 100 --max_stroke_frames 1024 --max_sent_frames 1024 --encoder "$PWD/$(cat $O/enc.txt)" --init results/projfix/llm_s2_small_os1encrw_leadctx_mac.pt --lead ctx --forms merge:0.6,chunk:0.2,one:0.2 --merge_p 0.1,0.9 --p_iphone 0.5 --corpus r2 --synth stitcho --dev_sent 100 --dev_word 100 --save last --amp off --workers 3 --seed 0 --name S_L --out_dir $O --overwrite ${X[@]+"${X[@]}"} || log "③ 失敗"; x -- synth --name S_L ${L[@]+"${L[@]}"} ${X[@]+"${X[@]}"} ;;
4) log "④ 候補"; export OMP_NUM_THREADS=1
     for m in "0 $N" "1 $NW"; do set -- $m; pids=(); for i in $(seq 0 $((PARTS - 1))); do x -- cands --words $1 --part "$i" --n "$2" --threads 1 ${X[@]+"${X[@]}"} & pids+=($!); done; for p in "${pids[@]}"; do wait "$p" || log "④ 失敗"; done; done
     x -- dev ${L[@]+"${L[@]}"} ${X[@]+"${X[@]}"}; x -- teacher ${X[@]+"${X[@]}"}; x -- stats | tee $O/stats.txt ;;
5) log "⑤ T_L"; x -- train --arm T --n_word 4 --lam 1.0 --steps $STEPS --name T_L ${X[@]+"${X[@]}"} && x -- synth --name T_L ${L[@]+"${L[@]}"} ${X[@]+"${X[@]}"} || log "⑤ 失敗"
     [ -e $O/T.pt ] || cp results/distill/S_T.pt $O/T.pt; x -- synth --name T ${L[@]+"${L[@]}"} ${X[@]+"${X[@]}"} ;;      # T に E を差し込んだだけ（比べる相手）
6) log "⑥ G_L"; x -- train --arm G --n_word 4 --lam 1.0 --steps $STEPS --name G_L ${X[@]+"${X[@]}"} && x -- synth --name G_L ${L[@]+"${L[@]}"} ${X[@]+"${X[@]}"} || log "⑥ 失敗" ;;
7) log "⑦ LL2"; enc 2 ;;
esac; done
log "朝までの計算はすべて終了"
