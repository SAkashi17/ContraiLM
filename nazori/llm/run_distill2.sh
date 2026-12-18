#!/bin/bash
# 選び直しの力を S に覚えさせる：やり直し（単語を保つ項を足す。results/distill/変更1.md）。2026-12-16
#   VM の tmux：tmux new-session -d -s distill2 "WAIT='day pairs' bash run_distill2.sh 2>&1 | tee -a results/distill/run2.out"
set -euo pipefail
cd "$(dirname "$0")"; [ -f "$HOME/venvs/nazori/bin/activate" ] && source "$HOME/venvs/nazori/bin/activate"; ulimit -n 65535 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 USE_HUB_KERNELS=NO PYTHONWARNINGS=ignore OMP_NUM_THREADS=1
O=results/distill; PARTS=${PARTS:-4}; N=${N:-500}; STEPS=${STEPS:-3000}; PILOT=${PILOT:-600}; X=(${DEVICE:+--device $DEVICE}); L=(${LIMIT:+--n $LIMIT})     # DEVICE・LIMIT は動作の確認用
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
for w in ${WAIT:-}; do log "$w が終わるのを待つ"; while tmux has-session -t "=$w" 2>/dev/null; do sleep 30; done; done
log "単語の候補（$PARTS × $N 個）"
pids=(); for i in $(seq 0 $((PARTS - 1))); do python distill.py cands --words 1 --part "$i" --n "$N" --threads 1 ${X[@]+"${X[@]}"} & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done
log "参考：CE だけで続けた C の試し"; python distill.py train --arm C --steps "$PILOT" --eval_every "$PILOT" --name pilot_C ${X[@]+"${X[@]}"}
for l in 0.1 0.3 1.0; do log "λ の試し $l（単語の項つき）"; python distill.py train --arm T --lam $l --n_word 4 --steps "$PILOT" --eval_every "$PILOT" --name pilot2_T_lam$l ${X[@]+"${X[@]}"}; done
LAM=$(python - <<'P'
import json
best = None
for l in ("0.1", "0.3", "1.0"):
    h = json.load(open(f"results/distill/pilot2_T_lam{l}_history.json")); a, b = h[0], h[-1]
    if b["word_read"] < a["word_read"] - 0.01: continue
    k = (round(b["top1"], 6), -b["kl"])
    if best is None or k > best[0]: best = (k, l)
print(best[1] if best else "NG")
P
)
log "選んだ λ：$LAM"; echo "$LAM" > $O/lam2.txt; [ "$LAM" != NG ] || { log "どの λ でも単語の成績が落ちた。止める"; exit 3; }
T=(--n_word 4 --lam "$LAM" --steps "$STEPS" ${X[@]+"${X[@]}"})
log "学習 T"; python distill.py train --arm T "${T[@]}"
log "学習 C"; python distill.py train --arm C --steps "$STEPS" ${X[@]+"${X[@]}"}
log "学習 G"; python distill.py train --arm G "${T[@]}"
log "合成の 400 文を読む"
pids=(); for m in S S_T S_C S_G; do python distill.py synth --name $m --threads 1 ${L[@]+"${L[@]}"} ${X[@]+"${X[@]}"} & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done
log "学習 T（種 1）"; python distill.py train --arm T "${T[@]}" --seed 1 --name S_T_s1; python distill.py synth --name S_T_s1 ${L[@]+"${L[@]}"} ${X[@]+"${X[@]}"}
log "選び直しの学習はすべて終了"
