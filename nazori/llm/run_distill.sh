#!/bin/bash
# 選び直しの力を S に覚えさせる（distill.py）。決め方は results/distill/決め方.md。2026-12-16
#   VM の tmux の中で  bash run_distill.sh 2>&1 | tee -a results/distill/run.out      途中で止まっても、もう一度同じ命令で続きから
set -euo pipefail
cd "$(dirname "$0")"
[ -f "$HOME/venvs/nazori/bin/activate" ] && source "$HOME/venvs/nazori/bin/activate"
ulimit -n 65535 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 USE_HUB_KERNELS=NO PYTHONWARNINGS=ignore OMP_NUM_THREADS=1
O=results/distill; PARTS=${PARTS:-4}; N=${N:-2500}; STEPS=${STEPS:-3000}; PILOT=${PILOT:-600}; X=(${DEVICE:+--device $DEVICE}); L=(${LIMIT:+--n $LIMIT})     # DEVICE・LIMIT は動作の確認用
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
log "候補を作る（$PARTS × $N 文）"
pids=(); for i in $(seq 0 $((PARTS - 1))); do python distill.py cands --part "$i" --n "$N" --threads 1 ${X[@]+"${X[@]}"} & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done
[ -e $O/dev.pkl ] || python distill.py dev ${L[@]+"${L[@]}"} ${X[@]+"${X[@]}"}
log "大きい LLM で採点"; python distill.py teacher ${X[@]+"${X[@]}"}; python distill.py stats | tee $O/stats.txt
for l in 0.1 0.3 1.0; do log "λ の試し $l"; python distill.py train --arm T --lam $l --steps "$PILOT" --eval_every "$PILOT" --name pilot_T_lam$l ${X[@]+"${X[@]}"}; done
LAM=$(python - <<'P'
import json
best = None
for l in ("0.1", "0.3", "1.0"):
    h = json.load(open(f"results/distill/pilot_T_lam{l}_history.json")); a, b = h[0], h[-1]
    if b["word_read"] < a["word_read"] - 0.01: continue
    k = (round(b["top1"], 6), -b["kl"])
    if best is None or k > best[0]: best = (k, l)
print(best[1] if best else "NG")
P
)
log "選んだ λ：$LAM"; echo "$LAM" > $O/lam.txt; [ "$LAM" != NG ] || { log "どの λ でも単語の成績が落ちた。止める"; exit 3; }
log "学習 T"; python distill.py train --arm T --lam "$LAM" --steps "$STEPS" ${X[@]+"${X[@]}"}
log "学習 C"; python distill.py train --arm C --steps "$STEPS" ${X[@]+"${X[@]}"}
log "学習 G"; python distill.py train --arm G --lam "$LAM" --steps "$STEPS" ${X[@]+"${X[@]}"}
log "合成の 400 文を読む"
pids=(); for m in S S_T S_C S_G; do python distill.py synth --name $m --threads 1 ${L[@]+"${L[@]}"} ${X[@]+"${X[@]}"} & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done
log "学習 T（種 1）"; python distill.py train --arm T --lam "$LAM" --steps "$STEPS" --seed 1 --name S_T_s1 ${X[@]+"${X[@]}"}; python distill.py synth --name S_T_s1 ${L[@]+"${L[@]}"} ${X[@]+"${X[@]}"}
log "すべて終了"
