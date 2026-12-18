#!/bin/bash
# 時間だけが違う線の組で読み取り部を学習する（VM の ~/nazori_enc）。決め方は results/pairs/決め方.md。2026-12-16
#   tmux new-session -d -s pairs "cd ~/nazori_enc/llm && WAIT='distill day' bash run_pairs.sh 2>&1 | tee -a results/pairs/run.out"
set -euo pipefail; ulimit -n 65535 2>/dev/null || true
cd "$(dirname "$0")"; [ -f "$HOME/venvs/nazori/bin/activate" ] && source "$HOME/venvs/nazori/bin/activate"
export OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore; mkdir -p results/pairs; S=${STEPS:-1200}
for w in ${WAIT:-}; do echo "$(date '+%m-%d %H:%M') $w が終わるのを待つ"; while tmux has-session -t "=$w" 2>/dev/null; do sleep 30; done; done
for seed in ${SEEDS:-1 2}; do for c in ${CONDS:-P H}; do
  case $c in P) pp=0.3;; H) pp=0;; esac; n=pr_enc_$c$seed; echo "==== $c 種 $seed $(date '+%m-%d %H:%M')"
  [ -e results/pairs/$n.pt ] || python train_pairs.py train --p_pair $pp -- --init results/onestroke/os1_enc.pt --name $n --steps $S --lr 2e-4 --warmup 100 \
    --ja_mix short:0.4,span:0.2,whole:0.3,piece:0.1 --max_frames 1024 --seed $seed --workers ${WORKERS:-3} --synth stitcho --en_no_double --out_dir results/pairs --eval_every $S ${EXTRA:-}
  [ -n "${NORW:-}" ] || [ -e results/${n}_rw.pt ] || python finetune_real.py --init results/pairs/$n.pt --train words --replay mix --steps 50 --workers 3 --name ${n}_rw
done; done
echo "組の試しはすべて終了 $(date '+%m-%d %H:%M')"
