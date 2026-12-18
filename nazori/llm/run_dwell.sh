#!/bin/bash
# 重なる文字での止まりを足す試し（VM の ~/nazori_enc で動かす）。決め方は results/doubles/決め方.md。
#   tmux new -d -s enc "cd ~/nazori_enc/llm && bash run_dwell.sh 2>&1 | tee -a results/doubles/run.out"
# WAIT に tmux の名前を書くと、その実行が終わるまで待つ（GPU を取り合わないため）。
set -eu; ulimit -n 65535 2>/dev/null || true
cd "$(dirname "$0")"; [ -f "$HOME/venvs/nazori/bin/activate" ] && source "$HOME/venvs/nazori/bin/activate"; mkdir -p results/doubles; PY=(${PYTHON:-python} -B); export OMP_NUM_THREADS=2
if [ -n "${WAIT:-}" ]; then echo "$(date '+%m-%d %H:%M') $WAIT が終わるのを待つ"; while tmux has-session -t "=$WAIT" 2>/dev/null; do sleep 30; done; fi
for seed in ${SEEDS:-1 2}; do for c in ${CONDS:-C D E A}; do
  opt=(); case $c in A) s=v1;; C) s=stitcho;; D) s=stitchod;; E) s=stitchod; opt=(--en_no_double);; esac
  while [ -n "${GATE:-}" ] && pgrep -f "$GATE" >/dev/null; do sleep 20; done      # GATE の学習が動いている間は、新しく始めない
  n=dw_enc_$c$seed; echo "==== $c 種 $seed $(date '+%m-%d %H:%M')"
  [ -e results/doubles/$n.pt ] || "${PY[@]}" train_encoder_os.py --init results/onestroke/os1_enc.pt --name $n --steps ${STEPS:-1200} --lr 2e-4 --warmup 100 \
    --ja_mix short:0.4,span:0.2,whole:0.3,piece:0.1 --max_frames 1024 --seed $seed --workers ${WORKERS:-3} --synth $s ${opt[@]+"${opt[@]}"} --out_dir results/doubles --eval_every ${STEPS:-1200}
  [ -n "${NORW:-}" ] || [ -e results/${n}_rw.pt ] || "${PY[@]}" finetune_real.py --init results/doubles/$n.pt --train words --replay mix --steps 50 --workers 3 --name ${n}_rw
done; done
echo "すべて終了 $(date '+%m-%d %H:%M')"
