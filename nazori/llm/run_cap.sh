#!/bin/bash
# 複製の上限を変える比較（Mac）。決め方は results/cap/決め方.md。  bash run_cap.sh 2>&1 | tee -a results/cap/run.out
set -eu
cd "$(dirname "$0")"; PY=(nice -n 10 "$HOME/venvs/nazori/bin/python" -B)
export OMP_NUM_THREADS=2
for c in ${CAPS:-2 8 0}; do
  n=cap_enc_$c; export NAZORI_MAX_EXTRA=$c; echo "==== 上限 $c 個 $(date '+%H:%M')"
  [ -e results/cap/$n.pt ] || "${PY[@]}" train_encoder_os.py --init results/onestroke/os1_enc.pt --name $n --steps ${STEPS:-1200} --lr 2e-4 --warmup 100 \
    --ja_mix short:0.4,span:0.2,whole:0.3,piece:0.1 --max_frames 1024 --seed 1 --workers 4 --synth v1 --out_dir results/cap --eval_every 1200
  [ -e results/${n}_rw.pt ] || "${PY[@]}" finetune_real.py --init results/cap/$n.pt --train words --replay mix --steps 50 --name ${n}_rw
done
echo "すべて終了 $(date '+%m-%d %H:%M')"
