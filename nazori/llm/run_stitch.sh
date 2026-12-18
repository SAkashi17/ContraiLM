#!/bin/bash
# 継ぎ合わせの小さな試し（Mac）。決め方は results/stitch/決め方.md。  bash run_stitch.sh 2>&1 | tee -a results/stitch/run.out
set -eu
cd "$(dirname "$0")"; PY=(nice -n 10 "$HOME/venvs/nazori/bin/python" -B); STEPS=${STEPS:-1200}
export OMP_NUM_THREADS=2
for s in ${CONDS:-v1 stitch stitcho}; do
  n=st_enc_$s
  [ -e results/stitch/$n.pt ] || "${PY[@]}" train_encoder_os.py --init results/onestroke/os1_enc.pt --name $n --steps $STEPS --lr 2e-4 --warmup 100 \
    --ja_mix short:0.4,span:0.2,whole:0.3,piece:0.1 --max_frames 1024 --seed 1 --workers 4 --synth $s --out_dir results/stitch --eval_every 1200
  [ -e results/${n}_rw.pt ] || "${PY[@]}" finetune_real.py --init results/stitch/$n.pt --train words --replay mix --steps 50 --name ${n}_rw
done
echo "すべて終了 $(date '+%m-%d %H:%M')"
