#!/bin/bash
# 読み取り部の試しを VM でまとめて回す（2026-12-15）。大事な順：①重なる文字での止まり C・D・E（種 1、種 2）→ ②A（種 1）→ ③複製の上限 2・8・0
#   tmux new -d -s enc "cd ~/nazori_enc/llm && bash run_enc_vm.sh 2>&1 | tee -a results/enc_vm.out"
# 言語モデルの学習（train_llm.py）が動いている間は、新しい学習を始めない（GPU のメモリを取り合わないため）。評価の間は並行で動かす。
set -eu; ulimit -n 65535
cd "$(dirname "$0")"; [ -f "$HOME/venvs/nazori/bin/activate" ] && source "$HOME/venvs/nazori/bin/activate"
export OMP_NUM_THREADS=2 GATE="python train_llm.py"; mkdir -p results/cap results/doubles
CONDS="C D E" SEEDS="1 2" bash run_dwell.sh
CONDS=A SEEDS=1 bash run_dwell.sh
for c in 2 8 0; do
  while pgrep -f "$GATE" >/dev/null; do sleep 20; done
  n=cap_enc_$c; echo "==== 上限 $c 個 $(date '+%m-%d %H:%M')"; export NAZORI_MAX_EXTRA=$c
  [ -e results/cap/$n.pt ] || python -B train_encoder_os.py --init results/onestroke/os1_enc.pt --name $n --steps 1200 --lr 2e-4 --warmup 100 \
    --ja_mix short:0.4,span:0.2,whole:0.3,piece:0.1 --max_frames 1024 --seed 1 --workers 3 --synth v1 --out_dir results/cap --eval_every 1200
  [ -e results/${n}_rw.pt ] || python -B finetune_real.py --init results/cap/$n.pt --train words --replay mix --steps 50 --workers 3 --name ${n}_rw
done
echo "読み取り部の試しはすべて終了 $(date '+%m-%d %H:%M')"
