#!/bin/bash
# EC1 のやり直し（12-18。綴りの食い違う 2 文を外した c50e で）。決め方は results/conv/決め方.md「追加 2・3」。
#   VM：tmux new-session -d -s night15 "WAIT=night14 bash run_night15.sh 2>&1 | tee -a results/conv/run15.out"
set -uo pipefail; cd "$(dirname "$0")"; source "$HOME/venvs/nazori/bin/activate"; ulimit -n 65535 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 USE_HUB_KERNELS=NO PYTHONWARNINGS=ignore PYTORCH_ALLOC_CONF=expandable_segments:True
O=results/conv; B=results/distill3/R3_G.pt; E=results/lg_enc_LL1_rw.pt; X=results/cv_enc_EC1_rw.pt; L=results/lg_enc_LLL1_rw.pt
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
for w in ${WAIT:-}; do log "$w が終わるのを待つ"; while tmux has-session -t "=$w" 2>/dev/null; do sleep 30; done; done
log "① 読み取り部 EC1"; ( cd "$HOME/nazori_enc/llm" && export OMP_NUM_THREADS=2 && for f in sentences_train_c50e.jsonl words_c50e.jsonl; do [ -e data/$f ] || ln -s ~/nazori/llm/data/$f data/$f; done && n=cv_enc_EC1 && { [ -e results/enc_long/$n.pt ] || python train_enc_corpus.py c50e --init results/enc_long/lg_enc_LLL1.pt --name $n --steps ${ES:-19200} --lr 2e-4 --warmup 100 --ja_mix short:0.4,span:0.2,whole:0.3,piece:0.1 --max_frames 1024 --seed 2 --workers 3 --synth stitcho --out_dir results/enc_long --eval_every 9600 --overwrite; } && { [ -e results/${n}_rw.pt ] || python finetune_real.py --init results/enc_long/$n.pt --train words --replay mix --steps 50 --workers 3 --name ${n}_rw; } && cp results/${n}_rw.pt "$HOME/nazori/llm/results/" ) || log "EC1 失敗"
export OMP_NUM_THREADS=1
log "② EC1 の物差し"; python conv_eval.py R3_G_EC1=$B=$X C1w_EC1=$O/C1w.pt=$X || log "② 失敗"
log "すべて終了"
