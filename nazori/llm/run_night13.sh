#!/bin/bash
# 朝までの続き（2026-12-17 夜）。決め方は results/conv/決め方.md の「追加 2」。night12 のあとに、1 つずつ。約 4 時間半。
#   VM：tmux new-session -d -s night13 "WAIT=night12 bash run_night13.sh 2>&1 | tee -a results/conv/run13.out"
set -uo pipefail; cd "$(dirname "$0")"; source "$HOME/venvs/nazori/bin/activate"; ulimit -n 65535 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 USE_HUB_KERNELS=NO PYTHONWARNINGS=ignore PYTORCH_ALLOC_CONF=expandable_segments:True
STEPS=${STEPS:-3000}; ES=${ES:-19200}; O=${O:-results/conv}; B=results/distill3/R3_G.pt; E=results/lg_enc_LL1_rw.pt; X=results/cv_enc_EC1_rw.pt
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
for w in ${WAIT:-}; do log "$w が終わるのを待つ"; while tmux has-session -t "=$w" 2>/dev/null; do sleep 30; done; done
log "① 読み取り部 EC1"; ( cd "$HOME/nazori_enc/llm" && export OMP_NUM_THREADS=2 && n=cv_enc_EC1 && { [ -e results/enc_long/$n.pt ] || python train_enc_corpus.py c50 --init results/enc_long/lg_enc_LLL1.pt --name $n --steps $ES --lr 2e-4 --warmup 100 --ja_mix short:0.4,span:0.2,whole:0.3,piece:0.1 --max_frames 1024 --seed 2 --workers 3 --synth stitcho --out_dir results/enc_long --eval_every 9600 --overwrite ${ENC_ARGS:-}; } && { [ -e results/${n}_rw.pt ] || python finetune_real.py --init results/enc_long/$n.pt --train words --replay mix --steps 50 --workers 3 --name ${n}_rw; } && cp results/${n}_rw.pt "$HOME/nazori/llm/results/" ) || log "EC1 失敗"
export OMP_NUM_THREADS=1
log "② EC1 の物差し"; python conv_eval.py R3_G_EC1=$B=$X C1_EC1=$O/C1.pt=$X C1_LLL1=$O/C1.pt=results/lg_enc_LLL1_rw.pt
log "③ R4_G の種 1"; r4() { python distill_x2.py --enc $E --base $B --dir results/distill4 --wgold 0 --seed0 10000 -- "$@"; }; r4 train --arm G --n_word 4 --lam 1.0 --steps $STEPS --seed 1 --name R4_G_s1 && r4 synth --name R4_G_s1 || log "R4_G_s1 失敗"
log "④ C1 の種 1"; c() { python distill_x3.py --corpus c50 --enc $E --base $B --dir $O --wgold 0 --seed0 11000 -- "$@"; }; c train --arm G --n_word 4 --lam 1.0 --steps $STEPS --seed 1 --name C1_s1 && c synth --name C1_s1 || log "C1_s1 失敗"
log "⑤ 物差し"; python conv_eval.py R4_G_s1=results/distill4/R4_G_s1.pt=$E C1_s1=$O/C1_s1.pt=$E
log "すべて終了"
