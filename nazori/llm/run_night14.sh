#!/bin/bash
# 12-18 の朝からの計算（run_night13.sh の組み直し）。決め方は results/conv/決め方.md「追加 3」。1 つずつ順番に。約 5 時間。
#   VM：tmux new-session -d -s night14 "WAIT=ctx bash run_night14.sh 2>&1 | tee -a results/conv/run14.out"
set -uo pipefail; cd "$(dirname "$0")"; source "$HOME/venvs/nazori/bin/activate"; ulimit -n 65535 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 USE_HUB_KERNELS=NO PYTHONWARNINGS=ignore PYTORCH_ALLOC_CONF=expandable_segments:True
STEPS=${STEPS:-3000}; O=results/conv; B=results/distill3/R3_G.pt; E=results/lg_enc_LL1_rw.pt; X=results/cv_enc_EC1_rw.pt; L=results/lg_enc_LLL1_rw.pt
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
for w in ${WAIT:-}; do log "$w が終わるのを待つ"; while tmux has-session -t "=$w" 2>/dev/null; do sleep 30; done; done
export OMP_NUM_THREADS=1
log "① K1w"; k() { python distill_x4.py --corpus k50 --enc $E --base $B --dir results/ctx --wgold 1 --seed0 12000 -- "$@"; }; k train --arm G --n_word 4 --lam 1.0 --steps $STEPS --name K1w && k synth --name K1w && python ctx_eval.py K1w=results/ctx/K1w.pt=$E && python conv_eval.py K1w=results/ctx/K1w.pt=$E || log "K1w 失敗"
log "② 読み取り部を 2 つ使う"; python ens_eval.py R3_G_LL1+LLL1=$B=$E+$L C1w_LL1+LLL1=$O/C1w.pt=$E+$L || log "② 失敗"; python conv_eval.py C1w_LLL1=$O/C1w.pt=$L
log "③ 読み取り部 EC1"; ( cd "$HOME/nazori_enc/llm" && export OMP_NUM_THREADS=2 && n=cv_enc_EC1 && { [ -e results/enc_long/$n.pt ] || python train_enc_corpus.py c50 --init results/enc_long/lg_enc_LLL1.pt --name $n --steps 19200 --lr 2e-4 --warmup 100 --ja_mix short:0.4,span:0.2,whole:0.3,piece:0.1 --max_frames 1024 --seed 2 --workers 3 --synth stitcho --out_dir results/enc_long --eval_every 9600 --overwrite; } && { [ -e results/${n}_rw.pt ] || python finetune_real.py --init results/enc_long/$n.pt --train words --replay mix --steps 50 --workers 3 --name ${n}_rw; } && cp results/${n}_rw.pt "$HOME/nazori/llm/results/" ) || log "EC1 失敗"
log "④ EC1 の物差し"; python conv_eval.py R3_G_EC1=$B=$X C1w_EC1=$O/C1w.pt=$X; python ens_eval.py C1w_LL1+LLL1+EC1=$O/C1w.pt=$E+$L+$X
log "⑤ C1w の種 1"; c() { python distill_x3.py --corpus c50 --enc $E --base $B --dir $O --wgold 1 --seed0 11000 -- "$@"; }; c train --arm G --n_word 4 --lam 1.0 --steps $STEPS --seed 1 --name C1w_s1 && c synth --name C1w_s1 && python conv_eval.py C1w_s1=$O/C1w_s1.pt=$E || log "C1w_s1 失敗"
log "すべて終了"
