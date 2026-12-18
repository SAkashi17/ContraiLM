#!/bin/bash
# 文節をまとめてなぞる形（merge）と、読みを直した文（--corpus r2）で、言語モデルの側（つなぎ部＋LoRA）を学習し直す。2026-12-15
#
#   VM：tmux の中で  bash run_merge.sh 2>&1 | tee -a results/merge.out
#   Mac：nohup nice -n 10 bash run_merge.sh >> results/merge/run.out 2>&1 &    （small 1 条件で約 2 時間）
#   CONDS="merge chunk"   … 回す条件（既定。この順）
#   STAGES="train eval"   … 段（既定）
#   DRY=1                 … 実行する命令を表示するだけ
#
# 条件（どちらも small、先頭に文脈の記号、段階② は Mac の同じ重み、学習率 3e-4、7,500 回、読みを直した文、iPhone の配置を半分。違うのは文の入力の形だけ）：
#   merge … merge:0.6,chunk:0.2,one:0.2。隣り合う文節をまとめて 1 本にし、文節の切れ目だけで離す（本物の記録の離し方に近い形）
#   chunk … chunk:1。文節ごとだけ（対照。これまでの学習と同じ形）
# 比べ方（測る前に決めたこと）：
#   ・主な比較は merge 対 chunk。続けてなぞる本物の eval2 20 文（nazori-pilot-7b242afffaaa158b.json）の読みの一致と文字の誤り。20 文なので、向きと入れ替わりを見る。
#   ・最後の重み（--save last）を使い、途中の良い所を選ばない。α は合成の文で決める（本物を見て選び直さない）。
#   ・落ちてはいけない所：文節ごとの合成（m1・m2 の chunk）と、本物の文章モード 40 文。
#   ・pool の 20 文は学習で見た文なので、成績には使わない。
set -euo pipefail
cd "$(dirname "$0")"
if [ -f "$HOME/venvs/nazori/bin/activate" ]; then source "$HOME/venvs/nazori/bin/activate"; fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 USE_HUB_KERNELS=NO
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
CONDS=${CONDS:-"merge chunk"}; STAGES=${STAGES:-"train eval"}; DRY=${DRY:-0}
OUT=results/merge; PLAN=results/onestroke/os1_plan.json; E="$PWD/results/os1_enc_rw.pt"; S2=results/projfix/llm_s2_small_os1encrw_leadctx_mac.pt
NCPU=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2); W=$(( NCPU > 6 ? 6 : NCPU > 2 ? NCPU - 1 : 1 ))
mkdir -p "$OUT"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
run() { log "実行: $*"; if [ "$DRY" != 1 ]; then "$@"; fi; }
have() { if [ -e "$1" ]; then log "出力があるので飛ばす: $1"; return 0; fi; return 1; }
for f in "$E" "$S2" "$PLAN" data/sentences_train_r2.jsonl data/words_r2.jsonl; do [ -e "$f" ] || { log "止まる: $f がない"; exit 2; }; done
log "開始（CONDS=$CONDS、STAGES=$STAGES、データを作る子プロセス $W 個）"
for c in $CONDS; do
  case $c in merge) F="merge:0.6,chunk:0.2,one:0.2" ;; chunk) F="chunk:1" ;; *) log "知らない条件: $c"; exit 2 ;; esac
  N=llm_s3_small_r2${c}_leadctx
  for s in $STAGES; do
    case $s in
      train)
        log "==== [$c] 段階③（7500 回、$F） ===="
        have "$OUT/$N.pt" || run python train_llm.py --stage 3 --size small --steps 7500 --batch 8 --lr 3e-4 --warmup 100 --max_stroke_frames 1024 --max_sent_frames 1024 \
          --encoder "$E" --init "$S2" --lead ctx --forms "$F" --merge_p 0.1,0.9 --p_iphone 0.5 --corpus r2 --dev_sent 100 --dev_word 100 --save last --amp off \
          --workers "$W" --name "$N" --out_dir "$OUT" ;;
      eval)
        log "==== [$c] 合成の文と、本物の文章モード 40 文 ===="
        have "$OUT/os1_eval_r2$c.json" || run python eval_onestroke.py run --ckpt "$OUT/$N.pt" --tag "r2$c" --plan "$PLAN" --also_alpha 0.5 --out_dir "$OUT"
        have "results/${N}_decode.json" || run python eval_decode.py --ckpt "$OUT/$N.pt" --n_test 20 ;;
      *) log "知らない段: $s"; exit 2 ;;
    esac
  done
done
log "すべて終了"
