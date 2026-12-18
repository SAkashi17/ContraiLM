#!/bin/bash
# 言語モデルの側（つなぎ部＋LoRA）を、新しい読み取り部と、継ぎ合わせの線で学習し直す。決め方は results/stitch/言語モデル_決め方.md。2026-12-15
#
#   VM：先に Mac で  bash vm_sync_os.sh  → VM の tmux の中で  bash run_stitch_lm.sh 2>&1 | tee -a results/stitch_lm.out
#   CONDS="S N"           … 回す条件（既定。大事な順）。S＝継ぎ合わせの線、N＝今の合成の線
#   FORM=merge            … 入力の形（merge か chunk。run_merge.sh の結果で決める）
#   LIMIT=2               … 検査用（評価の文の数を減らす）
#   STAGES="train eval"   DRY=1（表示だけ）   STEPS=7500   OUT=results/stitch_lm
# 見込み（T4）：学習 1 条件 約 35 分、評価 約 15 分。2 条件で約 1 時間 40 分。
# 本物の「続けて」「一筆」の線（data_onestroke）は VM に送らないので、Mac に重みを回収してから測る。
set -euo pipefail
cd "$(dirname "$0")"
if [ -f "$HOME/venvs/nazori/bin/activate" ]; then source "$HOME/venvs/nazori/bin/activate"; fi
ulimit -n 65535 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 USE_HUB_KERNELS=NO
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
CONDS=${CONDS:-"S N"}; FORM=${FORM:-merge}; STAGES=${STAGES:-"train eval"}; DRY=${DRY:-0}; STEPS=${STEPS:-7500}; OUT=${OUT:-results/stitch_lm}
PLAN=results/onestroke/os1_plan.json; E="$PWD/${ENC:-results/st_enc_stitcho_rw.pt}"; S2=results/projfix/llm_s2_small_os1encrw_leadctx_mac.pt
NCPU=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2); W=${WORKERS:-$(( NCPU > 6 ? 6 : NCPU > 2 ? NCPU - 1 : 1 ))}
mkdir -p "$OUT"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
run() { log "実行: $*"; if [ "$DRY" != 1 ]; then "$@"; fi; }
have() { if [ -e "$1" ]; then log "出力があるので飛ばす: $1"; return 0; fi; return 1; }
for f in "$E" "$S2" "$PLAN" data/sentences_train_r2.jsonl data/words_r2.jsonl data/stitch_units.npz; do [ -e "$f" ] || { log "止まる: $f がない"; exit 2; }; done
case $FORM in merge) F="merge:0.6,chunk:0.2,one:0.2" ;; chunk) F="chunk:1" ;; *) log "知らない形: $FORM"; exit 2 ;; esac
log "開始（CONDS=$CONDS、FORM=$FORM、STAGES=$STAGES、読み取り部 $E、データを作る子プロセス $W 個）"
for c in $CONDS; do
  case $c in S) SY=stitcho ;; N) SY=v1 ;; *) log "知らない条件: $c"; exit 2 ;; esac
  N=llm_s3_small_${FORM}_encC_$SY
  for s in $STAGES; do
    case $s in
      train)
        log "==== [$c] 段階③（$STEPS 回、$F、線 $SY） ===="
        have "$OUT/$N.pt" || run python train_llm.py --stage 3 --size small --steps "$STEPS" --batch 8 --lr 3e-4 --warmup 100 --max_stroke_frames 1024 --max_sent_frames 1024 \
          --encoder "$E" --init "$S2" --lead ctx --forms "$F" --merge_p 0.1,0.9 --p_iphone 0.5 --corpus r2 --synth "$SY" --dev_sent "${DEV:-100}" --dev_word "${DEV:-100}" --save last --amp off \
          --workers "$W" --name "$N" --out_dir "$OUT" ;;
      eval)
        log "==== [$c] 合成の文（m1 の文節ごと・一筆、α 0.5）と、本物の文章モード 40 文 ===="
        have "$OUT/os1_eval_${FORM}$c.json" || run python eval_onestroke.py run --ckpt "$OUT/$N.pt" --tag "${FORM}$c" --plan "$PLAN" --offplan --sets m1 --conds chunk,one --conds_ref "" --alpha_mode fixed:0.5 ${LIMIT:+--limit $LIMIT} --out_dir "$OUT"
        have "results/${N}_decode.json" || run python eval_decode.py --ckpt "$OUT/$N.pt" --alphas 0.5 --n_dev 20 --n_test 20 ;;
      *) log "知らない段: $s"; exit 2 ;;
    esac
  done
done
log "すべて終了"
