#!/bin/bash
# 2026-12-15 夜（本人の「寝ているあいだに、できる作業を進めて」）：
# 先頭に文脈の記号を置いたモデル（--lead ctx）を、Mac で段階③まで学習し、VM の small（これまでの形）と同じ評価で測る。
#
#   nohup bash run_lead_night.sh >> results/projfix/night.out 2>&1 &
#   SIZES="small medium"                  … 大きさ（既定。この順に回す）
#   STAGES="s3 decode synth"              … 大きさごとに回す段（既定）。最後に、全部の大きさをまとめて pilot を回す
#
# 01:57 に順番を組み替えた：段階② で、先頭の記号は small でも大きく効いた（開発用の文の読みの一致 48.8% → 77.4%）。
# 大きさを比べるには、small も先頭の記号つきで比べる必要があるので、small を先に回す。
#
# 段：
#   wait   … run_projfix.sh（段階② の比較）が終わるのを待つ（同じ GPU を取り合わないため）
#   s3     … 段階③：段階② の重み（llm_s2_<大きさ>_os1encrw_leadctx_mac.pt）から、VM と同じ手順で 7,500 回
#             （1 回 8 文、学習率 3e-4、warmup 100、上限 800 フレーム、読み取り部 os1_enc_rw）
#   decode … 本物の文章モード 40 文（eval_decode.py。合成の 100 文で α を決める部分は今まで通り）→ results/<重み>_decode.*
#   synth  … 合成の文（eval_onestroke.py run、実験 1 と同じ決めごと os1_plan.json）→ results/projfix/os1_eval_lead_<大きさ>_ctx.*
#   pilot  … （最後に 1 回）本物の一筆（P01 の 2 組 × 12 文、eval_pilot.py）。できている大きさを全部まとめて読ませる
#             → results/projfix/os1_pilot_P01ab_lead_ctx.*（大きさの間の入れ替わりも出る）
# 比べる相手（すでにある）：VM の small（これまでの形）results/vm/ の llm_s3_small_os1encrw_vmfix_decode.*、
#   onestroke/os1_eval_sz_small_os1encrw.*、onestroke/os1_pilot_P01ab_size_small_os1encrw.*
# 出力は新しい名前だけ（既存の結果は書き換えない）。
set -euo pipefail
cd "$(dirname "$0")"
if [ -f "$HOME/venvs/nazori/bin/activate" ]; then source "$HOME/venvs/nazori/bin/activate"; fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
SIZES=${SIZES:-"small medium"}
STAGES=${STAGES:-"s3 decode synth"}
PILOT=${PILOT:-1}
OUT=results/projfix
PLAN=results/onestroke/os1_plan.json
E="$PWD/results/os1_enc_rw.pt"
SESS1=../webapp/data_pilot/nazori-pilot-957c3fe9b973a327.json
SESS2=../webapp/data_pilot/nazori-pilot-40a243a1a8a0f3ac.json

log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
run() { log "実行: $*"; "$@"; }
have() { if [ -e "$1" ]; then log "出力があるので飛ばす: $1"; return 0; fi; return 1; }

log "開始（SIZES=$SIZES、STAGES=$STAGES、PILOT=$PILOT）"
for size in $SIZES; do
  S2="$OUT/llm_s2_${size}_os1encrw_leadctx_mac.pt"
  N3=llm_s3_${size}_os1encrw_leadctx_mac
  TAG=lead_${size}_ctx
  for st in $STAGES; do
    case $st in
      wait)
        log "==== 段階② の比較（run_projfix.sh）が終わるのを待つ ===="
        while ! sed -n '/先頭の記号の比較/,$p' "$OUT/run.out" | grep -q "すべて終了"; do
          if sed -n '/先頭の記号の比較/,$p' "$OUT/run.out" | grep -qE "Traceback|Error|Killed"; then log "止まる: 段階② の比較で問題が出た"; exit 1; fi
          sleep 30
        done
        log "段階② の比較が終わった" ;;
      s3)
        log "==== [$size] 段階③、先頭に文脈の記号（7500 回） ===="
        if [ ! -e "$S2" ]; then log "止まる: 段階② の重み $S2 がない"; exit 2; fi
        have "$OUT/$N3.pt" || run python train_llm.py --stage 3 --size "$size" --steps 7500 --batch 8 --lr 3e-4 --warmup 100 \
          --max_sent_frames 800 --encoder "$E" --init "$S2" --lead ctx --name "$N3" --out_dir "$OUT" ;;
      decode)
        log "==== [$size] 本物の文章モード 40 文 ===="
        have "results/${N3}_decode.json" || run python eval_decode.py --ckpt "$OUT/$N3.pt" --n_test 20 ;;
      synth)
        log "==== [$size] 合成の文 ===="
        have "$OUT/os1_eval_$TAG.json" || run python eval_onestroke.py run --ckpt "$OUT/$N3.pt" --tag "$TAG" --plan "$PLAN" \
          --also_alpha 0.5 --out_dir "$OUT" ;;
      *) log "知らない段: $st"; exit 2 ;;
    esac
  done
done

if [ "$PILOT" = 1 ]; then
  models=""
  for size in $SIZES; do
    j="$OUT/os1_eval_lead_${size}_ctx.json"
    if [ -e "$j" ]; then models="${models:+$models,}${size}_ctx=$j"; fi
  done
  log "==== 本物の一筆（P01 の 2 組 × 12 文）：$models ===="
  if [ -z "$models" ]; then log "止まる: 合成の文の評価の結果がない"; exit 2; fi
  run python eval_pilot.py "$SESS1" "$SESS2" --tag "P01ab_lead_ctx" --models "$models" --synth_ref none --out_dir "$OUT"
fi
log "すべて終了"
