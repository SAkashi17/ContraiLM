#!/usr/bin/env bash
# 事前検証の続き：段階③（zenz-small）の評価が出たら、xsmall より先に混合型（CTC の推定結果のローマ字も入れる。比較の B6）を試す。
# 段階②の出力が「入力を無視したもっともらしい文」になったため（2026-12-11）。
set -u
cd "$(dirname "$0")"
source ~/venvs/nazori/bin/activate
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
log() { echo "[$(date '+%H:%M:%S')] $*"; }

until [ -f results/llm_s3_small_eval.json ]; do sleep 30; done
pkill -f "^bash run_precheck.sh"; sleep 2; pkill -f "train_llm.py --stage 2 --size xsmall"; sleep 5
log "段階③の評価が出たので、xsmall の前に混合型を学習する"
python report_precheck.py > /dev/null

log "段階③ 混合型 zenz-v2.5-small（つなぎ部＋LoRA、CTC のローマ字も入力）"
python train_llm.py --stage 3 --size small --steps 4000 --init results/llm_s2_small.pt --hybrid
log "混合型の評価（P01 と合成）"
python eval_llm.py --ckpt results/llm_s3_small_hybrid.pt
python report_precheck.py > /dev/null

log "大きさの比較：zenz-v2.5-xsmall"
python train_llm.py --stage 2 --size xsmall --steps 1500
python train_llm.py --stage 3 --size xsmall --steps 4000 --init results/llm_s2_xsmall.pt
python eval_llm.py --ckpt results/llm_s3_xsmall.pt
python report_precheck.py > /dev/null
log "すべて終了"
