#!/usr/bin/env bash
# 事前検証の続き（2026-12-11 早朝）：評価用の文の 64% が学習時の長さの上限（440 フレーム）を超えており、
# 範囲外では読みの一致が 23%（範囲内は 43%）、15.6% で同じ文字のくり返しが止まらなかった。
# そこで段階③のモデルから、800 フレームまでの文を含めて追加で学習する。そのあと xsmall の比較。
set -u
cd "$(dirname "$0")"
source ~/venvs/nazori/bin/activate
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
log() { echo "[$(date '+%H:%M:%S')] $*"; }

log "段階③の続き：長い文も含めて学習（800 フレームまで、バッチ 8）"
python train_llm.py --stage 3 --size small --steps 2500 --batch 8 --lr 2e-4 --warmup 50 \
  --max_sent_frames 800 --init results/llm_s3_small.pt --name llm_s3_small_long
log "長い文も含めて学習したモデルの評価"
python eval_llm.py --ckpt results/llm_s3_small_long.pt
python report_precheck.py > /dev/null

log "大きさの比較：zenz-v2.5-xsmall"
python train_llm.py --stage 2 --size xsmall --steps 1500
python train_llm.py --stage 3 --size xsmall --steps 4000 --max_sent_frames 800 --batch 8 --init results/llm_s2_xsmall.pt
python eval_llm.py --ckpt results/llm_s3_xsmall.pt
python report_precheck.py > /dev/null
log "すべて終了"
