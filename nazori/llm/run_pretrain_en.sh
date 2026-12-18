#!/usr/bin/env bash
# 読み取り部を英語の実データ（FUTO Swipe）で事前学習し、日本語の合成で追加学習して、P01 で比べる。
#   nohup bash run_pretrain_en.sh > results/pretrain_en.out 2>&1 &
# 比べるもの（どれも同じ大きさの読み取り部、P01 は評価だけに使う）:
#   encoder     : 日本語の合成だけ（1万ステップ, これまでの基準）
#   enc_en      : 英語の実データだけ（1.6万ステップ）
#   enc_en_mix  : enc_en から、英語の実データと日本語の合成を半々で（8千ステップ）
#   enc_en_ft   : enc_en から、日本語の合成だけで（8千ステップ）
set -u
cd "$(dirname "$0")"
source ~/venvs/nazori/bin/activate
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
log() { echo "[$(date '+%H:%M:%S')] $*"; }

log "英語の実データで事前学習"
python train_encoder.py --data futo --steps 16000 --name enc_en
python eval_encoder.py --ckpt results/enc_en.pt

log "英語の実データ＋日本語の合成（半々）で追加学習"
python train_encoder.py --data mix --p_futo 0.5 --init results/enc_en.pt --steps 8000 --lr 5e-4 --name enc_en_mix
python eval_encoder.py --ckpt results/enc_en_mix.pt

log "日本語の合成だけで追加学習"
python train_encoder.py --data synth --init results/enc_en.pt --steps 8000 --lr 5e-4 --name enc_en_ft
python eval_encoder.py --ckpt results/enc_en_ft.pt

log "すべて終了"
