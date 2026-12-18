#!/bin/bash
# 少量の日本語の実データ（P01）で読み取り部を追加学習する。文節で学習 → 単語で測る、と、その逆。
#   nohup bash run_finetune_real.sh > results/finetune_real.out 2>&1 &   （約1時間半）
cd "$(dirname "$0")"
source ~/venvs/nazori/bin/activate
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
log() { echo "[$(date +%H:%M:%S)] $*"; }
for pair in ${VARIANTS:-enc_en_mix:mix enc_en_ft:synth encoder:synth}; do
  e=${pair%%:*}; r=${pair##*:}
  log "[$e] 文節で学習 → 単語モードで測る"
  python finetune_real.py --init results/$e.pt --replay $r --train chunks --name ${e}_rc
  python eval_encoder.py --ckpt results/${e}_rc.pt
  log "[$e] 単語モードで学習 → 文節で測る"
  python finetune_real.py --init results/$e.pt --replay $r --train words --name ${e}_rw
done
# 単語モードで追加学習した読み取り部を、学習済みのなぞり→文モデルに差し込んで、文章モードの 40 文を測る
log "なぞり→文モデルに差し込む（つなぎ部と LoRA は学習し直さない）"
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
python eval_llm.py --ckpt results/llm_s3_small_long.pt --only_sentences --encoder results/encoder_rw.pt
python eval_llm.py --ckpt results/llm_s3_small_enmix_long.pt --only_sentences --encoder results/enc_en_mix_rw.pt
python eval_llm.py --ckpt results/llm_s3_small_enft_long.pt --only_sentences --encoder results/enc_en_ft_rw.pt
log "すべて終了"
