#!/usr/bin/env bash
# 学習の手順の無駄を直して、なぞり→文モデル（small、読み取り部 enc_en_mix_rw）を学習し直す。Mac で約2時間40分。
#   nohup bash run_retrain_fix.sh > results/retrain_fix.out 2>&1 &
# これまでの手順：段階③（4000 ステップ、長い文なし）→ 長い文あり（2500 ステップ）。
#   段階③は「開発用データの損失が最も低い時点」を保存するが、開発用データには長い文があり、段階③は長い文を学習しない。
#   そのため損失は 1500 ステップ以降に上がり、保存されるのは 1500 ステップ時点。残りの 2500 ステップが使われていなかった。
# 直した手順：段階③の最初から長い文も入れて、1 本で 7500 ステップ学習する（見せる文の数は、実質 約 1.6 倍）。
#   段階②（つなぎ部だけ）は前回の結果をそのまま使う。
set -u
cd "$(dirname "$0")"
source ~/venvs/nazori/bin/activate
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
log() { echo "[$(date '+%H:%M:%S')] $*"; }
while pgrep -f 'run_biglm.sh|eval_biglm.py' > /dev/null; do sleep 20; done      # 先に動いている評価が終わるのを待つ
ENC=${ENC:-enc_en_mix_rw}
t=small_${ENC#enc_}
e="$PWD/results/$ENC.pt"
log "[${t}_fix] 段階③：最初から長い文も含めて 7500 ステップ"
python train_llm.py --stage 3 --size small --steps 7500 --batch 8 --lr 3e-4 --warmup 100 --max_sent_frames 800 \
  --encoder "$e" --init results/llm_s2_$t.pt --name llm_s3_${t}_fix
log "[${t}_fix] 復号の比較（貪欲法／ビーム探索／ビーム探索＋CTC）"
python eval_decode.py --ckpt results/llm_s3_${t}_fix.pt
log "[${t}_fix] 評価（文章モード、合成の文）"
# 単語モードの値は、この読み取り部の学習に使ったデータでの値なので使えない
python eval_llm.py --ckpt results/llm_s3_${t}_fix.pt
log "[${t}_fix] 組み合わせ（カスケード型の候補を、このモデルで採点する）"
python eval_combine.py --ckpt results/llm_s3_${t}_fix.pt --cascade results/enc_en_mix_rw_cascade.json --e2e results/llm_s3_${t}_fix_decode.json
log "すべて終了"
