#!/bin/bash
# VM（T4）で、なぞり→文モデルを学習して評価する。tmux の中で実行する（SSH が切れても続く）。
#   tmux new -s nazori
#   bash run_vm.sh 2>&1 | tee -a results/vm.out          （Ctrl-b d で離れる。戻るときは tmux attach -t nazori）
#   SIZES="small medium"  … 学習する LLM の大きさ（既定は small と medium。同じ読み取り部・同じ手順で比べる）
#   ENC=enc_en_mix_rw     … 読み取り部（既定は、P01 の単語モードで追加学習したもの。文章モードの 40 文は測るために残してある）
#   BENCH_ONLY=1          … 速さとメモリを測るだけで終わる（最初はこれで 10 分ほど確かめる）
# 初回は、LLM の重みを Hugging Face からダウンロードする（zenz-v2.5-small 約 0.2GB、medium 約 0.6GB）。
# 終わったら Mac で vm_fetch.sh を実行して結果を回収し、Azure Portal で VM を「停止済み（割り当て解除）」にする。
set -u
cd "$(dirname "$0")"
source ~/venvs/nazori/bin/activate
SIZES=${SIZES:-"small medium"}
ENC=${ENC:-enc_en_mix_rw}
W=$(( $(nproc) > 2 ? $(nproc) - 1 : 1 ))
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

log "速さとメモリを測る"
python bench_vm.py --sizes "${SIZES// /,}" --encoder results/$ENC.pt
[ -n "${BENCH_ONLY:-}" ] && { log "測るだけで終了"; exit 0; }

for size in $SIZES; do
  t=${size}_${ENC#enc_}
  e="$PWD/results/$ENC.pt"
  log "[$t] 段階② つなぎ部だけ"
  python train_llm.py --stage 2 --size $size --steps 1500 --workers $W --encoder "$e" --name llm_s2_$t
  log "[$t] 段階③ つなぎ部＋LoRA"
  python train_llm.py --stage 3 --size $size --steps 4000 --workers $W --encoder "$e" --init results/llm_s2_$t.pt --name llm_s3_$t
  log "[$t] 段階③の続き：長い文も含めて学習"
  python train_llm.py --stage 3 --size $size --steps 2500 --batch 8 --lr 2e-4 --warmup 50 --max_sent_frames 800 --workers $W \
    --encoder "$e" --init results/llm_s3_$t.pt --name llm_s3_${t}_long
  log "[$t] 評価（文章モード、合成の文）"
  # 読み取り部が P01 の単語モードで追加学習したもの（*_rw）のとき、単語モードの値は学習に使ったデータでの値なので使えない
  python eval_llm.py --ckpt results/llm_s3_${t}_long.pt
  log "[$t] 復号の比較（候補を 3 つ、CTC の併用）"
  python eval_decode.py --ckpt results/llm_s3_${t}_long.pt
  log "[$t] 終了"
done
log "すべて終了。Mac で bash vm_fetch.sh を実行し、VM を「停止済み（割り当て解除）」にしてください"
