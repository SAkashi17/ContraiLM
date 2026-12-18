#!/bin/bash
# Mac → VM：言語モデルの大きさの比較（run_vm_size.sh）に要るものを送る（Mac で実行。VM を起動してから）。2026-12-14
#   bash vm_sync_os.sh                 # VM（ssh aiexp）に送る
#   DEST=<フォルダ> bash vm_sync_os.sh  # VM の代わりに、この Mac の中のフォルダに写す（動作の確認用）
#
# 送るもの（合わせて約 250MB）：
#   プログラム（common・decoder・webapp の .py、llm の .py と .sh）、学習・評価の文（llm/data の 3 つ）、語彙（rq1/results/vocab）、
#   読み取り部（enc_en_mix_rw・os1_enc_rw）、評価の決めごと（results/onestroke/os1_plan.json）、
#   本物のなぞり：文章モード・単語モード（webapp/data/traces）と、一筆の試し（webapp/data_pilot の nazori-pilot-*.json と、その画面 webapp/pilot）。
#   zenz-v2.5-small の重み（この Mac の Hugging Face のキャッシュから写す。VM でダウンロードし直さない）。
#   （2026-12-15 追加）Mac で学習した段階② の重み（results/projfix/llm_s2_*_os1encrw_lead*_mac.pt、各 数 MB）。run_vm_size.sh の S2FROM=mac で使う。
#   （2026-12-15 追加）読みを直した学習の文（llm/data/sentences_train_r2.jsonl・words_r2.jsonl。run_merge.sh の --corpus r2 で使う。約 60MB、圧縮して送る）。
#   一筆の収集の記録（webapp/data_onestroke）は送らない。
# 送らないもの：英語の実データ（FUTO、約 0.9GB。読み取り部の学習にしか使わない）、学習の結果、受け取りの記録（received.jsonl）。
# 本物のなぞりは P01（本人）のデータだけ。ほかの人のデータを足したときは、送ってよいかを同意の範囲で確かめてから送る。
set -eu
cd "$(dirname "$0")/.."                      # nazori/
HOST=${HOST:-aiexp}
DEST=${DEST:-}
if [ -n "$DEST" ]; then
  mkdir -p "$DEST/nazori" "$DEST/.cache/huggingface/hub"
  TARGET="$DEST/nazori/"; HF_TARGET="$DEST/.cache/huggingface/hub/"
else
  TARGET="$HOST:nazori/"; HF_TARGET="$HOST:.cache/huggingface/hub/"
  ssh "$HOST" 'mkdir -p ~/nazori ~/.cache/huggingface/hub'
fi
others=$(ls webapp/data/traces/*.jsonl | grep -v '/P01\.jsonl$' || true)
if [ -n "$others" ]; then
  echo "止まる: webapp/data/traces に P01 以外の記録がある（$others）。送ってよいかを確かめてから、このスクリプトを直して送る" >&2
  exit 2
fi
S2MAC=(llm/results/projfix/llm_s2_*_os1encrw_lead*_mac.pt)   # 2026-12-15 追加（ないときは送らない）
[ -e "${S2MAC[0]}" ] || S2MAC=()
for f in llm/data/sentences_train_r2.jsonl llm/data/words_r2.jsonl llm/data/stitch_units.npz llm/results/st_enc_stitcho_rw.pt; do   # 後ろの 2 つは run_stitch_lm.sh 用（約 200MB）
  [ -e "$f" ] && S2MAC+=("$f"); done
rsync -avzR --exclude '__pycache__' --exclude '.DS_Store' ${S2MAC[@]+"${S2MAC[@]}"} \
  common/*.py decoder/*.py webapp/*.py webapp/sentences.json webapp/sentences_eval2.json webapp/sentences_pool.json \
  webapp/data/traces webapp/data/sessions.jsonl webapp/data_pilot/nazori-pilot-*.json webapp/pilot \
  rq1/results/vocab \
  llm/*.py llm/*.sh llm/requirements-vm.txt \
  llm/data/sentences_train.jsonl llm/data/sentences_test.jsonl llm/data/words.jsonl \
  llm/results/enc_en_mix_rw.pt llm/results/os1_enc_rw.pt llm/results/onestroke/os1_plan.json \
  "$TARGET"
# -L：キャッシュの中のリンク（重みの実体は別の場所にある）をたどって、中身を写す
rsync -avzL ~/.cache/huggingface/hub/models--Miwa-Keita--zenz-v2.5-small "$HF_TARGET"
echo "送りました。VM で:  cd ~/nazori/llm && bash vm_setup.sh（最初の 1 回だけ）→ tmux new -s nazori → BENCH_ONLY=1 bash run_vm_size.sh"
