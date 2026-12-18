#!/bin/bash
# Mac → VM：run_distill.sh に要るものを送る（Mac で実行）。本物のなぞり（P01 の線）は送らない。2026-12-16
set -eu
cd "$(dirname "$0")/.."
HOST=${HOST:-aiexp}; DEST=${DEST:-}                # DEST=<フォルダ> なら、VM の代わりに、この Mac の中に写す（動作の確認用。言語モデルは写さない）
if [ -n "$DEST" ]; then mkdir -p "$DEST/nazori"; T="$DEST/nazori/"; else ssh "$HOST" 'mkdir -p ~/nazori ~/.cache/huggingface/hub'; T="$HOST:nazori/"; fi
rsync -avzR --exclude '__pycache__' --exclude '.DS_Store' common/*.py decoder/*.py webapp/*.py llm/*.py llm/*.sh llm/requirements-vm.txt \
  rq1/results/vocab llm/data/sentences_train_r2.jsonl llm/data/words_r2.jsonl llm/data/sentences_test.jsonl llm/data/words.jsonl llm/data/stitch_units.npz \
  llm/results/st_enc_stitcho_rw.pt llm/results/stitch_lm/llm_s3_small_merge_encC_stitcho.pt llm/results/distill "$T"
[ -z "$DEST" ] || exit 0
for m in models--Miwa-Keita--zenz-v2.5-small models--llm-jp--llm-jp-3-150m; do rsync -avzL ~/.cache/huggingface/hub/$m "$HOST:.cache/huggingface/hub/"; done
