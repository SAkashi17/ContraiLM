#!/bin/bash
# Mac → VM：コードと、学習・評価に必要な小さなデータを送る（Mac で実行。VM が起動していること）。
#   bash vm_sync.sh          送るもの：コード、合成用の文（約60MB）、読み取り部（各 9MB）、語彙、収集した実データ（traces）
# 英語の実データ（FUTO、数 GB）は、読み取り部の学習にしか使わないので送らない。
set -eu
cd "$(dirname "$0")/.."                      # nazori/
HOST=${HOST:-aiexp}
rsync -avzR --exclude '__pycache__' --exclude '.DS_Store' \
  common decoder/*.py webapp/*.py webapp/sentences.json webapp/data/traces rq1/results/vocab \
  llm/*.py llm/*.sh llm/requirements-vm.txt \
  llm/data/sentences_train.jsonl llm/data/sentences_test.jsonl llm/data/words.jsonl \
  llm/results/enc*.pt llm/results/*_real.json \
  "$HOST:nazori/"
echo "送りました。VM で:  cd ~/nazori/llm && bash vm_setup.sh"
