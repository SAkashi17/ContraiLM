#!/bin/bash
# 幅と辞書の効かせ方を測る（設定の決め方.md、2026-12-18）
cd "$(dirname "$0")"; export GPU=16
for b in 16 24 32; do B=$b bash sel.sh Mall+b$b > /dev/null; done; bash sel.sh | cat
for m in Mall C1w; do for w in 1 0.5; do for c in 0 1 2 3 4; do for s in shortdev phr; do n=$(COST=$c BONUS=$w nice -n 5 ./work/check work/models/$m model work/$s.json | grep -oE "読み＋文の点 [0-9]+" | grep -oE "[0-9]+"); printf "%s\t引く点 %s\t倍率 %s\t%s\t%s\n" $m $c $w $s "$n"; done; done; done; done
