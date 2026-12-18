#!/bin/bash
# 合成の 1,304 個で、iPhone と同じ設定のモデルを比べる。 bash sel.sh 名前 …   → work/sel_結果.tsv（同じ名前があれば飛ばす）
cd "$(dirname "$0")"; export GPU=16; touch work/sel_結果.tsv
for m in "$@"; do for s in conv chunk phr word syn400; do grep -q "^$m	$s	" work/sel_結果.tsv || { n=$(OUT=work/hit_${m}_$s.txt nice -n 5 ./work/tune work/models/${m%%+*} model work/sel_$s.json ${B:-12} gpu | grep -oE "読み＋文の点 [0-9]+" | grep -oE "[0-9]+"); printf "%s\t%s\t%s\n" $m $s "$n" >> work/sel_結果.tsv; }; done; done
python3 - <<'P'
import collections
R=collections.defaultdict(dict)
for l in open("work/sel_結果.tsv",encoding="utf-8"): m,s,n=l.rstrip("\n").split("\t"); R[m][s]=int(n)
print("モデル\t会話の文\t文節\t決まり文句\t単語\t合成400\t合計")
for m,d in R.items(): print(m,*[d.get(s,"-") for s in ("conv","chunk","phr","word","syn400")],sum(d.values()),sep="\t")
P
