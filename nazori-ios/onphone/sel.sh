#!/bin/bash
# 合成 1,304 件で比較する。引数なしなら保存済みの表を表示する。
set -e -o pipefail
cd "$(dirname "$0")"
export GPU=16
for name in "$@"; do
    m=$(python3 model_names.py --id "$name")
    width=${B:-12}
    if [[ "$m" =~ \+b([0-9]+)$ ]]; then
        width=${BASH_REMATCH[1]}
        if [[ -n "${B:-}" && "$width" != "$B" ]]; then
            echo "モデル名にある探索幅 $width と B=$B が異なります。" >&2
            exit 1
        fi
    elif [[ "$width" != 12 ]]; then
        m="$m+b$width"
    fi
    for s in conv chunk phr word syn400; do
        if [[ -f work/sel_結果.tsv ]] && grep -q "^$m	$s	" work/sel_結果.tsv; then continue; fi
        n=$(OUT="work/hit_${m}_$s.txt" nice -n 5 ./work/tune "work/models/${m%%+*}" model "work/sel_$s.json" "$width" gpu |
            grep -oE "読み＋文の点 [0-9]+" | grep -oE "[0-9]+")
        printf "%s\t%s\t%s\n" "$m" "$s" "$n" >> work/sel_結果.tsv
    done
done
python3 - <<'P'
from collections import defaultdict
from pathlib import Path
from model_names import NAMES

table = Path("work/sel_結果.tsv")
if not table.is_file():
    print("保存済みの合成データの結果はありません。")
    raise SystemExit
results = defaultdict(dict)
for line in table.read_text(encoding="utf-8").splitlines():
    model, group, count = line.split("\t")
    results[model][group] = int(count)
print("モデルID\t会話の文\t文節\t決まり文句\t単語\t合成400\t合計\tモデル名\t探索幅")
for model, counts in results.items():
    base, _, width = model.partition("+b")
    cells = [counts.get(s, "-") for s in ("conv", "chunk", "phr", "word", "syn400")]
    print(model, *cells, sum(counts.values()), NAMES.get(base, base), width or 12, sep="\t")
P
