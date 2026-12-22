"""合成データの保存済みの正解数を比べる。python3 hits.py 初期の端末版 現行キーボード版"""
import sys
from math import comb
from pathlib import Path

from model_names import label, model_id

WORK = Path(__file__).resolve().parent / "work"
GROUPS = {"conv": "会話の文", "chunk": "文節", "phr": "決まり文句", "word": "単語", "syn400": "合成400"}


def read_hits(model):
    hits = {}
    for group in GROUPS:
        path = WORK / f"hit_{model}_{group}.txt"
        if not path.is_file():
            sys.exit(f"{label(model)} の保存結果がありません（{path.name}）")
        hits[group] = path.read_text().strip()
        if not hits[group] or set(hits[group]) - {"0", "1"}:
            sys.exit(f"正誤データを確認してください（{path.name}）")
    return hits


def paired_result(current, baseline):
    if len(current) != len(baseline):
        sys.exit("比較する 2 組の件数が一致しません。")
    gains = sum(x > y for x, y in zip(current, baseline))
    losses = sum(x < y for x, y in zip(current, baseline))
    n = gains + losses
    p = min(1, 2 * sum(comb(n, k) for k in range(min(gains, losses) + 1)) / 2**n)
    return f"+{gains}／−{losses} p={p:.2g}"


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit("使い方  python3 hits.py 基準のモデル 比べるモデル …")
    base = model_id(sys.argv[1])
    baseline = read_hits(base)
    for model in map(model_id, sys.argv[2:]):
        current = read_hits(model)
        details = [f"{name} {paired_result(current[k], baseline[k])}" for k, name in GROUPS.items()]
        total = paired_result("".join(current.values()), "".join(baseline.values()))
        print(label(model), "対", label(base), "｜全部", total, "｜", "、".join(details))
