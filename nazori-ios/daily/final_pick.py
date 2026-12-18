"""Tatoeba から学習に足す文を決める → day_add.jsonl。名前・彼／彼女・乱暴な言葉の文と、新しい 100 文によく似た文（文字 3 つの並びの重なり 0.45 以上）を除く。"""
import json, sys
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); from mixgap import BAD, J
G = lambda s: {s[i:i + 3] for i in range(len(s) - 2)}
E = [G(s["surface"]) for s in json.load(open(H.parents[1] / "nazori-ios/compare/new_sentences.json", encoding="utf-8"))["trials"]]
out, near = [], []
for s in J(H / "tatoeba.jsonl"):
    if BAD.search(s["surface"]): continue
    g = G(s["surface"])
    if any(len(g & e) / len(g | e) >= .45 for e in E): near.append(s["surface"]); continue
    out.append(s)
(H / "day_add.jsonl").write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in out), encoding="utf-8"); print("使う文", len(out), "似ていて除いた文", len(near), near[:40])
