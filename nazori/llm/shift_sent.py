"""線を左に 0.1 キーずらして S に読ませる（shift_check.py が前の線で選んだ量）。1 番目と、大きい LLM の選び直し（u=1）。2026-12-16
  → results/new100/ずらし.{txt}。前の 80 文と新しい 100 文を 1 回ずつ。"""
import json, sys
import numpy as np
sys.dont_write_bytecode = True
import dwell_rescore as d
import data, score
from eval_biglm import BigLM
OUT = d.HERE / "results" / "new100"; f0 = data.for_ours; out = []
data.for_ours = lambda it: [np.asarray(s, float) + np.array([-0.1, 0., 0.]) for s in f0(it)]
lm = None
for name, items, old in (("前の 80 文", d.items80(), "cands80.jsonl"), ("新しい 100 文", d.items100(), "cands100.jsonl")):
    p = OUT / f"S_ずらし_{old}"; d.decode_to(items, p); p.with_suffix(".npz").unlink(missing_ok=True); I = {i["id"]: i for i in items}; lm = lm or BigLM("llm-jp/llm-jp-3-150m", "mps")
    A, B = ([json.loads(l) for l in q.open(encoding="utf-8")] for q in (d.OUT / old, p)); sf = sorted({c["surface"] for r in A + B for c in r["cands"]}); big = dict(zip(sf, lm.score(sf, batch=16))); G = [score.kata(I[r["id"]]["reading"]) for r in A]; n = sum(map(len, G))
    for u in (0., 1.):
        x, y = ([score.kata(max(r["cands"], key=lambda c: c["total"] + u * big[c["surface"]])["reading"]) for r in C] for C in (A, B)); a, b = ([p == g for p, g in zip(z, G)] for z in (x, y)); pl = sum(q and not p for p, q in zip(a, b)); mi = sum(p and not q for p, q in zip(a, b))
        out.append(f"{name}、u={u:g}：読み {sum(a)} → {sum(b)}（+{pl}／−{mi}、p={score.mcnemar(pl, mi):.3f}）、文字の誤り {sum(map(score.edit, x, G)) / n:.1%} → {sum(map(score.edit, y, G)) / n:.1%}")
print("\n".join(out)); (OUT / "ずらし.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
