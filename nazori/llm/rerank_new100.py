"""S の候補を、大きい LLM（llm-jp-3-150m、u=1.0）で選び直す。決め方は results/new100/選び直し_決め方.md。2026-12-16
  python rerank_new100.py    → results/new100/選び直し.{json,md}"""
import json, os, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
HERE = Path(__file__).resolve().parent; CMP = HERE.parents[1] / "nazori-ios" / "compare"; OUT = HERE / "results" / "new100"
sys.path[:0] = [str(HERE), str(HERE.parent / "common"), str(HERE.parent / "webapp"), str(CMP)]
import torch
import data, new_run, score
from eval_biglm import BigLM
US = (0.0, 0.25, 0.5, 1.0, 2.0); MAIN = 1.0
lm = BigLM("llm-jp/llm-jp-3-150m", "mps" if torch.backends.mps.is_available() else "cpu"); res = {}; out = []
for name, items, f in (("前の 80 文", data.load(("m2", "c1", "s40")), "cands80.jsonl"), ("新しい 100 文", new_run.load(), "cands100.jsonl")):
    I = {i["id"]: i for i in items}; C = [json.loads(l) for l in (HERE / "results/dwell_direct" / f).open(encoding="utf-8")]; sf = sorted({c["surface"] for r in C for c in r["cands"]}); big = dict(zip(sf, lm.score(sf, batch=16)))
    R = {u: [] for u in US}
    for r in C:
        best: dict = {}
        for c in r["cands"]:
            k = score.kata(c["reading"])
            if k not in best or c["total"] > best[k]["total"]: best[k] = c
        for u in US: R[u].append(max(best.items(), key=lambda kc: kc[1]["total"] + u * float(big[kc[1]["surface"]])))
    g = [score.kata(I[r["id"]]["reading"]) for r in C]; gs = [score.norm(I[r["id"]]["surface"]) for r in C]; st = [r["set"] for r in C]; n = sum(map(len, g)); b = [x[0] == y for x, y in zip(R[0.0], g)]
    for u in US:
        a = [x[0] == y for x, y in zip(R[u], g)]; p = sum(x and not y for x, y in zip(a, b)); m = sum(y and not x for x, y in zip(a, b))
        out.append(f"{name} u={u:g}{'（決めた値）' if u == MAIN else ''}：読み {sum(a)}/{len(a)}（{'、'.join(f'{s} {sum(x for x, t in zip(a, st) if t == s)}/{st.count(s)}' for s in dict.fromkeys(st))}）、+{p}／−{m}、p={score.mcnemar(p, m):.4f}、文字の誤り {sum(score.edit(x[0], y) for x, y in zip(R[u], g)) / n:.1%}、文（表記をそろえて）{sum(score.norm(x[1]['surface']) == y for x, y in zip(R[u], gs))}")
    if "100" in name:
        ios = score.load(CMP / "results/new_ios.jsonl"); i = [score.kata(ios[r["id"]]["text"]) == y for r, y in zip(C, g)]; a = [x[0] == y for x, y in zip(R[MAIN], g)]
        for s in ("全部", "cor", "day"):
            K = [k for k in range(len(a)) if s in ("全部", st[k])]; p = sum(a[k] and not i[k] for k in K); m = sum(i[k] and not a[k] for k in K); out.append(f"選び直した S 対 iOS（{s}、{len(K)} 文）：{sum(a[k] for k in K)} 対 {sum(i[k] for k in K)}、+{p}／−{m}、p={score.mcnemar(p, m):.4f}")
    res[name] = [{"id": r["id"], "set": r["set"], "gold": y, "gold_s": I[r["id"]]["surface"], "before": R[0.0][k][1]["surface"], "after": R[MAIN][k][1]["surface"], "after_r": R[MAIN][k][0]} for k, (r, y) in enumerate(zip(C, g))]
print("\n".join(out)); (OUT / "選び直し.json").write_text(json.dumps({"summary": out, "rows": res}, ensure_ascii=False, indent=1), encoding="utf-8")
ch = [r for r in res["新しい 100 文"] if r["before"] != r["after"]]
(OUT / "選び直し.md").write_text("# S の候補を大きい LLM で選び直す\n\n" + "\n".join("- " + o for o in out) + "\n\n## 選び直しで変わった文（新しい 100 文）\n\n| 正解 | 前 | 後 | 読みが合ったか |\n|---|---|---|---|\n" + "\n".join(f"| {r['gold_s']} | {r['before']} | {r['after']} | {'○' if r['after_r'] == r['gold'] else '×'} |" for r in ch) + "\n", encoding="utf-8")
