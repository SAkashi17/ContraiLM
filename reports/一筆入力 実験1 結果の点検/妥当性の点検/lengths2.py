import os
import json
from pathlib import Path
R = Path(os.path.expanduser("~") + "/Downloads/人工知能演習/nazori/llm/results/onestroke")
def load(n):
    return [json.loads(l) for l in (R / f"os1_llm_{n}_s1_lengths.jsonl").read_text().splitlines() if l.strip()]
L = {n: load(n) for n in ["Bllm", "ctrl", "Bboth", "ctlnew"]}
keys = ["i", "n_sent", "n_strokes", "max_stroke", "max_sent", "T", "max_ctx", "emitted", "skipped"]
for a, b in [("Bllm", "Bboth"), ("ctrl", "ctlnew")]:
    diff = [ra["i"] for ra, rb in zip(L[a], L[b]) if any(ra[k] != rb[k] for k in keys)]
    print(a, "vs", b, ": rows differing in data fields:", len(diff), diff[:10])
# B vs ctrl: same batches for pure word batches? compare first rows
for i in range(12):
    ra, rb = L["Bllm"][i], L["ctrl"][i]
    print(i + 1, {k: ra[k] for k in ["n_strokes", "max_stroke", "max_sent", "T", "max_ctx"]}, "|", {k: rb[k] for k in ["n_strokes", "max_stroke", "max_sent", "T", "max_ctx"]})
# how many batches at/near cap
for n in L:
    rows = L[n]
    print(n, "batches with T==1024:", sum(r["T"] == 1024 for r in rows), " max_stroke>768:", sum(r["max_stroke"] > 768 for r in rows), " max_sent>768:", sum(r["max_sent"] > 768 for r in rows))
# total ctx tokens proxy
