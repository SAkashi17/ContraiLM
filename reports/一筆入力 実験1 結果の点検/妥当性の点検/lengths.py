import os
import json, statistics as st
from pathlib import Path
R = Path(os.path.expanduser("~") + "/Downloads/人工知能演習/nazori/llm/results/onestroke")
names = ["Bllm", "ctrl", "Bboth", "ctlnew"]
for n in names:
    rows = [json.loads(l) for l in (R / f"os1_llm_{n}_s1_lengths.jsonl").read_text().splitlines() if l.strip()]
    print(f"== {n}: {len(rows)} rows; keys {sorted(rows[0].keys())}")
    ns = [r["n_sent"] for r in rows]
    print("  n_sent: min", min(ns), "max", max(ns), "sum", sum(ns))
    nst = [r["n_strokes"] for r in rows]
    print("  n_strokes: mean %.2f min %d max %d sum %d" % (st.mean(nst), min(nst), max(nst), sum(nst)))
    for k in ("max_stroke", "max_sent", "T", "max_ctx"):
        v = [r[k] for r in rows]
        print(f"  {k}: mean {st.mean(v):.1f} median {st.median(v)} min {min(v)} max {max(v)}")
    # padded frames per batch = n_strokes * T
    pf = [r["n_strokes"] * r["T"] for r in rows]
    print("  n_strokes*T (padded frames/batch): mean %.0f, sum %d" % (st.mean(pf), sum(pf)))
    sp = [r["since_prev_s"] for r in rows if r["since_prev_s"] is not None]
    w = [r["wait_s"] for r in rows]
    print("  since_prev_s: mean %.3f median %.3f max %.2f; >5s: %d; >30s: %d" % (st.mean(sp), st.median(sp), max(sp), sum(x > 5 for x in sp), sum(x > 30 for x in sp)))
    big = [(r["i"], r["since_prev_s"]) for r in rows if r["since_prev_s"] and r["since_prev_s"] > 5]
    print("   big gaps (i, s):", big[:40])
    print("  wait_s: mean %.4f max %.2f; >1s: %d" % (st.mean(w), max(w), sum(x > 1 for x in w)))
    print("  t last:", rows[-1]["t"], " i last:", rows[-1]["i"], " i contiguous:", [r["i"] for r in rows] == list(range(1, len(rows) + 1)))
    ts = [r["t"] for r in rows]
    d = [b - a for a, b in zip(ts, ts[1:])]
    print("  dt between batches: max %.2f at i=%d" % (max(d), d.index(max(d)) + 2))
    print("  last emitted:", rows[-1]["emitted"], "skipped:", rows[-1]["skipped"])
    mm = [r["mps_mem"] for r in rows if r["mps_mem"]]
    print("  mps_mem GB: max %.2f" % (max(mm) / 2**30))
