"""今の iPhone の版の候補を、llm-jp-3-150m で選び直す（決め方は results/rerank/決め方.md）。2026-12-18
  python rerank_eval.py      u は合成（shortdev・phr・golden_synth）で決め、本物（180 文・短い線 250 本）は最後に 1 回"""
import json, sys
from math import comb
from pathlib import Path
import numpy as np, torch
sys.dont_write_bytecode = True
from eval_biglm import BigLM
W = Path(__file__).resolve().parents[2] / "nazori-ios/onphone/work"; U = (0, .1, .25, .5, 1.0)
kata = lambda s: "".join(chr(ord(c) + 96) if "ぁ" <= c <= "ゖ" else c for c in s)
def load(f):
    g = {x["id"]: kata(x["reading"]) for x in json.load(open(W / f"{f}.json"))}; return [(g[x["id"]], x["cands"], x["points"]) for x in json.load(open(W / f"cur_{f}.json"))]
S = {f: load(f) for f in ("shortdev", "phr", "golden_synth", "golden_real", "short_all")}
lm = BigLM("llm-jp/llm-jp-3-150m", "mps" if torch.backends.mps.is_available() else "cpu"); T = sorted({c[1] for v in S.values() for _, C, _ in v for c in C if c[1]}); B = dict(zip(T, lm.score(T, batch=32)))
ok = lambda v, u: [bool(C) and C[int(np.argmax([a + u * B.get(c[1], -1e3) for a, c in zip(p, C)]))][0] == g for g, C, p in v]
def mc(a, b): p, m = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b)); n = p + m; return f"+{p}／−{m} p={min(1, 2 * sum(comb(n, k) for k in range(min(p, m) + 1)) / 2 ** n) if n else 1:.3g}"
syn = {u: sum(sum(ok(S[f], u)) for f in ("shortdev", "phr", "golden_synth")) for u in U}
print("合成（shortdev＋phr＋golden_synth）", {u: (n, [sum(ok(S[f], u)) for f in ("shortdev", "phr", "golden_synth")]) for u, n in syn.items()})
best = min(U, key=lambda u: (-syn[u], u)); print("→ u =", best)
if best == 0: print("u＝0：選び直しは効かない。ここで止める"); sys.exit()
a = ok(S["golden_real"], best) + ok(S["short_all"], best); b = ok(S["golden_real"], 0) + ok(S["short_all"], 0)
print(f"本物 180 文：{sum(ok(S['golden_real'], 0))} → {sum(ok(S['golden_real'], best))}（{mc(ok(S['golden_real'], best), ok(S['golden_real'], 0))}）")
print(f"短い線 250 本：{sum(ok(S['short_all'], 0))} → {sum(ok(S['short_all'], best))}（{mc(ok(S['short_all'], best), ok(S['short_all'], 0))}）")
print(f"合わせた 430 本：{sum(b)} → {sum(a)}（{mc(a, b)}）")
