import os
import json, math, collections
from pathlib import Path
SRC = Path(os.path.expanduser("~") + "/Downloads/人工知能演習/nazori/llm/results/onestroke")
ROLE_FILES = [("A", "os1_eval_A.json"), ("B0", "os1_eval_B0.json"), ("Bllm", "os1_eval_Bllm_s1.json"), ("ctrl", "os1_eval_ctrl_s1.json"), ("Bboth", "os1_eval_Bboth_s1.json"), ("ctlnew", "os1_eval_ctlnew_s1.json")]
runs = {r: json.loads((SRC / f).read_text()) for r, f in ROLE_FILES}
Z = 1.959963984540054
# Wilson の区間（summary の read_ci）
bad = n = 0
for role, res in runs.items():
    for s, conds in res["summary"].items():
        for cond, agg in conds.items():
            c = agg["all"]; k, N = c["read_k"], c["n"]; p = k / N
            den = 1 + Z * Z / N; mid = (p + Z * Z / (2 * N)) / den; h = Z * math.sqrt(p * (1 - p) / N + Z * Z / (4 * N * N)) / den
            n += 1
            if abs(c["read_ci"][0] - max(0, mid - h)) > 1e-12 or abs(c["read_ci"][1] - min(1, mid + h)) > 1e-12:
                bad += 1
print("Wilson の区間: 比べた数", n, "合わない数", bad)
# lift1 と lift1r で指紋が同じ文
for role, res in runs.items():
    l1 = {r["idx"]: r for r in res["rows"] if r["set"] == "m1" and r["cond"] == "lift1" and r["alpha_kind"] == "main"}
    lr = {r["idx"]: r for r in res["rows"] if r["set"] == "m1" and r["cond"] == "lift1r" and r["alpha_kind"] == "main"}
    same = [i for i in l1 if l1[i]["fp"] == lr[i]["fp"]]
    print(role, "lift1 と lift1r の指紋が同じ文:", same, " そのうち 1 位の読みが違う文:", [i for i in same if l1[i]["pred_r"] != lr[i]["pred_r"]])
# 2×2 の形（m1・m2 の one、モデル用の α）
def k(role, s, cond):
    return sum(r["read"] for r in runs[role]["rows"] if r["set"] == s and r["cond"] == cond and r["alpha_kind"] == "main")
for s in ("m1", "m2"):
    print(s, "one:", {r: k(r, s, "one") for r in runs}, " chunk:", {r: k(r, s, "chunk") for r in runs})
# also の行で one の α=0.5（m1）の 2×2
def k5(role, cond):
    rows = [r for r in runs[role]["rows"] if r["set"] == "m1" and r["cond"] == cond and float(r["alpha"]) == 0.5]
    return sum(r["read"] for r in rows), len(rows)
print("m1 α=0.5:", {(r, c): k5(r, c) for r in runs for c in ("chunk", "one", "lift1", "lift2")})
