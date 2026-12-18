import json, sys, math
sys.path.insert(0, "/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/verify_run/audit")
from load import load_all, R
e = json.loads((R / "os1_enceval_m1.json").read_text())
print("enceval keys:", list(e.keys()))
print("plan sha:", e.get("plan", {}).get("sha256", "")[:12], "offplan:", e.get("offplan"), "settings:", json.dumps(e.get("settings"), ensure_ascii=False)[:300])
encs = e.get("encoders") or e.get("runs")
print(type(encs), (list(encs.keys()) if isinstance(encs, dict) else [list(x.keys()) for x in encs][:2]))
def get_rows(ent, s, c):
    rows = ent["rows"] if "rows" in ent else None
    return {r["idx"]: r for r in rows if r["set"] == s and r["cond"] == c}
ents = encs if isinstance(encs, list) else list(encs.values())
for ent in ents:
    print(" enc:", {k: (v if not isinstance(v, (list, dict)) else type(v).__name__) for k, v in ent.items()})
def sign(u, d):
    n = u + d
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(u, d) + 1)) / 2 ** n) if n else 1.0
old = [x for x in ents if "755275996f" in json.dumps(x.get("sha256", x.get("file", "")))][0]
new = [x for x in ents if "36ca89139b" in json.dumps(x.get("sha256", x.get("file", "")))][0]
for c in ("chunk", "one", "lift1", "lift2"):
    ro, rn = get_rows(old, "m1", c), get_rows(new, "m1", c)
    r0 = next(iter(ro.values()))
    if c == "chunk": print(" row keys:", list(r0.keys()), list(r0.get("enc", {}).keys()))
    eo = sum(r["enc"]["edit"] for r in ro.values()) / sum(r["enc"]["n_keys"] for r in ro.values())
    en = sum(r["enc"]["edit"] for r in rn.values()) / sum(r["enc"]["n_keys"] for r in rn.values())
    lo = sum(rn[i]["enc"]["edit"] / rn[i]["enc"]["n_keys"] < ro[i]["enc"]["edit"] / ro[i]["enc"]["n_keys"] for i in ro)
    hi = sum(rn[i]["enc"]["edit"] / rn[i]["enc"]["n_keys"] > ro[i]["enc"]["edit"] / ro[i]["enc"]["n_keys"] for i in ro)
    print(f"  m1 {c}: enc CER old {eo:.4f} -> new {en:.4f}; lower {lo} / higher {hi}; sign p={sign(lo, hi):.3g}; over_cap {sum(r['over_cap'] for r in ro.values())}")
# compare with eval rows' enc
D = load_all()
for role in ("A", "Bboth"):
    v = [r for r in D[role]["rows"] if r["set"] == "m1" and r["cond"] == "one" and r["alpha_kind"] == "main"]
    print(role, "eval rows enc CER one m1:", round(sum(r["enc"]["edit"] for r in v) / sum(r["enc"]["n_keys"] for r in v), 4))
# H4 pooled
def rows(role, s, c, kind="main"):
    return {(s, r["idx"]): r for r in D[role]["rows"] if r["set"] == s and r["cond"] == c and r["alpha_kind"] == kind}
def mcn(b, c):
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n) if n else 1.0
def h4(new, base, sets=("m1", "m2"), kind="main"):
    rb, rn = {}, {}
    for s in sets:
        rb.update(rows(base, s, "chunk", kind) or rows(base, s, "chunk")); rn.update(rows(new, s, "chunk", kind) or rows(new, s, "chunk"))
    idx = list(rb)
    b = sum(rn[i]["read"] and not rb[i]["read"] for i in idx); c = sum(rb[i]["read"] and not rn[i]["read"] for i in idx); n = len(idx)
    d = (b - c) / n; se = math.sqrt(max(b + c - (b - c) ** 2 / n, 0)) / n
    lo, hi = d - 1.96 * se, d + 1.96 * se
    v = "落ちていない" if lo > -0.05 else ("落ちた" if hi < 0 else "どちらとも言えない")
    eb = sum(rb[i]["edit"] for i in idx) / sum(rb[i]["n_gold"] for i in idx); en = sum(rn[i]["edit"] for i in idx) / sum(rn[i]["n_gold"] for i in idx)
    return f"n={n} {100*sum(rb[i]['read'] for i in idx)/n:.1f}%->{100*sum(rn[i]['read'] for i in idx)/n:.1f}% +{b}/-{c} p={mcn(b,c):.3f} diff={100*d:+.1f} [{100*lo:+.1f},{100*hi:+.1f}] {v}; CER {eb:.4f}->{en:.4f} ({en-eb:+.4f})"
print("--- H4 (chunk), pooled m1+m2, own alpha")
for new, base in (("Bboth", "A"), ("Bllm", "A"), ("Bllm", "ctrl"), ("Bboth", "ctlnew"), ("ctrl", "A"), ("ctlnew", "A"), ("B0", "A"), ("ctlnew", "B0"), ("Bboth", "B0")):
    print(f"  {new} vs {base}: {h4(new, base)}")
    print(f"       m1 only: {h4(new, base, ('m1',))}")
    print(f"       m2 only: {h4(new, base, ('m2',))}")
    print(f"       m1 only, alpha=0.5 where available: {h4(new, base, ('m1',), 'also')}")
