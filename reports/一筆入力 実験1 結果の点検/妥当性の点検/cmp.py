import json, sys, math, collections
sys.path.insert(0, "/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/verify_run/audit")
from load import load_all
D = load_all()
def rows(role, s, c, kind="main"):
    return {r["idx"]: r for r in D[role]["rows"] if r["set"] == s and r["cond"] == c and r["alpha_kind"] == kind}
def rows_common(role, s, c):
    """rows at alpha=0.5: 'also' if exists, else main if main alpha == 0.5"""
    a = rows(role, s, c, "also")
    if a: return a
    m = rows(role, s, c, "main")
    if m and all(abs(r["alpha"] - 0.5) < 1e-9 for r in m.values()): return m
    return None
def mcnemar(b, c):
    n = b + c
    if n == 0: return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)
def pair(base, new, keep=None):
    idx = [i for i in base if i in new and (keep is None or keep(base[i]))]
    b = sum(bool(new[i]["read"]) and not base[i]["read"] for i in idx)
    c = sum(bool(base[i]["read"]) and not new[i]["read"] for i in idx)
    kb = sum(bool(base[i]["read"]) for i in idx); kn = sum(bool(new[i]["read"]) for i in idx)
    n = len(idx)
    d = (b - c) / n
    se = math.sqrt(max(b + c - (b - c) ** 2 / n, 0)) / n
    return dict(n=n, base=kb, new=kn, b=b, c=c, p=mcnemar(b, c), diff=100 * d, lo=100 * (d - 1.96 * se), hi=100 * (d + 1.96 * se))
def show(tag, r):
    print(f"  {tag:58s} n={r['n']:3d}  {r['base']:3d}->{r['new']:3d} ({100*r['base']/r['n']:.1f}%->{100*r['new']/r['n']:.1f}%)  +{r['b']}/-{r['c']}  p={r['p']:.4g}  diff={r['diff']:+.1f} [{r['lo']:+.1f},{r['hi']:+.1f}]")

mains = [("H1", "Bboth", "A"), ("H2", "Bllm", "ctrl"), ("H5", "Bboth", "ctlnew"), ("B0vsA", "B0", "A"), ("BbothvsB0", "Bboth", "B0"), ("BllmvsA", "Bllm", "A"), ("ctlnew vs B0", "ctlnew", "B0"), ("ctrl vs A", "ctrl", "A"), ("Bboth vs Bllm", "Bboth", "Bllm"), ("ctlnew vs ctrl", "ctlnew", "ctrl")]
filters = {
 "all": None,
 "kana6_24": lambda r: r["info"]["kana6_24"],
 "not near_train": lambda r: not r["info"]["near_train"],
 "not near & not read_in_train": lambda r: not r["info"]["near_train"] and not r["info"]["read_in_train"],
 "not over_cap": lambda r: not r["over_cap"],
 "max_frames<=768": lambda r: r["max_frames"] <= 768,
 "max_frames>512": lambda r: r["max_frames"] > 512,
 "max_frames<=512": lambda r: r["max_frames"] <= 512,
}
for s in ("m1", "m2"):
    print(f"######## set {s}, cond one")
    for name, new, base in mains:
        print(f"== {name}: {new} vs {base}")
        rb, rn = rows(base, s, "one"), rows(new, s, "one")
        for fn, f in filters.items():
            show(f"own alpha / {fn}", pair(rb, rn, f))
        cb, cn = rows_common(base, s, "one"), rows_common(new, s, "one")
        if cb and cn:
            for fn in ("all", "kana6_24", "not near_train"):
                show(f"common alpha 0.5 / {fn}", pair(cb, cn, filters[fn]))
        else:
            print("  (no common-alpha rows for this set)")
# flags counts
for s in ("m1", "m2"):
    rr = rows("A", s, "one")
    v = list(rr.values())
    print(s, "n", len(v), "pair", sum(r["info"]["pair"] for r in v), "near_train", sum(r["info"]["near_train"] for r in v), "read_in_train", sum(r["info"]["read_in_train"] for r in v),
          "kana6_24", sum(r["info"]["kana6_24"] for r in v), "boundary_overlap", sum(r["info"]["boundary_overlap"] for r in v), "n_chunks==1", sum(r["info"]["n_chunks"] == 1 for r in v),
          "n_kana<=5", sum(r["info"]["n_kana"] <= 5 for r in v), ">=25", sum(r["info"]["n_kana"] >= 25 for r in v))
