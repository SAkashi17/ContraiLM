import json, sys, collections
sys.path.insert(0, "/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/verify_run/audit")
from load import load_all
D = load_all()
roles = list(D)
conds = ["chunk", "one", "lift1", "lift2", "lift1r", "cut1", "onep"]
def rows(d, s, c, kind="main"):
    return {r["idx"]: r for r in d["rows"] if r["set"] == s and r["cond"] == c and r["alpha_kind"] == kind}
print("| 条件(モデル) | 組 | 形 | 文 | over_cap | ctx_over | runaway | decoded でない | 最長1本(最大) | 最長1本(中央) | 読みの一致 |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
import statistics as st
for role in roles:
    for s, cs in (("m1", conds), ("m2", ["chunk", "one"])):
        for c in cs:
            rr = rows(D[role], s, c)
            if not rr: continue
            v = list(rr.values())
            print(f"| {role} | {s} | {c} | {len(v)} | {sum(bool(r['over_cap']) for r in v)} | {sum(bool(r['ctx_over']) for r in v)} | {sum(bool(r['runaway']) for r in v)} | {sum(not r['decoded'] for r in v)} | {max(r['max_frames'] for r in v)} | {st.median(r['max_frames'] for r in v)} | {sum(bool(r['read']) for r in v)}/{len(v)} |")
# also rows
print()
print("also rows:")
for role in roles:
    for c in conds:
        rr = rows(D[role], "m1", c, "also")
        if rr:
            v = list(rr.values())
            print(role, c, len(v), "over_cap", sum(bool(r['over_cap']) for r in v), "runaway", sum(bool(r['runaway']) for r in v), "not decoded", sum(not r['decoded'] for r in v), "read", sum(bool(r['read']) for r in v))
# fingerprints identical across roles?
print()
for s, cs in (("m1", conds), ("m2", ["chunk", "one"])):
    for c in cs:
        base = rows(D["A"], s, c)
        ok = True
        for role in roles[1:]:
            rr = rows(D[role], s, c)
            if set(rr) != set(base) or any(rr[i]["fp"] != base[i]["fp"] or rr[i]["gold_r"] != base[i]["gold_r"] or rr[i]["frames"] != base[i]["frames"] for i in base):
                ok = False
                print("  FP MISMATCH", s, c, role)
        print("fp same across 6 runs:", s, c, ok)
# which idx are over_cap in 'one' m1/m2
for s in ("m1", "m2"):
    rr = rows(D["A"], s, "one")
    oc = [(i, r["max_frames"], r["info"]["n_kana"]) for i, r in rr.items() if r["over_cap"]]
    print(s, "one over_cap idx (idx, frames, n_kana):", oc)
    # per-role results on those
    for i, _, _ in oc:
        print("   idx", i, {role: (rows(D[role], s, "one")[i]["read"], round(rows(D[role], s, "one")[i]["cer"], 3)) for role in roles})
for c in ("lift1", "lift2", "lift1r", "cut1", "onep", "chunk"):
    rr = rows(D["A"], "m1", c)
    oc = [(i, r["frames"]) for i, r in rr.items() if r["over_cap"]]
    print("m1", c, "over_cap:", oc)
rr = rows(D["A"], "m2", "chunk"); print("m2 chunk over_cap:", [(i, r["frames"]) for i, r in rr.items() if r["over_cap"]])
