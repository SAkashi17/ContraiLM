from pathlib import Path
import json, sys
sys.path.insert(0, "/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/verify_run/audit")
from load import load_all
D = load_all()
ca = D["A"]["check_against"]
print({k: v for k, v in ca.items() if k != "rows"})
for r in ca["rows"]:
    print("  ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
ref = json.load(open(str(Path(__file__).resolve().parents[3] / "nazori/llm/results/llm_s3_small_en_mix_rw_fix_decode.json")))
print("ref keys:", list(ref.keys()), "alpha:", ref.get("alpha"))
print("ref synth_test keys:", list(ref["synth_test"].keys()))
print("ref synth_dev keys:", list(ref["synth_dev"].keys()))
# alpha tables for all models
print()
print("alpha tables (alpha set, 100 general sentences): read% [cer_macro]")
for role, d in D.items():
    for mode in ("chunk", "one"):
        t = d["alpha"][mode]
        print(f"  {role:7s} {mode:5s} chosen={t['chosen']} extended={t.get('extended')} edge={t.get('edge')} | " + "  ".join(f"{a}:{round(100*v['read'])}[{v['cer']:.3f}]" for a, v in t["table"].items()))
# m1 results at own alpha vs 0.5 for 'one', lift1, lift2, chunk
print()
def k(role, s, c, kind):
    v = [r for r in D[role]["rows"] if r["set"] == s and r["cond"] == c and r["alpha_kind"] == kind]
    return (sum(r["read"] for r in v), v[0]["alpha"]) if v else None
for role in D:
    out = []
    for c in ("chunk", "one", "lift1", "lift2"):
        m = k(role, "m1", c, "main"); a = k(role, "m1", c, "also")
        out.append(f"{c}: own α={m[1]} → {m[0]}/200" + (f", α=0.5 → {a[0]}/200" if a else " (own=0.5)"))
    print(f"  {role:7s} " + " | ".join(out))
