import json, sys, collections
sys.path.insert(0, "/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/verify_run/audit")
from load import load_all
D = load_all()
r = D["Bllm"]["rows"][250]
print(json.dumps({k: (v if k != "cands" else v[:2]) for k, v in r.items()}, ensure_ascii=False)[:2500])
print()
for k, d in D.items():
    c = collections.Counter((r["set"], r["cond"], r.get("alpha_kind"), r.get("alpha")) for r in d["rows"])
    print("==", k, "plan sha", d["plan"]["sha256"][:12], "seconds", d.get("seconds"), "created", d.get("created"), "ckpt_step", d.get("ckpt_step"))
    for key in sorted(c, key=str):
        print("   ", key, c[key])
