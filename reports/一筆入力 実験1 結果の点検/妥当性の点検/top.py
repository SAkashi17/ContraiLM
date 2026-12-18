import json, sys
sys.path.insert(0, "/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/verify_run/audit")
from load import load_all
D = load_all()
for k, d in D.items():
    print("=====", k)
    print(" top keys:", list(d.keys()))
    for key in ["schema", "ckpt", "encoder", "plan", "offplan", "offplan_diffs", "mismatch", "also_alpha", "alpha"]:
        v = d.get(key, "<none>")
        s = json.dumps(v, ensure_ascii=False)
        print(f"  {key}: {s[:700]}")
    print("  settings:", json.dumps(d.get("settings"), ensure_ascii=False)[:1500])
    print("  sets:", json.dumps(d.get("sets"), ensure_ascii=False)[:600])
    tr = d.get("train")
    print("  train:", json.dumps(tr, ensure_ascii=False)[:900])
    print("  n rows:", len(d["rows"]))
    print("  check_against:", json.dumps(d.get("check_against"), ensure_ascii=False)[:300])
