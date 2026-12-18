import os
import json
from pathlib import Path
R = Path(os.path.expanduser("~") + "/Downloads/人工知能演習/nazori/llm/results/onestroke")
c = json.loads((R / "os1_compare_exp1.json").read_text())
for m in c["main"]:
    print("==", m["id"], m["new"], "vs", m["base"], m["cond"], m["sets"], "holm:", m.get("holm"), "| keys:", [k for k in m if k not in ("what",)])
    for k in m:
        if k in ("id", "new", "base", "cond", "sets", "metric", "test", "holm", "what"): continue
        v = m[k]
        if k == "by_scope":
            for sc, d in v.items():
                print("   scope", sc, {kk: (round(vv, 5) if isinstance(vv, float) else vv) for kk, vv in d.items() if kk in ("n", "read_base", "read_new", "only_new", "only_base", "p", "diff", "diff_lo", "diff_hi", "verdict", "cer_base", "cer_new", "lower", "higher", "cer_lower", "cer_higher", "cer_sign_p", "cer_diff", "cer_diff_lo", "cer_diff_hi", "cer_verdict", "sign_p", "n_lower", "n_higher")})
        else:
            print("   ", k, ":", json.dumps(v, ensure_ascii=False)[:700])
