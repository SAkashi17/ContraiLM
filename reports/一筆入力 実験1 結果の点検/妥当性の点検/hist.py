import os
import json, math
from pathlib import Path
R = Path(os.path.expanduser("~") + "/Downloads/人工知能演習/nazori/llm/results/onestroke")
names = ["Bllm", "ctrl", "Bboth", "ctlnew"]
H = {n: json.loads((R / f"os1_llm_{n}_s1_history.json").read_text()) for n in names}
for n in names:
    h = H[n]
    tr = [r for r in h if "loss" in r]
    dv = [r for r in h if "dev_loss" in r]
    fm = [r for r in h if "dev_form" in r]
    bad = [r for r in h for k, v in r.items() if isinstance(v, float) and (math.isnan(v) or math.isinf(v))]
    print(f"== {n}: train pts {len(tr)} (steps {tr[0]['step']}..{tr[-1]['step']}), dev pts {len(dv)}, form pts {len(fm)}, nan/inf {len(bad)}")
    print("   train loss first5:", [round(r["loss"], 3) for r in tr[:5]], " last5:", [round(r["loss"], 3) for r in tr[-5:]], " max:", round(max(r["loss"] for r in tr), 3), " min:", round(min(r["loss"] for r in tr), 3))
    print("   dev loss:", [(r["step"], round(r["dev_loss"], 3)) for r in dv])
    for f in ("chunk", "one", "lift1"):
        print(f"   dev[{f}] loss:", [round(r["form_loss"], 3) for r in fm if r["dev_form"] == f], " read_acc:", [round(r["form_read_acc"], 3) for r in fm if r["dev_form"] == f])
# dev sets identical across runs? step-250 dev[chunk] differs by model; can't compare. Compare A-init level: no step 0 eval.
