import json
from pathlib import Path
R = Path(__file__).resolve().parents[3] / "nazori/llm/results/onestroke"
c = json.loads((R / "os1_compare_exp1.json").read_text())
print(list(c.keys()))
for k in c:
    v = c[k]
    if k in ("primary", "models", "conds", "pairs", "cond_pairs", "h4"):
        continue
    s = json.dumps(v, ensure_ascii=False)
    print("==", k, ":", s[:1800])
