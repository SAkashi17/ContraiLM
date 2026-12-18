import os
import json, sys
from pathlib import Path
R = Path(os.path.expanduser("~") + "/Downloads/人工知能演習/nazori/llm/results/onestroke")
names = ["Bllm", "ctrl", "Bboth", "ctlnew"]
M = {n: json.loads((R / f"os1_llm_{n}_s1_manifest.json").read_text()) for n in names}

def flat(d, pre=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flat(v, pre + "/" + str(k)))
    elif isinstance(d, list):
        out[pre] = json.dumps(d, ensure_ascii=False)
    else:
        out[pre] = d
    return out

F = {n: flat(M[n]) for n in names}
keys = sorted(set().union(*[set(f) for f in F.values()]))
print("== keys that differ across the 4 manifests ==")
for k in keys:
    vals = [F[n].get(k, "<none>") for n in names]
    if len(set(map(str, vals))) > 1:
        print(k)
        for n, v in zip(names, vals):
            s = str(v)
            print(f"   {n:7s} {s[:200]}")
print()
print("== keys identical (selected) ==")
for k in keys:
    vals = [F[n].get(k, "<none>") for n in names]
    if len(set(map(str, vals))) == 1 and (k.startswith("/args") or k.startswith("/extra") or k.startswith("/plan") or k.startswith("/versions") or k.startswith("/env") or k in ("/seed", "/workers", "/device", "/platform") or (k.startswith("/files") and k.endswith("sha256"))):
        print(f"  {k} = {str(vals[0])[:120]}")
# code hashes all the same?
codes = [json.dumps(M[n]["code"], sort_keys=True) for n in names]
print("code hashes identical across 4:", len(set(codes)) == 1)
