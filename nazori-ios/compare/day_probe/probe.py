import json, os, sys, math, time
from pathlib import Path
sys.dont_write_bytecode = True
os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
ROOT = Path(os.path.expanduser("~") + "/Downloads/人工知能演習"); L = ROOT / "nazori/llm"; CMP = ROOT / "nazori-ios/compare"
sys.path[:0] = [str(L), str(ROOT / "nazori/common"), str(ROOT / "nazori/webapp"), str(CMP)]
import torch; torch.set_num_threads(2)
import data, new_run, score, ours as o
from eval_biglm import BigLM
items = new_run.load(); gold = {i["id"]: i for i in items}
lm = BigLM("llm-jp/llm-jp-3-150m", "cpu")
g = [i["surface"] for i in items]; s = dict(zip(g, lm.score(g, batch=16)))
for k in ("cor", "day"):
    G = [i["surface"] for i in items if i["set"] == k]
    print(f"llm-jp-150m 1 文字の驚き {k}: {-sum(float(s[x]) for x in G) / math.log(2) / sum(len(x) + 1 for x in G):.2f} bit", flush=True)
model, tok = o.eval_llm.load(L / "results/stitch_lm/llm_s3_small_merge_encC_stitcho.pt", "cpu")
base = {r["id"]: r["cands"][0] for r in map(json.loads, open(L / "results/new100/S.jsonl", encoding="utf-8"))}
t0 = time.time()
with open("cands24.jsonl", "w", encoding="utf-8") as f:
    for n, it in enumerate(items):
        c = o.decode.beam_decode(model, tok, [o.featurize(x) for x in data.for_ours(it)], "cpu", beams=24, alpha=0.5, nbest=24)
        f.write(json.dumps({"id": it["id"], "set": it["set"], "cands": c}, ensure_ascii=False) + "\n"); f.flush()
        if n in (4, 49): print(n + 1, "文", round(time.time() - t0), "秒", flush=True)
C = [json.loads(l) for l in open("cands24.jsonl", encoding="utf-8")]
sf = sorted({c["surface"] for r in C for c in r["cands"]}); big = dict(zip(sf, lm.score(sf, batch=16)))
json.dump({k: float(v) for k, v in big.items()}, open("big150.json", "w"), ensure_ascii=False)
