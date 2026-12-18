from pathlib import Path
import json,sys
sys.dont_write_bytecode=True
sys.path[:0]=[str(Path(__file__).resolve().parents[3] / "nazori-ios/compare")]
import new_run,score
from collections import Counter
I={i["id"]:i for i in new_run.load()}; big=json.load(open("big150.json")); W={r['id']:r for r in json.load(open(str(Path(__file__).resolve().parents[3] / "nazori/llm/results/new100/原因_S.json")))}
cn=Counter()
for r in map(json.loads,open("cands24.jsonl")):
    y=score.kata(I[r["id"]]["reading"]); best={}
    for c in r["cands"]:
        k=score.kata(c["reading"])
        if k not in best or c["total"]>best[k]["total"]: best[k]=c
    p,c=max(best.items(),key=lambda kc:kc[1]["total"]+big[kc[1]["surface"]]); cn[(r['set'],'読みの種類')]+=len(best)
    if p!=y and r["set"]=="day": print(I[r["id"]]["surface"],"→",c["surface"],"| 候補に正解" if y in best else "| 候補になし","| 読み取りの誤り",W[r["id"]]["enc_err"],W[r["id"]]["why"][-6:])
print({k:v/50 for k,v in cn.items()})
