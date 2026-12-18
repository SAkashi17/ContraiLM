from pathlib import Path
import json, sys
sys.dont_write_bytecode = True
sys.path[:0] = [str(Path(__file__).resolve().parents[3] / "nazori-ios/compare")]
import new_run, score
I = {i["id"]: i for i in new_run.load()}; big = json.load(open("big150.json"))
def run(C, name):
    for K in (8, 24):
        for u in (0, 1.0):
            ok, orc = {}, {}
            for r in C:
                y = score.kata(I[r["id"]]["reading"]); best = {}
                for c in r["cands"][:K]:
                    k = score.kata(c["reading"])
                    if k not in best or c["total"] > best[k]["total"]: best[k] = c
                p = max(best.items(), key=lambda kc: kc[1]["total"] + u * big.get(kc[1]["surface"], -1e9 if u else 0))[0]
                ok.setdefault(r["set"], []).append(p == y); orc.setdefault(r["set"], []).append(y in best)
            print(name, "候補", K, "選び直し", u, "合った", {k: sum(v) for k, v in ok.items()}, "候補に正解", {k: sum(v) for k, v in orc.items()})
run([json.loads(l) for l in open("cands24.jsonl", encoding="utf-8")], "ビーム24")
