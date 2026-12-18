"""新しい読み方（α 0.25、幅 32）で本物の 180 文を読み、<名前>_wide.json に残す。python wide.py 名前 読み取り部 重み …（3 つずつ）。2026-12-17"""
import json, sys
import numpy as np, torch
import distill as D
from decode import beam_decode
from feats import featurize
sys.path[:0] = [str(D.HERE.parent / "webapp"), str(D.HERE.parents[1] / "nazori-ios/compare")]
import data, new_run, score
torch.set_num_threads(4); O = D.HERE / "results/tune"; a = sys.argv[1:]; items = data.load(("m2", "c1", "s40")) + new_run.load(); I = [([featurize(x) for x in data.for_ours(i)], i) for i in items]
for n, e, c in zip(a[::3], a[1::3], a[2::3]):
    p = O / f"{n}_wide.json"
    if p.exists(): print("ある", n); continue
    D.ENC = D.HERE / e; m, tok, _ = D.load_model(D.HERE / c, "cpu"); R = []
    for F, i in I:
        x = beam_decode(m, tok, F, "cpu", beams=32, alpha=.25, nbest=3); R.append({"id": i["id"], "set": i["set"], "ok": score.kata(x[0]["reading"]) == score.kata(i["reading"]), "ed": score.edit(score.kata(x[0]["reading"]), score.kata(i["reading"])), "n": len(score.kata(i["reading"])), "cands": [[y["reading"], y["surface"]] for y in x]})
    p.write_text(json.dumps(R, ensure_ascii=False)); ok = [r["ok"] for r in R]; print(f"{n}：{sum(ok)}/180（新しい 100 文 {sum(ok[80:])}、日常 {sum(r['ok'] for r in R if r['set'] == 'day')}）、文字の誤り {sum(r['ed'] for r in R) / sum(r['n'] for r in R):.1%}", flush=True)
