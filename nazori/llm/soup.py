"""重みの平均（決め方は results/soup/決め方.md）。 python soup.py make 出力 入力1 入力2 … ／ python soup.py dev 名前=重み … ／ python soup.py words 名前=重み …。線の座標は書かない。2026-12-17"""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.dont_write_bytecode = True
import distill as D
from decode import beam_decode
sys.path[:0] = [str(D.HERE.parent / "webapp"), str(D.HERE.parents[1] / "nazori-ios/compare")]
import score
torch.set_num_threads(4); O = D.HERE / "results/soup"; cmd, A = sys.argv[1], sys.argv[2:]; hit = lambda c, r: score.kata(c["reading"]) == score.kata(r)  # noqa: E731
if cmd == "make":
    assert not Path(A[0]).exists(); C = [torch.load(p, map_location="cpu", weights_only=False) for p in A[1:]]; k = "trainable" if "trainable" in C[0] else "model"
    assert all(set(c[k]) == set(C[0][k]) for c in C); out = dict(C[0]); out[k] = {n: sum(c[k][n].float() for c in C).div(len(C)).to(v.dtype) for n, v in C[0][k].items()}; out["soup"] = A[1:]; torch.save(out, A[0]); print("作った", A[0], len(C), "個の平均")
else:
    D.ENC = D.HERE / "results/lg_enc_LL1_rw.pt"
    if cmd == "dev": I = [(r["feats"], r["gold"][0]) for r in D.load_items(D.HERE / "results/distill", "dev.pkl")]
    else:
        from feats import featurize
        W = [json.loads(l) for l in (D.HERE.parent / "webapp/data/traces/P01.jsonl").open(encoding="utf-8")]; I = [([featurize(np.array(r["points"], float))], r["reading"]) for r in W if r["phase"] == "trial" and r["status"] == "accepted" and r.get("task") != "sentences"]
    for a in A:
        n, p = a.split("=", 1); f = O / f"{n}_{cmd}.json"
        if f.exists(): print("ある", n); continue
        m, tok, _ = D.load_model(D.HERE / p, "cpu"); v = [hit(beam_decode(m, tok, F, "cpu", beams=32, alpha=.25, nbest=1)[0], r) for F, r in I]; f.write_text(json.dumps([bool(x) for x in v])); print(f"{cmd} {n}：{sum(v)}/{len(v)}", flush=True)
