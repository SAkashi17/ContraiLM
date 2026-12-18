"""デモ用に、読む速さを測る（CPU と MPS、探し方ごと）。本物の 180 文から 24 文だけ。 python bench_demo.py。2026-12-17"""
import json, sys, time
import torch
import distill as D
from decode import beam_decode
from decode2 import decode_reading_first
from feats import featurize
sys.path[:0] = [str(D.HERE.parent / "webapp"), str(D.HERE.parents[1] / "nazori-ios/compare")]
import data, new_run, score
torch.set_num_threads(4); D.ENC = D.HERE / "results/lg_enc_LL1_rw.pt"
I = [([featurize(x) for x in data.for_ours(i)], score.kata(i["reading"])) for i in (data.load(("m2", "c1", "s40")) + new_run.load())[::7][:24]]
for dev in ("cpu", "mps"):
    m, tok, _ = D.load_model(D.HERE / "results/distill3/R3_G.pt", dev)
    for n, f in (("幅32", lambda F: beam_decode(m, tok, F, dev, beams=32, alpha=.25, nbest=3)), ("読み先16", lambda F: decode_reading_first(m, tok, F, dev, beams=16, alpha=.25, n_read=4, sbeams=2)), ("読み先8", lambda F: decode_reading_first(m, tok, F, dev, beams=8, alpha=.25, n_read=3, sbeams=2)), ("読み先4", lambda F: decode_reading_first(m, tok, F, dev, beams=4, alpha=.25, n_read=2, sbeams=1))):
        f(I[0][0]); T = []; ok = 0
        for F, r in I: t = time.time(); c = f(F); T.append(time.time() - t); ok += score.kata(c[0]["reading"]) == r
        T.sort(); print(f"{dev} {n}：{ok}/{len(I)}、中央値 {T[len(T) // 2]:.2f} 秒、最大 {T[-1]:.2f} 秒", flush=True)
