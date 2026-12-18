"""新しい 100 文の線を、読み取り部だけで読んだ文字の誤り（決め方は results/enc_long/決め方.md）。 python enc_new100.py C1=重み L1=重み …  前半と後半を組にして差を出す。2026-12-16"""
import os, sys
from pathlib import Path
import numpy as np, torch
sys.dont_write_bytecode = True; HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "common"), str(HERE.parent / "webapp"), str(HERE.parents[1] / "nazori-ios/compare")]
import data, new_run
from encoder import greedy, load_encoder
from eval_pilot import spellings
from eval_stitch import ops
from feats import featurize
from swipe_llm import pad_feats
torch.set_num_threads(3); N = [([featurize(np.asarray(s, float)) for s in data.for_ours(i)], spellings(i["reading"])) for i in new_run.load()]; R = {}
for a in sys.argv[1:]:
    n, p = a.split("=", 1); m = load_encoder(Path(p)).eval(); E = []
    with torch.no_grad():
        for F, G in N:
            lp, ol = m(*pad_feats(F))[:2]; h = "".join(greedy(lp[q], int(ol[q])) for q in range(len(F))); E.append(min((ops(h, g)[0], len(g)) for g in G))
    R[n] = np.array(E, float); print(n, f"{R[n][:, 0].sum() / R[n][:, 1].sum():.1%}", "全部合った文", int((R[n][:, 0] == 0).sum()))
w = np.random.default_rng(0).integers(0, 100, (10000, 100))
for a, b in (("L1", "C1"), ("L2", "C2")):
    if a in R and b in R: d = R[a][:, 0] - R[b][:, 0]; q = d[w].sum(1) / R[b][:, 1][w].sum(1); print(f"{a} − {b}: {d.sum() / R[b][:, 1].sum():+.1%}（95% {np.percentile(q, 2.5):+.1%}〜{np.percentile(q, 97.5):+.1%}）")
