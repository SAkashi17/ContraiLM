"""答え合わせの見本。 python golden.py synth|real  → work/golden_<組>.json（real は本人の線なので、Mac の外に出さない。アプリにも入れない）
1 文：線（学習の配置）、線ごとの特徴の数と合計、読み取り部の対数確率（先頭の線だけ）、LLM に入れる列、答え（Q5_K_M、幅 8）"""
import itertools, json, sys
from pathlib import Path
import numpy as np, torch
H = Path(__file__).resolve().parent; N = H.parents[1] / "nazori"; sys.path[:0] = [str(N / "llm"), str(N / "common"), str(H.parent / "compare"), str(H)]
import distill as D
from decode2 import decode_reading_first
from feats import featurize
from llama_lm import LlamaLM
from swipe_llm import pad_feats
import acc_swap; Q = sys.argv[2] if len(sys.argv) > 2 else "Q5_K_M"
D.ENC = N / "llm/results/lg_enc_LL1_rw.pt"; m, tok, _ = D.load_model(N / "llm/results/distill3/R3_G.pt", "cpu"); M = acc_swap.Swap(m, LlamaLM(H / f"work/R3_G/{Q}.gguf")); w = sys.argv[1]
if w == "real":
    import data, new_run
    I = [(i["id"], i["reading"], data.for_ours(i)) for i in data.load(("m2", "c1", "s40")) + new_run.load()]
else:
    import onestroke as osk, distill
    rng = np.random.default_rng(77); corpus = osk.load_corpus("train", "r2"); I = []
    for k in range(40): s = corpus.sents[int(rng.integers(len(corpus.sents)))]; t, meta = osk.synth_form(s, rng, "merge" if k % 2 else "chunk", style=osk.synth_fns("stitcho")[1](rng), spelling="hepburn", dwell=osk.DwellConfig(), synth="stitcho", merge=osk.MergeOpts(.1, .9), layout="iphone"); I.append((str(k), "".join(c["reading"] for c in s["chunks"]), [np.round(x, 4) for x in t]))
O = []
for n, r, S in I:
    F = [featurize(s) for s in S]
    with torch.no_grad(): x, l = pad_feats(F); lp, ol = m.encoder(x, l); pre = m.prefix(m.encode_strokes(x, l)[0])
    c = decode_reading_first(M, tok, F, "cpu", beams=8, alpha=.25, n_read=4, sbeams=2)
    O.append({"id": n, "reading": r, "strokes": [np.asarray(s, float).tolist() for s in S], "frames": [len(f) for f in F], "feat_sum": [float(f.sum()) for f in F], "feat0": F[0].ravel().tolist() if w == "synth" else [], "lp0": lp[0, : int(ol[0])].ravel().tolist() if w == "synth" else [], "prefix_len": len(pre), "prefix": pre.ravel().tolist() if w == "synth" and len(O) < 5 else [], "cands": [[k["reading"], k["surface"], k["total"], k["joint"]] for k in c]})
(H / f"work/golden_{w}{"" if Q == "Q5_K_M" else "_" + Q}.json").write_text(json.dumps(O, ensure_ascii=False)); print(w, len(O), O[0]["cands"])
