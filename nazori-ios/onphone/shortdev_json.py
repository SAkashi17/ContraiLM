"""短い言葉の、開発用の合成の線（iPhone の配置、stitcho）。 python shortdev_json.py <種> <出力>：単語 250（よく使う語ほど出やすい）＋文節 250（取り置きの文 sentences_test の文節）"""
import json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; N = H.parents[1] / "nazori"; sys.path[:0] = [str(N / "llm"), str(N / "common")]
import onestroke as osk
rng = np.random.default_rng(int(sys.argv[1])); C = osk.load_corpus("train", "r2"); O = []
test = [json.loads(l) for l in (N / "llm/data/sentences_test.jsonl").open(encoding="utf-8")]; P = []
while len(P) < 250: s = C.words[int(rng.choice(len(C.words), p=C.wp))]; P.append(("語", s))
while len(P) < 500:
    s = test[int(rng.integers(len(test)))]; c = s["chunks"][int(rng.integers(len(s["chunks"])))]; P.append(("文節", {"surface": c["surface"], "chunks": [c]}))
for k, (w, s) in enumerate(P):
    t, _ = osk.synth_form(s, rng, "chunk", style=osk.synth_fns("stitcho")[1](rng), spelling="hepburn" if rng.random() < .5 else "kunrei", dwell=osk.DwellConfig(), synth="stitcho", merge=osk.MergeOpts(.1, .9), layout="iphone")
    O.append({"id": f"{w}:{k}", "reading": "".join(c["reading"] for c in s["chunks"]), "strokes": [np.round(x, 4).tolist() for x in t], "frames": [0], "feat_sum": [], "feat0": [], "lp0": [], "prefix_len": 0, "prefix": [], "cands": [["", "", 0, 0]]})
(H / f"work/{sys.argv[2]}.json").write_text(json.dumps(O, ensure_ascii=False)); print(len(O), [o["reading"] for o in O[:6]], [o["reading"] for o in O[-6:]])
