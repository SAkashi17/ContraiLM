"""決まり文句と「ん」の言葉の、合成の線。 python phrase_json.py <種> <1 つの本数> <出力>"""
import json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; N = H.parents[1] / "nazori"; sys.path[:0] = [str(N / "llm"), str(N / "common")]
import onestroke as osk
from kana_romaji import kana_to_romaji
rng = np.random.default_rng(int(sys.argv[1])); O = []
for l in (H / "phrases.tsv").read_text().split("\n"):
    if not l: continue
    r, w = l.split("\t")
    for k in range(int(sys.argv[2])):
        sp = "hepburn" if rng.random() < .5 else "kunrei"; t, _ = osk.synth_form({"surface": w, "chunks": [{"surface": w, "reading": r, "hepburn": kana_to_romaji(r, "hepburn"), "kunrei": kana_to_romaji(r, "kunrei")}]}, rng, "chunk", style=osk.synth_fns("stitcho")[1](rng), spelling=sp, dwell=osk.DwellConfig(), synth="stitcho", merge=osk.MergeOpts(.1, .9), layout="iphone")
        O.append({"id": f"{w}:{k}", "reading": r, "strokes": [np.round(x, 4).tolist() for x in t], "frames": [0], "feat_sum": [], "feat0": [], "lp0": [], "prefix_len": 0, "prefix": [], "cands": [["", "", 0, 0]]})
(H / f"work/{sys.argv[3]}.json").write_text(json.dumps(O, ensure_ascii=False)); print(len(O))
