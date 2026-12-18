"""「ん＋な行」を含むよくある言葉の、合成の線（英語の本物の線の継ぎ合わせ）。学習・設定選びとは別の種。 python nn_json.py → work/nn.json"""
import json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; N = H.parents[1] / "nazori"; sys.path[:0] = [str(N / "llm"), str(N / "common")]
import onestroke as osk
from kana_romaji import kana_to_romaji
W = ["こんにちは", "みんなで", "こんなに", "そんなの", "どんなの", "あんないします", "ざんねんです", "おんなのこ", "なんねんせい", "ほんにん", "たんにん", "にほんの", "じんの", "でんのう", "みんな", "こんなこと", "そんなことない", "てんねん", "はんのう", "きんねん"]
rng = np.random.default_rng(4242); O = []
for w in W:
    for k in range(10):
        s = {"surface": w, "chunks": [{"surface": w, "reading": w, "hepburn": kana_to_romaji(w, "hepburn"), "kunrei": kana_to_romaji(w, "kunrei")}]}
        t, _ = osk.synth_form(s, rng, "chunk", style=osk.synth_fns("stitcho")[1](rng), spelling="hepburn", dwell=osk.DwellConfig(), synth="stitcho", merge=osk.MergeOpts(.1, .9), layout="iphone")
        O.append({"id": f"{w}:{k}", "reading": w, "strokes": [np.round(x, 4).tolist() for x in t], "frames": [0], "feat_sum": [], "feat0": [], "lp0": [], "prefix_len": 0, "prefix": [], "cands": [["", "", 0, 0]]})
(H / "work/nn.json").write_text(json.dumps(O, ensure_ascii=False)); print(len(O))
