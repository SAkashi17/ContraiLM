"""本物の一筆（P01 の 2 組 × 12 文）と、同じ文の合成（各 10 回ぶん）で、読み取り部だけの綴りが「同じキーの連続」を残せたかを数える。読むだけ。"""
import json, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, ".")
import eval_pilot as ep
import onestroke as osk
from encoder import load_encoder, greedy
from feats import featurize
from swipe_llm import pad_feats

def align(a, b):
    """編集距離の対応づけ：a の位置 → b の位置（一致・置換のときだけ）。"""
    n, m = len(a), len(b)
    D = np.zeros((n + 1, m + 1), int); D[:, 0] = range(n + 1); D[0, :] = range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i-1, j] + 1, D[i, j-1] + 1, D[i-1, j-1] + (a[i-1] != b[j-1]))
    i, j, mp = n, m, {}
    while i > 0 and j > 0:
        if D[i, j] == D[i-1, j-1] + (a[i-1] != b[j-1]):
            if a[i-1] == b[j-1]: mp[i-1] = j-1
            i, j = i-1, j-1
        elif D[i, j] == D[i-1, j] + 1: i -= 1
        else: j -= 1
    return mp

def doubles_kept(gold, pred):
    mp = align(gold, pred)
    out = []
    for i in range(len(gold) - 1):
        if gold[i] == gold[i+1]:
            kept = i in mp and i+1 in mp and mp[i+1] == mp[i] + 1
            out.append(kept)
    return out

def read_lines(encs, items, device):
    res = {}
    for name, enc in encs.items():
        r = []
        for pts, reading in items:
            x, lens = pad_feats([featurize(pts)])
            with torch.no_grad():
                lp, ol = enc(x.to(device), lens.to(device))
            pred = greedy(lp[0].float().cpu(), int(ol[0]))
            gold = min(ep.spellings(reading), key=lambda g: ep.ev.edit_distance(pred, g))
            r.append((gold, pred))
        res[name] = r
    return res

device = "cpu"
torch.set_num_threads(4)
encs = {"今の読み取り部": load_encoder(Path("results/enc_en_mix_rw.pt")).to(device).eval(),
        "新しい読み取り部": load_encoder(Path("results/os1_enc_rw.pt")).to(device).eval()}
real, synth = [], []
for f, page in [("../webapp/data_pilot/nazori-pilot-957c3fe9b973a327.json", ep.PAGE_DEFAULT),
                ("../webapp/data_pilot/nazori-pilot-40a243a1a8a0f3ac.json", Path("../webapp/pilot/onestroke_pilot_set2.html"))]:
    d = json.loads(Path(f).read_text(encoding="utf-8"))
    for a in d["attempts"]:
        if a["phase"] == "trial" and a["status"] == "accepted" and a["sentence_id"] not in ("M02", "M08"):   # 線で確かめられなかった 2 文は除く
            real.append((np.asarray(a["points"], float), a["reading"]))
    stim = ep.page_stimuli(page)
    for k in range(10):
        for a in ep.synth_session(stim, k)["attempts"]:
            if a["phase"] == "trial" and a["sentence_id"] not in ("M02", "M08"):
                synth.append((np.asarray(a["points"], float), a["reading"]))
for label, items in (("本物（22 文）", real), ("合成（22 文 × 10 回）", synth)):
    res = read_lines(encs, items, device)
    for name, r in res.items():
        kept = [k for g, p in r for k in doubles_kept(g, p)]
        nd = sum(1 for g, p in r for i in range(len(g) - 1) if g[i] == g[i+1])
        edits = sum(ep.ev.edit_distance(p, g) for g, p in r); keys = sum(len(g) for g, p in r)
        # 連続の所以外の誤り（全体の編集の数 − 落とした連続の数）
        lost = len(kept) - sum(kept)
        print(f"{label} {name}: 連続を残せた {sum(kept)}／{len(kept)}（{sum(kept)/max(len(kept),1):.0%}） ｜ 綴りの誤り {edits}／{keys} 字（{edits/keys:.1%}）、うち連続の取りこぼし {lost}、それ以外 {edits-lost}（{(edits-lost)/keys:.1%}）", flush=True)
