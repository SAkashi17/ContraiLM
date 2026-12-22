"""誤りの切り分けの診断の書き足し：CTC の点での組の比べ（results/diag/決め方.md の「書き足し」）。学習はしない。

  python diag_ctc_pairs.py        → results/diag/ctc_pairs.json（数だけ）
重なりの所：正解の綴り 対 重なりを 1 文字減らした綴り。1 文字の所：正解 対 重ねた綴り。読み取り部の確率で、正解が勝つ割合。
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as Fn
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "common"), str(HERE.parent / "webapp")]
from feats import SYMBOLS
from encoder import load_encoder, dev_items
from eval_stitch import lines
from eval_pilot import spellings
from diag_doubles import ENC, OUT, make, run, greedy, align, runs, kind, auc


def ctc_scores(lp: np.ndarray, texts: list[str]) -> np.ndarray:
    """同じ線の確率で、いくつもの綴りの CTC の対数尤度。"""
    T = len(lp); x = torch.as_tensor(lp).unsqueeze(1).expand(T, len(texts), lp.shape[1]).contiguous()
    tg = [torch.tensor([SYMBOLS.index(c) + 1 for c in t]) for t in texts]
    loss = Fn.ctc_loss(x, torch.cat(tg), torch.full((len(texts),), T), torch.tensor([len(t) for t in tg]), blank=0, reduction="none", zero_infinity=False)
    return (-loss).numpy()


def pairs(LP, G):
    rows = []
    for lp, g in zip(LP, G):
        texts, meta = [g], []
        for (j, n, c) in runs(g):
            if c == "-": continue
            if n > 1: texts.append(g[:j] + g[j + 1:]); meta.append(("重なり", kind(c)))
            else: texts.append(g[:j] + c + g[j:]); meta.append(("1 文字", kind(c)))
        s = ctc_scores(lp, texts)
        for (typ, k), alt in zip(meta, s[1:]):
            rows.append({"typ": typ, "kind": k, "d": float(s[0] - alt)})       # 正の値なら正解が勝つ
    return rows


def summarize(rows):
    out = {}
    for typ in ("重なり", "1 文字"):
        for k in ("全部", "促音", "ん", "母音"):
            r = [x["d"] for x in rows if x["typ"] == typ and (k == "全部" or x["kind"] == k)]
            if r: out[f"{typ}・{k}"] = {"所": len(r), "正解が勝つ": int(sum(d > 0 for d in r)), "割合": round(float(np.mean([d > 0 for d in r])), 3), "差の中央値": round(float(np.median(r)), 2)}
    # 「重ねる方の綴りが、どれだけ点が高いか」で、重なりと 1 文字を分けられるか（同じ種類の中で）
    for k in ("全部", "促音", "ん", "母音"):
        pos = [x["d"] for x in rows if x["typ"] == "重なり" and (k == "全部" or x["kind"] == k)]
        neg = [-x["d"] for x in rows if x["typ"] == "1 文字" and (k == "全部" or x["kind"] == k)]
        a = auc(pos, neg)
        if a is not None: out[f"AUC・{k}"] = round(a, 3)
    return out


def main():
    torch.set_num_threads(4); m = load_encoder(ENC).eval(); res = {"モデル": ENC.name}
    L = lines(); F = [make(x[3]) for x in L]; LP = run(m, F); H = [greedy(lp) for lp in LP]
    G = [min(spellings(x[2]), key=lambda g, h=h: align(h, g)[0]) for x, h in zip(L, H)]
    res["本物 281 本"] = summarize(pairs(LP, G))
    syn = dev_items(2000); SF = [make(it["traj"]) for it in syn]; SLP = run(m, SF)
    res["合成 2,000 本"] = summarize(pairs(SLP, [it["keys"] for it in syn]))
    (OUT / "ctc_pairs.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
