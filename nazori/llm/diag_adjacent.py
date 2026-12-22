"""隣のキーの取り違えは、線がそのキーに届いていないせいか（results/diag/決め方.md の D）。学習はしない。

  python diag_adjacent.py     → results/diag/adjacent.json（数だけ。線の座標は書き出さない）
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "common"), str(HERE.parent / "webapp")]
from feats import KEY_XY, SYMBOLS
from encoder import load_encoder
from eval_stitch import lines
from eval_pilot import spellings
from diag_doubles import ENC, OUT, make, run, greedy, viterbi, align


def pairs(h: str, g: str):
    """編集距離の対応づけ：(g の位置, h の位置か None) の並び（余分な h は除く）。"""
    D = np.zeros((len(h) + 1, len(g) + 1), int); D[:, 0] = range(len(h) + 1); D[0] = range(len(g) + 1)
    for i in range(1, len(h) + 1):
        for j in range(1, len(g) + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (h[i - 1] != g[j - 1]))
    i, j, out = len(h), len(g), []
    while i or j:
        if i and j and D[i, j] == D[i - 1, j - 1] + (h[i - 1] != g[j - 1]): out.append((j - 1, i - 1)); i, j = i - 1, j - 1
        elif j and D[i, j] == D[i, j - 1] + 1: out.append((j - 1, None)); j -= 1
        else: i -= 1
    return out[::-1]


def key(c): return KEY_XY[SYMBOLS.index(c)]


def main():
    torch.set_num_threads(4); m = load_encoder(ENC).eval(); L = lines()
    F = [make(x[3]) for x in L]; LP = run(m, F); H = [greedy(lp) for lp in LP]
    G = [min(spellings(x[2]), key=lambda g, h=h: align(h, g)[0]) for x, h in zip(L, H)]     # A と同じ選び方
    subs, ok = [], []
    for f, lp, g, h in zip(F, LP, G, H):
        path = viterbi(lp, g)
        if path is None: continue
        xy = np.stack([f[:, 0] * 5.0 + 4.75, f[:, 1] * 1.5 + 1.0], 1)       # 特徴の位置 → キー幅の単位
        frames = {}
        for t, u in enumerate(path):
            if u >= 0: frames.setdefault(u, []).append(t)
        for j, i in pairs(h, g):
            if j not in frames or g[j] == "-": continue
            prev = max(frames[j - 1]) if j - 1 in frames else 0
            nxt = min(frames[j + 1]) if j + 1 in frames else len(lp) - 1
            seg = xy[2 * prev: min(len(xy), 2 * nxt + 2)]                   # 出力の 1 コマ ＝ 入力の 2 点
            dg = float(np.linalg.norm(seg - key(g[j]), axis=1).min())
            if i is not None and h[i] == g[j]: ok.append(dg)
            elif i is not None and h[i] != "-" and np.linalg.norm(key(h[i]) - key(g[j])) < 1.2:
                dw = float(np.linalg.norm(seg - key(h[i]), axis=1).min())
                subs.append({"正解のキーまで": dg, "取り違えたキーまで": dw, "pair": g[j] + "→" + h[i]})
    n = len(subs); closer = sum(s["取り違えたキーまで"] < s["正解のキーまで"] for s in subs)
    inside = sum(s["正解のキーまで"] < 0.5 for s in subs)
    q = lambda v: [round(float(x), 2) for x in np.percentile(v, [25, 50, 75])]
    res = {"隣のキーの取り違え": n, "取り違えたキーの方が近い": closer, "割合": round(closer / max(n, 1), 3),
           "正解のキーの中（中心から 0.5 未満）を通った": inside,
           "取り違え：正解のキーまでの距離（25・50・75%）": q([s["正解のキーまで"] for s in subs]),
           "取り違え：取り違えたキーまでの距離（同）": q([s["取り違えたキーまで"] for s in subs]),
           "正しく読めた文字：正解のキーまでの距離（同）": q(ok), "正しく読めた文字の数": len(ok),
           "正しく読めた文字のうち、正解のキーの中を通らなかった割合": round(float(np.mean([d >= 0.5 for d in ok])), 3)}
    both = lambda s: s["正解のキーまで"] < 0.5 and s["取り違えたキーまで"] < 0.5
    res["キーの中を通ったか"] = {"取り違えたキーだけ（正解に届いていない）": sum(s["正解のキーまで"] >= 0.5 and s["取り違えたキーまで"] < 0.5 for s in subs),
                            "両方（行き過ぎ・通り道）": sum(both(s) for s in subs),
                            "正解のキーだけ": sum(s["正解のキーまで"] < 0.5 and s["取り違えたキーまで"] >= 0.5 for s in subs),
                            "どちらも通らない": sum(s["正解のキーまで"] >= 0.5 and s["取り違えたキーまで"] >= 0.5 for s in subs)}
    for kind, sel in (("近い方を読んだ", [s for s in subs if s["取り違えたキーまで"] < s["正解のキーまで"]]), ("遠い方を読んだ", [s for s in subs if s["取り違えたキーまで"] >= s["正解のキーまで"]])):
        res[f"{kind}：多い組"] = sorted({p: sum(x["pair"] == p for x in sel) for p in {x["pair"] for x in sel}}.items(), key=lambda kv: -kv[1])[:8]
    (OUT / "adjacent.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
