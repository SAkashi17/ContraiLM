"""誤りの切り分けの診断（読み取り部）。決め方は results/diag/決め方.md の A。学習はしない。

  python diag_doubles.py          → results/diag/enc.json（数だけ。線の座標は書き出さない）
本物の文の線 281 本（eval_stitch.py と同じ）と、合成の 2,000 本（encoder.dev_items）を、X の読み取り部 EC1 で読む。
"""
from __future__ import annotations
import json, math, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "common"), str(HERE.parent / "webapp")]
import feats
from feats import featurize, FEAT_DIM, SYMBOLS
from encoder import load_encoder, pad_len, dev_items
from eval_stitch import lines
from eval_pilot import spellings

ENC = HERE / "results/cv_enc_EC1_rw.pt"
OUT = HERE / "results/diag"
NEAR = slice(4, 4 + len(SYMBOLS))          # 27 キーへの近さ
LOGR = FEAT_DIM - 1                         # 止まりの比の log


def kind(c: str) -> str:
    return "ん" if c == "n" else "母音" if c in "aiueo" else "その他" if c == "-" else "促音"


def make(traj, cap: int = 4, clip: float | None = None) -> np.ndarray:
    feats.MAX_EXTRA = cap
    f = featurize(np.asarray(traj, float))
    feats.MAX_EXTRA = 4
    if clip is not None:
        f = f.copy(); f[:, LOGR] = np.minimum(f[:, LOGR], clip)
    return f


@torch.no_grad()
def run(model, F: list[np.ndarray]) -> list[np.ndarray]:
    """特徴 → コマごとの log 確率（出力の長さで切ったもの）。"""
    out = [None] * len(F); order = np.argsort([len(f) for f in F])
    for s in range(0, len(order), 16):
        idx = order[s:s + 16]; ln = torch.tensor([len(F[k]) for k in idx])
        x = torch.zeros(len(idx), pad_len(int(ln.max())), FEAT_DIM)
        for q, k in enumerate(idx): x[q, :len(F[k])] = torch.as_tensor(F[k])
        lp, ol = model(x, ln)[:2]
        for q, k in enumerate(idx): out[k] = lp[q, :int(ol[q])].numpy()
    return out


def greedy(lp: np.ndarray) -> str:
    out, prev = [], 0
    for i in lp.argmax(-1):
        if i != prev and i != 0: out.append(SYMBOLS[i - 1])
        prev = i
    return "".join(out)


def align(h: str, g: str):
    """編集距離の対応づけ。返り値：(編集の数, g の各文字に対応した h の位置か None, 余分な h の位置のリスト)"""
    D = np.zeros((len(h) + 1, len(g) + 1), int); D[:, 0] = range(len(h) + 1); D[0] = range(len(g) + 1)
    for i in range(1, len(h) + 1):
        for j in range(1, len(g) + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (h[i - 1] != g[j - 1]))
    i, j, to, extra = len(h), len(g), [None] * len(g), []
    while i or j:
        if i and j and D[i, j] == D[i - 1, j - 1] + (h[i - 1] != g[j - 1]):
            i, j = i - 1, j - 1
            if h[i] == g[j]: to[j] = i
        elif j and D[i, j] == D[i, j - 1] + 1: j -= 1
        else: i -= 1; extra.append(i)
    return int(D[-1, -1]), to, extra


def viterbi(lp: np.ndarray, g: str):
    """CTC の強制アラインメント。返り値：各コマの、正解の何文字目か（空白は -1）。コマが足りなければ None。"""
    lab = [SYMBOLS.index(c) + 1 for c in g]; ext = [0]
    for l in lab: ext += [l, 0]
    S, T = len(ext), len(lp)
    if T < len(lab) + sum(a == b for a, b in zip(lab, lab[1:])): return None
    NEG = -1e30; dp = np.full((T, S), NEG); bp = np.zeros((T, S), int); ext_a = np.array(ext)
    skip = np.zeros(S, bool); skip[2:] = (ext_a[2:] != 0) & (ext_a[2:] != ext_a[:-2])
    dp[0, 0] = lp[0, 0]
    if S > 1: dp[0, 1] = lp[0, ext[1]]
    ar = np.arange(S)
    for t in range(1, T):
        p = dp[t - 1]; c1 = np.concatenate([[NEG], p[:-1]]); c2 = np.concatenate([[NEG, NEG], p[:-2]]); c2[~skip] = NEG
        st = np.stack([p, c1, c2]); k = st.argmax(0); dp[t] = st[k, ar] + lp[t, ext_a]; bp[t] = ar - k
    s = S - 1 if S == 1 or dp[-1, S - 1] >= dp[-1, S - 2] else S - 2
    if dp[-1, s] <= NEG / 2: return None
    path = [0] * T
    for t in range(T - 1, -1, -1):
        path[t] = (s - 1) // 2 if s % 2 else -1; s = bp[t, s]
    return path


def runs(g: str):
    """(始まり, 長さ, 文字)。長さ 1 は 1 文字の所。"""
    out, j = [], 0
    while j < len(g):
        k = j
        while k + 1 < len(g) and g[k + 1] == g[j]: k += 1
        out.append((j, k - j + 1, g[j])); j = k + 1
    return out


def on_key(f: np.ndarray, path, start: int, n: int, c: str):
    """その文字のキーの上にいる入力のコマの区間 → (間引き後のコマ数, 止まりの log の最大, 複製の数, 隣のコマを借りたか)。"""
    near = f[:, NEAR].argmax(1); ck = SYMBOLS.index(c)
    outs = [t for t, u in enumerate(path) if start <= u < start + n] if path else []
    if not outs: return None
    centers = [min(2 * t, len(f) - 1) for t in outs]
    seed = next((i for i in centers if near[i] == ck), None)
    if seed is None:                                         # 割り当てられた所がキーの上にない：近くを探す
        lo, hi = max(0, min(centers) - 6), min(len(f), max(centers) + 7)
        cand = [i for i in range(lo, hi) if near[i] == ck]
        if not cand: return (0, float(f[centers, LOGR].max()), 0, True)
        seed = min(cand, key=lambda i: min(abs(i - x) for x in centers))
    a = b = seed
    while a > 0 and near[a - 1] == ck: a -= 1
    while b + 1 < len(f) and near[b + 1] == ck: b += 1
    seg = f[a:b + 1]; dup = int(sum(np.array_equal(seg[i], seg[i - 1]) for i in range(1, len(seg))))
    borrowed = any(not (a - 1 <= x <= b + 1) for x in centers)
    return (math.ceil((b - a + 1) / 2), float(seg[:, LOGR].max()), dup, borrowed)


def analyse(F, LP, G, H):
    """線ごとに、重なりと 1 文字の所を調べる。"""
    sites, edits, chars, rep_edits, short = [], 0, 0, 0, 0
    for li, (f, lp, g, h) in enumerate(zip(F, LP, G, H)):
        e, to, extra = align(h, g); edits += e; chars += len(g)
        path = viterbi(lp, g); short += path is None
        hm = {i: j for j, i in enumerate(to) if i is not None}
        for (j, n, c) in runs(g):
            got = sum(to[j + q] is not None for q in range(n))
            ex = sum(1 for i in extra if h[i] == c and ((i - 1) in hm and hm[i - 1] in range(j, j + n) or (i + 1) in hm and hm[i + 1] in range(j, j + n)))
            k = on_key(f, path, j, n, c)
            sites.append({"line": li, "n": n, "c": c, "kind": kind(c), "got": got, "extra": ex,
                          "frames": None if k is None else k[0], "logr": None if k is None else k[1], "dup": None if k is None else k[2], "borrowed": None if k is None else k[3]})
            if n > 1: rep_edits += (n - got) + ex
            else: rep_edits += ex
    return sites, {"編集": edits, "文字": chars, "重なりに関わる編集": rep_edits, "コマが足りない線": short}


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg): return None
    r = np.concatenate([pos, neg]).argsort().argsort().astype(float) + 1
    allv = np.concatenate([pos, neg])
    for v in np.unique(allv):                                # 同じ値は順位の平均
        m = allv == v; r[m] = r[m].mean()
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def bins(sites):
    rep = [s for s in sites if s["n"] > 1 and s["frames"] is not None]
    out = {}
    for name, test in (("2 以下", lambda x: x <= 2), ("3", lambda x: x == 3), ("4", lambda x: x == 4), ("5 以上", lambda x: x >= 5)):
        b = [s for s in rep if test(s["frames"] - (s["n"] * 2 - 1) + 3)]   # 必要な数（2 文字なら 3）にそろえた余裕で分ける
        out[name] = {"所": len(b), "落ち": sum(s["got"] < s["n"] for s in b)}
    for k in ("促音", "ん", "母音", "その他"):
        b = [s for s in sites if s["n"] > 1 and s["kind"] == k]
        out[k] = {"所": len(b), "落ち": sum(s["got"] < s["n"] for s in b), "コマ 3 未満（必要数に足りない）": sum(1 for s in b if s["frames"] is not None and s["frames"] < s["n"] * 2 - 1)}
    return out


def summary(sites, tot):
    rep = [s for s in sites if s["n"] > 1]; one = [s for s in sites if s["n"] == 1]
    d = {"線の数": None, **tot, "CER": round(tot["編集"] / tot["文字"], 4), "重なりの所": len(rep), "重なりの落ち": sum(s["got"] < s["n"] for s in rep),
         "1 文字の所": len(one), "にせの重なり": sum(s["extra"] > 0 for s in one), "重なりに関わる編集の割合": round(tot["重なりに関わる編集"] / max(tot["編集"], 1), 3),
         "区分": bins(sites)}
    rk = [s for s in rep if s["frames"] is not None]
    d["重なり：キーの上のコマ（中央値・2 以下の割合）"] = [float(np.median([s["frames"] for s in rk])) if rk else None, round(sum(s["frames"] <= 2 for s in rk) / max(len(rk), 1), 3)]
    d["重なり：隣のコマを借りた割合"] = round(sum(bool(s["borrowed"]) for s in rk) / max(len(rk), 1), 3)
    letters = {s["c"] for s in rep}
    ok = [s for s in one if s["c"] in letters and s["frames"] is not None]
    d["AUC 止まりの log（重なり 対 同じ文字の 1 文字）"] = auc([s["logr"] for s in rk], [s["logr"] for s in ok])
    d["AUC キーの上のコマ"] = auc([s["frames"] for s in rk], [s["frames"] for s in ok])
    for k in ("促音", "ん", "母音"):
        r2 = [s for s in rk if s["kind"] == k]; o2 = [s for s in ok if s["kind"] == k]
        d[f"AUC 止まりの log・{k}"] = auc([s["logr"] for s in r2], [s["logr"] for s in o2])
    return d


def mcnemar(a: list[bool], b: list[bool]) -> dict:
    """a・b：同じ所で「落ちた」か。正確な両側の検定。"""
    x = sum(p and not q for p, q in zip(a, b)); y = sum(q and not p for p, q in zip(a, b)); n = x + y
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(x, y) + 1)) / 2 ** n)
    return {"今だけ落ちた": x, "介入だけ落ちた": y, "p": round(p, 4)}


def main():
    torch.set_num_threads(4); OUT.mkdir(parents=True, exist_ok=True)
    m = load_encoder(ENC).eval(); L = lines(); res = {"モデル": ENC.name, "線": len(L)}
    # 合成：止まりの log の分布と、同じ診断
    syn = dev_items(2000); SF = [make(it["traj"]) for it in syn]
    uniq = np.concatenate([f[[0] + [i for i in range(1, len(f)) if not np.array_equal(f[i], f[i - 1])], LOGR] for f in SF])
    p99 = float(np.percentile(uniq, 99)); res["合成の止まりの log の 99% 点"] = round(p99, 3)
    SLP = run(m, SF); SG = [it["keys"] for it in syn]; SH = [greedy(lp) for lp in SLP]
    s_sites, s_tot = analyse(SF, SLP, SG, SH); res["合成"] = summary(s_sites, s_tot); res["合成"]["線の数"] = len(syn)
    # 本物：今（上限 4）と介入
    variants = {"今（上限 4）": dict(cap=4), "(a) 上限 0": dict(cap=0), "(b) 上限 8": dict(cap=8), "(c) log を切り詰め": dict(cap=4, clip=p99)}
    per = {}
    for name, kw in variants.items():
        F = [make(x[3], **kw) for x in L]; LP = run(m, F); H = [greedy(lp) for lp in LP]
        G = [min(spellings(x[2]), key=lambda g, h=h: align(h, g)[0]) for x, h in zip(L, H)]
        sites, tot = analyse(F, LP, G, H); d = summary(sites, tot); d["線の数"] = len(L)
        if name.startswith("今"):
            real_unique = np.concatenate([f[[0] + [i for i in range(1, len(f)) if not np.array_equal(f[i], f[i - 1])], LOGR] for f in F])
            d["合成の 99% 点を超える本物のコマの割合"] = round(float((real_unique > p99).mean()), 4)
            d["組ごと"] = {}
            for grp in ("文章", "続けて・練習文", "続けて・評価文", "一筆"):
                idx = {i for i, x in enumerate(L) if x[0] == grp}
                gs = [s for s in sites if s["line"] in idx]; rep = [s for s in gs if s["n"] > 1]
                d["組ごと"][grp] = {"線": len(idx), "重なり": len(rep), "落ち": sum(s["got"] < s["n"] for s in rep)}
        per[name] = (sites, G, H, d); res[name] = d
    # 介入と今の比べ：重なりの落ち（McNemar）、CER（文を単位にしたブートストラップ）
    base_sites, base_G, base_H, _ = per["今（上限 4）"]; rng = np.random.default_rng(0)
    keys = sorted({(x[0], x[1]) for x in L}); pos = {k: q for q, k in enumerate(keys)}; ps = {}
    for name in list(variants)[1:]:
        sites, G, H, _ = per[name]
        # 同じ所どうし：線の番号と始まりの位置、正解の綴りが同じときだけ比べる
        a, b = [], []
        bl = defaultdict(list); vl = defaultdict(list)
        for s in base_sites:
            if s["n"] > 1: bl[s["line"]].append(s)
        for s in sites:
            if s["n"] > 1: vl[s["line"]].append(s)
        for li in bl:
            if base_G[li] != G[li]: continue
            for s0, s1 in zip(bl[li], vl[li]): a.append(s0["got"] < s0["n"]); b.append(s1["got"] < s1["n"])
        A = np.zeros((len(keys), 4))
        for i, x in enumerate(L):
            q = pos[(x[0], x[1])]; A[q] += (align(H[i], G[i])[0], len(G[i]), align(base_H[i], base_G[i])[0], len(base_G[i]))
        B = A[rng.integers(0, len(keys), (10000, len(keys)))].sum(1); v = B[:, 0] / B[:, 1] - B[:, 2] / B[:, 3]
        p = float(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())))
        ps[name] = p
        res[name]["今との比べ"] = {"CER の差": round(float(A[:, 0].sum() / A[:, 1].sum() - A[:, 2].sum() / A[:, 3].sum()), 4),
                                "95%": np.percentile(v, [2.5, 97.5]).round(4).tolist(), "p（ブートストラップ）": round(p, 4),
                                "重なりの落ち（同じ綴りの所）": mcnemar(a, b), "比べた重なり": len(a)}
    order = sorted(ps, key=ps.get); adj, run_max = {}, 0.0
    for r, k in enumerate(order):
        run_max = max(run_max, min(1.0, ps[k] * (len(order) - r))); adj[k] = round(run_max, 4)
    for k in adj: res[k]["今との比べ"]["CER の p（Holm）"] = adj[k]
    (OUT / "enc.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
