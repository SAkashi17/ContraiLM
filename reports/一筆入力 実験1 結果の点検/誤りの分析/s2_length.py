"""2. 文の長さごとの読みの一致と、m1・m2 の差の説明。"""
import sys
from collections import Counter, defaultdict

import numpy as np

from common import ORDER, load_all, load_sents, pct, table, wilson

D, META = load_all()
sents = load_sents()


def band(r):
    n = r["info"]["n_kana"]
    return "〜10" if n <= 10 else "11〜16" if n <= 16 else "17〜20" if n <= 20 else "21〜24" if n <= 24 else "25〜"


BANDS = ["〜10", "11〜16", "17〜20", "21〜24", "25〜"]


def fband(r):
    f = sum(r["frames"])
    return "〜384" if f <= 384 else "385〜512" if f <= 512 else "513〜640" if f <= 640 else "641〜768" if f <= 768 else "769〜"


FB = ["〜384", "385〜512", "513〜640", "641〜768", "769〜"]


def by(rows, fn, keys):
    g = defaultdict(list)
    for r in rows:
        g[fn(r)].append(r)
    return [(k, sum(x["read"] for x in g[k]), len(g[k])) for k in keys if k in g]


print("## Bboth：かなの数ごとの読みの一致")
head = ["かな"] + ["m1 chunk", "m1 one", "m1 lift1", "m1 lift2", "m2 chunk", "m2 one"]
cols = [("m1", "chunk"), ("m1", "one"), ("m1", "lift1"), ("m1", "lift2"), ("m2", "chunk"), ("m2", "one")]
tab = {c: dict((k, (a, b)) for k, a, b in by(D["Bboth"][c].values(), band, BANDS)) for c in cols}
print(table(head, [[b] + [pct(*tab[c][b]) if b in tab[c] else "—" for c in cols] for b in BANDS]))

print("\n## Bboth：文節の数ごとの読みの一致")
tab = {c: dict((k, (a, b)) for k, a, b in by(D["Bboth"][c].values(), lambda r: r["info"]["n_chunks"], [1, 2, 3, 4, 5, 6])) for c in cols}
print(table(["文節"] + head[1:], [[b] + [pct(*tab[c][b]) if b in tab[c] else "—" for c in cols] for b in [2, 3, 4, 5, 6]]))

print("\n## Bboth：フレームの数（文全体の合計。one は 1 本の長さ）ごとの読みの一致")
tab = {c: dict((k, (a, b)) for k, a, b in by(D["Bboth"][c].values(), fband, FB)) for c in cols}
print(table(["フレーム"] + head[1:], [[b] + [pct(*tab[c][b]) if b in tab[c] else "—" for c in cols] for b in FB]))

print("\n## one のフレームの数（one の 1 本の長さ）で、chunk と one を同じ文で並べる（Bboth、m1＋m2）")
rows = []
for b in FB:
    for s in ("m1", "m2"):
        idx = [i for i, r in D["Bboth"][(s, "one")].items() if fband(r) == b]
        if not idx:
            continue
        rows.append([b, s, len(idx), pct(sum(D["Bboth"][(s, "chunk")][i]["read"] for i in idx), len(idx)), pct(sum(D["Bboth"][(s, "one")][i]["read"] for i in idx), len(idx)),
                     f"{np.mean([D['Bboth'][(s, 'one')][i]['enc']['edit'] / D['Bboth'][(s, 'one')][i]['enc']['n_keys'] for i in idx]):.3f}",
                     f"{np.mean([D['Bboth'][(s, 'chunk')][i]['enc']['edit'] / D['Bboth'][(s, 'chunk')][i]['enc']['n_keys'] for i in idx]):.3f}"])
print(table(["one のフレーム", "組", "文", "chunk 読みの一致", "one 読みの一致", "読み取り部の綴りの誤り率（one、文ごとの平均）", "同（chunk）"], rows))

print("\n## 全モデル：かなの数ごとの one の読みの一致（m1／m2）")
rows = []
for m in ORDER:
    for s in ("m1", "m2"):
        t = dict((k, (a, b)) for k, a, b in by(D[m][(s, "one")].values(), band, BANDS))
        rows.append([m, s] + [pct(*t[b]) if b in t else "—" for b in BANDS])
print(table(["モデル", "組"] + BANDS, rows))

print("\n## 全モデル：かなの数ごとの chunk の読みの一致（m1／m2）")
rows = []
for m in ORDER:
    for s in ("m1", "m2"):
        t = dict((k, (a, b)) for k, a, b in by(D[m][(s, "chunk")].values(), band, BANDS))
        rows.append([m, s] + [pct(*t[b]) if b in t else "—" for b in BANDS])
print(table(["モデル", "組"] + BANDS, rows))

# ---- m1 と m2 の差を、長さでそろえる（直接法の標準化）
print("\n## m1 と m2 の one の差を、長さでそろえる（m2 の成績を、m1 の文の分布に合わせ直す）")


def standardize(m, cond, fn, keys):
    r1 = {k: (a, b) for k, a, b in by(D[m][("m1", cond)].values(), fn, keys)}
    r2 = {k: (a, b) for k, a, b in by(D[m][("m2", cond)].values(), fn, keys)}
    n1 = sum(b for _, b in r1.values())
    # m2 の層ごとの割合を、m1 の層の重みで足す（m2 にない層は m1 の重みから外して、割り直す）
    w = {k: r1[k][1] for k in r1 if k in r2 and r2[k][1] > 0}
    tot = sum(w.values())
    exp = sum(w[k] * r2[k][0] / r2[k][1] for k in w) / tot
    raw1 = sum(a for a, _ in r1.values()) / n1
    raw2 = sum(a for a, _ in r2.values()) / sum(b for _, b in r2.values())
    return raw1, raw2, exp, tot / n1


rows = []
for m in ORDER:
    for cond in ("one", "chunk"):
        for name, fn, keys in (("かなの帯（5 つ）", band, BANDS), ("文節の数", lambda r: r["info"]["n_chunks"], [1, 2, 3, 4, 5, 6]),
                               ("かなの帯 × 文節の数", lambda r: (band(r), r["info"]["n_chunks"]), [(b, c) for b in BANDS for c in range(1, 7)]),
                               ("フレームの帯", fband, FB)):
            raw1, raw2, exp, cover = standardize(m, cond, fn, keys)
            rows.append([m, cond, name, f"{100 * raw1:.1f}%", f"{100 * raw2:.1f}%", f"{100 * (raw2 - raw1):+.1f}", f"{100 * exp:.1f}%", f"{100 * (exp - raw1):+.1f}", f"{100 * cover:.0f}%"])
print(table(["モデル", "入力", "そろえる軸", "m1（そのまま）", "m2（そのまま）", "差", "m2 を m1 の分布に合わせた値", "そろえたあとの差", "m1 のうち使えた文"], rows))

# ---- ロジスティック回帰（numpy の Newton 法）。read ~ 組(m2) + かな + 文節
print("\n## ロジスティック回帰：one の読みの一致 ~ 組（m2=1）＋ かなの数 ＋ 文節の数（Bboth と、ほかのモデル）")


def logit(X, y, iters=50):
    X = np.column_stack([np.ones(len(X)), X]).astype(float)
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-9 * np.eye(X.shape[1])
        w = w + np.linalg.solve(H, X.T @ (y - p))
    p = 1 / (1 + np.exp(-X @ w))
    H = X.T @ (X * (p * (1 - p))[:, None])
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return w, se


rows = []
for m in ORDER:
    for cond in ("one", "chunk"):
        rs = [(1, r) for r in D[m][("m2", cond)].values()] + [(0, r) for r in D[m][("m1", cond)].values()]
        y = np.array([float(r["read"]) for _, r in rs])
        for name, feats in (("組だけ", lambda s, r: [s]), ("組＋かな", lambda s, r: [s, r["info"]["n_kana"]]),
                            ("組＋かな＋文節", lambda s, r: [s, r["info"]["n_kana"], r["info"]["n_chunks"]]),
                            ("組＋かな＋文節＋同じキーの連続（境目以外）＋境目の重なり", lambda s, r: [s, r["info"]["n_kana"], r["info"]["n_chunks"], float(r["info"]["inner_double"]), float(r["info"]["boundary_overlap"])])):
            X = np.array([feats(s, r) for s, r in rs], dtype=float)
            w, se = logit(X, y)
            rows.append([m, cond, name, f"{w[1]:+.2f}（±{1.96 * se[1]:.2f}）", f"{np.exp(w[1]):.2f}", "  ".join(f"{v:+.3f}" for v in w[2:])])
print(table(["モデル", "入力", "入れた変数", "組（m2）の係数（95% の幅）", "オッズ比", "ほかの係数（かな、文節、…）"], rows))

# ---- m1 の中の、最小対の語の種類
print("\n## m1 の文が含む最小対の語（pair_words）")
c = Counter(w for i in range(0, 200) for w in sents[i]["pair_words"])
print(dict(c.most_common()))
print("m2 の pair_words:", Counter(len(sents[i]["pair_words"]) for i in range(400, 600)))
