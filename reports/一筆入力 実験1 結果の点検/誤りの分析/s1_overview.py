"""1. 全体の確認：行の数、指紋の一致、summary と rows の一致、モデル × 条件の読みの一致、m1 と m2 の文の性質。"""
from collections import Counter

import numpy as np

from common import ORDER, load_all, load_sents, pct, table

D, META = load_all()
sents = load_sents()

print("## 行の数と α")
for m in ORDER:
    print(m, {k: (len(v), sorted({r["alpha"] for r in v.values()})) for k, v in D[m].items()})

print("\n## 指紋（fp）がモデルの間で同じか")
for key in D["Bboth"]:
    for m in ORDER:
        if key not in D[m]:
            print("  ない:", m, key)
            continue
        bad = [i for i in D["Bboth"][key] if D[m][key][i]["fp"] != D["Bboth"][key][i]["fp"]]
        same_gold = all(D[m][key][i]["gold_r"] == D["Bboth"][key][i]["gold_r"] for i in D["Bboth"][key])
        if bad or not same_gold:
            print("  食い違い:", m, key, len(bad), same_gold)
print("  （食い違いの行が出ていなければ、全部同じ）")

print("\n## summary と rows の一致（読みの一致の数）")
ok = True
for m in ORDER:
    for (s, c), rows in D[m].items():
        k = sum(r["read"] for r in rows.values())
        ks = META[m]["summary"][s][c]["all"]["read_k"]
        if k != ks:
            ok = False
            print("  食い違い", m, s, c, k, ks)
print("  一致" if ok else "  食い違いあり")

print("\n## 読みの一致（モデル × 条件）")
conds = [("m1", "chunk"), ("m1", "one"), ("m1", "lift1"), ("m1", "lift2"), ("m1", "lift1r"), ("m1", "cut1"), ("m1", "onep"), ("m2", "chunk"), ("m2", "one")]
rows = []
for m in ORDER:
    rows.append([m] + [pct(sum(r["read"] for r in D[m][k].values()), len(D[m][k])) if k in D[m] else "—" for k in conds])
print(table(["モデル"] + [f"{s} {c}" for s, c in conds], rows))

print("\n## 上位 3 件に正しい読み（read3）")
rows = []
for m in ORDER:
    rows.append([m] + [pct(sum(r["read3"] for r in D[m][k].values()), len(D[m][k])) if k in D[m] else "—" for k in conds])
print(table(["モデル"] + [f"{s} {c}" for s, c in conds], rows))

print("\n## 読み取り部だけ：綴りが全部合った文の割合（enc.all_exact）と綴りの文字誤り率")
rows = []
for m in ORDER:
    row = [m]
    for k in conds:
        if k not in D[m]:
            row.append("—"); continue
        rs = list(D[m][k].values())
        ex = sum(r["enc"]["all_exact"] for r in rs)
        cer = sum(r["enc"]["edit"] for r in rs) / sum(r["enc"]["n_keys"] for r in rs)
        row.append(f"{100 * ex / len(rs):.1f}%／{cer:.3f}")
    rows.append(row)
print(table(["モデル"] + [f"{s} {c}" for s, c in conds], rows))

print("\n## m1 と m2 の文の性質（Bboth の one の行の info から）")
def prof(setname):
    rs = list(D["Bboth"][(setname, "one")].values())
    n = len(rs)
    nk = np.array([r["info"]["n_kana"] for r in rs])
    nc = np.array([r["info"]["n_chunks"] for r in rs])
    fr = np.array([r["frames"][0] for r in rs])
    nkeys = np.array([r["enc"]["n_keys"] for r in rs])
    out = {"n": n, "かな 平均": round(nk.mean(), 2), "かな 中央": float(np.median(nk)), "かな 最大": int(nk.max()),
           "文節 平均": round(nc.mean(), 2), "キー 平均": round(nkeys.mean(), 1), "フレーム 平均": round(fr.mean(), 1), "フレーム 中央": float(np.median(fr)),
           "フレーム 最大": int(fr.max())}
    for k in ("kana6_24", "boundary_overlap", "romaji_mismatch", "pair", "inner_double", "read_in_train", "near_train"):
        out[k] = sum(bool(r["info"][k]) for r in rs)
    out["hepburn"] = sum(r["sp"] == "hepburn" for r in rs)
    out["over_cap"] = sum(r["over_cap"] for r in rs)
    out["ctx_over"] = sum(r["ctx_over"] for r in rs)
    out["band"] = dict(sorted(Counter(("<=5" if r["info"]["n_kana"] <= 5 else ">=25") if r["info"]["band"] == "other" else r["info"]["band"] for r in rs).items()))
    out["n_chunks"] = dict(sorted(Counter(r["info"]["n_chunks"] for r in rs).items()))
    return out
p1, p2 = prof("m1"), prof("m2")
print(table(["項目", "m1", "m2"], [[k, p1[k], p2[k]] for k in p1]))

# 文の並び：line（もとのコーパスの行番号）や pair_words の分布が、番号で変わるか
print("\n## 評価文 800 の並び（100 文ごと）")
rows = []
for a in range(0, 800, 100):
    ss = sents[a:a + 100]
    nk = [sum(len(c["reading"]) for c in s["chunks"]) for s in ss]
    rows.append([f"{a}〜{a + 99}", round(float(np.mean(nk)), 2), round(float(np.mean([len(s['chunks']) for s in ss])), 2),
                 sum(bool(s.get("pair_words")) for s in ss), sorted({k for s in ss for k in s})])
print(table(["番号", "かな 平均", "文節 平均", "pair_words のある文", "キー"], rows))
