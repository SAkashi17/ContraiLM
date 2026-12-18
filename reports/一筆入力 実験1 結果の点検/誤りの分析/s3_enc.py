"""3. 読み取り部だけの綴り（enc）が合っていた文／外れた文で分けた、一体型の読みの一致。"""
from collections import Counter, defaultdict

import numpy as np

from common import ORDER, load_all, pct, table

D, META = load_all()


def ebucket(r):
    e = r["enc"]["edit"]
    return "0（全部合った）" if e == 0 else "1" if e == 1 else "2" if e == 2 else "3〜4" if e <= 4 else "5〜"


EB = ["0（全部合った）", "1", "2", "3〜4", "5〜"]

print("## 読み取り部の綴りの誤りの数（文全体）ごとの、一体型の読みの一致")
rows = []
for m in ORDER:
    for key in (("m1", "chunk"), ("m1", "one"), ("m2", "chunk"), ("m2", "one"), ("m1", "lift1"), ("m1", "lift2")):
        g = defaultdict(list)
        for r in D[m][key].values():
            g[ebucket(r)].append(r)
        rows.append([m, key[0], key[1]] + [pct(sum(x["read"] for x in g[b]), len(g[b])) for b in EB])
print(table(["モデル", "組", "入力"] + [f"綴りの誤り {b}" for b in EB], rows))

print("\n## 4 つのます（読み取り部の綴りが全部合った × 一体型の読みが合った）")
rows = []
for m in ORDER:
    for key in (("m1", "chunk"), ("m1", "one"), ("m2", "chunk"), ("m2", "one")):
        rs = list(D[m][key].values())
        a = sum(r["enc"]["all_exact"] and r["read"] for r in rs)
        b = sum(r["enc"]["all_exact"] and not r["read"] for r in rs)
        c = sum((not r["enc"]["all_exact"]) and r["read"] for r in rs)
        d = sum((not r["enc"]["all_exact"]) and not r["read"] for r in rs)
        rows.append([m, key[0], key[1], a, b, c, d, pct(a, a + b), pct(c, c + d)])
print(table(["モデル", "組", "入力", "綴り○ 読み○", "綴り○ 読み×", "綴り× 読み○", "綴り× 読み×", "綴り○のときの読みの一致", "綴り×のときの読みの一致"], rows))

# 読み取り部の綴りの誤りの数の分布（one と chunk）
print("\n## 読み取り部の綴りの誤りの数の分布（文の数）")
rows = []
for m in ("A", "Bboth"):
    for key in (("m1", "chunk"), ("m1", "one"), ("m2", "chunk"), ("m2", "one")):
        c = Counter(ebucket(r) for r in D[m][key].values())
        rs = list(D[m][key].values())
        rows.append([m + ("（古い読み取り部）" if m == "A" else "（新しい読み取り部）"), key[0], key[1]] + [c.get(b, 0) for b in EB]
                    + [f"{np.mean([r['enc']['edit'] for r in rs]):.2f}", f"{np.median([r['enc']['ctc_score'] for r in rs]):.2f}"])
print(table(["読み取り部", "組", "入力"] + EB + ["誤りの数の平均", "正解の読みの CTC の点数（中央値）"], rows))

# 同じ文で、chunk と one の読み取り部の誤りの数を比べる
print("\n## 同じ文で、読み取り部の綴りの誤りの数：one − chunk（新しい読み取り部＝Bboth の行）")
for s in ("m1", "m2"):
    diff = [D["Bboth"][(s, "one")][i]["enc"]["edit"] - D["Bboth"][(s, "chunk")][i]["enc"]["edit"] for i in D["Bboth"][(s, "one")]]
    print(s, "one の方が多い", sum(d > 0 for d in diff), "同じ", sum(d == 0 for d in diff), "one の方が少ない", sum(d < 0 for d in diff), "平均の差", round(float(np.mean(diff)), 2))

# 読み取り部の誤りの数が同じ文どうしで、chunk と one の一体型の成績を比べる（読み取り部の成績をそろえたら差は消えるか）
print("\n## 読み取り部の誤りの数でそろえた、chunk と one の読みの一致（Bboth、m1＋m2）")
rows = []
for b in EB:
    row = [b]
    for cond in ("chunk", "one"):
        rs = [r for s in ("m1", "m2") for r in D["Bboth"][(s, cond)].values() if ebucket(r) == b]
        row.append(pct(sum(r["read"] for r in rs), len(rs)))
    rows.append(row)
print(table(["読み取り部の綴りの誤り", "chunk", "one"], rows))

# one の成績を、chunk の「誤りの数ごとの成績」で予測する（読み取り部の誤りの増え方だけで説明できるか）
print("\n## 「one の読み取り部の誤りの分布」に「chunk の誤りの数ごとの成績」を当てはめた予測")
rows = []
for m in ORDER:
    for s in ("m1", "m2"):
        rate = {}
        for e in range(0, 40):
            rs = [r for r in D[m][(s, "chunk")].values() if min(r["enc"]["edit"], 5) == e]
            if rs:
                rate[e] = sum(r["read"] for r in rs) / len(rs)
        one = list(D[m][(s, "one")].values())
        pred = np.mean([rate.get(min(r["enc"]["edit"], 5), 0.0) for r in one])
        act = np.mean([r["read"] for r in one])
        ch = np.mean([r["read"] for r in D[m][(s, "chunk")].values()])
        rows.append([m, s, f"{100 * ch:.1f}%", f"{100 * pred:.1f}%", f"{100 * act:.1f}%", f"{100 * (act - pred):+.1f}"])
print(table(["モデル", "組", "chunk の実際", "one の予測（読み取り部の誤りの増え方だけ）", "one の実際", "実際 − 予測"], rows))

# CTC の点数（正解の読みの点数）と一体型
print("\n## 正解の読みの CTC の点数（文ごと）の四分位ごとの、一体型の読みの一致（Bboth の one、m1＋m2）")
rs = [r for s in ("m1", "m2") for r in D["Bboth"][(s, "one")].values()]
sc = np.array([r["enc"]["ctc_score"] for r in rs])
qs = np.quantile(sc, [0.25, 0.5, 0.75])
rows = []
for name, lo, hi in (("下位 25%", -1e9, qs[0]), ("25〜50%", qs[0], qs[1]), ("50〜75%", qs[1], qs[2]), ("上位 25%", qs[2], 1e9)):
    sel = [r for r in rs if lo < r["enc"]["ctc_score"] <= hi]
    rows.append([name, f"{lo:.1f}〜{hi:.1f}", pct(sum(r["read"] for r in sel), len(sel)), pct(sum(r["read3"] for r in sel), len(sel))])
print(table(["点数の帯", "範囲", "読みの一致", "上位 3 件に正解"], rows))
