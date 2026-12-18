"""9. 正解のかなの種類ごとの誤り率（促音・撥音・長音に偏っているか）と、まとめ用の数字。"""
from collections import Counter, defaultdict
from math import comb

import numpy as np

from common import ORDER, align, kana_to_romaji, load_all, load_sents, pct, table, wilson

D, META = load_all()
sents = load_sents()
VOW = "アイウエオ"
ROW = {}
for v, chars in zip("aiueo", ["アカサタナハマヤラワガザダバパァャ", "イキシチニヒミリギジヂビピィ", "ウクスツヌフムユルグズヅブプゥュヴ", "エケセテネヘメレゲゼデベペェ", "オコソトノホモヨロヲゴゾドボポォョ"]):
    for ch in chars:
        ROW[ch] = v
V2K = dict(zip("aiueo", VOW))


def classes(gold, bounds):
    """正解の読みの各かな → 種類。"""
    out = []
    for i, ch in enumerate(gold):
        prev = gold[i - 1] if i else ""
        if ch == "ッ":
            c = "促音（ッ）"
        elif ch == "ン":
            c = "撥音（ン）"
        elif ch == "ー":
            c = "長音記号（ー）"
        elif ch in VOW and prev and ROW.get(prev) and V2K[ROW[prev]] == ch:
            c = "直前と同じ母音のかな・文節の頭（は＋あ…）" if i in bounds else "直前と同じ母音のかな・文節の中（おお、いい、うう）"
        elif ch in VOW:
            c = "そのほかの母音のかな（おう、えい、語頭など）"
        else:
            c = "そのほかのかな"
        out.append(c)
    return out


CL = ["促音（ッ）", "撥音（ン）", "直前と同じ母音のかな・文節の中（おお、いい、うう）", "直前と同じ母音のかな・文節の頭（は＋あ…）", "そのほかの母音のかな（おう、えい、語頭など）", "そのほかのかな", "長音記号（ー）"]


def kana_bounds(i):
    out, n = set(), 0
    for c in sents[i]["chunks"][:-1]:
        n += len(c["reading"])
        out.add(n)
    return out


print("## 正解のかなの種類ごとの誤り率（そのかなが、予測で脱落または置き換えになった割合。全部の文）")
rows = []
for m in ("A", "B0", "Bllm", "ctlnew", "Bboth"):
    for s in ("m1", "m2"):
        tab = {c: defaultdict(lambda: [0, 0, 0]) for c in ("chunk", "one")}
        for cond in ("chunk", "one"):
            for i, r in D[m][(s, cond)].items():
                cls = classes(r["gold_r"], kana_bounds(i))
                st = {gi: op for op, gi, pi in align(r["gold_r"], r["pred_r"]) if op != "I"}
                for gi, c in enumerate(cls):
                    t = tab[cond][c]
                    t[0] += 1
                    t[1] += st[gi] == "D"
                    t[2] += st[gi] == "S"
        for c in CL:
            a, b = tab["chunk"][c], tab["one"][c]
            if a[0] < 5:
                continue
            rows.append([m, s, c, a[0], f"{100 * (a[1] + a[2]) / a[0]:.1f}%（脱落 {a[1]}、置き換え {a[2]}）", f"{100 * (b[1] + b[2]) / b[0]:.1f}%（脱落 {b[1]}、置き換え {b[2]}）",
                         f"{((b[1] + b[2]) / b[0]) / max((a[1] + a[2]) / a[0], 1e-9):.1f} 倍"])
print(table(["モデル", "組", "正解のかなの種類", "かなの数", "chunk の誤り率", "one の誤り率", "one ÷ chunk"], rows))

# 誤りの全体に占める割合（Bboth）
print("\n## Bboth：かなの誤り（脱落＋置き換え）のうち、種類ごとの割合")
rows = []
for s in ("m1", "m2"):
    for cond in ("chunk", "one"):
        cnt, base = Counter(), Counter()
        for i, r in D["Bboth"][(s, cond)].items():
            cls = classes(r["gold_r"], kana_bounds(i))
            st = {gi: op for op, gi, pi in align(r["gold_r"], r["pred_r"]) if op != "I"}
            for gi, c in enumerate(cls):
                base[c] += 1
                if st[gi] in ("D", "S"):
                    cnt[c] += 1
        n, nb = sum(cnt.values()), sum(base.values())
        rows.append([s, cond, n] + [f"{100 * cnt[c] / n:.0f}%（かな全体では {100 * base[c] / nb:.1f}%）" for c in CL[:6]])
print(table(["組", "入力", "誤りのかな"] + CL[:6], rows))

# まとめ用：区間
print("\n## まとめ用：Bboth の読みの一致と Wilson の 95% 区間")
rows = []
for key in (("m1", "chunk"), ("m1", "one"), ("m2", "chunk"), ("m2", "one")):
    rs = list(D["Bboth"][key].values())
    k = sum(r["read"] for r in rs)
    lo, hi = wilson(k, len(rs))
    rows.append([key[0], key[1], pct(k, len(rs)), f"{100 * lo:.1f}〜{100 * hi:.1f}%"])
print(table(["組", "入力", "読みの一致", "95% 区間"], rows))


def fisher(a, b, c, d):
    n = a + b + c + d
    r1, c1 = a + b, a + c
    p = lambda x: comb(r1, x) * comb(n - r1, c1 - x) / comb(n, c1)   # noqa: E731
    p0 = p(a)
    return min(1.0, sum(p(x) for x in range(max(0, c1 - (n - r1)), min(r1, c1) + 1) if p(x) <= p0 * (1 + 1e-9)))


print("\n## m1 と m2 の one の差（対応のない比較。Fisher の正確検定。事後の見方）")
rows = []
for m in ORDER:
    for cond in ("one", "chunk"):
        a = sum(r["read"] for r in D[m][("m1", cond)].values())
        c = sum(r["read"] for r in D[m][("m2", cond)].values())
        rows.append([m, cond, pct(a, 200), pct(c, 200), f"{(c - a) / 2:+.1f}", f"{fisher(a, 200 - a, c, 200 - c):.4f}"])
print(table(["モデル", "入力", "m1", "m2", "差（ポイント）", "p"], rows))

# one と chunk の差（m2、境目の重なりのない文）
print("\n## Bboth：境目の重なりのない文だけで、chunk と one（McNemar）")
for s in ("m1", "m2"):
    c, o = D["Bboth"][(s, "chunk")], D["Bboth"][(s, "one")]
    idx = [i for i in o if not o[i]["info"]["boundary_overlap"]]
    b = sum(c[i]["read"] and not o[i]["read"] for i in idx)
    cc = sum(o[i]["read"] and not c[i]["read"] for i in idx)
    n = b + cc
    p = min(1.0, 2 * sum(comb(n, j) for j in range(min(b, cc) + 1)) / 2 ** n)
    print(s, len(idx), "chunk", pct(sum(c[i]["read"] for i in idx), len(idx)), "one", pct(sum(o[i]["read"] for i in idx), len(idx)), f"chunk だけ○ {b}、one だけ○ {cc}、p={p:.4f}")
    idx = [i for i in o if not o[i]["info"]["boundary_overlap"] and not o[i]["info"]["inner_double"]]
    b = sum(c[i]["read"] and not o[i]["read"] for i in idx)
    cc = sum(o[i]["read"] and not c[i]["read"] for i in idx)
    n = b + cc
    p = min(1.0, 2 * sum(comb(n, j) for j in range(min(b, cc) + 1)) / 2 ** n)
    print(s, "同じキーの連続がない文", len(idx), "chunk", pct(sum(c[i]["read"] for i in idx), len(idx)), "one", pct(sum(o[i]["read"] for i in idx), len(idx)), f"chunk だけ○ {b}、one だけ○ {cc}、p={p:.4f}")

# α を決める組（alpha）は一般の文だけか
print("\n## α を決めた組（700〜799）の文の種類")
print("pair_words のある文:", sum(bool(sents[i].get("pair_words")) for i in range(700, 800)), "／100")
print("Bboth の α の表（one）:", {k: (v["read"], round(v["cer"], 4)) for k, v in META["Bboth"]["alpha"]["one"]["table"].items()})
print("Bboth の α の表（chunk）:", {k: (v["read"], round(v["cer"], 4)) for k, v in META["Bboth"]["alpha"]["chunk"]["table"].items()})
