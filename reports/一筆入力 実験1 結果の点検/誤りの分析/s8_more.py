"""8. 差の分解（境目の重なり・文節の中の連続）、境目をまたぐ連続のキー、最小対の語の種類、検定、参考の条件（lift1r・cut1・onep）の誤り。"""
from collections import Counter, defaultdict
from math import comb

import jaconv
import numpy as np

from common import ORDER, align, kana_to_romaji, load_all, load_sents, pct, table

D, META = load_all()
sents = load_sents()
PAIRS = [("きて", "きって", "促音"), ("いて", "いって", "促音"), ("おと", "おっと", "促音"), ("さか", "さっか", "促音"), ("いた", "いった", "促音"),
         ("おばさん", "おばあさん", "長音"), ("おじさん", "おじいさん", "長音"), ("ゆき", "ゆうき", "長音"), ("とる", "とおる", "長音"), ("とり", "とおり", "長音"),
         ("きた", "きった", "促音"), ("もと", "もっと", "促音"), ("じけん", "じっけん", "促音"), ("また", "まった", "促音"), ("している", "しっている", "促音"),
         ("おく", "おおく", "長音"), ("とく", "とおく", "長音"), ("きて", "きいて", "長音"), ("いえ", "いいえ", "長音"), ("みな", "みんな", "撥音")]
SHORT = {a for a, b, _ in PAIRS}
LONG = {b for a, b, _ in PAIRS}
OTHER = {}
for a, b, _ in PAIRS:
    OTHER.setdefault(a, []).append(b)
    OTHER.setdefault(b, []).append(a)


def fisher(a, b, c, d):
    """2×2 の Fisher の正確検定（両側）。[[a, b], [c, d]]"""
    n = a + b + c + d
    r1, c1 = a + b, a + c

    def p(x):
        return comb(r1, x) * comb(n - r1, c1 - x) / comb(n, c1)
    p0 = p(a)
    return min(1.0, sum(p(x) for x in range(max(0, c1 - (n - r1)), min(r1, c1) + 1) if p(x) <= p0 * (1 + 1e-9)))


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def bounds_keys(i, sp):
    whole = kana_to_romaji("".join(c["reading"] for c in sents[i]["chunks"]), sp)
    n = len(sents[i]["chunks"])
    return whole, [len(whole) - len(kana_to_romaji("".join(c["reading"] for c in sents[i]["chunks"][j:]), sp)) for j in range(1, n)]


def pred_keys(pred_r, sp):
    try:
        return kana_to_romaji(jaconv.kata2hira(pred_r), sp)
    except Exception:
        return None


def klass(r):
    bo, idb = r["info"]["boundary_overlap"], r["info"]["inner_double"]
    return "境目の重なりあり" if bo else "境目の重なりなし・文節の中の連続あり" if idb else "同じキーの連続なし"


KL = ["境目の重なりあり", "境目の重なりなし・文節の中の連続あり", "同じキーの連続なし"]

print("## chunk と one の差を、文の種類で分ける（差のうち、どの種類の文が何ポイントぶんか）")
rows = []
for m in ORDER:
    for s in ("m1", "m2"):
        c, o = D[m][(s, "chunk")], D[m][(s, "one")]
        tot = (sum(r["read"] for r in c.values()) - sum(r["read"] for r in o.values())) / 2.0
        row = [m, s, f"{tot:+.1f}"]
        for k in KL:
            idx = [i for i in o if klass(o[i]) == k]
            kc, ko = sum(c[i]["read"] for i in idx), sum(o[i]["read"] for i in idx)
            b = sum(c[i]["read"] and not o[i]["read"] for i in idx)
            cc = sum(o[i]["read"] and not c[i]["read"] for i in idx)
            row += [len(idx), f"{100 * kc / len(idx):.1f}% → {100 * ko / len(idx):.1f}%", f"{(kc - ko) / 2.0:+.1f}", f"{mcnemar(b, cc):.4f}"]
        rows.append(row)
head = ["モデル", "組", "chunk − one（ポイント）"]
for k in KL:
    head += [f"{k}：文", "chunk → one", "差への寄与（ポイント）", "p（McNemar。事後の見方）"]
print(table(head, rows))

print("\n## 境目の重なりのある文／ない文の one の読みの一致の差（Fisher の正確検定。事後の見方）")
rows = []
for m in ORDER:
    for s in ("m1", "m2"):
        o = D[m][(s, "one")]
        y = [r for r in o.values() if r["info"]["boundary_overlap"]]
        n = [r for r in o.values() if not r["info"]["boundary_overlap"]]
        a, b = sum(r["read"] for r in y), len(y) - sum(r["read"] for r in y)
        c, d = sum(r["read"] for r in n), len(n) - sum(r["read"] for r in n)
        rows.append([m, s, pct(a, a + b), pct(c, c + d), f"{fisher(a, b, c, d):.4f}"])
print(table(["モデル", "組", "境目の重なりあり", "なし", "p"], rows))

print("\n## m1 と m2 の one の差を、文の種類（境目の重なり × 文節の中の連続の 4 種類）でそろえる")
rows = []
for m in ORDER:
    for cond in ("one", "chunk"):
        r1, r2 = D[m][("m1", cond)], D[m][("m2", cond)]
        kk = lambda r: (r["info"]["boundary_overlap"], r["info"]["inner_double"])   # noqa: E731
        g1, g2 = defaultdict(list), defaultdict(list)
        for r in r1.values():
            g1[kk(r)].append(r["read"])
        for r in r2.values():
            g2[kk(r)].append(r["read"])
        exp = sum(len(g1[k]) * np.mean(g2[k]) for k in g1) / 200
        raw1, raw2 = np.mean([r["read"] for r in r1.values()]), np.mean([r["read"] for r in r2.values()])
        rows.append([m, cond, f"{100 * raw1:.1f}%", f"{100 * raw2:.1f}%", f"{100 * (raw2 - raw1):+.1f}", f"{100 * exp:.1f}%", f"{100 * (raw2 - exp):+.1f}", f"{100 * (exp - raw1):+.1f}"])
print(table(["モデル", "入力", "m1", "m2", "差", "m2 の種類ごとの成績を m1 の文の割合に当てはめた値", "文の種類の割合で説明できるぶん", "同じ種類の中の差（説明できないぶん）"], rows))

print("\n## 境目をまたぐ連続のキーごと（one。Bboth、m1＋m2）")
tab = defaultdict(lambda: [0, 0, 0])
for s in ("m1", "m2"):
    for i, r in D["Bboth"][(s, "one")].items():
        whole, bk = bounds_keys(i, r["sp"])
        st_e = {gi: op for op, gi, pi in align(whole, r["enc"]["greedy"][0]) if op != "I"}
        pk = pred_keys(r["pred_r"], r["sp"])
        st_p = {gi: op for op, gi, pi in align(whole, pk) if op != "I"}
        for j in bk:
            if whole[j] == whole[j - 1]:
                t = tab[whole[j] * 2]
                t[0] += 1
                t[1] += st_e.get(j) == "=" and st_e.get(j - 1) == "="
                t[2] += st_p.get(j) == "=" and st_p.get(j - 1) == "="
print(table(["キー", "数", "読み取り部（greedy）が読めた", "一体型で保たれた"], [[k, v[0], pct(v[1], v[0]), pct(v[2], v[0])] for k, v in sorted(tab.items(), key=lambda kv: -kv[1][0])]))

print("\n## 文節の中の連続のキーごと（Bboth、m1＋m2。one と chunk）")
tab = defaultdict(lambda: [0, 0, 0])
for s in ("m1", "m2"):
    for cond, col in (("one", 1), ("chunk", 2)):
        for i, r in D["Bboth"][(s, cond)].items():
            whole, bk = bounds_keys(i, r["sp"])
            pk = pred_keys(r["pred_r"], r["sp"])
            st_p = {gi: op for op, gi, pi in align(whole, pk) if op != "I"}
            for j in range(1, len(whole)):
                if whole[j] == whole[j - 1] and j not in bk:
                    t = tab[whole[j] * 2]
                    if cond == "one":
                        t[0] += 1
                    t[col] += st_p.get(j) == "=" and st_p.get(j - 1) == "="
print(table(["キー", "数", "one で保たれた", "chunk で保たれた"], [[k, v[0], pct(v[1], v[0]), pct(v[2], v[0])] for k, v in sorted(tab.items(), key=lambda kv: -kv[1][0])]))

# 最小対の語の種類（m1）
print("\n## m1：文が含む最小対の語が「短い方」（きて・いえ・している…）か「長い方」（きって・いった・みんな…）か")
rows = []
for m in ("A", "B0", "Bllm", "ctlnew", "Bboth"):
    g = defaultdict(list)
    for i in range(200):
        pw = set(sents[i]["pair_words"])
        k = "長い方だけ" if pw <= LONG else "短い方だけ" if pw <= SHORT else "両方"
        g[k].append(i)
    for k in ("短い方だけ", "長い方だけ", "両方"):
        idx = g[k]
        if not idx:
            continue
        row = [m, k, len(idx)]
        for cond in ("chunk", "one"):
            rs = [D[m][("m1", cond)][i] for i in idx]
            sw = 0
            for r in rs:
                reading = "".join(c["reading"] for c in sents[r["idx"]]["chunks"])
                cands = set()
                for w in sents[r["idx"]]["pair_words"]:
                    for o in OTHER.get(w, []):
                        st = 0
                        while True:
                            kk = reading.find(w, st)
                            if kk < 0:
                                break
                            cands.add(jaconv.hira2kata(reading[:kk] + o + reading[kk + len(w):]))
                            st = kk + 1
                sw += r["pred_r"] in cands
            row += [pct(sum(r["read"] for r in rs), len(rs)), sw]
        rows.append(row)
print(table(["モデル", "最小対の語", "文", "chunk 読みの一致", "chunk で組のもう一方になった文", "one 読みの一致", "one で組のもう一方になった文"], rows))

# 参考の条件の誤り
print("\n## 参考の条件（lift1r・cut1・onep）の誤りの中身（Bboth と Bllm、m1。キーの単位）")


def key_ops(r):
    whole, bk = bounds_keys(r["idx"], r["sp"])
    pk = pred_keys(r["pred_r"], r["sp"])
    out = Counter()
    if pk is None:
        return out
    for op, gi, pi in align(whole, pk):
        if op == "=":
            continue
        if op == "D":
            k = whole[gi]
            run = (gi > 0 and whole[gi - 1] == k) or (gi + 1 < len(whole) and whole[gi + 1] == k)
            out["連続が減った" if run else "抜けた"] += 1
        elif op == "I":
            k = pk[pi]
            run = (gi > 0 and whole[gi - 1] == k) or (gi < len(whole) and whole[gi] == k)
            out["同じキーが増えた" if run else "入った"] += 1
        else:
            out["置き換え"] += 1
    return out


KO = ["連続が減った", "同じキーが増えた", "抜けた", "入った", "置き換え"]
rows = []
for m in ("Bllm", "Bboth"):
    for cond in ("one", "lift1", "lift1r", "cut1", "onep"):
        rs = list(D[m][("m1", cond)].values())
        tot = Counter()
        for r in rs:
            tot += key_ops(r)
        n = sum(tot.values())
        nk = sum(r["enc"]["n_keys_joined"] for r in rs)
        rows.append([m, cond, pct(sum(r["read"] for r in rs), len(rs)), f"{sum(r['edit'] for r in rs) / sum(r['n_gold'] for r in rs):.3f}", n] + [tot.get(k, 0) for k in KO]
                    + [f"{sum(r['enc']['edit_joined'] for r in rs) / nk:.3f}", f"{np.mean([len(r['pred_r']) - len(r['gold_r']) for r in rs]):+.2f}"])
print(table(["モデル", "条件", "読みの一致", "読みの文字誤り率", "誤りのキー（全部の文）"] + KO + ["読み取り部の綴りの誤り率（つないだ値）", "予測の長さ − 正解の長さ（かな、平均）"], rows))

# onep：入れた止まりの数と、同じキーが増えた数
print("\n## onep：入れた止まりの記録（proc）と、one からの変化（Bboth、m1）")
ex = D["Bboth"][("m1", "onep")][0]["proc"]
print("proc の例:", str(ex)[:400])
rows = []
o, p = D["Bboth"][("m1", "one")], D["Bboth"][("m1", "onep")]
g = defaultdict(list)
for i in p:
    pr = p[i]["proc"] or {}
    n = len(pr.get("at", pr.get("pauses", []))) if isinstance(pr, dict) else 0
    g[n].append(i)
for n in sorted(g):
    idx = g[n]
    rows.append([n, len(idx), pct(sum(o[i]["read"] for i in idx), len(idx)), pct(sum(p[i]["read"] for i in idx), len(idx)),
                 f"{np.mean([key_ops(p[i])['同じキーが増えた'] for i in idx]):.2f}", f"{np.mean([key_ops(o[i])['同じキーが増えた'] for i in idx]):.2f}"])
print(table(["入れた止まりの数", "文", "one", "onep", "同じキーが増えた数（onep、1 文あたり）", "同（one）"], rows))

print("\n## 例：onep で外れた文（Bboth、one では当たっていた文から 8 つ）")
ids = sorted(i for i in o if o[i]["read"] and not p[i]["read"])[:8]
print(table(["番号", "正解の読み", "onep の予測", "読み取り部の綴り（onep）"], [[i, p[i]["gold_r"], p[i]["pred_r"], p[i]["enc"]["greedy"][0]] for i in ids]))

print("\n## 例：cut1・lift1r で外れた文（Bboth、one では当たっていた文から 5 つずつ）")
for cond in ("cut1", "lift1r"):
    q = D["Bboth"][("m1", cond)]
    ids = sorted(i for i in o if o[i]["read"] and not q[i]["read"])[:5]
    print(table(["条件", "番号", "正解の読み", "予測", "読み取り部の綴り（なぞりごと）", "加工の記録"], [[cond, i, q[i]["gold_r"], q[i]["pred_r"], " | ".join(q[i]["enc"]["greedy"]), str(q[i]["proc"])[:120]] for i in ids]))
