"""5. 読み取り部だけ（greedy の綴り）の誤りの種類。同じキーの連続を、読み取り部がどれだけ読めているか。位置ごとの誤り。"""
from collections import Counter, defaultdict

import numpy as np

from common import ORDER, align, kana_to_romaji, load_all, load_sents, pct, table

D, META = load_all()
sents = load_sents()


def bounds_keys(i, sp):
    whole = kana_to_romaji("".join(c["reading"] for c in sents[i]["chunks"]), sp)
    n = len(sents[i]["chunks"])
    return whole, [len(whole) - len(kana_to_romaji("".join(c["reading"] for c in sents[i]["chunks"][j:]), sp)) for j in range(1, n)]


def enc_ops(r):
    """読み取り部の greedy の綴りと、目標の綴りの対応。返り値は [(op, kind, 文全体での位置（0〜1）, 連続の所か, 境目をまたぐ連続か)] と、連続ごとの成否。
    one は文全体、chunk はなぞりごと（文節ごと）に比べる。"""
    i, sp = r["idx"], r["sp"]
    whole, bk = bounds_keys(i, sp)
    greedy = r["enc"]["greedy"]
    if r["cond"] == "chunk":
        targets = [c[sp] for c in sents[i]["chunks"]]
    elif r["cond"] == "one":
        targets = [whole]
    else:
        return None
    ops, runs = [], []
    off = 0
    total = sum(len(t) for t in targets)
    for t, g in zip(targets, greedy):
        al = align(t, g)
        stat = {gi: op for op, gi, pi in al if op != "I"}
        for op, gi, pi in al:
            if op == "=":
                continue
            if op == "D":
                run = (gi > 0 and t[gi - 1] == t[gi]) or (gi + 1 < len(t) and t[gi + 1] == t[gi])
                kind = "連続が減った" if run else "抜けた"
            elif op == "I":
                run = (gi > 0 and t[gi - 1] == g[pi]) or (gi < len(t) and t[gi] == g[pi])
                kind = "連続が増えた" if run else "入った"
            else:
                kind = "置き換え"
            ops.append((op, kind, (off + min(gi, len(t) - 1)) / max(total - 1, 1)))
        for j in range(1, len(t)):
            if t[j] == t[j - 1]:
                is_b = r["cond"] == "one" and j in bk
                runs.append((is_b, stat.get(j) == "=" and stat.get(j - 1) == "="))
        off += len(t)
    return ops, runs, total


print("## 読み取り部だけ（greedy の綴り）：誤りの種類（全部の文。キーの数に対する割合）")
KIN = ["連続が減った", "連続が増えた", "抜けた", "入った", "置き換え"]
rows = []
for m, name in (("A", "古い読み取り部"), ("Bboth", "新しい読み取り部")):
    for key in (("m1", "chunk"), ("m1", "one"), ("m2", "chunk"), ("m2", "one")):
        ops, runs, tot = [], [], 0
        for r in D[m][key].values():
            o, ru, t = enc_ops(r)
            ops += o; runs += ru; tot += t
        c = Counter(k for _, k, _ in ops)
        third = Counter("前" if p < 1 / 3 else "中" if p < 2 / 3 else "後" for _, _, p in ops)
        inn = [ok for b, ok in runs if not b]
        bd = [ok for b, ok in runs if b]
        rows.append([name, key[0], key[1], tot, len(ops), f"{len(ops) / tot:.3f}"] + [f"{c.get(k, 0)}（{100 * c.get(k, 0) / max(len(ops), 1):.0f}%）" for k in KIN]
                    + [f"{third['前']}／{third['中']}／{third['後']}", pct(sum(inn), len(inn)), pct(sum(bd), len(bd)) if bd else "—"])
print(table(["読み取り部", "組", "入力", "キー", "誤り", "誤り率"] + KIN + ["位置 前／中／後（数）", "文節の中の連続を読めた", "境目をまたぐ連続を読めた"], rows))

# 連続を除いたら、one と chunk の読み取り部の誤り率はどれだけ違うか
print("\n## 連続の増減を除いた誤り率（読み取り部だけ）")
rows = []
for m, name in (("A", "古い読み取り部"), ("Bboth", "新しい読み取り部")):
    for s in ("m1", "m2"):
        row = [name, s]
        for cond in ("chunk", "one"):
            ops, tot = [], 0
            for r in D[m][(s, cond)].values():
                o, ru, t = enc_ops(r)
                ops += o; tot += t
            non = sum(k not in ("連続が減った", "連続が増えた") for _, k, _ in ops)
            row += [f"{len(ops) / tot:.3f}", f"{non / tot:.3f}", f"{(len(ops) - non) / tot:.3f}"]
        rows.append(row)
print(table(["読み取り部", "組", "chunk 全部", "chunk 連続以外", "chunk 連続", "one 全部", "one 連続以外", "one 連続"], rows))

# 位置ごとの誤り率（one、10 等分）
print("\n## 読み取り部だけ：one の綴りの位置（10 等分）ごとの誤りの数")
rows = []
for m, name in (("A", "古い読み取り部"), ("Bboth", "新しい読み取り部")):
    for s in ("m1", "m2"):
        for cond in ("chunk", "one"):
            h = np.zeros(10, dtype=int)
            for r in D[m][(s, cond)].values():
                for _, k, p in enc_ops(r)[0]:
                    h[min(int(p * 10), 9)] += 1
            rows.append([name, s, cond] + list(h))
print(table(["読み取り部", "組", "入力"] + [f"{10 * k}〜{10 * k + 10}%" for k in range(10)], rows))

# 文ごと：読み取り部の誤りが「連続だけ」の文
print("\n## 文ごと：読み取り部（新）の誤りの中身と、一体型（Bboth）の読みの一致")
rows = []
for s in ("m1", "m2"):
    for cond in ("chunk", "one"):
        g = defaultdict(list)
        for r in D["Bboth"][(s, cond)].values():
            ops = enc_ops(r)[0]
            kinds = {k for _, k, _ in ops}
            if not ops:
                c = "誤りなし"
            elif kinds <= {"連続が減った", "連続が増えた"}:
                c = "連続の増減だけ"
            elif kinds & {"連続が減った", "連続が増えた"}:
                c = "連続の増減＋ほかの誤り"
            else:
                c = "ほかの誤りだけ"
            g[c].append(r)
        for c in ("誤りなし", "連続の増減だけ", "連続の増減＋ほかの誤り", "ほかの誤りだけ"):
            rows.append([s, cond, c, len(g[c]), pct(sum(r["read"] for r in g[c]), len(g[c])), pct(sum(r["read3"] for r in g[c]), len(g[c]))])
print(table(["組", "入力", "読み取り部の誤りの中身", "文", "一体型の読みの一致", "上位 3 件に正解"], rows))

# 連続ごと：読み取り部が読めた／読めなかった × 一体型が保った／落とした（one）
print("\n## 同じキーの連続 1 つごと：読み取り部（greedy）が読めたか × 一体型の予測で保たれたか（one）")
import jaconv


def pred_keys(pred_r, sp):
    try:
        return kana_to_romaji(jaconv.kata2hira(pred_r), sp)
    except Exception:
        return None


rows = []
for m in ("A", "B0", "Bllm", "ctlnew", "Bboth"):
    for s in ("m1", "m2"):
        tabs = {False: Counter(), True: Counter()}
        for r in D[m][(s, "one")].values():
            whole, bk = bounds_keys(r["idx"], r["sp"])
            g = r["enc"]["greedy"][0]
            st_e = {gi: op for op, gi, pi in align(whole, g) if op != "I"}
            pk = pred_keys(r["pred_r"], r["sp"])
            if pk is None:
                continue
            st_p = {gi: op for op, gi, pi in align(whole, pk) if op != "I"}
            for j in range(1, len(whole)):
                if whole[j] == whole[j - 1]:
                    e_ok = st_e.get(j) == "=" and st_e.get(j - 1) == "="
                    p_ok = st_p.get(j) == "=" and st_p.get(j - 1) == "="
                    tabs[j in bk][(e_ok, p_ok)] += 1
        for b in (False, True):
            t = tabs[b]
            rows.append([m, s, "境目をまたぐ" if b else "文節の中", sum(t.values()), pct(t[(True, True)] + t[(True, False)], sum(t.values())),
                         pct(t[(True, True)], t[(True, True)] + t[(True, False)]), pct(t[(False, True)], t[(False, True)] + t[(False, False)])])
print(table(["モデル", "組", "連続の場所", "連続の数", "読み取り部が読めた", "読めた連続のうち、一体型が保った", "読めなかった連続のうち、一体型が補った"], rows))
