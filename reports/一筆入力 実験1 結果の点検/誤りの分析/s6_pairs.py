"""6. 候補（上位 3 件）、chunk と one の食い違いの中身、例、lift と one、A → B0 → Bboth、どの条件でも外れる文。"""
import random
from collections import Counter, defaultdict

import jaconv
import numpy as np

from common import ORDER, align, kana_to_romaji, load_all, load_sents, pct, table

D, META = load_all()
sents = load_sents()


def bounds_keys(i, sp):
    whole = kana_to_romaji("".join(c["reading"] for c in sents[i]["chunks"]), sp)
    n = len(sents[i]["chunks"])
    return whole, [len(whole) - len(kana_to_romaji("".join(c["reading"] for c in sents[i]["chunks"][j:]), sp)) for j in range(1, n)]


def key_kinds(r):
    """予測の読みをローマ字にして、正解の綴りと比べたときの誤りの種類のリスト。"""
    whole, bk = bounds_keys(r["idx"], r["sp"])
    try:
        pk = kana_to_romaji(jaconv.kata2hira(r["pred_r"]), r["sp"])
    except Exception:
        return ["読めない"]
    out = []
    for op, gi, pi in align(whole, pk):
        if op == "=":
            continue
        if op == "D":
            k = whole[gi]
            run = (gi > 0 and whole[gi - 1] == k) or (gi + 1 < len(whole) and whole[gi + 1] == k)
            at_b = run and any(0 < b < len(whole) and whole[b - 1] == whole[b] == k and abs(b - gi) <= 1 for b in bk)
            out.append("連続が減った（境目）" if at_b else "連続が減った（中）" if run else "抜けた")
        elif op == "I":
            k = pk[pi]
            run = (gi > 0 and whole[gi - 1] == k) or (gi < len(whole) and whole[gi] == k)
            out.append("連続が増えた" if run else "入った")
        else:
            out.append("置き換え")
    return out


def miss_class(r):
    ks = key_kinds(r)
    runs = [k for k in ks if k.startswith("連続")]
    if not ks:
        return "綴りは同じ"
    if len(runs) == len(ks):
        if all(k == "連続が減った（境目）" for k in ks):
            return "連続の増減だけ（境目をまたぐ連続だけ）"
        return "連続の増減だけ（文節の中を含む）"
    if runs:
        return "連続の増減＋ほかの誤り"
    return "ほかの誤りだけ（置き換え・抜け・入り）"


MC = ["連続の増減だけ（文節の中を含む）", "連続の増減だけ（境目をまたぐ連続だけ）", "連続の増減＋ほかの誤り", "ほかの誤りだけ（置き換え・抜け・入り）", "綴りは同じ"]

# ---------- 候補
print("## 上位 3 件（cands は表記の上位 3 件。read3 は「上位 3 件のどれかの読みが正解」）")
rows = []
for m in ORDER:
    for key in (("m1", "chunk"), ("m1", "one"), ("m2", "chunk"), ("m2", "one"), ("m1", "lift1"), ("m1", "lift2")):
        rs = list(D[m][key].values())
        n = len(rs)
        k1 = sum(r["read"] for r in rs)
        k3 = sum(r["read3"] for r in rs)
        miss = n - k1
        s1 = sum(r["surf"] for r in rs)
        s3 = sum(r["surf3"] for r in rs)
        ncand = Counter(len(r["cands"]) for r in rs)
        rows.append([m, key[0], key[1], pct(k1, n), pct(k3, n), f"+{100 * (k3 - k1) / n:.1f}", pct(k3 - k1, miss), pct(s1, n), pct(s3, n), dict(sorted(ncand.items()))])
print(table(["モデル", "組", "入力", "1 位の読みの一致", "上位 3 件に正しい読み（選び直しの上限）", "上乗せ（ポイント）", "外れた文のうち、候補に正解があった割合", "文の一致（1 位）", "文の一致（上位 3 件）", "候補の数の分布"], rows))

# ---------- chunk と one の食い違い
print("\n## chunk と one の 2×2（同じ文）")
rows = []
for m in ORDER:
    for s in ("m1", "m2"):
        c, o = D[m][(s, "chunk")], D[m][(s, "one")]
        a = sum(c[i]["read"] and o[i]["read"] for i in c)
        b = sum(c[i]["read"] and not o[i]["read"] for i in c)
        cc = sum((not c[i]["read"]) and o[i]["read"] for i in c)
        d = sum((not c[i]["read"]) and not o[i]["read"] for i in c)
        rows.append([m, s, a, b, cc, d])
print(table(["モデル", "組", "両方○", "chunk だけ○", "one だけ○", "両方×"], rows))

print("\n## 「chunk だけ○」の文で、one の誤りの中身（キーの単位）")
rows = []
for m in ("A", "B0", "Bllm", "ctlnew", "Bboth"):
    for s in ("m1", "m2"):
        c, o = D[m][(s, "chunk")], D[m][(s, "one")]
        only_c = [o[i] for i in c if c[i]["read"] and not o[i]["read"]]
        cl = Counter(miss_class(r) for r in only_c)
        rows.append([m, s, len(only_c)] + [f"{cl.get(k, 0)}（{100 * cl.get(k, 0) / max(len(only_c), 1):.0f}%）" for k in MC]
                    + [f"{np.mean([r['edit'] for r in only_c]):.2f}", pct(sum(r["read3"] for r in only_c), len(only_c))])
print(table(["モデル", "組", "chunk だけ○"] + MC + ["編集距離の平均", "one の上位 3 件に正解"], rows))

print("\n## 外れた文全部の、誤りの中身（文ごと。キーの単位）")
rows = []
for m in ("A", "B0", "Bllm", "ctlnew", "Bboth"):
    for key in (("m1", "chunk"), ("m1", "one"), ("m2", "chunk"), ("m2", "one"), ("m1", "lift1"), ("m1", "lift2")):
        miss = [r for r in D[m][key].values() if not r["read"]]
        cl = Counter(miss_class(r) for r in miss)
        rows.append([m, key[0], key[1], len(miss)] + [cl.get(k, 0) for k in MC])
print(table(["モデル", "組", "入力", "外れた文"] + MC, rows))

# 「もし連続の増減の誤りが全部直ったら」の読みの一致（その文の誤りが連続だけの文が正解になる）
print("\n## 「同じキーの連続の増減」の誤りだけの文が全部当たったとしたら（上限の目安。実際に測った値ではない）")
rows = []
for m in ("A", "B0", "Bllm", "ctlnew", "Bboth"):
    for s in ("m1", "m2"):
        row = [m, s]
        for cond in ("chunk", "one"):
            rs = list(D[m][(s, cond)].values())
            k = sum(r["read"] for r in rs)
            ro = sum((not r["read"]) and miss_class(r).startswith("連続の増減だけ") for r in rs)
            rb = sum((not r["read"]) and miss_class(r) == "連続の増減だけ（境目をまたぐ連続だけ）" for r in rs)
            row += [f"{100 * k / len(rs):.1f}%", f"{100 * (k + ro) / len(rs):.1f}%（+{ro}）", f"{100 * (k + rb) / len(rs):.1f}%（+{rb}）"]
        rows.append(row)
print(table(["モデル", "組", "chunk 実際", "chunk 連続が直ったら", "chunk 境目の連続だけ直ったら", "one 実際", "one 連続が直ったら", "one 境目の連続だけ直ったら"], rows))

# 境目の重なりのある文／ない文
print("\n## 境目の重なり（文全体の綴りで、文節の境目に同じキーが続く）のある文／ない文")
rows = []
for m in ORDER:
    for s in ("m1", "m2"):
        for flag in (True, False):
            idx = [i for i, r in D[m][(s, "one")].items() if r["info"]["boundary_overlap"] == flag]
            rows.append([m, s, "ある" if flag else "ない", len(idx), pct(sum(D[m][(s, "chunk")][i]["read"] for i in idx), len(idx)), pct(sum(D[m][(s, "one")][i]["read"] for i in idx), len(idx))])
print(table(["モデル", "組", "境目の重なり", "文", "chunk", "one"], rows))

print("\n## 文節の中に同じキーの連続（inner_double）のある文／ない文、境目の重なりとの組み合わせ（Bboth）")
rows = []
for s in ("m1", "m2"):
    for bo in (False, True):
        for idb in (False, True):
            idx = [i for i, r in D["Bboth"][(s, "one")].items() if r["info"]["boundary_overlap"] == bo and r["info"]["inner_double"] == idb]
            rows.append([s, "ある" if bo else "ない", "ある" if idb else "ない", len(idx), pct(sum(D["Bboth"][(s, "chunk")][i]["read"] for i in idx), len(idx)),
                         pct(sum(D["Bboth"][(s, "one")][i]["read"] for i in idx), len(idx))])
print(table(["組", "境目の重なり", "文節の中の連続", "文", "chunk", "one"], rows))

# 同じキーの連続の数（文全体の綴り）ごと
print("\n## 文全体の綴りの中の、同じキーの連続の数ごとの読みの一致（Bboth）")
rows = []
for s in ("m1", "m2"):
    g = defaultdict(list)
    for i, r in D["Bboth"][(s, "one")].items():
        whole, bk = bounds_keys(i, r["sp"])
        n = sum(whole[j] == whole[j - 1] for j in range(1, len(whole)))
        g[min(n, 3)].append(i)
    for n in sorted(g):
        idx = g[n]
        rows.append([s, f"{n}" + ("以上" if n == 3 else ""), len(idx), pct(sum(D["Bboth"][(s, "chunk")][i]["read"] for i in idx), len(idx)),
                     pct(sum(D["Bboth"][(s, "one")][i]["read"] for i in idx), len(idx)), f"{np.mean([D['Bboth'][(s, 'one')][i]['info']['n_kana'] for i in idx]):.1f}"])
print(table(["組", "連続の数", "文", "chunk", "one", "かなの平均"], rows))

# ---------- 例
print("\n## 例：Bboth、chunk で当たって one で外れた文（m1 から 10、m2 から 10。番号の小さい順ではなく、固定の種で引く）")
rnd = random.Random(0)
for s in ("m1", "m2"):
    c, o = D["Bboth"][(s, "chunk")], D["Bboth"][(s, "one")]
    ids = sorted(i for i in c if c[i]["read"] and not o[i]["read"])
    pick = sorted(rnd.sample(ids, min(10, len(ids))))
    rows = []
    for i in pick:
        r = o[i]
        whole, _ = bounds_keys(i, r["sp"])
        rows.append([s, i, r["gold_r"], r["pred_r"], r["edit"], miss_class(r), "○" if r["read3"] else "×", whole, r["enc"]["greedy"][0], r["enc"]["edit"]])
    print(table(["組", "番号", "正解の読み", "one の予測", "編集距離", "誤りの中身", "上位 3 件に正解", "正解の綴り", "読み取り部の綴り（one）", "綴りの誤り"], rows))
    print()

print("## 例：Bboth、one で当たって chunk で外れた文（m1 から 10、m2 から 10）")
for s in ("m1", "m2"):
    c, o = D["Bboth"][(s, "chunk")], D["Bboth"][(s, "one")]
    ids = sorted(i for i in c if (not c[i]["read"]) and o[i]["read"])
    pick = sorted(rnd.sample(ids, min(10, len(ids))))
    rows = []
    for i in pick:
        r = c[i]
        rows.append([s, i, r["gold_r"], r["pred_r"], r["edit"], miss_class(r), "○" if r["read3"] else "×", " ".join(sents[i]["chunks"][j][r["sp"]] for j in range(len(sents[i]["chunks"]))),
                     " ".join(r["enc"]["greedy"]), r["enc"]["edit"]])
    print(table(["組", "番号", "正解の読み", "chunk の予測", "編集距離", "誤りの中身", "上位 3 件に正解", "正解の綴り（文節ごと）", "読み取り部の綴り（chunk）", "綴りの誤り"], rows))
    print()

# ---------- lift と one
print("## lift1・lift2 と one（m1、同じ文）")
rows = []
for m in ORDER:
    o = D[m][("m1", "one")]
    for cond in ("lift1", "lift2", "lift1r", "cut1", "onep"):
        l = D[m][("m1", cond)]
        a = sum(o[i]["read"] and l[i]["read"] for i in o)
        b = sum(o[i]["read"] and not l[i]["read"] for i in o)
        c = sum((not o[i]["read"]) and l[i]["read"] for i in o)
        d = sum((not o[i]["read"]) and not l[i]["read"] for i in o)
        rows.append([m, cond, a, b, c, d, f"{100 * (c - b) / 200:+.1f}"])
print(table(["モデル", "条件", "両方○", "one だけ○（離すと悪くなった）", "離した方だけ○（離すと良くなった）", "両方×", "差（ポイント）"], rows))

print("\n## 離すと良くなった／悪くなった文の性質（Bboth、lift1 と lift2）")
rows = []
for cond in ("lift1", "lift2"):
    o, l = D["Bboth"][("m1", "one")], D["Bboth"][("m1", cond)]
    groups = {"良くなった（one × → 離す ○）": [i for i in o if (not o[i]["read"]) and l[i]["read"]], "悪くなった（one ○ → 離す ×）": [i for i in o if o[i]["read"] and not l[i]["read"]],
              "両方○": [i for i in o if o[i]["read"] and l[i]["read"]], "両方×": [i for i in o if not o[i]["read"] and not l[i]["read"]]}
    for name, idx in groups.items():
        if not idx:
            continue
        rows.append([cond, name, len(idx), f"{np.mean([o[i]['info']['n_kana'] for i in idx]):.1f}", f"{np.mean([o[i]['frames'][0] for i in idx]):.0f}",
                     f"{np.mean([max(l[i]['frames']) for i in idx]):.0f}", f"{np.mean([any(l[i]['cut_at_boundary']) for i in idx]):.2f}", f"{np.mean([any(l[i]['cut_in_double']) for i in idx]):.2f}",
                     f"{np.mean([o[i]['info']['boundary_overlap'] for i in idx]):.2f}", f"{np.mean([o[i]['enc']['edit'] for i in idx]):.2f}", f"{np.mean([l[i]['enc']['edit'] for i in idx]):.2f}",
                     f"{np.mean([l[i]['n_lift'] for i in idx]):.2f}"])
print(table(["条件", "分け方", "文", "かなの平均", "one のフレーム", "離したときの最長の 1 本", "切った位置に文節の境目がある割合", "切った位置が同じキーの連続の中の割合", "境目の重なりのある文の割合",
             "読み取り部の綴りの誤り（one）", "同（離したとき）", "実際に切れた数"], rows))

print("\n## 切った位置ごとの読みの一致（m1。lift1・lift2）")
rows = []
for m in ("A", "B0", "Bllm", "ctlnew", "Bboth"):
    for cond in ("lift1", "lift2"):
        l, o, c = D[m][("m1", cond)], D[m][("m1", "one")], D[m][("m1", "chunk")]
        for name, fn in (("切った位置に文節の境目がある", lambda r: any(r["cut_at_boundary"])), ("切った位置は全部、文節の途中", lambda r: r["cut_at_boundary"] and not any(r["cut_at_boundary"])),
                         ("切った位置が全部、文節の境目", lambda r: r["cut_at_boundary"] and all(r["cut_at_boundary"])),
                         ("切った位置に、同じキーの連続の中がある", lambda r: any(r["cut_in_double"])), ("同じキーの連続の中では切っていない", lambda r: r["cut_in_double"] and not any(r["cut_in_double"]))):
            idx = [i for i in l if fn(l[i])]
            if idx:
                rows.append([m, cond, name, len(idx), pct(sum(l[i]["read"] for i in idx), len(idx)), pct(sum(o[i]["read"] for i in idx), len(idx)), pct(sum(c[i]["read"] for i in idx), len(idx))])
print(table(["モデル", "条件", "切った位置", "文", "離したときの読みの一致", "同じ文の one", "同じ文の chunk"], rows))

# 長い文ほど、離すと良くなるか
print("\n## one のフレームの数ごとの、one・lift1・lift2・chunk（Bboth、m1）")
rows = []
for lo, hi in ((0, 384), (385, 512), (513, 640), (641, 768), (769, 9999)):
    idx = [i for i, r in D["Bboth"][("m1", "one")].items() if lo <= r["frames"][0] <= hi]
    rows.append([f"{lo}〜{hi}", len(idx)] + [pct(sum(D["Bboth"][("m1", c)][i]["read"] for i in idx), len(idx)) for c in ("one", "lift1", "lift2", "chunk")]
                + [f"{np.mean([D['Bboth'][('m1', c)][i]['enc']['edit'] for i in idx]):.2f}" for c in ("one", "lift1", "lift2", "chunk")])
print(table(["one のフレーム", "文", "one", "lift1", "lift2", "chunk", "綴りの誤り one", "lift1", "lift2", "chunk"], rows))

# 最長の 1 本の長さごと（全部の条件をまとめる）：読み取り部の誤り率
print("\n## なぞり 1 本の長さ（フレーム）ごとの、読み取り部（新）の綴りの誤り率（Bboth の行。なぞり 1 本ずつ。chunk・one・lift1・lift2 をまとめる）")
from common import edit_distance
buck = defaultdict(lambda: [0, 0, 0])
for cond in ("chunk", "one", "lift1", "lift2"):
    for r in D["Bboth"][("m1", cond)].values():
        whole, bk = bounds_keys(r["idx"], r["sp"])
        if cond == "chunk":
            targets = [c[r["sp"]] for c in sents[r["idx"]]["chunks"]]
        elif cond == "one":
            targets = [whole]
        else:
            continue                                   # lift は、切れ端の目標の綴りが rows にないので、下で別に見る
        for t, g, f in zip(targets, r["enc"]["greedy"], r["frames"]):
            b = "〜128" if f <= 128 else "129〜256" if f <= 256 else "257〜512" if f <= 512 else "513〜768" if f <= 768 else "769〜"
            buck[(cond, b)][0] += edit_distance(t, g)
            buck[(cond, b)][1] += len(t)
            buck[(cond, b)][2] += 1
rows = [[c, b, v[2], v[1], f"{v[0] / max(v[1], 1):.3f}"] for (c, b), v in sorted(buck.items())]
print(table(["入力", "1 本の長さ", "なぞりの数", "キー", "綴りの誤り率"], rows))

# ---------- A → B0 → Bboth
print("\n## A → B0 → Bboth（one、同じ文）")
for s in ("m1", "m2"):
    a, b, c = D["A"][(s, "one")], D["B0"][(s, "one")], D["Bboth"][(s, "one")]
    pat = Counter(("○" if a[i]["read"] else "×") + ("○" if b[i]["read"] else "×") + ("○" if c[i]["read"] else "×") for i in a)
    print(s, "（A・B0・Bboth の順）", dict(sorted(pat.items(), key=lambda kv: -kv[1])))

print("\n## A → B0 → Bboth の型ごとの文の性質（one、m1＋m2）")
rows = []
groups = defaultdict(list)
for s in ("m1", "m2"):
    a, b, c = D["A"][(s, "one")], D["B0"][(s, "one")], D["Bboth"][(s, "one")]
    for i in a:
        groups[("○" if a[i]["read"] else "×") + ("○" if b[i]["read"] else "×") + ("○" if c[i]["read"] else "×")].append((s, i))
for patn, lst in sorted(groups.items(), key=lambda kv: -len(kv[1])):
    A = [D["A"][(s, "one")][i] for s, i in lst]
    B = [D["Bboth"][(s, "one")][i] for s, i in lst]
    C = [D["Bboth"][(s, "chunk")][i] for s, i in lst]
    rows.append([patn, len(lst), sum(s == "m1" for s, _ in lst), f"{np.mean([r['info']['n_kana'] for r in A]):.1f}", f"{np.mean([r['frames'][0] for r in A]):.0f}",
                 f"{np.mean([r['enc']['edit'] for r in A]):.2f}", f"{np.mean([r['enc']['edit'] for r in B]):.2f}", f"{np.mean([r['info']['boundary_overlap'] for r in A]):.2f}",
                 f"{np.mean([r['info']['inner_double'] for r in A]):.2f}", pct(sum(r["read"] for r in C), len(C))])
print(table(["型（A・B0・Bboth）", "文", "うち m1", "かなの平均", "one のフレーム", "綴りの誤り（古い読み取り部）", "綴りの誤り（新しい読み取り部）", "境目の重なり", "文節の中の連続", "Bboth の chunk の読みの一致"], rows))

# ---------- どの条件でも外れる文
print("\n## 6 つのモデルのどれでも one が外れる文／どれでも当たる文")
rows = []
for s in ("m1", "m2"):
    ids = list(D["A"][(s, "one")])
    never = [i for i in ids if not any(D[m][(s, "one")][i]["read"] for m in ORDER)]
    always = [i for i in ids if all(D[m][(s, "one")][i]["read"] for m in ORDER)]
    never_all = [i for i in ids if not any(D[m][(s, c)][i]["read"] for m in ORDER for c in ("one", "chunk"))]
    never_chunk = [i for i in ids if not any(D[m][(s, "chunk")][i]["read"] for m in ORDER)]
    for name, idx in (("どのモデルでも one が外れる", never), ("どのモデルでも one が当たる", always), ("どのモデルでも chunk が外れる", never_chunk), ("one も chunk も、どのモデルでも外れる", never_all), ("全部の文", ids)):
        if not idx:
            rows.append([s, name, 0] + ["—"] * 9)
            continue
        B = [D["Bboth"][(s, "one")][i] for i in idx]
        C = [D["Bboth"][(s, "chunk")][i] for i in idx]
        rows.append([s, name, len(idx), f"{np.mean([r['info']['n_kana'] for r in B]):.1f}", f"{np.mean([r['info']['n_chunks'] for r in B]):.2f}", f"{np.mean([r['frames'][0] for r in B]):.0f}",
                     f"{np.mean([r['enc']['edit'] for r in B]):.2f}", f"{np.mean([r['enc']['edit'] for r in C]):.2f}", f"{np.mean([r['info']['boundary_overlap'] for r in B]):.2f}",
                     f"{np.mean([r['info']['inner_double'] for r in B]):.2f}", pct(sum(r["read"] for r in C), len(C)), pct(sum(r["read3"] for r in B), len(B))])
print(table(["組", "分け方", "文", "かなの平均", "文節の平均", "one のフレーム", "綴りの誤り（one）", "綴りの誤り（chunk）", "境目の重なり", "文節の中の連続", "Bboth の chunk の読みの一致", "Bboth の one の上位 3 件に正解"], rows))

print("\n## どのモデルでも one が外れる文の、Bboth の誤りの中身")
for s in ("m1", "m2"):
    ids = [i for i in D["A"][(s, "one")] if not any(D[m][(s, "one")][i]["read"] for m in ORDER)]
    cl = Counter(miss_class(D["Bboth"][(s, "one")][i]) for i in ids)
    print(s, len(ids), dict(cl), "編集距離の平均", round(float(np.mean([D["Bboth"][(s, "one")][i]["edit"] for i in ids])), 2))
