"""4. 外れた文の誤りの大きさ・種類・位置。かなの単位と、キー（ローマ字の綴り）の単位の両方で見る。"""
from pathlib import Path
import sys
from collections import Counter

import jaconv
import numpy as np

from common import ORDER, align, kana_to_romaji, load_all, load_sents, pct, table

D, META = load_all()
sents = load_sents()
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "nazori/webapp"))
PAIRS = [("きて", "きって", "促音"), ("いて", "いって", "促音"), ("おと", "おっと", "促音"), ("さか", "さっか", "促音"), ("いた", "いった", "促音"),
         ("おばさん", "おばあさん", "長音"), ("おじさん", "おじいさん", "長音"), ("ゆき", "ゆうき", "長音"), ("とる", "とおる", "長音"), ("とり", "とおり", "長音"),
         ("きた", "きった", "促音"), ("もと", "もっと", "促音"), ("じけん", "じっけん", "促音"), ("また", "まった", "促音"), ("している", "しっている", "促音"),
         ("おく", "おおく", "長音"), ("とく", "とおく", "長音"), ("きて", "きいて", "長音"), ("いえ", "いいえ", "長音"), ("みな", "みんな", "撥音")]   # webapp/wordlist.py の PAIRS を写したもの（読むだけ）
OTHER = {}
for a, b, _ in PAIRS:
    OTHER.setdefault(a, []).append(b)
    OTHER.setdefault(b, []).append(a)

# QWERTY の隣（置き換えが「隣のキー」かを見る）
ROWS = ["qwertyuiop", "asdfghjkl-", "zxcvbnm"]
POSK = {}
for y, row in enumerate(ROWS):
    for x, ch in enumerate(row):
        POSK[ch] = (x + 0.5 * y, y)


def kdist(a, b):
    if a not in POSK or b not in POSK:
        return 9.0
    (x1, y1), (x2, y2) = POSK[a], POSK[b]
    return ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5


def chunk_bounds_kana(i):
    """gold の読みの中で、2 番目以降の文節が始まる位置（かな）。"""
    out, n = [], 0
    for c in sents[i]["chunks"][:-1]:
        n += len(c["reading"])
        out.append(n)
    return out


def chunk_bounds_keys(i, sp):
    whole = kana_to_romaji("".join(c["reading"] for c in sents[i]["chunks"]), sp)
    n = len(sents[i]["chunks"])
    out = []
    for j in range(1, n):
        tail = kana_to_romaji("".join(c["reading"] for c in sents[i]["chunks"][j:]), sp)
        out.append(len(whole) - len(tail))
    return whole, out


VOW = {"ア": "a", "イ": "i", "ウ": "u", "エ": "e", "オ": "o"}


def kana_class(ch):
    return "促音（ッ）" if ch == "ッ" else "撥音（ン）" if ch == "ン" else "長音記号（ー）" if ch == "ー" else "母音のかな（アイウエオ）" if ch in VOW else "小さいかな（ャュョ）" if ch in "ャュョァィゥェォ" else "そのほかのかな"


def pred_keys(pred_r, sp):
    try:
        return kana_to_romaji(jaconv.kata2hira(pred_r), sp)
    except Exception:
        return None


def analyse(r):
    """外れた 1 文の誤りを分ける。"""
    i, sp = r["idx"], r["sp"]
    g, p = r["gold_r"], r["pred_r"]
    ops = [o for o in align(g, p) if o[0] != "="]
    n = len(g)
    kb = chunk_bounds_kana(i)
    kana_ops = []
    for op, gi, pi in ops:
        pos = min(gi, n - 1) / max(n - 1, 1)
        near = any(abs(gi - b) <= 1 or (op != "I" and gi + 1 == b) for b in kb) if kb else False
        # near：誤りの位置が、文節の境目の前後 1 かな以内
        near = any(b - 1 <= gi <= b for b in kb)
        ch = g[gi] if op in ("S", "D") else p[pi]
        kana_ops.append({"op": op, "pos": pos, "near": near, "cls": kana_class(ch), "g": g[gi] if op != "I" else "", "p": p[pi] if op != "D" else ""})
    # キーの単位
    whole, bk = chunk_bounds_keys(i, sp)
    pk = pred_keys(p, sp)
    key_ops = []
    if pk is not None:
        for op, gi, pi in align(whole, pk):
            if op == "=":
                continue
            if op == "D":
                k = whole[gi]
                run = (gi > 0 and whole[gi - 1] == k) or (gi + 1 < len(whole) and whole[gi + 1] == k)
                at_b = run and any((b == gi and whole[b - 1] == k) or (b == gi + 1 and whole[gi + 1] == k and whole[gi] == k) for b in bk)
                # at_b：その同じキーの連続が、文節の境目をまたいでいる
                at_b = run and any(0 < b < len(whole) and whole[b - 1] == whole[b] == k and abs(b - gi) <= 1 for b in bk)
                kind = "同じキーの連続が 1 つ減った（境目をまたぐ連続）" if at_b else "同じキーの連続が 1 つ減った（文節の中）" if run else "キーが抜けた（連続でない）"
            elif op == "I":
                k = pk[pi]
                run = (gi > 0 and whole[gi - 1] == k) or (gi < len(whole) and whole[gi] == k)
                kind = "同じキーが 1 つ増えた（連続が伸びた・できた）" if run else "キーが入った（連続でない）"
            else:
                d = kdist(whole[gi], pk[pi])
                kind = "隣のキーとの置き換え" if d <= 1.2 else "離れたキーとの置き換え"
            near = any(abs(gi - b) <= 1 for b in bk)
            key_ops.append({"op": op, "kind": kind, "pos": min(gi, len(whole) - 1) / max(len(whole) - 1, 1), "near": near,
                            "g": whole[gi] if op != "I" else "", "p": pk[pi] if op != "D" else ""})
    return kana_ops, key_ops, whole, pk


def size_bucket(e):
    return "1 かな" if e == 1 else "2〜3 かな" if e <= 3 else "4 かな以上"


SB = ["1 かな", "2〜3 かな", "4 かな以上"]

print("## 外れた文の誤りの大きさ（読みの編集距離）")
rows = []
for m in ORDER:
    for key in (("m1", "chunk"), ("m1", "one"), ("m2", "chunk"), ("m2", "one"), ("m1", "lift1"), ("m1", "lift2")):
        miss = [r for r in D[m][key].values() if not r["read"]]
        c = Counter(size_bucket(r["edit"]) for r in miss)
        rows.append([m, key[0], key[1], len(miss)] + [f"{c.get(b, 0)}（{100 * c.get(b, 0) / max(len(miss), 1):.0f}%）" for b in SB]
                    + [f"{np.mean([r['edit'] for r in miss]):.2f}", f"{np.median([r['edit'] for r in miss]):.0f}", sum(r["runaway"] for r in miss),
                       sum(len(r["pred_r"]) < len(r["gold_r"]) for r in miss), sum(len(r["pred_r"]) > len(r["gold_r"]) for r in miss), sum(len(r["pred_r"]) == len(r["gold_r"]) for r in miss)])
print(table(["モデル", "組", "入力", "外れた文"] + SB + ["編集距離の平均", "中央値", "暴走", "予測が短い", "予測が長い", "同じ長さ"], rows))

print("\n## 誤りの種類（かなの単位。外れた文の、かなごとの誤りを全部数える）")
rows = []
for m in ("A", "B0", "Bllm", "Bboth"):
    for key in (("m1", "chunk"), ("m1", "one"), ("m2", "chunk"), ("m2", "one")):
        miss = [r for r in D[m][key].values() if not r["read"]]
        ops = [o for r in miss for o in analyse(r)[0]]
        c = Counter(o["op"] for o in ops)
        n = len(ops)
        third = Counter("前" if o["pos"] < 1 / 3 else "中" if o["pos"] < 2 / 3 else "後" for o in ops)
        rows.append([m, key[0], key[1], len(miss), n, f"{100 * c['D'] / n:.0f}%", f"{100 * c['I'] / n:.0f}%", f"{100 * c['S'] / n:.0f}%",
                     f"{100 * third['前'] / n:.0f}／{100 * third['中'] / n:.0f}／{100 * third['後'] / n:.0f}", f"{100 * sum(o['near'] for o in ops) / n:.0f}%"])
print(table(["モデル", "組", "入力", "外れた文", "誤りのかな", "脱落", "挿入", "置き換え", "位置 前／中／後（%）", "文節の境目の前後 1 かな"], rows))

# 境目の近くに偏っているかの基準：全部のかなのうち、境目の前後 1 かなの割合
for s, rng in (("m1", range(0, 200)), ("m2", range(400, 600))):
    tot = near = 0
    for i in rng:
        n = sum(len(c["reading"]) for c in sents[i]["chunks"])
        kb = chunk_bounds_kana(i)
        tot += n
        near += sum(any(b - 1 <= g <= b for b in kb) for g in range(n))
    print(f"（基準）{s}：全部のかなのうち、文節の境目の前後 1 かなに当たる割合 {100 * near / tot:.0f}%")

print("\n## 誤りのかなの種類（Bboth。脱落・置き換えは正解の側のかな、挿入は予測の側のかな）")
rows = []
for key in (("m1", "chunk"), ("m1", "one"), ("m2", "chunk"), ("m2", "one")):
    miss = [r for r in D["Bboth"][key].values() if not r["read"]]
    ops = [o for r in miss for o in analyse(r)[0]]
    for op, name in (("D", "脱落"), ("I", "挿入"), ("S", "置き換え")):
        sel = [o for o in ops if o["op"] == op]
        c = Counter(o["cls"] for o in sel)
        rows.append([key[0], key[1], name, len(sel)] + [c.get(k, 0) for k in ("促音（ッ）", "撥音（ン）", "長音記号（ー）", "母音のかな（アイウエオ）", "小さいかな（ャュョ）", "そのほかのかな")])
print(table(["組", "入力", "種類", "数", "促音（ッ）", "撥音（ン）", "長音記号（ー）", "母音のかな", "小さいかな", "そのほか"], rows))
# 基準：正解の読みの中の、かなの種類の割合
for s in ("m1", "m2"):
    c = Counter(kana_class(ch) for r in D["Bboth"][(s, "one")].values() for ch in r["gold_r"])
    n = sum(c.values())
    print(f"（基準）{s} の正解の読みのかな {n}：" + "、".join(f"{k} {100 * v / n:.1f}%" for k, v in c.most_common()))

print("\n## 誤りの種類（キーの単位。予測の読みをローマ字に直して、正解の綴りと比べる）")
KINDS = ["同じキーの連続が 1 つ減った（文節の中）", "同じキーの連続が 1 つ減った（境目をまたぐ連続）", "同じキーが 1 つ増えた（連続が伸びた・できた）", "キーが抜けた（連続でない）", "キーが入った（連続でない）",
         "隣のキーとの置き換え", "離れたキーとの置き換え"]
rows = []
only_run = {}
for m in ("A", "B0", "Bllm", "ctlnew", "Bboth"):
    for key in (("m1", "chunk"), ("m1", "one"), ("m2", "chunk"), ("m2", "one"), ("m1", "lift1"), ("m1", "lift2")):
        miss = [r for r in D[m][key].values() if not r["read"]]
        per = [analyse(r)[1] for r in miss]
        ops = [o for p in per for o in p]
        c = Counter(o["kind"] for o in ops)
        n = max(len(ops), 1)
        # 連続だけの誤り（その文のキーの誤りが、全部「同じキーの連続の増減」）
        onlyrun = sum(bool(p) and all("連続が" in o["kind"] or "増えた" in o["kind"] for o in p) for p in per)
        zero = sum(not p for p in per)
        only_run[(m, key)] = (onlyrun, len(miss))
        rows.append([m, key[0], key[1], len(miss), len(ops)] + [f"{c.get(k, 0)}（{100 * c.get(k, 0) / n:.0f}%）" for k in KINDS] + [f"{onlyrun}（{100 * onlyrun / max(len(miss), 1):.0f}%）", zero])
print(table(["モデル", "組", "入力", "外れた文", "誤りのキー"] + KINDS + ["誤りが「同じキーの連続の増減」だけの文", "綴りは同じ（かなだけ違う）文"], rows))

# 基準：正解の綴りの中の、同じキーの連続の数
print("\n## （基準）正解の綴りの中の、同じキーの連続の数（1 文あたり）")
rows = []
for s in ("m1", "m2"):
    inner = bound = keys = 0
    for r in D["Bboth"][(s, "one")].values():
        whole, bk = chunk_bounds_keys(r["idx"], r["sp"])
        keys += len(whole)
        for j in range(1, len(whole)):
            if whole[j] == whole[j - 1]:
                if j in bk:
                    bound += 1
                else:
                    inner += 1
    rows.append([s, round(keys / 200, 1), round(inner / 200, 2), round(bound / 200, 2)])
print(table(["組", "キーの数", "文節の中の連続", "境目をまたぐ連続（one だけに現れる）"], rows))

# 同じキーの連続ごとの成否：one と chunk
print("\n## 同じキーの連続 1 つごとの成否（正解の綴りの連続の所が、予測の綴りでも連続になっているか）")


def run_outcomes(r):
    """正解の綴りの、同じキーが 2 つ続く所ごとに (境目か, 保たれたか)。予測と正解の綴りの対応から見る。"""
    whole, bk = chunk_bounds_keys(r["idx"], r["sp"])
    pk = pred_keys(r["pred_r"], r["sp"])
    if pk is None:
        return []
    al = align(whole, pk)
    stat = {gi: op for op, gi, pi in al if op != "I"}
    out = []
    for j in range(1, len(whole)):
        if whole[j] == whole[j - 1]:
            ok = stat.get(j) == "=" and stat.get(j - 1) == "="
            out.append((j in bk, ok))
    return out


rows = []
for m in ("A", "B0", "Bllm", "ctlnew", "Bboth"):
    for key in (("m1", "chunk"), ("m1", "one"), ("m2", "chunk"), ("m2", "one"), ("m1", "lift1"), ("m1", "lift2")):
        oc = [o for r in D[m][key].values() for o in run_outcomes(r)]
        inn = [ok for b, ok in oc if not b]
        bd = [ok for b, ok in oc if b]
        rows.append([m, key[0], key[1], pct(sum(inn), len(inn)), pct(sum(bd), len(bd))])
print(table(["モデル", "組", "入力", "文節の中の連続が保たれた", "境目をまたぐ連続が保たれた"], rows))

# 挿入：連続でない所に、同じキーが増えた（「いえ」→「いいえ」型）の数を、文あたりで
print("\n## 連続でない所のキーが 2 つに増えた数（正解は 1 つなのに、予測で同じキーが 2 つ続いた）")
rows = []
for m in ("A", "B0", "Bllm", "ctlnew", "Bboth"):
    for key in (("m1", "chunk"), ("m1", "one"), ("m2", "chunk"), ("m2", "one")):
        n = 0
        nsent = 0
        for r in D[m][key].values():
            ko = analyse(r)[1] if not r["read"] else []
            k = sum(o["kind"].startswith("同じキーが 1 つ増えた") for o in ko)
            n += k
            nsent += k > 0
        rows.append([m, key[0], key[1], n, nsent])
print(table(["モデル", "組", "入力", "増えた数", "それがある文"], rows))

# 最小対：m1 の外れた文のうち、「最小対の語を、組のもう一方に置き換えた読み」になった文
print("\n## 最小対の語の入れ替わり（m1。予測の読みが、最小対の語を組のもう一方に替えた読みと同じ）")


def swaps(i):
    reading = "".join(c["reading"] for c in sents[i]["chunks"])
    out = set()
    for w in sents[i].get("pair_words", []):
        for o in OTHER.get(w, []):
            start = 0
            while True:
                k = reading.find(w, start)
                if k < 0:
                    break
                out.add(jaconv.hira2kata(reading[:k] + o + reading[k + len(w):]))
                start = k + 1
    out.discard(jaconv.hira2kata(reading))
    return out


def pair_spans(i):
    """正解の読みの中で、最小対の語が出る範囲（かなの位置の集合）。"""
    reading = "".join(c["reading"] for c in sents[i]["chunks"])
    pos = set()
    for w in sents[i].get("pair_words", []):
        start = 0
        while True:
            k = reading.find(w, start)
            if k < 0:
                break
            pos |= set(range(k, k + len(w)))
            start = k + 1
    return pos, len(reading)


rows = []
for m in ORDER:
    for cond in ("chunk", "one", "lift1", "lift2"):
        rs = list(D[m][("m1", cond)].values())
        miss = [r for r in rs if not r["read"]]
        sw = sum(r["pred_r"] in swaps(r["idx"]) for r in miss)
        # 誤りが最小対の語の範囲に掛かっている文
        touch = only = 0
        for r in miss:
            pos, n = pair_spans(r["idx"])
            gis = [min(gi, n - 1) for op, gi, pi in align(r["gold_r"], r["pred_r"]) if op != "="]
            t = [gi in pos or (gi - 1) in pos for gi in gis]
            touch += any(t)
            only += all(t)
        rows.append([m, cond, len(miss), f"{sw}（{100 * sw / len(miss):.0f}%）", f"{touch}（{100 * touch / len(miss):.0f}%）", f"{only}（{100 * only / len(miss):.0f}%）"])
print(table(["モデル", "入力", "外れた文", "入れ替わりだけ（もう一方の語になった）", "誤りが最小対の語に掛かっている文", "誤りが全部、最小対の語の中"], rows))
pos_share = np.mean([len(pair_spans(i)[0]) / pair_spans(i)[1] for i in range(200)])
print(f"（基準）m1 の文で、最小対の語が占めるかなの割合の平均 {100 * pos_share:.0f}%")

# よくある置き換え・脱落・挿入（Bboth one）
print("\n## よくある誤り（Bboth の one、m1＋m2。キーの単位）")
ops = [o for s in ("m1", "m2") for r in D["Bboth"][(s, "one")].values() if not r["read"] for o in analyse(r)[1]]
print("脱落したキー:", Counter(o["g"] for o in ops if o["op"] == "D").most_common(12))
print("入ったキー:", Counter(o["p"] for o in ops if o["op"] == "I").most_common(12))
print("置き換え（正解→予測）:", Counter(o["g"] + "→" + o["p"] for o in ops if o["op"] == "S").most_common(20))
ops = [o for s in ("m1", "m2") for r in D["Bboth"][(s, "chunk")].values() if not r["read"] for o in analyse(r)[1]]
print("（chunk）脱落したキー:", Counter(o["g"] for o in ops if o["op"] == "D").most_common(12))
print("（chunk）入ったキー:", Counter(o["p"] for o in ops if o["op"] == "I").most_common(12))
print("（chunk）置き換え:", Counter(o["g"] + "→" + o["p"] for o in ops if o["op"] == "S").most_common(20))
