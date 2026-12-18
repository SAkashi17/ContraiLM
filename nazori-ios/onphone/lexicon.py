"""よく使う言葉の辞書を作る → work/lexicon.tsv（読み、文、出てきた回数。読みごとに、いちばん多い書き方だけ）と、iPhone 用の ../Model/lexicon.bin
lexicon.bin：[綴りの数 u32][言葉の数 u32][綴りの位置 u32 ×（数＋1）][綴りの言葉の番号 u32][言葉の文字の位置 u32 ×（数＋1）][言葉に足す点 f32：0.2 × 回数の対数、決まり文句はさらに 6（設定の決め方.md）][綴りの ASCII（辞書順）][言葉：読み TAB 文 の UTF-8]
元：学習の文（田中コーパス）の単語と文節、日常の文（Tatoeba）の文節、決まり文句（phrases.tsv。回数は 2000 とみなす）。
取り置きの文（sentences_test）と、本人の線の文（開発・評価の文）は使わない。"""
import collections, json, re
from pathlib import Path
H = Path(__file__).resolve().parent; N = H.parents[1] / "nazori/llm/data"; C = collections.Counter(); kana = re.compile(r"[ぁ-ゖー]+\Z")
skip = {s["surface"] for f in ("sentences.json", "sentences_eval2.json") for s in json.loads((N.parents[1] / "webapp" / f).read_text()).get("trials", [])} | {s["surface"] for s in json.loads((H.parent / "compare/new_sentences.json").read_text())["trials"]} | {json.loads(l)["surface"] for l in (N / "sentences_test.jsonl").open()}
def add(r, s, n):
    if kana.match(r) and 1 < len(r) <= 14: C[r, s] += n
for l in (N / "words_r2.jsonl").open(): w = json.loads(l); add(w["chunks"][0]["reading"], w["surface"], max(1, int(w["count"] ** .9)))
n = 0
for f in ("sentences_train_r2.jsonl",):
    for l in (N / f).open():
        s = json.loads(l)
        if s["surface"] in skip: n += 1; continue
        for c in s["chunks"]: add(c["reading"], c["surface"], 1)
d = H.parent / "daily/out/sentences_train_d50.jsonl"
if d.exists():
    for l in d.open():
        s = json.loads(l)
        if s["surface"] in skip: n += 1; continue
        for c in s["chunks"]: add(c["reading"], c["surface"], 1)
P = {}
for l in (H / "phrases.tsv").read_text().split("\n"):
    if l: r, s = l.split("\t"); P[r] = s; C[r, s] += 2000
B = {}
for (r, s), k in C.items(): B.setdefault(r, []).append((k, s))
O = sorted(((sum(k for k, _ in v), r, P.get(r) or max(v)[1]) for r, v in B.items()), reverse=True); O = [o for o in O if o[0] >= 3]
(H / "work/lexicon.tsv").write_text("".join(f"{r}\t{s}\t{k}\n" for k, r, s in O)); print("言葉", len(O), "除いた文", n, O[:12], [o for o in O if o[1] in ("もはや", "こんにちは", "こみちは", "もうはやった")])

import math, struct, sys
import numpy as np
sys.path.insert(0, str(N.parents[1] / "common")); from kana_romaji import _VOWELS, _syllables
def spell(r, style, n):                              # OnDevice/Romaji.swift の Nasal と同じ 3 通り
    y = _syllables(r, style); o = []
    for j, s in enumerate(y):
        x = y[j + 1] if j + 1 < len(y) else ""; plain = bool(x) and x not in ("っ", "ん", "ー")
        if s == "ー": o.append("-")
        elif s == "っ": o.append(x[0] if plain and x[0] not in _VOWELS else "xtu")
        elif s == "ん": o.append(("n" if plain and x[0] not in _VOWELS and x[0] not in "yn" else "nn") if n == 0 else "n" if n == 1 or not (plain and x[0] == "n") else "")
        else: o.append(s)
    return "".join(o)
S = set(); E = []
for k, r, s in O:
    try: v = {spell(r, st, n) for st in ("hepburn", "kunrei") for n in range(3)}
    except ValueError: continue
    S |= {(x, len(E)) for x in v}; E.append((r, s, k))
S = sorted(S, key=lambda x: (x[0].encode(), x[1])); K = [x.encode() for x, _ in S]; T = [f"{r}\t{s}".encode() for r, s, _ in E]; pos = lambda L: np.cumsum([0] + [len(x) for x in L]).astype("<u4").tobytes()
(H.parent / "Model/lexicon.bin").write_bytes(struct.pack("<II", len(S), len(E)) + pos(K) + np.array([i for _, i in S], "<u4").tobytes() + pos(T) + np.array([.2 * math.log(k) + (6 if r in P else 0) for r, _, k in E], "<f4").tobytes() + b"".join(K) + b"".join(T)); print("綴り", len(S), "言葉", len(E))
