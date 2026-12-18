"""会話の文を混ぜた学習のファイルを作る（決め方は nazori/llm/results/conv/決め方.md）。2026-12-17
  ~/venvs/nazori/bin/python -I -B make_conv.py
文   cv  = Tatoeba の日常の文（day_add）＋会話文（RealPersonaChat。あいさつなどのある文は全部、残りは無作為）。c50 = 今の文 r2 と cv を半分ずつ
単語 cv = c50 = r2 の単語（回数の平方根）40%＋会話の文節・2 文節（同）40%＋決まり文句 20%   ※「回数で引く」半分の中の割合。残りの半分は一様
除くもの：新しい 2 つの 100 文とよく似た文（文字 3 つの並びの重なり 0.45 以上）、評価用に取り置いた会話の 400 文。nazori/ は読むだけ。出力は out/"""
import json, random, re, sys
from collections import Counter
from pathlib import Path
H = Path(__file__).resolve().parent; ROOT = H.parents[1]; N = ROOT / "nazori"; O = H / "out"
sys.path[:0] = [str(H), str(N / "llm"), str(N / "common")]
from kana_romaji import kana_to_romaji
from mixgap import BAD, J
r = random.Random(20261217); dump = lambda x: json.dumps(x, ensure_ascii=False); KEEP = ("line", "surface", "chunks", "pair_words")
G = lambda s: {s[i:i + 3] for i in range(len(s) - 2)} or {s}
TR = lambda p: [G(s["surface"]) for s in json.load(open(p, encoding="utf-8"))["trials"]]
E = TR(ROOT / "nazori-ios/compare/new_sentences.json") + TR(N / "llm/results/final100/文.json"); ix = {}
for k, e in enumerate(E):
    for g in e: ix.setdefault(g, set()).add(k)


def near(s):
    g = G(s); return any(len(g & E[k]) / len(g | E[k]) >= .45 for k in {k for x in g for k in ix.get(x, ())})


tat = list(J(H / "day_add.jsonl")); rpc = [s for s in J(H / "chat.jsonl") if not BAD.search(s["surface"])]; n0 = len(tat), len(rpc)
tat = [s for s in tat if not near(s["surface"])]; rpc = [s for s in rpc if not near(s["surface"])]; print("似た文を除いた", n0, "→", (len(tat), len(rpc)))
seen = {s["surface"] for s in tat}; rpc = [s for s in rpc if s["surface"] not in seen]; r.shuffle(rpc); dev, rpc = rpc[:400], rpc[400:]
phr = [l.split("\t") for l in (ROOT / "nazori-ios/onphone/phrases.tsv").read_text(encoding="utf-8").split("\n") if l]
hi = re.compile("|".join(re.escape(w) for _, w in phr if len(w) >= 4) + "|お疲れ|了解|ありがと|よろしく|おはよ|ごめん|もはや|なるほど")
R2 = (N / "llm/data/sentences_train_r2.jsonl").read_text(encoding="utf-8").splitlines(); need = len(R2) - len(tat)
g = [s for s in rpc if hi.search(s["surface"])][: need // 4]; gs = {id(s) for s in g}; rest = [s for s in rpc if id(s) not in gs][: need - len(g)]
cv = [dump({k: s[k] for k in KEEP}) for s in tat + g + rest]; r.shuffle(cv); mix = R2 + cv; r.shuffle(mix)
(O / "sentences_train_cv.jsonl").write_text("\n".join(cv) + "\n", encoding="utf-8"); (O / "sentences_train_c50.jsonl").write_text("\n".join(mix) + "\n", encoding="utf-8")
print("cv", len(cv), "（Tatoeba", len(tat), "、会話：あいさつなど", len(g), "、ほか", len(rest), "） c50", len(mix))

W = list(J(N / "llm/data/words_r2.jsonl")); have = {w for _, w in phr}; kana = lambda c: sum(len(x["reading"]) for x in c); C = Counter(); U = {}
for s in tat + rpc:
    for n in (1, 2):
        for k in range(len(s["chunks"]) - n + 1):
            c = s["chunks"][k:k + n]
            if 2 <= kana(c) <= 10: t = "".join(x["surface"] for x in c); C[t] += 1; U.setdefault(t, Counter())[dump(c)] += 1
con = [(t, n) for t, n in C.most_common() if n >= 4 and t not in have][:15000]
one = lambda t: (lambda c: [{"surface": t, **{k: "".join(x[k] for x in c) for k in ("reading", "hepburn", "kunrei")}}])(json.loads(U[t].most_common(1)[0][0]))      # 1 本のなぞりにまとめる
P = [{"surface": w, "chunks": [{"surface": w, "reading": k, "hepburn": kana_to_romaji(k, "hepburn"), "kunrei": kana_to_romaji(k, "kunrei")}]} for k, w in phr]
part = lambda L, share: (lambda z: [share * x ** .5 / z for x in L])(sum(x ** .5 for x in L))
out = [{**w, "count": c} for w, c in zip(W, part([w["count"] for w in W], .4))] + [{"surface": t, "count": c, "chunks": one(t)} for (t, _), c in zip(con, part([n for _, n in con], .4))] + [{**p, "count": .2 / len(P)} for p in P]
m = {}
for w in out:                                                              # 同じ言葉は 1 つにまとめて、重みを足す
    if w["surface"] in m: m[w["surface"]]["count"] += w["count"]
    else: m[w["surface"]] = dict(w)
out = list(m.values())
for t in ("cv", "c50"): (O / f"words_{t}.jsonl").write_text("".join(dump({k: w[k] for k in ("surface", "count", "chunks")}) + "\n" for w in out), encoding="utf-8")
k1 = sum(w["count"] for w in out if kana(w["chunks"]) == 1); print("単語の一覧", len(out), "：r2", len(W), "、会話の文節", len(con), "、決まり文句", len(P), f"｜1 文字の割合 {k1:.3f}（r2 は 0.338）", "例", [t for t, _ in r.sample(con, 25)])
(O / "conv_dev.json").write_text(json.dumps([{k: s[k] for k in KEEP} for s in dev], ensure_ascii=False), encoding="utf-8"); print("評価用", len(dev), [s["surface"] for s in dev[:5]])
for x in ("こんにちは", "もはや", "了解", "お疲れ", "ありがとう", "よろしく"): print(x, "文", sum(x in l for l in mix), "単語", [f"{w['count']:.5f}" for w in out if w["surface"] == x], end="　")
