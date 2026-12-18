import json, random, re, sys
from collections import Counter
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); import gap
J = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
BAD = re.compile("トム|メアリ|メリー|ジョン|ジャック|ボブ|マイク|クリス|レオ|ジェ|ナンシー|ケン[はがをに]|サミ|ライラ|ヤニ|彼[はがをのにもら]|彼女|彼$|死|殺|クソ|くそ|馬鹿|バカ|エロ|セックス|お前|てめ|首相|大統領")
if __name__ == "__main__":
    rng = random.Random(0); T = [s["surface"] for s in J(H.parents[1] / "nazori/llm/data/sentences_train_r2.jsonl")]; C = [s["surface"] for s in J(H / "chat.jsonl")]; A, Z = J(H / "tatoeba.jsonl"), J(H / "zenz.jsonl")
    a = [s["surface"] for s in A if not BAD.search(s["surface"])]; ak = [s["surface"] for s in A if s["kind"] and not BAD.search(s["surface"])]; z = [s["surface"] for s in Z if not BAD.search(s["surface"])]; zk = [s["surface"] for s in Z if s["kind"] in ("ask", "plan") and not BAD.search(s["surface"])]
    for L in (T, C, a, ak, z, zk): rng.shuffle(L)
    t2 = [s for s in T if not re.search("彼|彼女", s)]; print("文の数：今", len(T), "会話", len(C), "Tatoeba（名前などを除く）", len(a), "うち種類に合う", len(ak), "zenz", len(z), "うち頼みごと・予定", len(zk), "今の文で彼・彼女なし", len(t2))
    N = json.load(open(H.parents[1] / "nazori-ios/compare/new_sentences.json", encoding="utf-8"))["trials"]; S = {k: [s["surface"] for s in N if s["set"] == k] for k in ("cor", "day")}
    q = min(len(a), 56000); conds = {"今 11.2 万": T, "今＋会話 5.6 万": T + C[:56000], "今＋Tatoeba 5.6 万": T + a[:q], "今＋Tatoeba 全部": T + a, "今＋zenz": T + z, "今＋Tatoeba＋zenz": T + a + z, "今＋Tatoeba＋zenz＋会話 5.6 万": T + a + z + C[:56000],
        "今の半分＋Tatoeba 5.6 万（同じ量）": T[:56000] + a[:q], "今（彼なし）＋Tatoeba＋zenz＋会話 5.6 万": t2 + a + z + C[:56000], "Tatoeba だけ": a}
    base = None
    for n, L in conds.items():
        m = gap.LM(L); b = {k: [m.bits(x) for x in v] for k, v in S.items()}; r = {k: sum(map(sum, v)) / sum(map(len, v)) for k, v in b.items()}; d = [sum(x) / len(x) for x in b["day"]]; base = base or d
        print(f"{n}（{len(L)}）｜文集 {r['cor']:.2f}｜日常 {r['day']:.2f}｜近くなった文 {sum(x < y - 1e-9 for x, y in zip(d, base))}/50", flush=True)
    G = lambda s: {s[i:i + 3] for i in range(len(s) - 2)}
    for nm, L in (("今", T), ("会話", C), ("Tatoeba", a), ("zenz", z)):                                 # ほとんど同じ文がないか
        g = [(x, G(x)) for x in L]; best = []
        for s in S["day"]: h = G(s); best.append(max(((len(h & k) / len(h | k) if h | k else 0), x, s) for x, k in g))
        best.sort(reverse=True); print(nm, "いちばん似た文", [(round(v, 2), x, s) for v, x, s in best[:3]])
