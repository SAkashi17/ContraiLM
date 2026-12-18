"""読んだ結果どうしを比べる：python cmp.py 名前=前半のパス …（<パス>_real.jsonl と <パス>_synth.jsonl）。最初の名前を、ほかの全部と比べる。2026-12-16"""
import json, sys
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path[:0] = [str(H.parents[1] / "nazori-ios/compare")]
import score
k = lambda r: score.kata(r["cands"][0]["reading"]); g = lambda r: score.kata(r["gold"][0]); R = {}  # noqa: E731
for a in sys.argv[1:]:
    n, p = a.split("=", 1)
    for w in ("real", "synth"):
        f = H / f"results/{p}_{w}.jsonl"
        if f.exists(): R[n, w] = [json.loads(l) for l in f.open(encoding="utf-8")]
names = [a.split("=", 1)[0] for a in sys.argv[1:]]
for n in names:
    o = [n]
    for w in ("real", "synth"):
        if (n, w) in R: A = R[n, w]; o.append(f"{w} {sum(k(r) == g(r) for r in A)}/{len(A)} 誤り {sum(score.edit(k(r), g(r)) for r in A) / sum(len(g(r)) for r in A):.1%}" + (f"（前80 {sum(k(r) == g(r) for r in A[:80])}・新100 {sum(k(r) == g(r) for r in A[80:])}・日常 {sum(k(r) == g(r) for r in A if r['set'] == 'day')}）" if w == "real" else ""))
    for p in H.glob(f"results/*/{dict(a.split('=', 1) for a in sys.argv[1:])[n].split('/')[-1]}_history.json"): h = json.loads(p.read_text()); "word_read" in h[0] and o.append(f"単語 {h[0]['word_read']:.3f}→{h[-1]['word_read']:.3f}")
    print("｜".join(o))
for m in names[1:]:
    P = M = 0
    for w in ("real", "synth"):
        if (names[0], w) in R and (m, w) in R: A, B = R[names[0], w], R[m, w]; p = sum(k(a) == g(a) and k(b) != g(b) for a, b in zip(A, B)); q = sum(k(b) == g(b) and k(a) != g(a) for a, b in zip(A, B)); P += p; M += q; print(f"  {names[0]} 対 {m} {w}：+{p}／−{q} p={score.mcnemar(p, q):.4f}")
    print(f"  {names[0]} 対 {m} 合わせて：+{P}／−{M} p={score.mcnemar(P, M):.4f}")
