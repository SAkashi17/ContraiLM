"""会話の学習の判定（決め方は results/conv/決め方.md）。 python conv_judge.py 相手 名前 …"""
import json, sys
from math import comb
from pathlib import Path
H = Path(__file__).resolve().parent / "results"
def mc(a, b): p, m = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b)); n = p + m; return f"+{p}／−{m} p={min(1, 2 * sum(comb(n, k) for k in range(min(p, m) + 1)) / 2 ** n) if n else 1:.2g}"
E = lambda n: json.load(open(H / f"conv/eval_{n}.json", encoding="utf-8"))
ok = lambda r: bool(r["cands"]) and (r["cands"][0]["reading"] if isinstance(r["cands"][0], dict) else r["cands"][0][0]) == (r["gold"][0] if isinstance(r["gold"], list) else r["gold"])
def synth(n):
    for d in ("conv", "distill4", "distill3", "joint", "ctx"):
        p = H / d / f"{n}_synth.jsonl"
        if p.exists(): return [ok(json.loads(l)) for l in p.open(encoding="utf-8")]
base = sys.argv[1]; B = E(base); SB = synth(base); print("相手", base, "｜700 個", sum(r["ok"] for r in B if r["kind"] != "決まり文句"), "｜合成 400", sum(SB) if SB else "")
for n in sys.argv[2:]:
    A = E(n); S = synth(n); f = lambda K, R: [r["ok"] for r in R if r["kind"] in K]; row = []
    for w, K in (("700 個", ("会話の文", "会話の文節", "単語")), ("会話の文", ("会話の文",)), ("文節", ("会話の文節",)), ("単語", ("単語",)), ("決まり文句", ("決まり文句",))): row.append(f"{w} {sum(f(K, A))}（{mc(f(K, A), f(K, B))}）")
    print(n, "｜".join(row), "｜合成 400", f"{sum(S)}（{mc(S, SB)}）" if S and SB else "なし")
