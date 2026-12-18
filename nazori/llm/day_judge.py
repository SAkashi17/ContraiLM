"""D1（日常の文を混ぜた学習）を S と比べる。決め方は results/day/決め方.md。結果を見る前に書いた。2026-12-16"""
import json, os, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent / "common"), str(HERE.parent / "decoder"), str(HERE.parent / "webapp"), str(HERE.parents[1] / "nazori-ios/compare")]
import score
from eval_biglm import BigLM
load = lambda p: [json.loads(l) for l in open(HERE / "results" / p, encoding="utf-8")]  # noqa: E731
A, B = load("day/D1_real.jsonl"), load("distill/S_real.jsonl"); assert [r["id"] for r in A] == [r["id"] for r in B] and len(A) == 180
t = sorted({c["surface"] for r in A + B for c in r["cands"]}, key=len); big = dict(zip(t, BigLM("llm-jp/llm-jp-3-150m", "mps").score(t, batch=16)))


def pick(r, u):
    best = {}
    for c in r["cands"]:
        k = score.kata(c["reading"])
        if k not in best or c["total"] > best[k]["total"]: best[k] = c
    return max(best.items(), key=lambda kc: kc[1]["total"] + u * big[kc[1]["surface"]])


g = [score.kata(r["gold"][0]) for r in A]; st = np.array([r["set"] for r in A]); n = np.array([len(x) for x in g]); out = []; say = lambda s: (print(s), out.append(s))  # noqa: E731
G = {"日常 50": st == "day", "残り 130": st != "day", "文集 50": st == "cor", "前の 80": ~np.isin(st, ["day", "cor"]), "全部 180": st != ""}; V = {}
for u, ttl in ((0.0, "モデルだけ（判定に使う）"), (1.0, "大きい LLM で選び直し")):
    pa, pb = [pick(r, u) for r in A], [pick(r, u) for r in B]; a, b = (np.array([p[0] == y for p, y in zip(P, g)]) for P in (pa, pb)); ea, eb = (np.array([score.edit(p[0], y) for p, y in zip(P, g)]) for P in (pa, pb)); V[u] = (a, b)
    say(f"## {ttl}")
    for k, m in G.items():
        pl, mi = int((a & ~b & m).sum()), int((b & ~a & m).sum()); say(f"{k}：D1 {int(a[m].sum())}、S {int(b[m].sum())}、+{pl}／−{mi}、p={score.mcnemar(pl, mi):.3f}、文字の誤り D1 {ea[m].sum() / n[m].sum():.1%}・S {eb[m].sum() / n[m].sum():.1%}")
    if not u: D = [{"id": r["id"], "gold": r["gold"][1], "D1": x[1]["surface"], "S": y[1]["surface"], "D1ok": bool(p), "Sok": bool(q)} for r, x, y, p, q in zip(A, pa, pb, a, b) if p != q]
a, b = V[0.0]; dd = int(a[G["日常 50"]].sum() - b[G["日常 50"]].sum()); dr = int(a[G["残り 130"]].sum() - b[G["残り 130"]].sum())
say(f"判定：日常 {dd:+d}、残り {dr:+d} → " + ("D3・S3 をすすめる" if dd >= 3 and dr >= -5 else "すすめない。理由を調べる" if dd <= 0 else "向きがはっきりしない。すすめない"))
p = HERE / "results/day/D1_synth.jsonl"; q = HERE / "results/distill/S_synth.jsonl"
if q.exists(): X, Y = load("day/D1_synth.jsonl"), load("distill/S_synth.jsonl"); f = lambda R: np.array([score.kata(r["cands"][0]["reading"]) == score.kata(r["gold"][0]) for r in R]); x, y = f(X), f(Y); pl, mi = int((x & ~y).sum()), int((y & ~x).sum()); say(f"合成の 400 文（文集の文）：D1 {int(x.sum())}、S {int(y.sum())}、+{pl}／−{mi}、p={score.mcnemar(pl, mi):.3f}")  # noqa: E702,E731
else: X = load("day/D1_synth.jsonl"); say(f"合成の 400 文（文集の文）：D1 {sum(score.kata(r['cands'][0]['reading']) == score.kata(r['gold'][0]) for r in X)}（S はまだ）")
(HERE / "results/day/比較.json").write_text(json.dumps({"summary": out, "違う文": D}, ensure_ascii=False, indent=1), encoding="utf-8"); (HERE / "results/day/比較.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
