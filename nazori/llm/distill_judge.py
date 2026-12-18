"""distill.py の結果を、results/distill/決め方.md のとおりに採点する（Mac で動かす）。結果を見る前に書いた。2026-12-16
  python distill_judge.py [--out フォルダ]   → <out>/判定.{txt,json}
選び直し（参考の上限）は、候補を読みごとにまとめ、S の点数 ＋ 1.0 × 大きい LLM の log P(文＋「。」) で並べる（rerank_new100.py と同じ）。"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
HERE = Path(__file__).resolve().parent; CMP = HERE.parents[1] / "nazori-ios" / "compare"
sys.path[:0] = [str(HERE), str(HERE.parent / "common"), str(HERE.parent / "decoder"), str(HERE.parent / "webapp"), str(CMP)]
import score  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, default=HERE / "results" / "distill"); a = ap.parse_args()
NAMES = {"S": "S（今）", "S_T": "T（先生は大きい LLM）", "S_C": "C（学習を続けるだけ）", "S_G": "G（先生は正解）", "S_T_s1": "T（種 1、参考）"}
load = lambda p: [json.loads(l) for l in p.open(encoding="utf-8")]  # noqa: E731
raw = {(n, w): load(p) for n in NAMES for w in ("real", "synth") if (p := a.out / f"{n}_{w}.jsonl").exists()}
from eval_biglm import BigLM  # noqa: E402
import torch  # noqa: E402
texts = sorted({c["surface"] for (n, _), R in raw.items() for r in R for c in r["cands"]}, key=len)
cache = a.out / "judge_big.json"; big = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
todo = [t for t in texts if t not in big]
if todo:
    big.update(zip(todo, BigLM("llm-jp/llm-jp-3-150m", "mps" if torch.backends.mps.is_available() else "cpu").score(todo, batch=16))); cache.write_text(json.dumps(big, ensure_ascii=False), encoding="utf-8")


def pick(r, u):
    best: dict = {}
    for c in r["cands"]:
        k = score.kata(c["reading"])
        if k not in best or c["total"] > best[k]["total"]: best[k] = c
    return max(best.items(), key=lambda kc: kc[1]["total"] + u * big[kc[1]["surface"]])


RES: dict = {}
for (n, w), R in raw.items():
    for tag, u in (("", 0.0), ("＋選び直し", 1.0)):
        P = [pick(r, u) for r in R]; g = [score.kata(r["gold"][0]) for r in R]
        RES[n + tag, w] = {"id": [r.get("id", r.get("sid")) for r in R], "grp": [("新100" if r["set"] in ("cor", "day") else "前80") if w == "real" else "合成" for r in R], "set": [r.get("set", "合成") for r in R],
                           "ok": np.array([p[0] == y for p, y in zip(P, g)]), "ed": np.array([score.edit(p[0], y) for p, y in zip(P, g)], float), "n": np.array([len(y) for y in g], float),
                           "surf": np.array([score.norm(p[1]["surface"]) == score.norm(r["gold"][1]) for p, r in zip(P, R)]), "pred": [p[1]["surface"] for p in P], "gold": [r["gold"][1] for r in R]}
out: list = []; say = lambda t="": (print(t), out.append(t))  # noqa: E731
rng = np.random.default_rng(20261216); J: dict = {}
for w, ttl in (("real", "本物の 180 文"), ("synth", "合成の 400 文")):
    K = [k for k in RES if k[1] == w]
    if not K: continue
    say(f"## {ttl}")
    for k in K:
        d = RES[k]; gr = np.array(d["set"]); lab = {"m2": "続けて", "c1": "一筆", "s40": "文章モード", "cor": "cor", "day": "日常"}
        parts = "、".join(f"{lab.get(s, s)} {int(d['ok'][gr == s].sum())}/{int((gr == s).sum())}" for s in dict.fromkeys(d["set"])) if w == "real" else ""
        say(f"- {NAMES[k[0].replace('＋選び直し', '')]}{'＋選び直し' if '＋' in k[0] else ''}：読み {int(d['ok'].sum())}/{len(d['ok'])}（{d['ok'].mean():.1%}）、文字の誤り {d['ed'].sum() / d['n'].sum():.1%}、文 {int(d['surf'].sum())}" + (f"［{parts}］" if parts else ""))
    say()
    for x, y in (("S_T", "S"), ("S_T", "S_C"), ("S_T", "S_G"), ("S_C", "S"), ("S_G", "S"), ("S_T", "S＋選び直し"), ("S＋選び直し", "S"), ("S_T＋選び直し", "S＋選び直し"), ("S_T_s1", "S")):
        if (x, w) not in RES or (y, w) not in RES: continue
        A, B = RES[x, w], RES[y, w]; assert A["id"] == B["id"], (x, y)
        pl, mi = int((A["ok"] & ~B["ok"]).sum()), int((B["ok"] & ~A["ok"]).sum()); N = len(A["ok"]); W = rng.integers(0, N, (10000, N)); dd = A["ed"] - B["ed"]
        q = np.percentile(dd[W].sum(1) / A["n"][W].sum(1), [2.5, 97.5]); g = np.array(A["grp"])
        J[f"{x}−{y}|{w}"] = r = {"a": int(A["ok"].sum()), "b": int(B["ok"].sum()), "plus": pl, "minus": mi, "p": float(score.mcnemar(pl, mi)), "cer": float(dd.sum() / A["n"].sum()), "ci": [float(v) for v in q], "by": {s: int(A["ok"][g == s].sum()) - int(B["ok"][g == s].sum()) for s in dict.fromkeys(A["grp"])}}
        say(f"- {x} 対 {y}：{r['a']} 対 {r['b']}、+{pl}／−{mi}、p={r['p']:.4f}、文字の誤り {r['cer']:+.1%}（95% {q[0]:+.1%}〜{q[1]:+.1%}）" + (f"、組ごとの差 {r['by']}" if w == "real" else ""))
    if ("S_T", w) in RES and RES["S＋選び直し", w]["ok"].sum() > RES["S", w]["ok"].sum():
        t, s, u = (RES[k, w]["ok"].astype(float) for k in ("S_T", "S", "S＋選び直し")); W = rng.integers(0, len(t), (10000, len(t))); den = u[W].sum(1) - s[W].sum(1); f = (t[W].sum(1) - s[W].sum(1))[den > 0] / den[den > 0]
        say(f"- 取り戻せた割合（T−S）÷（S＋選び直し−S）：{(t.sum() - s.sum()) / max(u.sum() - s.sum(), 1):.0%}（95% {np.percentile(f, 2.5):.0%}〜{np.percentile(f, 97.5):.0%}）"); J[f"回収|{w}"] = float((t.sum() - s.sum()) / max(u.sum() - s.sum(), 1))
    say()
m = J.get("S_T−S|real")
if m:
    say("## 判定"); ok = m["p"] < .05 and m["a"] > m["b"] and min(m["by"].values()) >= 0
    say("1. " + ("覚えた（T が S より上）" if ok else "「覚えた」とは言えない。主のモデルは S のまま"))
    c = [J.get(f"S_T−S_C|{w}") for w in ("real", "synth")]; cs = [bool(r and r["p"] < .05 and r["a"] > r["b"]) for r in c]
    say("2. 学習を長くしただけではない：" + ("両方で言える" if all(cs) else f"本物 {'言える' if cs[0] else '分からない'}、合成 {'言える' if cs[1] else '分からない'}"))
    c = [J.get(f"S_T−S_G|{w}") for w in ("real", "synth")]; say("3. T 対 G：" + "、".join(f"{l} " + ("T が上" if r["p"] < .05 and r["a"] > r["b"] else "G が上" if r["p"] < .05 else "この文の数では分からない") for l, r in zip(("本物", "合成"), c) if r))
(a.out / "判定.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
(a.out / "判定.json").write_text(json.dumps({"pairs": J, "rows": {f"{k[0]}|{k[1]}": {"id": d["id"], "set": d["set"], "ok": d["ok"].tolist(), "pred": d["pred"], "gold": d["gold"]} for k, d in RES.items()}}, ensure_ascii=False, indent=1), encoding="utf-8")
