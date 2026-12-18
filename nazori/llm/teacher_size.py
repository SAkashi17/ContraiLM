"""先生（大きい言語モデル）の大きさで、選び直しの伸びしろが変わるか。Mac だけで動かす（本物の線の候補の文を使うため）。2026-12-18
  python teacher_size.py      合成：R3_G の監視用 200 文（8 候補）、本物：iPhone と同じ設定の 180 文・短い線 250 本。重み u は合成で選ぶ"""
import json, pickle, sys, time
from math import comb
from pathlib import Path
import numpy as np, torch
sys.dont_write_bytecode = True
from eval_biglm import BigLM
H = Path(__file__).resolve().parent; W = H.parents[1] / "nazori-ios/onphone/work"; OUT = H / "results/teacher"
kata = lambda s: "".join(chr(ord(c) + 96) if "ぁ" <= c <= "ゖ" else c for c in s)
S = {"合成 200": [(r["gold"][0], r["cands"][: r["n_beam"]], (r["s0"] + .5 * r["ctc"])[: r["n_beam"]].tolist()) for r in pickle.load(open(H / "results/distill4/dev.pkl", "rb"))]}
for n, f in (("本物 180", "golden_real"), ("短い線 250", "short_all")):
    g = {x["id"]: kata(x["reading"]) for x in json.load(open(W / f"{f}.json"))}; S[n] = [(g[x["id"]], x["cands"], x["points"]) for x in json.load(open(W / f"pts_{f}.json"))]
def mc(a, b): p, m = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b)); n = p + m; return f"+{p}／−{m} p={min(1, 2 * sum(comb(n, k) for k in range(min(p, m) + 1)) / 2 ** n):.3f}" if n else "同じ"
texts = sorted({c[1] for v in S.values() for _, C, _ in v for c in C if c[1]}, key=len); dev = "mps" if torch.backends.mps.is_available() else "cpu"; print("文", len(texts), dev, {n: (len(v), "候補の中", sum(any(c[0] == g for c in C) for g, C, _ in v)) for n, v in S.items()}, flush=True)
for name in ("150m", "440m", "980m"):
    t = time.time(); lm = BigLM(f"llm-jp/llm-jp-3-{name}", dev); B = dict(zip(texts, lm.score(texts, batch=32))); del lm; torch.mps.empty_cache() if dev == "mps" else None
    for n, v in S.items():
        base = [bool(C) and C[int(np.argmax(p))][0] == g for g, C, p in v]; row = []
        for u in (.25, .5, 1.0, 1.5):
            ok = [bool(C) and C[int(np.argmax([a + u * B.get(c[1], -1e3) for a, c in zip(p, C)]))][0] == g for g, C, p in v]; row.append(f"u={u}: {sum(ok)}（{mc(ok, base)}）")
        print(name, n, "自分だけ", sum(base), "｜", "　".join(row), flush=True)
    print(f"  {time.time() - t:.0f} 秒", flush=True); json.dump(B, open(OUT / f"本物の文を含む_{name}.json", "w"), ensure_ascii=False)
