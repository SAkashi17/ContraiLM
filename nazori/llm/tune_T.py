"""読み方の設定を、監視用の合成の文で選ぶ（決め方は results/tune/決め方.md）。 python tune_T.py dev ／ python tune_T.py real <α> <幅>。2026-12-16"""
import json, sys, time
import numpy as np, torch
import distill as D
from decode import beam_decode
sys.path[:0] = [str(D.HERE.parent / "webapp"), str(D.HERE.parents[1] / "nazori-ios/compare")]
import score
torch.set_num_threads(4); O = D.HERE / "results/tune"; T = D.HERE / "results/distill/S_T.pt"; L1 = D.HERE / "results/lg_enc_L1_rw.pt"; C = D.ENC
def go(m, tok, I, a, b):  # noqa: E302
    ok, t = [], time.time()
    for F, r in I: c = beam_decode(m, tok, F, "cpu", beams=b, alpha=a, nbest=1); ok.append(score.kata(c[0]["reading"]) == score.kata(r))
    return np.array(ok), (time.time() - t) / len(I)
if sys.argv[1] == "dev":  # noqa: E305
    I = [(r["feats"], r["gold"][0]) for r in D.load_items(D.HERE / "results/distill", "dev.pkl")]; m, tok, _ = D.load_model(T, "cpu"); R = {}
    for a in (.25, .5, .75, 1.): ok, t = go(m, tok, I, a, 8); R[a] = int(ok.sum()); print(f"α {a} 幅 8：{R[a]}/200、{t:.2f} 秒", flush=True)
    a = max(R, key=lambda x: (R[x], -abs(x - .5))); prev = R[a]; best = 8
    for b in (16, 32):
        ok, t = go(m, tok, I, a, b); n = int(ok.sum()); print(f"α {a} 幅 {b}：{n}/200、{t:.2f} 秒", flush=True)
        if best == b // 2 and n >= prev + 2: best = b
        prev = n
    print("選んだ設定：α", a, "幅", best); (O / "設定.json").write_text(json.dumps({"alpha": a, "beams": best}))
else:
    import data, new_run
    from feats import featurize
    s = json.loads((O / "設定.json").read_text()); items = data.load(("m2", "c1", "s40")) + new_run.load(); I = [([featurize(x) for x in data.for_ours(i)], i["reading"]) for i in items]; out = {}
    for n, e in (("T", C), ("T＋L1", L1)):
        D.ENC = e; m, tok, _ = D.load_model(T, "cpu"); x, _ = go(m, tok, I, .5, 8); y, t = go(m, tok, I, s["alpha"], s["beams"]); p, q = int((y & ~x).sum()), int((x & ~y).sum()); out[n] = y.tolist(); print(f"{n}：今まで {int(x.sum())}/180 → 選んだ設定 {int(y.sum())}/180、+{p}／−{q}、p={score.mcnemar(p, q):.3f}、新しい 100 文 {int(y[80:].sum())}、1 文 {t:.2f} 秒", flush=True)
    (O / "本物.json").write_text(json.dumps(out))
