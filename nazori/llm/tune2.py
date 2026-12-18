"""速い探し方の試しと、S を同じ設定で読む（決め方は results/tune/決め方.md の続き）。 python tune2.py dev|real|S"""
import json, sys, time
import numpy as np, torch
import distill as D
from decode import beam_decode
from decode2 import decode_reading_first
sys.path[:0] = [str(D.HERE.parent / "webapp"), str(D.HERE.parents[1] / "nazori-ios/compare")]
import score
torch.set_num_threads(4); O = D.HERE / "results/tune"; T = D.HERE / "results/distill/S_T.pt"; L1 = D.HERE / "results/lg_enc_L1_rw.pt"; hit = lambda c, r: score.kata(c["reading"]) == score.kata(r)  # noqa: E731


def rf(m, tok, I, b):
    A, t = {"読みの点": [], "読み＋文の点": []}, time.time()
    for F, r in I:
        c = decode_reading_first(m, tok, F, "cpu", beams=b, alpha=.25, n_read=4, sbeams=2); A["読みの点"].append(hit(c[0], r)); A["読み＋文の点"].append(hit(max(c, key=lambda x: x["joint"]), r))
    return {k: np.array(v) for k, v in A.items()}, (time.time() - t) / len(I)


def real_items():
    import data, new_run
    from feats import featurize
    return [([featurize(x) for x in data.for_ours(i)], i["reading"]) for i in data.load(("m2", "c1", "s40")) + new_run.load()]


if sys.argv[1] == "dev":
    I = [(r["feats"], r["gold"][0]) for r in D.load_items(D.HERE / "results/distill", "dev.pkl")]; m, tok, _ = D.load_model(T, "cpu"); ok = []
    for b in (8, 16):
        A, t = rf(m, tok, I, b)
        for k, v in A.items(): print(f"読みが先 幅 {b}（{k}）：{int(v.sum())}/200、{t:.2f} 秒", flush=True); ok.append((t, b, k, int(v.sum())))
    g = sorted((x for x in ok if x[3] >= 114), key=lambda x: (x[0], -x[3])); (O / "設定2.json").write_text(json.dumps(g[0] if g else None, ensure_ascii=False)); print("選んだ探し方", g[0] if g else "なし（幅 32 のまま）")
elif sys.argv[1] == "real":
    s = json.loads((O / "設定2.json").read_text()); old = json.loads((O / "本物.json").read_text())["T＋L1"]
    if s: D.ENC = L1; m, tok, _ = D.load_model(T, "cpu"); A, t = rf(m, tok, real_items(), s[1]); v = A[s[2]]; o = np.array(old); p, q = int((v & ~o).sum()), int((o & ~v).sum()); print(f"T＋L1 読みが先 幅 {s[1]}（{s[2]}）：{int(v.sum())}/180、新しい 100 文 {int(v[80:].sum())}、{t:.2f} 秒。今の探し方の幅 32（{int(o.sum())}）との差 +{p}／−{q}", flush=True)
else:
    I = real_items(); T32 = np.array(json.loads((O / "本物.json").read_text())["T"]); m, tok, _ = D.load_model(D.S_CKPT, "cpu"); v = np.array([hit(beam_decode(m, tok, F, "cpu", beams=32, alpha=.25, nbest=1)[0], r) for F, r in I]); p, q = int((T32 & ~v).sum()), int((v & ~T32).sum()); print(f"S α 0.25 幅 32：{int(v.sum())}/180、新しい 100 文 {int(v[80:].sum())}、日常 {int(v[130:].sum())}。T（同じ設定）との差 +{p}／−{q}、p={score.mcnemar(p, q):.5f}"); (O / "S_本物.json").write_text(json.dumps(v.tolist()))
