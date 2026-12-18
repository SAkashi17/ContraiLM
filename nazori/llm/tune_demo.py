"""デモの読み方を選ぶ：開発用の合成 200 文（dev.pkl）で、幅と並べ方ごとの正解数と時間（R3_G＋LL1、MPS）。選び方：ていねいな読み方（α 0.25・幅 32）から 4 文を超えて減らない中で、いちばん速いもの。python tune_demo.py。2026-12-17"""
import json, time
import torch
import distill as D, tune2_hit as H
from decode import beam_decode
from decode2 import decode_reading_first
D.ENC = D.HERE / "results/lg_enc_LL1_rw.pt"; dev = "mps"; m, tok, _ = D.load_model(D.HERE / "results/distill3/R3_G.pt", dev)
I = [(r["feats"], r["gold"][0]) for r in D.load_items(D.HERE / "results/distill", "dev.pkl")]; R = {}
t = time.time(); R["幅32"] = (sum(H.hit(beam_decode(m, tok, F, dev, beams=32, alpha=.25, nbest=1)[0], r) for F, r in I), (time.time() - t) / len(I)); print("幅32", R["幅32"], flush=True)
for b, n, s in ((8, 4, 2), (12, 4, 2), (16, 4, 2), (16, 6, 4)):
    A = [0, 0]; t = time.time()
    for F, r in I: c = decode_reading_first(m, tok, F, dev, beams=b, alpha=.25, n_read=n, sbeams=s); A[0] += H.hit(c[0], r); A[1] += H.hit(max(c, key=lambda x: x["joint"]), r)
    T = (time.time() - t) / len(I); R[f"読み先 幅{b} 読み{n} 文{s}"] = (A, T); print(b, n, s, "読みの点", A[0], "読み＋文の点", A[1], f"{T:.2f} 秒", flush=True)
(D.HERE / "results/tune/デモ_dev.json").write_text(json.dumps(R, ensure_ascii=False))
