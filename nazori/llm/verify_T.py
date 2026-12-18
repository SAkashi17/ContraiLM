"""T の検証（Mac、学習なし）。決め方は results/verify_T/決め方.md。 python verify_T.py words|beam|quant。線の座標は書かない。2026-12-16"""
import json, os, sys, time
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True; HERE = Path(__file__).resolve().parent; OUT = HERE / "results/verify_T"
sys.path[:0] = [str(HERE), str(HERE.parent / "common"), str(HERE.parent / "webapp"), str(HERE.parents[1] / "nazori-ios/compare")]
import torch
import distill as D
import score
from decode import beam_decode
from feats import featurize
torch.set_num_threads(4); ok = lambda c, r: score.kata(c[0]["reading"]) == score.kata(r)  # noqa: E731
S, T = D.S_CKPT, HERE / "results/distill/S_T.pt"; C, C0 = D.ENC, HERE / "results/stitch/st_enc_stitcho.pt"


def sents():
    import data, new_run
    return [([featurize(s) for s in data.for_ours(i)], i["reading"], i["set"]) for i in data.load(("m2", "c1", "s40")) + new_run.load()]


def run(model, tok, items, beams=8):
    a, e, n, t = [], 0, 0, []
    for F, r, _ in items:
        t0 = time.perf_counter(); c = beam_decode(model, tok, F, "cpu", beams=beams, alpha=D.ALPHA, nbest=beams); t.append(time.perf_counter() - t0); a.append(bool(ok(c, r))); e += score.edit(score.kata(c[0]["reading"]), score.kata(r)); n += len(score.kata(r))
    return np.array(a), e / n, float(np.median(t))


def words():
    W = [json.loads(l) for l in (HERE.parent / "webapp/data/traces/P01.jsonl").open(encoding="utf-8")]; W = [r for r in W if r["phase"] == "trial" and r["status"] == "accepted" and r.get("task") != "sentences"]; I = [([featurize(np.array(r["points"], float))], r["reading"], "w") for r in W]; R = {}
    for en, enc in (("C0（主）", C0), ("C（この線で調整ずみ）", C)):
        for mn, ck in (("S", S), ("T", T)):
            D.ENC = enc; m, tok, _ = D.load_model(ck, "cpu"); R[en, mn] = run(m, tok, I); print(f"単語 {len(I)} 本 読み取り部 {en} {mn}：正解 {int(R[en, mn][0].sum())}、文字の誤り {R[en, mn][1]:.1%}", flush=True)
        a, b = R[en, "T"][0], R[en, "S"][0]; p, q = int((a & ~b).sum()), int((b & ~a).sum()); print(f"  T − S：+{p}／−{q}、p={score.mcnemar(p, q):.3f}", flush=True)


def beam():
    I = sents(); m, tok, _ = D.load_model(T, "cpu")
    for b in (1, 2, 4, 8): a, e, t = run(m, tok, I, b); print(f"幅 {b}：読み {int(a.sum())}/180、文字の誤り {e:.1%}、1 文の時間の中央値 {t:.2f} 秒（Mac の CPU、4 スレッド）", flush=True)


def quant():
    I = sents(); ref = None
    for bits in (32, 8, 4):
        m, tok, _ = D.load_model(T, "cpu"); m.lm = m.lm.merge_and_unload(); n = size = 0
        with torch.no_grad():
            for k, p in m.lm.named_parameters():
                n += p.numel()
                if bits == 32 or p.ndim < 2: size += p.numel() * 4; continue
                emb = "wte" in k or "wpe" in k or "lm_head" in k; w = p if emb else p.T                     # Conv1D は (入力, 出力)。1 行＝出力 1 本にそろえる
                q = 2 ** (bits - 1) - 1; g = w.shape[1] if bits == 8 else 32; pad = -w.shape[1] % g; v = torch.nn.functional.pad(w, (0, pad)).reshape(w.shape[0], -1, g); s = v.abs().amax(-1, keepdim=True).clamp(min=1e-9) / q
                v = ((v / s).round().clamp(-q - 1, q) * s).reshape(w.shape[0], -1)[:, :w.shape[1]]; p.copy_(v if emb else v.T); size += w.numel() * bits / 8 + s.numel() * 2
        a, e, _ = run(m, tok, I); ref = a if ref is None else ref; pl, mi = int((a & ~ref).sum()), int((ref & ~a).sum())
        print(f"{bits} ビット：読み {int(a.sum())}/180（元との差 +{pl}／−{mi}）、文字の誤り {e:.1%}、言語モデルの重み 約 {size / 1e6:.0f} MB（数 {n / 1e6:.1f} 百万）", flush=True)


if __name__ == "__main__":
    {"words": words, "beam": beam, "quant": quant}[sys.argv[1]]()
