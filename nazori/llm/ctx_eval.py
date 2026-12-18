"""前の文が手がかりになるか（合成の線。決め方は results/ctx/決め方.md）。 python ctx_eval.py 名前=重み=読み取り部 …   出力 results/ctx/eval_<名前>.json。2026-12-18
  data/ctx_dev.json（前の文つきの取り置きの文）を、前の文あり・なしで読む。読み方は iPhone と同じ幅 12・α 0.25。線はどのモデルも同じ"""
import json, os, pickle, sys
from math import comb
import numpy as np
sys.dont_write_bytecode = True
import ctx_model as C
import distill as D
from decode import beam_decode
from feats import featurize
OUT = D.HERE / "results/ctx"; N = int(os.environ.get("LIMIT", "0"))


def items():
    import onestroke as osk
    rng = np.random.default_rng(51218); R = []
    for s in json.loads((D.HERE / "data/ctx_dev.json").read_text(encoding="utf-8")):
        t, _ = osk.synth_form(s, rng, "merge", style=osk.synth_fns("stitcho")[1](rng), spelling="hepburn" if rng.random() < .5 else "kunrei", dwell=osk.DwellConfig(), synth="stitcho", merge=osk.MergeOpts(.1, .9), layout="iphone")
        R.append((s["kind"], [featurize(x) for x in t], D.gold_reading(s), s["surface"], s["ctx"]))
    return R


def test(a, b):
    p, m = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b)); n = p + m
    return f"+{p}／−{m} p={min(1, 2 * sum(comb(n, k) for k in range(min(p, m) + 1)) / 2 ** n):.3f}"


def main():
    p = OUT / "eval_items.pkl"
    if not p.exists(): p.write_bytes(pickle.dumps(items()))
    I = pickle.loads(p.read_bytes()); dev = D.device_of(""); I = I[:: max(1, len(I) // N)] if N else I
    for a in sys.argv[1:]:
        n, ck, enc = a.split("="); f = OUT / f"eval_{n}.json"
        if f.exists(): print("ある", n); continue
        if not (D.HERE / ck).exists(): print("重みがない", n, ck); continue
        D.ENC = D.HERE / enc; m, tok, _ = D.load_model(D.HERE / ck, dev); C.install(m); R = []
        for k, x, r, s, c in I:
            row = {"kind": k, "gold": r, "text": s, "ctx": c}
            for w, t in (("with", c), ("without", "")):
                m.ctx_fixed = C.ctx_ids(tok, t); b = beam_decode(m, tok, x, dev, beams=12, alpha=.25, nbest=12); b = b[0] if b else {"reading": "", "surface": ""}
                row[w] = {"reading": b["reading"], "surface": b["surface"], "read": b["reading"] == r, "both": b["reading"] == r and b["surface"] == s}
            R.append(row)
        f.write_text(json.dumps(R, ensure_ascii=False))
        for k in ["全部"] + sorted({x["kind"] for x in R}):
            G = [x for x in R if k in ("全部", x["kind"])]; print(n, k, len(G), "、".join(f"{w2}：前の文あり {sum(x['with'][w] for x in G)}・なし {sum(x['without'][w] for x in G)}（{test([x['with'][w] for x in G], [x['without'][w] for x in G])}）" for w, w2 in (("read", "読み"), ("both", "読みと文"))), flush=True)


if __name__ == "__main__": main()
