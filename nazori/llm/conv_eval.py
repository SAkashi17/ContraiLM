"""短い言葉と会話の文の物差し（全部合成の線。決め方は results/conv/決め方.md）。 python conv_eval.py 名前=重み=読み取り部 …   出力 results/conv/eval_<名前>.json。2026-12-17
  会話の文 200・会話の文節 300・決まり文句 204・ふつうの単語 200。iPhone の配置。読み方は iPhone と同じ幅 12・α 0.25（辞書なし）。線は作りおき（results/conv/eval_items.pkl）で、どのモデルも同じ"""
import json, os, pickle, sys
import numpy as np
sys.dont_write_bytecode = True
import distill as D
from decode import beam_decode
from feats import featurize
OUT = D.HERE / "results/conv"; N = int(os.environ.get("LIMIT", "0"))


def items():
    import onestroke as osk
    rng = np.random.default_rng(91217); dev = json.loads((D.HERE / "data/conv_dev.json").read_text(encoding="utf-8")); W = osk.load_corpus("train", "r2"); P = [("会話の文", s) for s in dev[:200]]
    one = lambda w, c: P.append((w, {"surface": "".join(x["surface"] for x in c), "chunks": c}))
    for s in dev[200:350] * 2: one("会話の文節", [s["chunks"][int(rng.integers(len(s["chunks"])))]])
    words = [json.loads(l) for l in (D.HERE / "data/words_c50.jsonl").open(encoding="utf-8")]; phr = {l.split("\t")[1] for l in (OUT / "phrases.tsv").read_text(encoding="utf-8").split("\n") if l}
    for w in [w for w in words if w["surface"] in phr] * 2: one("決まり文句", w["chunks"])
    k = 0
    while k < 200:
        s = W.words[int(rng.choice(len(W.words), p=W.wp))]
        if sum(len(c["reading"]) for c in s["chunks"]) >= 2: one("単語", s["chunks"]); k += 1
    R = []
    for w, s in P:
        t, _ = osk.synth_form(s, rng, "merge" if w == "会話の文" else "chunk", style=osk.synth_fns("stitcho")[1](rng), spelling="hepburn" if rng.random() < .5 else "kunrei", dwell=osk.DwellConfig(), synth="stitcho", merge=osk.MergeOpts(.1, .9), layout="iphone")
        R.append((w, [featurize(x) for x in t], D.gold_reading(s), s["surface"]))
    return R


def main():
    p = OUT / "eval_items.pkl"
    if not p.exists(): p.write_bytes(pickle.dumps(items()))
    I = pickle.loads(p.read_bytes()); dev = D.device_of(""); I = I[:: max(1, len(I) // N)] if N else I
    for a in sys.argv[1:]:
        n, ck, enc = a.split("="); f = OUT / f"eval_{n}.json"
        if f.exists(): print("ある", n); continue
        if not (D.HERE / ck).exists(): print("重みがない", n, ck); continue
        D.ENC = D.HERE / enc; m, tok, _ = D.load_model(D.HERE / ck, dev); R = []
        for w, x, r, s in I:
            c = beam_decode(m, tok, x, dev, beams=int(os.environ.get("BEAMS", "12")), alpha=.25, nbest=12); R.append({"kind": w, "gold": r, "text": s, "got": c[0]["reading"] if c else "", "ok": bool(c) and c[0]["reading"] == r, "in": any(y["reading"] == r for y in c)})
        f.write_text(json.dumps(R, ensure_ascii=False)); K = list(dict.fromkeys(x["kind"] for x in R))
        print(n, "、".join(f"{k} {sum(x['ok'] for x in R if x['kind'] == k)}/{sum(x['kind'] == k for x in R)}（候補 {sum(x['in'] for x in R if x['kind'] == k)}）" for k in K), flush=True)


if __name__ == "__main__": main()
