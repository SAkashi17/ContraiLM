"""復号のしかたを比べる：貪欲法（これまで）／ビーム探索（候補を複数）／ビーム探索＋読み取り部（CTC）の併用。

  合成の文（学習に使っていない 800 文のうち）
    ・後ろの n_dev 文で、CTC の重み α を決める（読みの一致が最も高い α。同じなら文字誤り率が低い方）
    ・前の n_test 文で、貪欲法・α=0・決めた α を比べる
  文章モードの実データ（40 文）
    ・貪欲法・α=0・合成で決めた α を比べる。ほかの α の値も参考に出す（実データを見て α を選ぶのは後知恵なので、主な結果には使わない）
  どちらも、1位の読みの一致・文の一致・読みの文字誤り率と、上位 3 件に正解が入る割合を出す。

  python eval_decode.py --ckpt results/llm_s3_small_enmix_long.pt --encoder results/enc_en_mix_rw.pt
  → results/<ckpt名>[__<読み取り部名>]_decode.json, _decode.md
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jaconv
import numpy as np
import torch

from compare_encoders import mcnemar
from decode import beam_decode
from encoder import Corpus
from eval_llm import cer, load, load_sentence_trials, pair_swap, split_output
from feats import featurize
from swipe_llm import synth_sentence
from synth2 import DwellConfig

HERE = Path(__file__).resolve().parent
R = HERE / "results"


def run(model, tok, device, items, alpha, beams):
    """items: [(文節ごとの特徴量, 正解の読み, 正解の文)]。alpha が None なら貪欲法。文ごとの記録を返す。"""
    rows = []
    for feats, gold_r, gold_s in items:
        if alpha is None:
            r, s = split_output(tok.decode(model.generate(feats, device=device)))
            cands = [{"reading": r, "surface": s}]
        else:
            cands = beam_decode(model, tok, feats, device, beams=beams, alpha=alpha, nbest=3)
        top = cands[0]
        rows.append({"read": top["reading"] == gold_r, "surf": top["surface"] == gold_s, "cer": float(cer(top["reading"], gold_r)),
                     "read3": any(c["reading"] == gold_r for c in cands), "surf3": any(c["surface"] == gold_s for c in cands),
                     "pred": top["surface"], "pred_reading": top["reading"], "cands": [c["surface"] for c in cands]})
    return rows


def summ(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in ("read", "surf", "cer", "read3", "surf3")} | {"n": len(rows)}


def line(label, o):
    return f"| {label} | {o['read']:.1%} | {o['surf']:.1%} | {o['cer']:.3f} | {o['read3']:.1%} | {o['surf3']:.1%} |"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--encoder", default="")
    ap.add_argument("--beams", type=int, default=8)
    ap.add_argument("--alphas", default="0,0.1,0.2,0.3,0.5,1.0")
    ap.add_argument("--n_dev", type=int, default=100)
    ap.add_argument("--n_test", type=int, default=200)
    ap.add_argument("--device", default="")
    args = ap.parse_args()
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    ckpt, enc = Path(args.ckpt), (Path(args.encoder) if args.encoder else None)
    model, tok = load(ckpt, device, enc)
    alphas = [float(a) for a in args.alphas.split(",")]
    name = ckpt.stem + (f"__{enc.stem}" if enc else "")
    t0 = time.time()
    log = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)   # noqa: E731

    # 合成の文（eval_llm.py と同じ乱数で軌跡を作る）
    sents = Corpus("test").sents
    rng = np.random.default_rng(99)
    synth = []
    for s in sents:
        tr = synth_sentence(s, rng, dwell=DwellConfig())
        synth.append(([featurize(t) for t in tr], jaconv.hira2kata("".join(c["reading"] for c in s["chunks"])), s["surface"]))
    dev, test = synth[len(synth) - args.n_dev:], synth[: args.n_test]
    res = {"ckpt": str(ckpt), "encoder": str(enc) if enc else None, "beams": args.beams, "synth_dev": {}, "synth_test": {}, "real": {}}
    for a in alphas:
        res["synth_dev"][str(a)] = summ(run(model, tok, device, dev, a, args.beams))
        log(f"合成・α を決める {len(dev)} 文  α={a}: 読み一致 {res['synth_dev'][str(a)]['read']:.1%}  CER {res['synth_dev'][str(a)]['cer']:.3f}")
    best = max(alphas, key=lambda a: (res["synth_dev"][str(a)]["read"], -res["synth_dev"][str(a)]["cer"]))
    res["alpha"] = best
    log(f"→ α = {best}")

    methods = [("貪欲法（これまで）", None), ("ビーム探索（α=0）", 0.0)] + ([(f"ビーム探索＋CTC（α={best}）", best)] if best > 0 else [])
    md = [f"# 復号の比較（{name}、ビーム幅 {args.beams}）", "", f"CTC の重み α は、合成の {len(dev)} 文で決めた: **α = {best}**", "",
          "| α | " + " | ".join(str(a) for a in alphas) + " |", "|---|" + "---|" * len(alphas),
          "| 読みの一致 | " + " | ".join(f"{res['synth_dev'][str(a)]['read']:.1%}" for a in alphas) + " |",
          "| 読みの文字誤り率 | " + " | ".join(f"{res['synth_dev'][str(a)]['cer']:.3f}" for a in alphas) + " |", ""]
    head = ["| 方法 | 読みの一致（1位） | 文の一致（1位） | 読みの文字誤り率 | 上位3件に正解の読み | 上位3件に正解の文 |", "|---|---|---|---|---|---|"]

    md += [f"## 合成の文（{len(test)} 文）", ""] + head
    rows = {}
    for label, a in methods:
        rows[label] = run(model, tok, device, test, a, args.beams)
        res["synth_test"][label] = summ(rows[label])
        md.append(line(label, res["synth_test"][label])); log("合成", md[-1])
    base = rows[methods[0][0]]
    for label, _ in methods[1:]:
        v = mcnemar([r["read"] for r in base], [r["read"] for r in rows[label]])
        res["synth_test"][label]["vs_greedy_read"] = v
        md.append(f"- {label} と貪欲法（読みの一致）: +{v['only_new']}／−{v['only_base']}、p={v['p']:.4f}")

    data = load_sentence_trials()
    if data:
        real = [([featurize(t) for t in trajs], jaconv.hira2kata("".join(c["reading"] for c in s["chunks"])), s["surface"]) for _, s, trajs in data]
        md += ["", f"## 文章モードの実データ（{len(real)} 文）", ""] + head
        rows = {}
        extra = [(f"（参考）α={a}", a) for a in alphas if a not in (0.0, best)]
        for label, a in methods + extra:
            rows[label] = run(model, tok, device, real, a, args.beams)
            res["real"][label] = summ(rows[label])
            md.append(line(label, res["real"][label])); log("実データ", md[-1])
        base = rows[methods[0][0]]
        md.append("")
        for label, _ in methods[1:]:
            v = mcnemar([r["read"] for r in base], [r["read"] for r in rows[label]])
            lower = [b["cer"] > r["cer"] for b, r in zip(base, rows[label])]; higher = [b["cer"] < r["cer"] for b, r in zip(base, rows[label])]
            sign = mcnemar(higher, lower)
            v3 = mcnemar([r["surf"] for r in base], [r["surf3"] for r in rows[label]])
            res["real"][label] |= {"vs_greedy_read": v, "cer_lower": int(sum(lower)), "cer_higher": int(sum(higher)), "sign_p": sign["p"], "top3_vs_greedy_surf": v3}
            md.append(f"- {label} と貪欲法: 読みの一致 +{v['only_new']}／−{v['only_base']}（p={v['p']:.3f}）、"
                      f"文字誤り率が下がった文 {sum(lower)}／上がった文 {sum(higher)}（p={sign['p']:.3f}）、"
                      f"貪欲法の1位の文と比べた上位3件 +{v3['only_new']}／−{v3['only_base']}（p={v3['p']:.3f}）")
        last = methods[-1][0]
        md += ["", f"文ごとの出力（正解 → 貪欲法 ／ {last} の上位3件。○ は上位3件に正解の文がある）", ""]
        for (_, s, _), b, r in zip(data, base, rows[last]):
            md.append(f"- {'○' if r['surf3'] else '　'} {s['surface']} → {b['pred']} ／ {'、'.join(r['cands'])}")
        res["real_rows"] = {label: [{k: r[k] for k in ("read", "surf", "cer", "read3", "surf3", "pred", "cands")} for r in rs] for label, rs in rows.items()}
        pair = [bool(s["pair_words"]) and pair_swap(s) is not None for _, s, _ in data]
        res["real_pair"] = {label: {"n": int(sum(pair)), "read": float(np.mean([r["read"] for r, p in zip(rs, pair) if p])),
                                    "swapped": float(np.mean([r["pred_reading"] == pair_swap(s) for r, p, (_, s, _) in zip(rs, pair, data) if p]))}
                            for label, rs in rows.items()}
    res["seconds"] = time.time() - t0
    (R / f"{name}_decode.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (R / f"{name}_decode.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    log("書き出し:", R / f"{name}_decode.md")


if __name__ == "__main__":
    main()
