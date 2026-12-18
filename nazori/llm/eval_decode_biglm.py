"""エンドツーエンド型（なぞり→文モデル）が自分で出した候補を、大きい日本語 LLM の「文としての自然さ」で選び直す。

カスケード型の候補は使わない。エンドツーエンド型の単体の成績を上げるための実験。

  候補  : ビーム探索＋CTC（decode.py）の上位の候補を、読みごとにまとめたもの（同じ読みで表記だけ違う候補は、点数の高い方を残す）
  点数  : なぞり→文モデルの点数（LLM の対数尤度 ＋ α·CTC） ＋ u × 大きい LLM の log P(文 ＋「。」)
  α は、そのモデルの eval_decode.py の結果（合成の文で決めた値）を使う。u は合成の文（評価用の後ろ 100 文）で決める。実データは見ない。

  python eval_decode_biglm.py --ckpt results/llm_s3_small_en_mix_rw_long.pt
  → results/<モデル名>_decode_biglm.json, _decode_biglm.md。候補は results/<モデル名>_e2e_cands.pkl に保存して使い回す。
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import jaconv
import numpy as np
import torch

from compare_encoders import mcnemar
from eval_biglm import BigLM
from eval_llm import cer

HERE = Path(__file__).resolve().parent
R = HERE / "results"
US = [0.0, 0.25, 0.5, 1.0, 2.0]


def build(ckpt: Path, device: str, alpha: float, beams: int, n_dev: int, n_test: int):
    from decode import beam_decode
    from encoder import Corpus
    from eval_llm import load, load_sentence_trials
    from feats import featurize
    from swipe_llm import synth_sentence
    from synth2 import DwellConfig
    model, tok = load(ckpt, device)
    sents = Corpus("test").sents
    rng = np.random.default_rng(99)                       # eval_decode.py と同じ軌跡
    synth = [(synth_sentence(s, rng, dwell=DwellConfig()), jaconv.hira2kata("".join(c["reading"] for c in s["chunks"])), s["surface"]) for s in sents]
    data = load_sentence_trials()
    sets = {"dev": synth[len(synth) - n_dev:], "test": synth[:n_test],
            "real": [(trajs, jaconv.hira2kata("".join(c["reading"] for c in s["chunks"])), s["surface"]) for _, s, trajs in data]}
    out = {}
    for name, items in sets.items():
        cands = []
        for trajs, _, _ in items:
            nb = beam_decode(model, tok, [featurize(t) for t in trajs], device, beams=beams, alpha=alpha, nbest=beams)
            best: dict = {}
            for c in nb:                                  # 読みごとに、点数のいちばん高い候補を残す
                if c["reading"] not in best or c["total"] > best[c["reading"]]["total"]:
                    best[c["reading"]] = c
            cands.append(sorted(best.values(), key=lambda c: -c["total"]))
        out[name] = {"cands": cands, "gold": [(r, s) for _, r, s in items]}
        print(f"  候補を作った: {name} {len(items)} 文（読みの違う候補は平均 {np.mean([len(c) for c in cands]):.1f} 件）", flush=True)
    return out


def run(d, big, u):
    rows = []
    for cands, (gold_r, gold_s) in zip(d["cands"], d["gold"]):
        order = sorted(range(len(cands)), key=lambda i: -(cands[i]["total"] + (u * big[cands[i]["surface"]] if u else 0.0)))[:3]
        top = [(cands[i]["reading"], cands[i]["surface"]) for i in order]
        rows.append({"read": top[0][0] == gold_r, "surf": top[0][1] == gold_s, "cer": float(cer(top[0][0], gold_r)),
                     "read3": any(r == gold_r for r, _ in top), "surf3": any(s == gold_s for _, s in top),
                     "oracle": any(c["reading"] == gold_r for c in cands), "pred": top[0][1], "cands": [s for _, s in top]})
    return rows


def summ(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in ("read", "surf", "cer", "read3", "surf3", "oracle")} | {"n": len(rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--models", default="llm-jp/llm-jp-3-150m,llm-jp/llm-jp-3-980m")
    ap.add_argument("--beams", type=int, default=12)
    ap.add_argument("--n_dev", type=int, default=100)
    ap.add_argument("--n_test", type=int, default=200)
    ap.add_argument("--device", default="")
    ap.add_argument("--batch", type=int, default=16, help="大きい LLM に一度に入れる文の数（48 だと、長い候補があるときに Mac のメモリが足りなくなった）")
    ap.add_argument("--cands", default="", help="候補のファイル（eval_decode2.py が書いた *_e2e2_cands.pkl）。指定すると、結果は *_decode2_biglm に書く")
    args = ap.parse_args()
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    ckpt = Path(args.ckpt)
    t0 = time.time()
    log = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)   # noqa: E731
    dj = json.loads((R / f"{ckpt.stem}_decode.json").read_text(encoding="utf-8"))
    alpha = dj["alpha"]
    cache = Path(args.cands) if args.cands else R / f"{ckpt.stem}_e2e_cands.pkl"
    stem = f"{ckpt.stem}_decode2_biglm" if args.cands else f"{ckpt.stem}_decode_biglm"
    if cache.exists():
        sets = pickle.loads(cache.read_bytes())
    else:
        sets = build(ckpt, device, alpha, args.beams, args.n_dev, args.n_test)
        cache.write_bytes(pickle.dumps(sets))
    how = f"読みを先に決める復号（{cache.name}）の結果" if args.cands else f"ビーム探索＋CTC（α={alpha}、幅 {args.beams}）の結果を読みごとにまとめたもの"
    log(f"候補の準備ができた（{how}）")
    surfaces = sorted({c["surface"] for d in sets.values() for cs in d["cands"] for c in cs})
    res = {"ckpt": str(ckpt), "alpha": alpha, "beams": args.beams, "cands": str(cache), "models": {}}
    base = {k: run(sets[k], {}, 0.0) for k in sets}
    b = {k: summ(v) for k, v in base.items()}
    res["base"] = b
    head = ["| 採点 | u | 合成の文：読みの一致 | 実際の文：読みの一致 | 文の一致 | 読みの文字誤り率 | 上位3件に正解の読み | 候補の中に正解の読み |", "|---|---|---|---|---|---|---|---|"]
    md = [f"# エンドツーエンド型の候補を、大きい日本語 LLM で選び直す（{ckpt.stem}）", "",
          f"候補は、{how}。u は合成の {len(sets['dev']['gold'])} 文で決めた。カスケード型の候補は使っていない。", ""] + head
    md.append(f"| なぞり→文モデルだけ | 0 | {b['test']['read']:.1%} | {b['real']['read']:.1%} | {b['real']['surf']:.1%} | {b['real']['cer']:.3f} | {b['real']['read3']:.1%} | {b['real']['oracle']:.1%} |")
    notes = []
    for name in args.models.split(","):
        lm = BigLM(name, device)
        big = dict(zip(surfaces, lm.score(surfaces, batch=args.batch)))
        dev = {u: summ(run(sets["dev"], big, u)) for u in US}
        ub = max((u for u in US if u > 0), key=lambda u: (dev[u]["read"], -dev[u]["cer"]))
        rows = {k: run(sets[k], big, ub) for k in ("test", "real")}
        t, r = summ(rows["test"]), summ(rows["real"])
        mt = mcnemar([x["read"] for x in base["test"]], [x["read"] for x in rows["test"]])
        mr = mcnemar([x["read"] for x in base["real"]], [x["read"] for x in rows["real"]])
        lower = [x["cer"] > y["cer"] for x, y in zip(base["real"], rows["real"])]; higher = [x["cer"] < y["cer"] for x, y in zip(base["real"], rows["real"])]
        by_u = {str(u): summ(run(sets["real"], big, u))["read"] for u in US}
        res["models"][name] = {"params": lm.params, "u": ub, "dev": {str(u): dev[u] for u in US}, "test": t, "real": r, "test_vs_base": mt, "real_vs_base": mr,
                               "cer_lower": int(sum(lower)), "cer_higher": int(sum(higher)), "sign_p": mcnemar(higher, lower)["p"], "real_by_u": by_u,
                               "real_rows": rows["real"]}
        md.append(f"| ＋{name.split('/')[-1]}（{lm.params / 1e6:.0f}M） | {ub} | {t['read']:.1%} | {r['read']:.1%} | {r['surf']:.1%} | {r['cer']:.3f} | {r['read3']:.1%} | {r['oracle']:.1%} |")
        notes.append(f"- {name.split('/')[-1]}: 合成の文 +{mt['only_new']}／−{mt['only_base']}（p={mt['p']:.3f}）、実際の文 +{mr['only_new']}／−{mr['only_base']}（p={mr['p']:.3f}）、"
                     f"文字誤り率が下がった文 {sum(lower)}／上がった文 {sum(higher)}。（参考）実際の文での u ごとの値: " + "、".join(f"u={u} {by_u[str(u)]:.0%}" for u in US))
        log(md[-1]); log(notes[-1])
        last = (name, rows["real"])
        del lm
        if device == "mps":
            torch.mps.empty_cache()
    md += ["", "なぞり→文モデルだけ（u=0）との差（読みの一致）", ""] + notes
    md += ["", f"文ごとの出力（正解 → なぞり→文モデルだけ ／ ＋{last[0].split('/')[-1]} の上位3件。○ は 1位の読みが正解）", ""]
    for (gold_r, gold_s), a, c in zip(sets["real"]["gold"], base["real"], last[1]):
        md.append(f"- {'○' if c['read'] else '　'} {gold_s} → {a['pred']} ／ {'、'.join(c['cands'])}")
    res["seconds"] = time.time() - t0
    res["base_real_rows"] = [{k: r[k] for k in ("read", "surf", "cer", "read3", "surf3", "oracle", "pred")} for r in base["real"]]
    (R / f"{stem}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (R / f"{stem}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    log("書き出し:", R / f"{stem}.md")


if __name__ == "__main__":
    main()
