"""読みを先に決める復号（decode2.py）を、これまでのビーム探索＋CTC（decode.py）と比べる。なぞり→文モデルだけを使う。

  合成の文（学習に使っていない 800 文のうち）
    ・後ろの n_dev 文で、CTC の重み α と、候補の並べ方（read／joint）を決める（読みの一致が最も高い組。同じなら文字誤り率が低い方）
    ・前の n_test 文で、これまでのビーム探索＋CTC（α は eval_decode.py が決めた値）と比べる（同じ文どうしの比較）
  文章モードの実データ（40 文）
    ・合成で決めた設定で測り、eval_decode.py の結果（文ごとの記録）と同じ文どうしで比べる
    ・ほかの設定の値も参考に出す（実データを見て設定を選ぶのは後知恵なので、主な結果には使わない）

  python eval_decode2.py --ckpt results/llm_s3_small_en_mix_rw_fix.pt
  → results/<ckpt名>_decode2.json, _decode2.md。候補は results/<ckpt名>_e2e2_cands.pkl（eval_decode_biglm.py --cands で使える）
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
from decode import beam_decode
from decode2 import decode_reading_first, rank
from encoder import Corpus
from eval_llm import cer, load, load_sentence_trials
from feats import featurize
from swipe_llm import synth_sentence
from synth2 import DwellConfig

HERE = Path(__file__).resolve().parent
R = HERE / "results"
KEYS = ("read", "surf", "cer", "read3", "surf3", "oracle")


def row(cands, gold_r, gold_s):
    top = cands[:3]
    return {"read": top[0]["reading"] == gold_r, "surf": top[0]["surface"] == gold_s, "cer": float(cer(top[0]["reading"], gold_r)),
            "read3": any(c["reading"] == gold_r for c in top), "surf3": any(c["surface"] == gold_s for c in top),
            "oracle": any(c["reading"] == gold_r for c in cands), "pred": top[0]["surface"], "pred_reading": top[0]["reading"],
            "cands": [c["surface"] for c in top], "n_cands": len(cands)}


def summ(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in KEYS} | {"n": len(rows), "n_cands": float(np.mean([r["n_cands"] for r in rows]))}


def line(label, o):
    return f"| {label} | {o['read']:.1%} | {o['surf']:.1%} | {o['cer']:.3f} | {o['read3']:.1%} | {o['surf3']:.1%} | {o['oracle']:.1%} |"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--beams", type=int, default=8)
    ap.add_argument("--n_read", type=int, default=8)
    ap.add_argument("--sbeams", type=int, default=4)
    ap.add_argument("--alphas", default="0,0.1,0.2,0.3,0.5,1.0")
    ap.add_argument("--n_dev", type=int, default=100)
    ap.add_argument("--n_test", type=int, default=200)
    ap.add_argument("--device", default="")
    ap.add_argument("--smoke", default="", help="試運転：少ない文で動かし、結果をこのフォルダに書く（results は汚さない）")
    args = ap.parse_args()
    if args.smoke:
        args.n_dev, args.n_test, args.alphas = 3, 3, "0,0.5"
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    ckpt = Path(args.ckpt)
    name = ckpt.stem
    old = json.loads((R / f"{name}_decode.json").read_text(encoding="utf-8"))
    model, tok = load(ckpt, device)
    alphas = [float(a) for a in args.alphas.split(",")]
    t0 = time.time()
    log = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)   # noqa: E731

    sents = Corpus("test").sents
    rng = np.random.default_rng(99)                       # eval_decode.py と同じ軌跡
    synth = []
    for s in sents:
        tr = synth_sentence(s, rng, dwell=DwellConfig())
        synth.append(([featurize(t) for t in tr], jaconv.hira2kata("".join(c["reading"] for c in s["chunks"])), s["surface"]))
    data = load_sentence_trials()
    sets = {"dev": synth[len(synth) - args.n_dev:], "test": synth[: args.n_test],
            "real": [([featurize(t) for t in trajs], jaconv.hira2kata("".join(c["reading"] for c in s["chunks"])), s["surface"]) for _, s, trajs in data]}
    if args.smoke:
        data, sets["real"] = data[:4], sets["real"][:4]
    memos = {k: [dict() for _ in v] for k, v in sets.items()}

    def decode(split, alpha):
        return [decode_reading_first(model, tok, f, device, beams=args.beams, alpha=alpha, n_read=args.n_read, sbeams=args.sbeams, memo=m)
                for (f, _, _), m in zip(sets[split], memos[split])]

    def rows_of(split, cands, by):
        return [row(rank(c, by), r, s) for c, (_, r, s) in zip(cands, sets[split])]

    res = {"ckpt": str(ckpt), "beams": args.beams, "n_read": args.n_read, "sbeams": args.sbeams, "old_alpha": old["alpha"], "dev": {}, "real_all": {}}
    for a in alphas:
        c = decode("dev", a)
        for by in ("read", "joint"):
            res["dev"][f"{a}|{by}"] = summ(rows_of("dev", c, by))
        log(f"合成・設定を決める {len(sets['dev'])} 文  α={a}: read {res['dev'][f'{a}|read']['read']:.1%}（CER {res['dev'][f'{a}|read']['cer']:.3f}）"
            f"  joint {res['dev'][f'{a}|joint']['read']:.1%}（CER {res['dev'][f'{a}|joint']['cer']:.3f}）")
    best = max(res["dev"], key=lambda k: (res["dev"][k]["read"], -res["dev"][k]["cer"]))
    ba, bby = float(best.split("|")[0]), best.split("|")[1]
    res["alpha"], res["by"] = ba, bby
    log(f"→ α = {ba}、並べ方 = {bby}")
    by_name = {"read": "読みの点数で並べる", "joint": "読み＋文の点数で並べる"}

    head = ["| 方法 | 読みの一致（1位） | 文の一致（1位） | 読みの文字誤り率 | 上位3件に正解の読み | 上位3件に正解の文 | 候補の中に正解の読み |", "|---|---|---|---|---|---|---|"]
    md = [f"# 読みを先に決める復号（{name}）", "",
          f"段 1 のビーム幅 {args.beams}、読みの違う候補 {args.n_read} 件まで、段 2（文）のビーム幅 {args.sbeams}。",
          f"CTC の重み α と候補の並べ方は、合成の {len(sets['dev'])} 文で決めた: **α = {ba}、{by_name[bby]}**", "",
          "| α | " + " | ".join(str(a) for a in alphas) + " |", "|---|" + "---|" * len(alphas)]
    for by in ("read", "joint"):
        md.append(f"| 読みの一致（{by_name[by]}） | " + " | ".join(f"{res['dev'][f'{a}|{by}']['read']:.1%}" for a in alphas) + " |")
    md.append("")

    # 合成の文：これまでのビーム探索＋CTC を同じ文で計算し直して比べる
    old_label = f"これまで：ビーム探索＋CTC（α={old['alpha']}）"
    new_label = f"読みを先に決める（α={ba}、{by_name[bby]}）"
    old_test = []
    for f, r, s in sets["test"]:
        c = beam_decode(model, tok, f, device, beams=args.beams, alpha=old["alpha"], nbest=3)
        old_test.append(row(c, r, s))
    log("合成", line(old_label, summ(old_test)))
    test_c = decode("test", ba)
    new_test = rows_of("test", test_c, bby)
    v = mcnemar([r["read"] for r in old_test], [r["read"] for r in new_test])
    v3 = mcnemar([r["read3"] for r in old_test], [r["read3"] for r in new_test])
    vs = mcnemar([r["surf"] for r in old_test], [r["surf"] for r in new_test])
    res["synth_test"] = {"old": summ(old_test), "new": summ(new_test), "read": v, "read3": v3, "surf": vs}
    md += [f"## 合成の文（{len(new_test)} 文）", ""] + head + [line(old_label, summ(old_test)), line(new_label, summ(new_test)), "",
           f"- 読みの一致: +{v['only_new']}／−{v['only_base']}（p={v['p']:.4f}）、文の一致: +{vs['only_new']}／−{vs['only_base']}（p={vs['p']:.4f}）、"
           f"上位3件に正解の読み: +{v3['only_new']}／−{v3['only_base']}（p={v3['p']:.4f}）",
           "- 「これまで」の候補は上位 3 件だけなので、「候補の中に正解の読み」は上位3件と同じ値。", ""]
    log("合成", line(new_label, summ(new_test)), f"読み +{v['only_new']}／−{v['only_base']} p={v['p']:.4f}")

    # 実データ
    real_c = {a: decode("real", a) for a in alphas}
    for a in alphas:
        for by in ("read", "joint"):
            res["real_all"][f"{a}|{by}"] = summ(rows_of("real", real_c[a], by))
    new_real = rows_of("real", real_c[ba], bby)
    ok = [k for k in old["real_rows"] if "CTC" in k]
    old_real = (old["real_rows"][ok[0]] if ok else old["real_rows"]["ビーム探索（α=0）"])[: len(new_real)]
    v = mcnemar([r["read"] for r in old_real], [r["read"] for r in new_real])
    v3 = mcnemar([r["read3"] for r in old_real], [r["read3"] for r in new_real])
    vs = mcnemar([r["surf"] for r in old_real], [r["surf"] for r in new_real])
    lower = [b["cer"] > r["cer"] for b, r in zip(old_real, new_real)]; higher = [b["cer"] < r["cer"] for b, r in zip(old_real, new_real)]
    sign = mcnemar(higher, lower)
    o = {k: float(np.mean([r[k] for r in old_real])) for k in ("read", "surf", "cer", "read3", "surf3")} | {"oracle": float(np.mean([r["read3"] for r in old_real]))}
    res["real"] = {"old": o, "new": summ(new_real), "read": v, "read3": v3, "surf": vs, "cer_lower": int(sum(lower)), "cer_higher": int(sum(higher)), "sign_p": sign["p"]}
    res["real_rows"] = {"old": old_real, "new": [{k: r[k] for k in KEYS + ("pred", "pred_reading", "cands")} for r in new_real]}
    md += [f"## 文章モードの実データ（{len(new_real)} 文）", ""] + head + [line(old_label, o), line(new_label, summ(new_real)), "",
           f"- 読みの一致: +{v['only_new']}／−{v['only_base']}（p={v['p']:.3f}）、文の一致: +{vs['only_new']}／−{vs['only_base']}（p={vs['p']:.3f}）、"
           f"上位3件に正解の読み: +{v3['only_new']}／−{v3['only_base']}（p={v3['p']:.3f}）、文字誤り率が下がった文 {sum(lower)}／上がった文 {sum(higher)}（p={sign['p']:.3f}）", ""]
    chk = R / "real_sentence_check.json"
    if chk.exists():
        mask = [r["complete"] for r in json.loads(chk.read_text(encoding="utf-8"))["rows"]]
        if len(mask) == len(new_real):
            n = sum(mask)
            cnt = lambda rows, k: sum(r[k] for r, m in zip(rows, mask) if m)   # noqa: E731
            res["real_complete"] = {"n": n, "old": {k: cnt(old_real, k) for k in ("read", "surf", "read3")}, "new": {k: cnt(new_real, k) for k in ("read", "surf", "read3", "oracle")}}
            md += [f"- なぞりがそろっている {n} 文に限ると、読みの一致は {cnt(old_real, 'read')} 文（{cnt(old_real, 'read') / n:.1%}）→ {cnt(new_real, 'read')} 文（{cnt(new_real, 'read') / n:.1%}）、"
                   f"上位3件に正解の読みは {cnt(old_real, 'read3')} 文 → {cnt(new_real, 'read3')} 文、候補の中に正解の読みは {cnt(new_real, 'oracle')} 文。", ""]
    md += ["（参考）実データでの、ほかの設定の読みの一致（実データを見て設定を選ぶのは後知恵）", "", "| α | " + " | ".join(str(a) for a in alphas) + " |", "|---|" + "---|" * len(alphas)]
    for by in ("read", "joint"):
        md.append(f"| {by_name[by]} | " + " | ".join(f"{res['real_all'][f'{a}|{by}']['read']:.1%}" for a in alphas) + " |")
    md.append("| 候補の中に正解の読み | " + " | ".join(f"{res['real_all'][f'{a}|read']['oracle']:.1%}" for a in alphas) + " |")
    md += ["", f"文ごとの出力（正解 → これまで ／ {new_label} の上位3件。○ は 1位の読みが正解、△ は上位3件に正解の読み）", ""]
    for (_, s, _), b, r in zip(data, old_real, new_real):
        md.append(f"- {'○' if r['read'] else '△' if r['read3'] else '　'} {s['surface']} → {b['pred']} ／ {'、'.join(r['cands'])}")
    log("実データ", line(old_label, o))
    log("実データ", line(new_label, summ(new_real)), f"読み +{v['only_new']}／−{v['only_base']} p={v['p']:.3f}")

    # 候補を保存する（大きい LLM での選び直しに使える形。total は、決めた並べ方の点数）
    dev_c = decode("dev", ba)
    key = "total" if bby == "read" else "joint"
    pack = {k: {"cands": [[{"reading": c["reading"], "surface": c["surface"], "total": c[key]} for c in rank(cs, bby)] for cs in cc],
                "gold": [(r, s) for _, r, s in sets[k]]} for k, cc in (("dev", dev_c), ("test", test_c), ("real", real_c[ba]))}
    out = Path(args.smoke) if args.smoke else R
    (out / f"{name}_e2e2_cands.pkl").write_bytes(pickle.dumps(pack))
    res["seconds"] = time.time() - t0
    (out / f"{name}_decode2.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / f"{name}_decode2.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    log("書き出し:", out / f"{name}_decode2.md")


if __name__ == "__main__":
    main()
