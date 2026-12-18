"""組み合わせ：カスケード型が出した文の読みの候補を、一体型（なぞり→文モデル）で採点して選び直す。

  候補  : eval_cascade.py と同じ（読み取り部＋文節の辞書＋文節の 2-gram で、文の読みの候補を 20 件）
  点数  : カスケード型の点数（CTC ＋ λ·言語モデル）
          ＋ w × zenz の変換の対数尤度
          ＋ g × 一体型の対数尤度 log P(読み | なぞり)      ← これを足すのが今回の違い。g = 0 ならカスケード型と同じ
  重み（λ, b, w, g）は合成の文（評価用の後ろ 100 文）で決める。実データは見ない。
  出力の文は、選んだ読みを zenz で変換したもの（カスケード型と同じ）。

  python eval_combine.py --ckpt results/llm_s3_small_en_mix_rw_long.pt \\
      --cascade results/enc_en_mix_rw_cascade.json --e2e results/llm_s3_small_en_mix_rw_long_decode.json
  → results/<モデル名>_combine.json, _combine.md
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import jaconv
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(HERE.parent / "decoder"))
from compare_encoders import mcnemar  # noqa: E402
from encoder import Corpus, load_encoder  # noqa: E402
from eval_cascade import Converter, build_lexicon, decode_sentences, nbest  # noqa: E402
from eval_ctc import CTCLexiconDecoder  # noqa: E402
from eval_llm import cer, load, load_sentence_trials  # noqa: E402
from feats import featurize  # noqa: E402
from swipe_llm import SEP_OUT, resolve_encoder, synth_sentence  # noqa: E402
from synth2 import DwellConfig  # noqa: E402

R = HERE / "results"
SETTINGS = [(1.0, 0.7), (1.5, 0.0), (2.0, 0.0), (2.0, 0.7)]      # 候補を作るときの（λ, b）
WS = [0.0, 1.0, 4.0]
GS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]


def prepare(model, tok, device, enc, dec, index, lm, conv, items):
    """文ごとに、候補の作り方（λ, b）ごとの [(カスケード型の点数, 読み, 変換結果, 変換の尤度, 一体型の尤度)] を作る。"""
    cands_all = decode_sentences(enc, dec, index, items)
    out = []
    for cands, (trajs, _, _) in zip(cands_all, items):
        nb = {st: nbest(cands, st[0], st[1], lm) for st in SETTINGS}
        readings = list(dict.fromkeys(r for v in nb.values() for _, r in v))
        cv = dict(zip(readings, conv.convert(readings)))
        feats = [featurize(t) for t in trajs]
        e2e = {}
        for k in range(0, len(readings), 32):
            part = readings[k:k + 32]
            ids = [tok(jaconv.hira2kata(r) + SEP_OUT, add_special_tokens=False).input_ids for r in part]
            e2e.update(zip(part, model.score(feats, ids, device=device).tolist()))
        out.append({st: [(s, r, cv[r][0], cv[r][1], e2e[r]) for s, r in v] for st, v in nb.items()})
    return out


def run(prep, items, st, w, g):
    rows = []
    for p, (_, gold_r, gold_s) in zip(prep, items):
        c = p[st]
        order = sorted(range(len(c)), key=lambda i: -(c[i][0] + w * c[i][3] + g * c[i][4]))[:3]
        top = [(jaconv.hira2kata(c[i][1]), c[i][2]) for i in order]
        rows.append({"read": top[0][0] == gold_r, "surf": top[0][1] == gold_s, "cer": float(cer(top[0][0], gold_r)),
                     "read3": any(r == gold_r for r, _ in top), "surf3": any(s == gold_s for _, s in top),
                     "oracle": any(jaconv.hira2kata(x[1]) == gold_r for x in c), "pred": top[0][1], "cands": [s for _, s in top]})
    return rows


def summ(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in ("read", "surf", "cer", "read3", "surf3", "oracle")} | {"n": len(rows)}


def line(label, o):
    return f"| {label} | {o['read']:.1%} | {o['surf']:.1%} | {o['cer']:.3f} | {o['read3']:.1%} | {o['surf3']:.1%} |"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="一体型のモデル（採点に使う）")
    ap.add_argument("--cascade", default="", help="カスケード型の結果（eval_cascade.py の json）")
    ap.add_argument("--e2e", default="", help="一体型の結果（eval_decode.py の json）")
    ap.add_argument("--n_dev", type=int, default=100)
    ap.add_argument("--n_test", type=int, default=200)
    ap.add_argument("--device", default="")
    args = ap.parse_args()
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    log = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)   # noqa: E731
    ckpt = Path(args.ckpt)
    model, tok = load(ckpt, device)
    enc = load_encoder(resolve_encoder(torch.load(ckpt, map_location="cpu")["encoder"]))    # 候補づくりは CPU で
    entries, index, lm = build_lexicon()
    dec = CTCLexiconDecoder(entries, "raw", ("hepburn", "kunrei"))
    conv = Converter()

    sents = Corpus("test").sents
    rng = np.random.default_rng(99)                       # eval_decode.py・eval_cascade.py と同じ軌跡
    synth = [(synth_sentence(s, rng, dwell=DwellConfig()), jaconv.hira2kata("".join(c["reading"] for c in s["chunks"])), s["surface"]) for s in sents]
    dev, test = synth[len(synth) - args.n_dev:], synth[: args.n_test]
    data = load_sentence_trials()
    real = [(trajs, jaconv.hira2kata("".join(c["reading"] for c in s["chunks"])), s["surface"]) for _, s, trajs in data]

    res = {"ckpt": str(ckpt), "dev": {}}
    pd = prepare(model, tok, device, enc, dec, index, lm, conv, dev); log("合成（重みを決める文）の候補と点数を作った")
    grid = [(st, w, g) for st in SETTINGS for w in WS for g in GS]
    name = lambda st, w, g: f"{st[0]},{st[1]},{w},{g}"   # noqa: E731
    for st, w, g in grid:
        res["dev"][name(st, w, g)] = summ(run(pd, dev, st, w, g))
    key = lambda x: (res["dev"][name(*x)]["read"], -res["dev"][name(*x)]["cer"])   # noqa: E731
    best0 = max((x for x in grid if x[2] == 0), key=key)                 # 一体型の点数なし（＝カスケード型）
    best = max((x for x in grid if x[2] > 0), key=key)                   # 一体型の点数あり
    res["params"] = {"cascade": best0, "combine": best}
    for st in SETTINGS:
        log(f"λ={st[0]} b={st[1]}: " + "   ".join(f"w={w}: " + " ".join(f"{res['dev'][name(st, w, g)]['read']:.0%}" for g in GS) for w in WS))
    methods = [(f"カスケード型だけ（λ={best0[0][0]}、b={best0[0][1]}、w={best0[1]}）", *best0),
               (f"組み合わせ（λ={best[0][0]}、b={best[0][1]}、w={best[1]}、g={best[2]}）", *best)]
    log("→", [m[0] for m in methods])

    head = ["| 方法 | 読みの一致（1位） | 文の一致（1位） | 読みの文字誤り率 | 上位3件に正解の読み | 上位3件に正解の文 |", "|---|---|---|---|---|---|"]
    md = [f"# 組み合わせ：カスケード型の候補を、一体型で採点する（{ckpt.stem}）", "",
          f"重みは合成の {len(dev)} 文で決めた。g は一体型の点数の重み（0 ならカスケード型と同じ）。", "",
          "合成の文（重みを決める文）での読みの一致（w ごとに、g = " + "、".join(str(g) for g in GS) + " の順）", "",
          "| λ, b | " + " | ".join(f"w={w}" for w in WS) + " |", "|---|" + "---|" * len(WS)]
    md += [f"| {st[0]}, {st[1]} | " + " | ".join(" ".join(f"{res['dev'][name(st, w, g)]['read']:.0%}" for g in GS) for w in WS) + " |" for st in SETTINGS]
    for title, items, tag in ((f"合成の文（{len(test)} 文）", test, "synth_test"), (f"文章モードの実データ（{len(real)} 文）", real, "real")):
        if not items:
            continue
        pr = prepare(model, tok, device, enc, dec, index, lm, conv, items)
        md += ["", f"## {title}", ""] + head
        res[tag], res[tag + "_rows"] = {}, {}
        for label, st, w, g in methods:
            rows = run(pr, items, st, w, g)
            res[tag][label] = summ(rows); res[tag + "_rows"][label] = rows
            md.append(line(label, res[tag][label])); log(tag, md[-1])
        a, b = (res[tag + "_rows"][m[0]] for m in methods)
        v = mcnemar([r["read"] for r in a], [r["read"] for r in b])
        res[tag]["combine_vs_cascade"] = v
        md += ["", f"- 組み合わせ と カスケード型だけ（読みの一致）: +{v['only_new']}／−{v['only_base']}、p={v['p']:.3f}"]
        if tag == "real":
            res["real_grid"] = {name(st, w, g): summ(run(pr, items, st, w, g)) for st, w, g in grid}
            comb = b
            for label, path, pick in (("カスケード型（B4、eval_cascade.py）", args.cascade, lambda d: next(v for k, v in d.items() if k.startswith("B4"))),
                                      ("一体型（ビーム探索＋CTC、eval_decode.py）", args.e2e, lambda d: next(v for k, v in d.items() if k.startswith("ビーム探索＋CTC")))):
                if not path:
                    continue
                other = pick(json.loads(Path(path).read_text(encoding="utf-8"))["real_rows"])
                v = mcnemar([r["read"] for r in other], [r["read"] for r in comb])
                lower = [x["cer"] > y["cer"] for x, y in zip(other, comb)]; higher = [x["cer"] < y["cer"] for x, y in zip(other, comb)]
                res.setdefault("vs", {})[label] = {"read": v, "other_read": float(np.mean([r["read"] for r in other])), "cer_lower": int(sum(lower)),
                                                   "cer_higher": int(sum(higher)), "sign_p": mcnemar(higher, lower)["p"]}
                md.append(f"- 組み合わせ と {label}（{np.mean([r['read'] for r in other]):.1%}）: +{v['only_new']}／−{v['only_base']}、p={v['p']:.3f}。"
                          f"組み合わせの方が文字誤り率が低い文 {sum(lower)}／高い文 {sum(higher)}（p={res['vs'][label]['sign_p']:.3f}）")
            md += ["", "（参考）実データでの読みの一致（w ごとに、g = " + "、".join(str(g) for g in GS) + " の順）。実データを見て重みを選ぶのは後知恵なので、主な結果には使わない", "",
                   "| λ, b | " + " | ".join(f"w={w}" for w in WS) + " |", "|---|" + "---|" * len(WS)]
            md += [f"| {st[0]}, {st[1]} | " + " | ".join(" ".join(f"{res['real_grid'][name(st, w, g)]['read']:.0%}" for g in GS) for w in WS) + " |" for st in SETTINGS]
            md += ["", "文ごとの出力（正解 → 組み合わせの上位3件。○ は 1位の読みが正解）", ""]
            for (_, s, _), r in zip(data, comb):
                md.append(f"- {'○' if r['read'] else '　'} {s['surface']} → {'、'.join(r['cands'])}")
    res["seconds"] = time.time() - t0
    (R / f"{ckpt.stem}_combine.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (R / f"{ckpt.stem}_combine.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    log("書き出し:", R / f"{ckpt.stem}_combine.md")


if __name__ == "__main__":
    main()
