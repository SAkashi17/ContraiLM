"""Gboard と同じ作りの方式（Gboard 型）を、ContraiLM と同じ読み取り部・同じ 40 文で測る（2026-12-17）。

Gboard 型 = 読み取り部（CTC）＋ 文節の辞書 ＋ 文節の n-gram。Ouyang ら（2017、arXiv 1704.03987）の「線の点＋辞書＋言葉の点」の形。
本物の Gboard ではない。部品は eval_cascade.py のもの（B3・B4）をそのまま使い、読み取り部だけ、今の ContraiLM と同じ LL1 にする。
  - 重み（λ・2-gram の割合・LLM の重み）は、合成の 100 文だけで決める。本物の 40 文は見ない。
  - 比べる相手は results/tune/R3_G_LL1_wide.json の s40（文章モードの 40 文。文節ごとに指を離したもの）。
  - 新しい 100 文や「続けて」の文は、文節の区切りがないので、この方式では読めない。

  python eval_gboard_type.py              → results/gboard_type/結果.json と画面への要約（Mac の CPU で約 8 分）
  python eval_gboard_type.py --no_llm     LLM での並べ直しを省く（約 1 分）
  --out 別の.json                         書き出し先を変える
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
sys.path.insert(0, str(HERE))
import eval_cascade as C  # noqa: E402

R = HERE / "results"
h2k = jaconv.hira2kata


def evaluate(cands_all, items, lam, b, lm, conv=None, w=0.0):
    """文ごとの結果。conv があれば、変換の対数尤度を重み w で足して並べ直す。"""
    rows = []
    for cands, (_, gold, surf) in zip(cands_all, items):
        nb = C.nbest(cands, lam, b, lm)
        score = [s for s, _ in nb]
        if conv:
            score = [s + w * v[1] for s, v in zip(score, conv.convert([r for _, r in nb]))]
        order = sorted(range(len(nb)), key=lambda i: -score[i])
        pred = h2k(nb[order[0]][1])
        rows.append({"ok": pred == gold, "cer": float(C.cer(pred, gold)), "pred": pred, "gold": gold, "surf": surf,
                     "top3": any(h2k(nb[i][1]) == gold for i in order[:3]), "orc": any(h2k(r) == gold for _, r in nb)})
    return rows


def key(rows):
    return (sum(r["ok"] for r in rows), -sum(r["cer"] for r in rows))


def char_err(rows):
    return sum(r["cer"] * len(r["gold"]) for r in rows) / sum(len(r["gold"]) for r in rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default=str(R / "lg_enc_LL1_rw.pt"))
    ap.add_argument("--contrailm", default=str(R / "tune" / "R3_G_LL1_wide.json"))
    ap.add_argument("--out", default=str(R / "gboard_type" / "結果.json"))
    ap.add_argument("--no_llm", action="store_true")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.time()
    log = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)   # noqa: E731

    enc = C.load_encoder(Path(args.encoder))
    entries, index, lm = C.build_lexicon()
    dec = C.CTCLexiconDecoder(entries, "raw", ("hepburn", "kunrei"))
    log(f"文節の辞書 {len(entries)} 種類")

    sents = C.Corpus("test").sents                        # 合成の線は eval_cascade.py と同じ（乱数 99）
    rng = np.random.default_rng(99)
    reading = lambda s: h2k("".join(c["reading"] for c in s["chunks"]))   # noqa: E731
    synth = [(C.synth_sentence(s, rng, dwell=C.DwellConfig()), reading(s), s["surface"]) for s in sents]
    dev = synth[len(synth) - 100:]
    data = C.load_sentence_trials()
    real = [(trajs, reading(s), s["surface"]) for _, s, trajs in data]
    cd, cr = C.decode_sentences(enc, dec, index, dev), C.decode_sentences(enc, dec, index, real)
    log(f"候補を作った（合成 {len(dev)} 文・本物 {len(real)} 文）")

    # 重みは合成の 100 文だけで決める
    grid = [(lam, b) for lam in C.LAMS for b in C.BIGS if not (lam == 0 and b > 0)]
    on_dev = {g: evaluate(cd, dev, *g, lm) for g in grid}
    g1 = max((g for g in grid if g[1] == 0), key=lambda g: key(on_dev[g]))
    g3 = max(grid, key=lambda g: key(on_dev[g]))
    res = {"params": {"辞書＋頻度": g1, "Gboard 型": g3}, "dev_ok": {"辞書＋頻度": key(on_dev[g1])[0], "Gboard 型": key(on_dev[g3])[0]}, "rows": {}}
    res["rows"]["辞書＋頻度"] = evaluate(cr, real, *g1, lm)
    res["rows"]["Gboard 型"] = evaluate(cr, real, *g3, lm)
    if not args.no_llm:
        conv = C.Converter()
        on_dev4 = {(g, w): evaluate(cd, dev, *g, lm, conv, w) for g in grid for w in C.WS[1:]}
        g4 = max(on_dev4, key=lambda q: key(on_dev4[q]))
        res["params"]["Gboard 型＋LLM の並べ直し"] = [*g4[0], g4[1]]
        res["dev_ok"]["Gboard 型＋LLM の並べ直し"] = key(on_dev4[g4])[0]
        res["rows"]["Gboard 型＋LLM の並べ直し"] = evaluate(cr, real, *g4[0], lm, conv, g4[1])
    log("合成の 100 文で決めた重み（λ, 2-gram の割合, LLM の重み）", res["params"], res["dev_ok"])

    ids = [str(s["id"]) for _, s, _ in data]
    other = {x["id"].split(":")[1]: x for x in json.loads(Path(args.contrailm).read_text(encoding="utf-8")) if x["set"] == "s40"}
    ours = [other[i] for i in ids]                        # 番号が合わなければ、ここで止まる
    res["summary"] = {"ContraiLM": {"ok": sum(y["ok"] for y in ours), "n": len(ours), "char_err": sum(y["ed"] for y in ours) / sum(y["n"] for y in ours)}}
    for name, rows in res["rows"].items():
        for r, i, y in zip(rows, ids, ours):
            assert len(r["gold"]) == y["n"], f"正解の読みの長さが合わない：{i}"
            r["id"] = i
        v = C.mcnemar([r["ok"] for r in rows], [y["ok"] for y in ours])
        res["summary"][name] = {"ok": sum(r["ok"] for r in rows), "n": len(rows), "char_err": char_err(rows),
                                "top3": sum(r["top3"] for r in rows), "in20": sum(r["orc"] for r in rows), "vs_contrailm": v}
    for name, s in res["summary"].items():
        log(name, s)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    log("書き出し:", out)


if __name__ == "__main__":
    main()
