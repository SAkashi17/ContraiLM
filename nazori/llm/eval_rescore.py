"""辞書の候補を、なぞり→文モデルで採点し直す（P01 の単語モード）。

自由に生成すると語彙の外に崩れやすいので、読み取り部＋辞書（eval_encoder.py と同じ）が出した上位 K 語に候補を絞り、
なぞり→文モデルの「読み 」の対数尤度で並べ直す。比べるのは次の3つ。
  ctc        : CTC の対数尤度 ＋ λ·log P(語)（eval_encoder.py と同じ。λ は合成の単語で決めた値）
  llm        : なぞり→文モデルの対数尤度だけ（候補は上の上位 K 語）
  ctc+llm    : CTC ＋ λ·log P(語) ＋ w·なぞり→文モデル（w は合成の単語で決める）
止まりの特徴を消した入力でも測る。

  python eval_rescore.py --ckpt results/llm_s3_small.pt   → results/<ckpt名>_rescore.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import jaconv
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(HERE.parent / "decoder"))
sys.path.insert(0, str(HERE.parent / "webapp"))
from encoder import POS, load_encoder  # noqa: E402
from eval_ctc import CTCLexiconDecoder  # noqa: E402
from eval_encoder import load_trials, logprobs  # noqa: E402
from eval_llm import load  # noqa: E402
from feats import featurize  # noqa: E402
from lexicon import load_ja  # noqa: E402
from swipe_llm import SEP_OUT, resolve_encoder  # noqa: E402
from synth2 import random_style, synth_stroke  # noqa: E402
from wordlist import PAIRS  # noqa: E402

K = 20
W_GRID = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]


def candidates_scores(dec, model, tok, traj, lp, lam, device, no_dwell=False):
    idx = dec.candidates(traj)
    ll = dec.loglik(lp, idx)
    best = np.full(len(dec.entries), -np.inf)
    np.maximum.at(best, dec.owner[idx], ll)
    cand = np.nonzero(best > -np.inf)[0]
    base = best[cand] + lam * dec.log_prior[cand]
    order = np.argsort(-base)[:K]
    cand, base = cand[order], base[order]
    readings = [jaconv.hira2kata(dec.entries[i].reading) for i in cand]
    ids = [tok(r + SEP_OUT, add_special_tokens=False).input_ids for r in readings]
    s = model.score([featurize(traj, no_dwell=no_dwell)], ids, device=device)
    return cand, base, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.set_num_threads(4)
    # 候補を出す CTC は、そのなぞり→文モデルが使っている読み取り部と同じものにする
    enc_path = resolve_encoder(torch.load(args.ckpt, map_location="cpu")["encoder"])
    enc = load_encoder(enc_path)
    real = HERE / "results" / ("encoder_real.json" if enc_path.stem == "encoder" else f"{enc_path.stem}_real.json")
    lam = json.loads(real.read_text(encoding="utf-8"))["lambda"]
    entries = load_ja(10000)
    index = {e.reading: i for i, e in enumerate(entries)}
    dec = CTCLexiconDecoder(entries, "raw", ("hepburn", "kunrei"))
    model, tok = load(Path(args.ckpt), args.device)

    # w を合成の単語で決める
    rng = np.random.default_rng(11)
    f = np.array([e.freq for e in entries]); pf = f / f.sum()
    dev_idx = [int(rng.choice(len(entries), p=pf)) if k % 2 == 0 else int(rng.integers(len(entries))) for k in range(300)]
    dev_traj = [synth_stroke(entries[i].spellings["hepburn" if rng.random() < 0.5 else "kunrei"], POS, rng, **random_style(rng))
                for i in dev_idx]
    dev = [candidates_scores(dec, model, tok, t, lp, lam, args.device) for t, lp in zip(dev_traj, logprobs(enc, dev_traj))]
    acc = {w: np.mean([c[np.argmax(b + w * s)] == g for (c, b, s), g in zip(dev, dev_idx)]) for w in W_GRID}
    w = max(acc, key=acc.get)
    llm_only_dev = np.mean([c[np.argmax(s)] == g for (c, _, s), g in zip(dev, dev_idx)])
    print("合成の単語での 1位（w 別）:", {k: round(v, 3) for k, v in acc.items()}, "→ w =", w, f"／LLM だけ {llm_only_dev:.3f}")

    trials = load_trials()
    trajs = [np.asarray(r["points"], dtype=float) for r in trials]
    res = {"ckpt": args.ckpt, "K": K, "lambda": lam, "w": w, "synth_dev": {str(k): v for k, v in acc.items()}}
    for cond in ("dwell", "no_dwell"):
        nd = cond == "no_dwell"
        lps = logprobs(enc, trajs, no_dwell=nd)
        st = {m: {"all": [0, 0], "pair": [0, 0], "forced_long": [0, 0], "forced_short": [0, 0]} for m in ("ctc", "llm", "ctc+llm")}
        for r, t, lp in zip(trials, trajs, lps):
            c, b, s = candidates_scores(dec, model, tok, t, lp, lam, args.device, no_dwell=nd)
            g = index.get(r["reading"], -1)
            scores = {"ctc": b, "llm": s, "ctc+llm": b + w * s}
            for m, sc in scores.items():
                ok = c[int(np.argmax(sc))] == g
                st[m]["all"][0] += ok; st[m]["all"][1] += 1
                if r["pair_id"] is not None:
                    st[m]["pair"][0] += ok; st[m]["pair"][1] += 1
                    a, bb, _ = PAIRS[r["pair_id"]]
                    other = bb if r["reading"] == a else a
                    oi = index.get(other, -1)
                    pos = {int(ci): k for k, ci in enumerate(c)}
                    if g in pos and oi in pos:                       # 両方が候補に入っているときだけ、組の2語で比べる
                        side = "forced_long" if len(r["reading"]) > len(other) else "forced_short"
                        st[m][side][0] += sc[pos[g]] > sc[pos[oi]]; st[m][side][1] += 1
        res[cond] = {}
        for m, d in st.items():
            o = {k: v[0] / max(v[1], 1) for k, v in d.items()}
            o["forced_balanced"] = 0.5 * (o["forced_long"] + o["forced_short"])
            o["n"] = {k: v[1] for k, v in d.items()}
            res[cond][m] = o
            print(f"  {cond:9s} {m:8s} 全体 1位 {o['all']:.1%}  最小対 1位 {o['pair']:.1%}  組の2語で選ぶ {o['forced_balanced']:.1%}"
                  f"（長い方が正解 {o['forced_long']:.1%}・短い方 {o['forced_short']:.1%}）", flush=True)
    out = HERE / "results" / f"{Path(args.ckpt).stem}_rescore.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("書き出し:", out)


if __name__ == "__main__":
    main()
