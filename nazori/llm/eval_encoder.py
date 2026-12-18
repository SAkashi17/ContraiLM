"""読み取り部（段階①）だけを、辞書つき推定で P01 の実データに当てる（比較の基準 B2 の止まりあり版）。

推定: 始点・終点で候補を絞り、綴りそのまま（重複を縮めない）の CTC 対数尤度 ＋ λ·log P(語) で並べる
（decoder/eval_ctc.py の CTCLexiconDecoder を target="raw" で使う）。λ は合成の単語の開発データで決める。
止まりの特徴を消した入力（no_dwell）でも測り、止まりがどれだけ効いているかを見る。

  python eval_encoder.py   → results/encoder_real.json
  python eval_encoder.py --ckpt results/enc_en_mix.pt   → results/enc_en_mix_real.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(HERE.parent / "decoder"))
from encoder import POS, greedy, load_encoder, pad_len  # noqa: E402
from kana_romaji import kana_to_romaji  # noqa: E402
from eval_ctc import CTCLexiconDecoder  # noqa: E402
from feats import FEAT_DIM, featurize  # noqa: E402
from lexicon import load_ja  # noqa: E402
from synth2 import random_style, synth_stroke  # noqa: E402

TRACES = HERE.parent / "webapp" / "data" / "traces"
LM_GRID = [0.0, 0.1, 0.25, 0.5, 1.0]


def load_trials():
    out = []
    for p in sorted(TRACES.glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if (r.get("task", "words") != "sentences"            # 文章モードの文節は除く（単語モードだけ）
                    and r["phase"] == "trial" and r["status"] == "accepted" and len(r["points"]) >= 2):
                out.append(r)
    return out


# 文章モードの文の組（webapp の --sets と同じ名前）。評価と学習で文が混ざらないように、読み込むときは必ず組を指定する
#   common = 共通の 40 文（測るための文）、eval2 = 測るための追加の 100 文、train = 学習用の、人ごとに違う文
SENTENCE_FILES = {"common": ("sentences.json", "trials"), "eval2": ("sentences_eval2.json", "trials"),
                  "train": ("sentences_pool.json", "pool")}


def sentence_set(which: str = "common") -> dict:
    """文の組 → {文の id: 文}。"+" でつなぐと合わせる（例 "common+eval2"）。"""
    out = {}
    for name in which.split("+"):
        f, key = SENTENCE_FILES[name]
        for s in json.loads((HERE.parent / "webapp" / f).read_text(encoding="utf-8"))[key]:
            out[s["id"]] = s
    return out


def load_sentence_chunks(which: str = "common", traces: Path | None = None):
    """文章モードの実データの文節（本番・受理されたもの。同じ文節は最後のなぞり）。
    which で文の組を選ぶ（既定は共通の 40 文。学習に使うのは train だけにする）。"""
    ids = set(sentence_set(which))
    last = {}
    for p in sorted((traces or TRACES).glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if (r.get("task") == "sentences" and r["phase"] == "trial" and r["status"] == "accepted"
                    and r["sentence_id"] in ids and len(r["points"]) >= 2):
                last[(r["pid"], r.get("session_id"), r["sentence_id"], r["chunk_index"])] = r
    return list(last.values())


def spellings(reading: str) -> set[str]:
    return {kana_to_romaji(reading, "hepburn"), kana_to_romaji(reading, "kunrei")}


@torch.no_grad()
def logprobs(model, trajs, no_dwell=False):
    out = []
    for k in range(0, len(trajs), 128):
        fs = [featurize(t, no_dwell=no_dwell) for t in trajs[k:k + 128]]
        lens = torch.tensor([len(f) for f in fs])
        x = torch.zeros(len(fs), pad_len(int(lens.max())), FEAT_DIM)
        for j, f in enumerate(fs):
            x[j, : len(f)] = torch.as_tensor(f)
        lp, ol = model(x, lens)
        out += [lp[j, : int(ol[j])] for j in range(len(fs))]
    return out


def decode_all(dec, trajs, lps, lam, topk=3):
    return [dec.rank(dec.candidates(t), dec.loglik(lp, dec.candidates(t)), lam, topk=topk) for t, lp in zip(trajs, lps)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(HERE / "results" / "encoder.pt"))
    args = ap.parse_args()
    torch.set_num_threads(4)
    ckpt = Path(args.ckpt)
    model = load_encoder(ckpt)
    out_name = "encoder_real.json" if ckpt.stem == "encoder" else f"{ckpt.stem}_real.json"
    entries = load_ja(10000)
    index = {e.reading: i for i, e in enumerate(entries)}
    dec = CTCLexiconDecoder(entries, "raw", ("hepburn", "kunrei"))

    # λ を合成の単語（頻度どおり半分・均等半分）で決める
    rng = np.random.default_rng(5)
    f = np.array([e.freq for e in entries]); pf = f / f.sum()
    dev_idx = [int(rng.choice(len(entries), p=pf)) if k % 2 == 0 else int(rng.integers(len(entries))) for k in range(600)]
    dev_traj = []
    for i in dev_idx:
        sp = entries[i].spellings["hepburn" if rng.random() < 0.5 else "kunrei"]
        dev_traj.append(synth_stroke(sp, POS, rng, **random_style(rng)))
    dev_lp = logprobs(model, dev_traj)
    cand = [(t, lp, dec.candidates(t)) for t, lp in zip(dev_traj, dev_lp)]
    lls = [dec.loglik(lp, idx) for _, lp, idx in cand]
    acc = {lam: np.mean([(dec.rank(idx, ll, lam, 1) or [-1])[0] == g for (_, _, idx), ll, g in zip(cand, lls, dev_idx)])
           for lam in LM_GRID}
    lam = max(acc, key=acc.get)
    print("合成の単語での 1位（λ別）:", {k: round(v, 3) for k, v in acc.items()}, "→ λ =", lam)

    trials = load_trials()
    trajs = [np.asarray(r["points"], dtype=float) for r in trials]
    res = {"lambda": lam, "synth_dev_top1": acc[lam]}

    # 辞書なし（greedy）で綴りをそのまま読み当てる割合。辞書に頼らない読み取りの力（文章モードの一体型に効く）
    chunks = load_sentence_chunks()
    g_words = [greedy(lp, len(lp)) in spellings(r["reading"]) for r, lp in zip(trials, logprobs(model, trajs))]
    g_chunks = [greedy(lp, len(lp)) in spellings(r["reading"])
                for r, lp in zip(chunks, logprobs(model, [np.asarray(r["points"], dtype=float) for r in chunks]))]
    res["greedy_spelling_exact"] = {"words": float(np.mean(g_words)) if g_words else None, "n_words": len(g_words),
                                    "sentence_chunks": float(np.mean(g_chunks)) if g_chunks else None,
                                    "n_chunks": len(g_chunks)}
    print("辞書なし greedy の綴り一致: 単語モード {:.1%}（{}回）  文章モードの文節 {}".format(
        res["greedy_spelling_exact"]["words"], len(g_words),
        f"{np.mean(g_chunks):.1%}（{len(g_chunks)}文節）" if g_chunks else "なし"))
    for cond in ("dwell", "no_dwell"):
        lps = logprobs(model, trajs, no_dwell=cond == "no_dwell")
        stats = defaultdict(lambda: [0, 0, 0])
        forced = [0, 0]
        for r, t, lp in zip(trials, trajs, lps):
            idx = dec.candidates(t)
            ll = dec.loglik(lp, idx)
            top = dec.rank(idx, ll, lam, topk=3)
            g = index.get(r["reading"], -1)
            for unit in ("全体", f"組:{r['set']}", f"種類:{r['category']}"):
                s = stats[unit]
                s[0] += bool(top) and top[0] == g; s[1] += g in top; s[2] += 1
            if r["pair_id"] is not None:                       # 組の2語だけで比べる（長短の判定）
                from wordlist import PAIRS  # noqa: E402
                a, b, _ = PAIRS[r["pair_id"]]
                other = b if r["reading"] == a else a
                both = dec.rank(idx, ll, lam, topk=len(entries))
                ra = both.index(g) if g in both else 10 ** 9
                rb = both.index(index[other]) if index.get(other) in both else 10 ** 9
                forced[0] += ra < rb; forced[1] += 1
        res[cond] = {u: {"top1": a / n, "top3": b / n, "n": n} for u, (a, b, n) in stats.items()}
        res[cond]["組の2語で選ぶ"] = {"acc": forced[0] / max(forced[1], 1), "n": forced[1]}
        print(cond, "全体 1位 {:.1%}  最小対 1位 {:.1%}  組の2語で選ぶ {:.1%}".format(
            res[cond]["全体"]["top1"], res[cond]["組:pair"]["top1"], res[cond]["組の2語で選ぶ"]["acc"]))
    res["ckpt"] = ckpt.name
    (HERE / "results" / out_name).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parent / "webapp"))
    main()
