"""CTC の推定モデル＋辞書つき推定を、SHARK2 と同じ合成データで評価する。

推定の手順:
  1. モデルで各フレームの記号の確率（CTC の出力）を求める
  2. 始点・終点で見本を絞り込む（SHARK2 と同じ、半径 1.5 キー）
  3. 各見本のキー列の CTC 対数尤度を計算し、λ·log P(語)（単語の頻度）を足して並べ替える
     （同じ語の複数の綴りは最も良いものを採用）

比較する条件（日本語）:
  ctc_raw_hep        : 綴りそのままで学習したモデル ＋ ヘボン式の辞書（補正なし）
  ctc_raw_both       : 綴りそのままで学習したモデル ＋ ヘボン式・訓令式の辞書
  ctc_collapsed_hep  : 重複を縮めて学習したモデル ＋ ヘボン式の辞書（重複の展開のみ）
  ctc_collapsed_both : 重複を縮めて学習したモデル ＋ ヘボン式・訓令式の辞書（提案手法）
λ は開発用データ（testsets の dev）で条件ごとに決める。

出力: results/ctc_synth.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from keyboard import collapse, key_positions  # noqa: E402
from ctc_data import SYM2ID, collate, featurize  # noqa: E402
from ctc_model import GestureCTC  # noqa: E402
import testsets  # noqa: E402

LM_GRID = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
PRUNE_RADIUS = 1.5


def load_model(name: str) -> GestureCTC:
    ck = torch.load(HERE / "results" / "models" / f"{name}.pt", map_location="cpu")
    m = GestureCTC()
    m.load_state_dict(ck["model"])
    m.eval()
    return m


class CTCLexiconDecoder:
    def __init__(self, entries, target: str, spelling_keys):
        pos = key_positions()
        self.entries = entries
        owner, kind, seqs, starts, ends, seen = [], [], [], [], [], set()
        for i, e in enumerate(entries):
            for k in spelling_keys:
                if k not in e.spellings:
                    continue
                s = e.spellings[k]
                key = collapse(s) if target == "collapsed" else s
                if (i, key) in seen:
                    continue
                seen.add((i, key))
                owner.append(i); kind.append(k)
                seqs.append([SYM2ID[c] for c in key])
                starts.append(pos[key[0]]); ends.append(pos[key[-1]])
        self.owner = np.array(owner)
        self.kind = np.array(kind)
        self.lens = torch.tensor([len(s) for s in seqs])
        self.tgt = torch.zeros(len(seqs), int(self.lens.max()), dtype=torch.long)
        for j, s in enumerate(seqs):
            self.tgt[j, : len(s)] = torch.tensor(s)
        self.start = np.stack(starts); self.end = np.stack(ends)
        f = np.array([e.freq for e in entries])
        self.log_prior = np.log(f / f.sum())

    def candidates(self, traj, allowed=None):
        xy = traj[:, :2]
        ok = (np.linalg.norm(self.start - xy[0], axis=1) <= PRUNE_RADIUS) & \
             (np.linalg.norm(self.end - xy[-1], axis=1) <= PRUNE_RADIUS)
        if allowed is not None:
            ok &= allowed
        idx = np.nonzero(ok)[0]
        if len(idx) == 0:
            idx = np.nonzero(allowed)[0] if allowed is not None else np.arange(len(self.owner))
        return idx

    def loglik(self, lp: torch.Tensor, idx: np.ndarray) -> np.ndarray:
        """lp: (T, C) の対数確率。見本 idx ごとの CTC 対数尤度。"""
        T = lp.shape[0]
        B = len(idx)
        tgt = self.tgt[idx]
        tl = self.lens[idx]
        nll = F.ctc_loss(lp.unsqueeze(1).expand(T, B, lp.shape[1]), tgt, torch.full((B,), T, dtype=torch.long),
                         tl, blank=0, reduction="none", zero_infinity=False)
        ll = -nll.numpy()
        ll[~np.isfinite(ll)] = -np.inf          # 長すぎて出力できない見本は除外
        return ll

    def rank(self, idx, ll, lm_weight, topk=3):
        best = np.full(len(self.entries), -np.inf)
        np.maximum.at(best, self.owner[idx], ll)
        cand = np.nonzero(best > -np.inf)[0]
        if len(cand) == 0:
            return []
        total = best[cand] + lm_weight * self.log_prior[cand]
        k = min(topk, len(cand))
        part = np.argpartition(-total, k - 1)[:k]
        return [int(cand[j]) for j in part[np.argsort(-total[part])]]


@torch.no_grad()
def model_logprobs(model, items):
    out = []
    for k in range(0, len(items), 256):
        chunk = items[k:k + 256]
        x, lens, _, _ = collate([(featurize(it["traj"]), [1]) for it in chunk])
        lp, ol = model(x, lens)
        out += [lp[j, : int(ol[j])] for j in range(len(chunk))]
    return out


def precompute(dec, items, lps, allowed):
    res = []
    for it, lp in zip(items, lps):
        idx = dec.candidates(it["traj"], allowed)
        res.append((idx, dec.loglik(lp, idx)))
    return res


def accuracy(dec, items, pre, lm_weight):
    top1 = top3 = 0
    preds = []
    for it, (idx, ll) in zip(items, pre):
        r = dec.rank(idx, ll, lm_weight)
        top1 += bool(r) and r[0] == it["i"]
        top3 += it["i"] in r[:3]
        preds.append(r[0] if r else -1)
    return {"top1": top1 / len(items), "top3": top3 / len(items)}, preds


def main():
    lang = "ja"
    entries = testsets.entries_for(lang)
    dev = testsets.get(lang, "dev"); dev_items = dev["mid/freq"] + dev["mid/uniform"]
    test = testsets.get(lang, "test")
    configs = {
        "ctc_raw_hep": ("ctc_ja_raw", "raw", ("hepburn",)),
        "ctc_raw_both": ("ctc_ja_raw", "raw", ("hepburn", "kunrei")),
        "ctc_collapsed_hep": ("ctc_ja_collapsed", "collapsed", ("hepburn",)),
        "ctc_collapsed_both": ("ctc_ja_collapsed", "collapsed", ("hepburn", "kunrei")),
    }
    out = {"lm_grid": LM_GRID}
    cache_lp = {}
    for cname, (mname, target, keys) in configs.items():
        model = load_model(mname)
        dec = CTCLexiconDecoder(entries, target, keys)
        if mname not in cache_lp:
            cache_lp[mname] = {"dev": model_logprobs(model, dev_items),
                               **{k: model_logprobs(model, v) for k, v in test.items()}}
        lps = cache_lp[mname]
        pre_dev = precompute(dec, dev_items, lps["dev"], None)
        scores = {lam: accuracy(dec, dev_items, pre_dev, lam)[0]["top1"] for lam in LM_GRID}
        lam = max(scores, key=scores.get)
        row = {"model": mname, "target": target, "spellings": list(keys), "lm_weight": lam, "dev_top1": scores[lam],
               "dev_by_lm": scores, "test": {}}
        for key, items in test.items():
            pre = precompute(dec, items, lps[key], None)
            acc, preds = accuracy(dec, items, pre, lam)
            cats = {}
            for it, p in zip(items, preds):
                c = entries[it["i"]].category
                cats.setdefault(c, [0, 0]); cats[c][0] += p == it["i"]; cats[c][1] += 1
            errs = [(it, p) for it, p in zip(items, preds) if p != it["i"]]
            same = sum(1 for it, p in errs if p >= 0 and
                       any(collapse(s) == collapse(it["keys"]) for s in entries[p].spellings.values()))
            row["test"][key] = {**acc, "by_category": {c: {"top1": a / n, "n": n} for c, (a, n) in cats.items()},
                                "errors": len(errs), "errors_same_collapsed_keys": same}
        # 1回あたりの処理時間（モデル＋辞書つき推定、CPU）
        model = load_model(mname)
        lat = []
        for it in test["mid/uniform"][:200]:
            t0 = time.perf_counter()
            lp = model_logprobs(model, [it])[0]
            idx = dec.candidates(it["traj"])
            dec.rank(idx, dec.loglik(lp, idx), lam)
            lat.append(time.perf_counter() - t0)
        row["latency_ms"] = {"mean": float(np.mean(lat) * 1000), "p95": float(np.percentile(lat, 95) * 1000)}
        out[cname] = row
        print(cname, "λ=", lam, {k: (round(v["top1"], 3), round(v["top3"], 3)) for k, v in row["test"].items()},
              "latency", round(row["latency_ms"]["mean"], 1), "ms", flush=True)

    # 辞書なし（キー列の完全一致）：重複を縮めたモデルの参考値
    lps = cache_lp["ctc_ja_collapsed"]
    from train_ctc import greedy
    free = {}
    for key, items in test.items():
        hit = sum(greedy(lp, lp.shape[0]) == collapse(it["keys"]) for it, lp in zip(items, lps[key]))
        free[key] = hit / len(items)
    out["collapsed_greedy_exact_keys"] = free
    (HERE / "results" / "ctc_synth.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved results/ctc_synth.json")


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
