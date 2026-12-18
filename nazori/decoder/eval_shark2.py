"""SHARK2 を合成データで評価する（実データを集める前の確認）。

手順:
  1. 開発用の合成データ（乱数の種 1）で、σ_s・σ_l・言語モデルの重み・枝刈りの幅を格子探索で決める（言語ごと）
  2. 評価用の合成データ（乱数の種 2）で、ばらつき 3 段階 × 語の選び方 2 通りの正解率を測る
     - freq    : 頻度どおりに語を選ぶ（実際の入力に近い）
     - uniform : 語彙から均等に選ぶ（珍しい語も同じ重みで評価）
  3. 日本語は、入力の綴りをヘボン式・訓令式で半々にし、
     見本を「ヘボン式だけ（綴り揺れの統合なし）」と「両方（統合あり）」で比べる

出力: results/shark2_synth.json
注意: 合成データは人のなぞりの代わりにはならない。実データでの評価は Web アプリで集めてから行う。
"""

from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from keyboard import collapse, key_positions  # noqa: E402
from lexicon import load_en, load_ja  # noqa: E402
from synth import synth_with_preset  # noqa: E402
from shark2 import Shark2  # noqa: E402

VOCAB_N = 10000
N_DEV, N_TEST = 500, 1000
GRID = {
    "sigma_s": [0.02, 0.03, 0.05, 0.08],
    "sigma_l": [0.25, 0.5, 1.0, 2.0],
    "lm_weight": [0.1, 0.25, 0.5, 1.0],
    "prune_sigma": [2.0, 3.0, 1e9],
}


def make_set(entries, n, how, rng, lang, preset, pos):
    freq = np.array([e.freq for e in entries])
    if how == "freq":
        ids = rng.choice(len(entries), size=n, p=freq / freq.sum())
    else:
        ids = rng.choice(len(entries), size=n, replace=True)
    items = []
    for i in ids:
        e = entries[i]
        if lang == "ja":
            style = "hepburn" if rng.random() < 0.5 else "kunrei"
        else:
            style = "en"
        keys = e.spellings[style]
        items.append({"i": int(i), "style": style, "keys": keys,
                      "traj": synth_with_preset(keys, pos, rng, preset)})
    return items


def rank_of(result, i):
    for r, (j, _) in enumerate(result):
        if j == i:
            return r
    return None


def evaluate(dec, raws, items, params, allowed=None, topk=3):
    top1 = top3 = 0
    preds = []
    for raw, it in zip(raws, items):
        res = dec.score(raw, params["sigma_s"], params["sigma_l"], params["lm_weight"],
                        params["prune_sigma"], topk=topk, allowed=allowed)
        r = rank_of(res, it["i"])
        top1 += r == 0
        top3 += r is not None and r < 3
        preds.append(res[0][0] if res else -1)
    n = len(items)
    return {"top1": top1 / n, "top3": top3 / n}, preds


def tune(dec, pos, entries, lang, rng):
    items = make_set(entries, N_DEV, "freq", rng, lang, "mid", pos) + \
            make_set(entries, N_DEV, "uniform", rng, lang, "mid", pos)
    raws = [dec.raw_distances(it["traj"]) for it in items]
    best, best_acc = None, -1
    for vals in itertools.product(*GRID.values()):
        p = dict(zip(GRID.keys(), vals))
        acc, _ = evaluate(dec, raws, items, p, topk=1)
        if acc["top1"] > best_acc:
            best, best_acc = p, acc["top1"]
    return best, best_acc


def main():
    pos = key_positions()
    out = {"settings": {"vocab_n": VOCAB_N, "n_dev_each": N_DEV, "n_test_each": N_TEST, "grid": GRID}}
    langs = {"ja": load_ja(VOCAB_N), "en": load_en(VOCAB_N)}
    for lang, entries in langs.items():
        dec = Shark2(entries, pos, spelling_keys=("hepburn", "kunrei") if lang == "ja" else ("en",))
        print(f"[{lang}] templates={len(dec.loc)} tuning...", flush=True)
        t0 = time.time()
        params, dev_acc = tune(dec, pos, entries, lang, np.random.default_rng(1))
        print(f"[{lang}] best={params} dev_top1={dev_acc:.3f} ({time.time() - t0:.0f}s)", flush=True)
        res = {"params": params, "dev_top1": dev_acc, "test": {}}
        hep_only = dec.kind != "kunrei" if lang == "ja" else None
        rng = np.random.default_rng(2)
        latencies = []
        for preset in ("low", "mid", "high"):
            for how in ("freq", "uniform"):
                items = make_set(entries, N_TEST, how, rng, lang, preset, pos)
                raws = []
                for it in items:
                    t1 = time.perf_counter()
                    raws.append(dec.raw_distances(it["traj"]))
                    latencies.append(time.perf_counter() - t1)
                key = f"{preset}/{how}"
                acc_all, preds = evaluate(dec, raws, items, params)
                row = {"variants_on": acc_all}
                if lang == "ja":
                    acc_hep, _ = evaluate(dec, raws, items, params, allowed=hep_only)
                    row["variants_off"] = acc_hep
                    # 種類別（統合ありの条件）
                    cats = {}
                    for it, p in zip(items, preds):
                        c = entries[it["i"]].category
                        cats.setdefault(c, [0, 0])
                        cats[c][0] += p == it["i"]
                        cats[c][1] += 1
                    row["by_category"] = {c: {"top1": a / n, "n": n} for c, (a, n) in cats.items()}
                # 誤りのうち、正解と重複縮約後のキー列が同じ（軌跡では区別できない）ものの割合
                errs = [(it, p) for it, p in zip(items, preds) if p != it["i"]]
                same = 0
                for it, p in errs:
                    if p >= 0 and any(collapse(s) == collapse(it["keys"]) for s in entries[p].spellings.values()):
                        same += 1
                row["errors"] = len(errs)
                row["errors_same_collapsed_keys"] = same
                res["test"][key] = row
                print(f"[{lang}] {key}: {row['variants_on']}" + (f" off={row.get('variants_off')}" if lang == "ja" else ""), flush=True)
        res["latency_ms"] = {"mean": float(np.mean(latencies) * 1000), "p95": float(np.percentile(latencies, 95) * 1000)}
        out[lang] = res
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "shark2_synth.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved results/shark2_synth.json")


if __name__ == "__main__":
    main()
