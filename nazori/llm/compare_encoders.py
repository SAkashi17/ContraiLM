"""読み取り部どうしを、P01 の実データ（単語モード・文章モード）と英語の実データ・日本語の合成で比べる。

  python compare_encoders.py   → results/encoder_compare.json, results/encoder_compare.md

測るもの（どれも辞書なしの greedy。正解の綴りはヘボン式・訓令式のうち近い方）:
  - 綴りの完全一致、文字誤り率（CER）、誤りの内訳（余分な文字・抜けた文字・置き換え）
  - 基準（日本語の合成だけの encoder.pt）との対応のある比較（McNemar の正確検定）
あわせて、始点・終点が狙ったキーの中心からどれだけずれているかを、P01 と英語の実データで比べる。
"""

from __future__ import annotations

import json
import sys
from math import comb
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(HERE.parent / "webapp"))
from encoder import POS, dev_items, futo_dev_items, greedy, load_encoder  # noqa: E402
from eval_encoder import load_sentence_chunks, load_trials, logprobs, spellings  # noqa: E402

MODELS = {"encoder": "日本語の合成だけ（基準）", "enc_en": "英語の実データだけ",
          "enc_en_mix": "英語 → 英語＋日本語の合成（半々）", "enc_en_ft": "英語 → 日本語の合成だけ"}


def edit_ops(pred: str, gold: str) -> tuple[int, int, int]:
    """(置き換え, 余分, 抜け)。余分 = pred にだけある文字、抜け = gold にだけある文字。"""
    n, m = len(pred), len(gold)
    d = np.zeros((n + 1, m + 1), dtype=int)
    d[:, 0] = np.arange(n + 1); d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (pred[i - 1] != gold[j - 1]))
    i, j, sub, ins, dele = n, m, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (pred[i - 1] != gold[j - 1]):
            sub += pred[i - 1] != gold[j - 1]; i -= 1; j -= 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            ins += 1; i -= 1
        else:
            dele += 1; j -= 1
    return sub, ins, dele


def score(preds: list[str], golds: list[set[str]]) -> dict:
    exact, ops, glen = [], np.zeros(3), 0
    for p, gs in zip(preds, golds):
        best = min(gs, key=lambda g: sum(edit_ops(p, g)))
        exact.append(p in gs)
        ops += edit_ops(p, best); glen += len(best)
    return {"exact": float(np.mean(exact)), "cer": float(ops.sum() / glen), "sub": float(ops[0] / glen),
            "extra": float(ops[1] / glen), "missing": float(ops[2] / glen), "n": len(preds),
            "mean_len": glen / len(preds), "_exact": exact}


def mcnemar(a: list[bool], b: list[bool]) -> dict:
    """a が基準、b が比べる側。b だけ正解・a だけ正解の数と、両側の正確検定の p 値。"""
    up = sum(y and not x for x, y in zip(a, b)); down = sum(x and not y for x, y in zip(a, b))
    n = up + down
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(up, down) + 1)) / 2 ** n) if n else 1.0
    return {"only_new": up, "only_base": down, "p": p}


def endpoint_offset(trajs, golds) -> dict:
    """始点・終点と、狙ったキーの中心との差（キー幅単位）。綴りは始点・終点が近い方を選ぶ。"""
    ds = []
    for t, gs in zip(trajs, golds):
        best = None
        for g in gs:
            a, b = POS[g[0]], POS[g[-1]]
            v = np.array([t[0, :2] - a, t[-1, :2] - b])
            if best is None or np.abs(v).sum() < np.abs(best).sum():
                best = v
        ds.append(best)
    ds = np.asarray(ds)
    return {"start_dx": float(np.median(ds[:, 0, 0])), "start_dy": float(np.median(ds[:, 0, 1])),
            "end_dx": float(np.median(ds[:, 1, 0])), "end_dy": float(np.median(ds[:, 1, 1])),
            "start_dist": float(np.median(np.linalg.norm(ds[:, 0], axis=1))),
            "end_dist": float(np.median(np.linalg.norm(ds[:, 1], axis=1)))}


def main():
    torch.set_num_threads(4)
    words = load_trials(); chunks = load_sentence_chunks()
    en = futo_dev_items(2000); ja = dev_items(2000)
    sets = {
        "P01 単語モード": ([np.asarray(r["points"], float) for r in words], [spellings(r["reading"]) for r in words]),
        "P01 文章モード": ([np.asarray(r["points"], float) for r in chunks], [spellings(r["reading"]) for r in chunks]),
        "英語の実データ": ([it["traj"] for it in en], [{it["keys"]} for it in en]),
        "日本語の合成": ([it["traj"] for it in ja], [{it["keys"]} for it in ja]),
    }
    res = {"models": MODELS, "sets": {}, "offset": {k: endpoint_offset(*v) for k, v in sets.items()}}
    keep = {}
    for name in MODELS:
        model = load_encoder(HERE / "results" / f"{name}.pt")
        for sname, (trajs, golds) in sets.items():
            preds = [greedy(lp, len(lp)) for lp in logprobs(model, trajs)]
            s = score(preds, golds)
            keep[(name, sname)] = s.pop("_exact")
            if sname.startswith("P01"):
                s["examples"] = [{"gold": sorted(g), "pred": p} for p, g in list(zip(preds, golds))[:12]]
            res["sets"].setdefault(sname, {})[name] = s
    for sname in sets:
        for name in MODELS:
            if name != "encoder":
                res["sets"][sname][name]["vs_base"] = mcnemar(keep[("encoder", sname)], keep[(name, sname)])
    pooled = {name: keep[(name, "P01 単語モード")] + keep[(name, "P01 文章モード")] for name in MODELS}
    res["pooled_P01"] = {name: {"exact": float(np.mean(v)), "n": len(v),
                                **({"vs_base": mcnemar(pooled["encoder"], v)} if name != "encoder" else {})}
                         for name, v in pooled.items()}
    (HERE / "results" / "encoder_compare.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    lines = ["# 読み取り部の比較（辞書なしの greedy）", ""]
    for sname, by in res["sets"].items():
        n = next(iter(by.values()))
        lines += [f"## {sname}（{n['n']} 件、正解の綴りの長さ 平均 {n['mean_len']:.1f} 文字）", "",
                  "| 読み取り部 | 綴りの完全一致 | 文字誤り率 | 置き換え | 余分 | 抜け | 基準との比較 |", "|---|---|---|---|---|---|---|"]
        for name, s in by.items():
            v = s.get("vs_base")
            cmp_ = f"+{v['only_new']} / −{v['only_base']}（p={v['p']:.3f}）" if v else "—"
            lines.append(f"| {MODELS[name]} | {s['exact']:.1%} | {s['cer']:.3f} | {s['sub']:.3f} | {s['extra']:.3f} | "
                         f"{s['missing']:.3f} | {cmp_} |")
        lines.append("")
    lines += ["## P01 の単語モードと文章モードを合わせた綴りの完全一致", "", "| 読み取り部 | 完全一致 | 基準との比較 |", "|---|---|---|"]
    for name, s in res["pooled_P01"].items():
        v = s.get("vs_base")
        lines.append(f"| {MODELS[name]} | {s['exact']:.1%}（{s['n']} 件） | "
                     + (f"+{v['only_new']} / −{v['only_base']}（p={v['p']:.4f}）" if v else "—") + " |")
    lines += ["", "## 始点・終点のずれ（狙ったキーの中心との差の中央値、キー幅単位。y は下向きが正）", "",
              "| データ | 始点 dx | 始点 dy | 終点 dx | 終点 dy | 始点の距離 | 終点の距離 |", "|---|---|---|---|---|---|---|"]
    for k, o in res["offset"].items():
        lines.append(f"| {k} | {o['start_dx']:+.2f} | {o['start_dy']:+.2f} | {o['end_dx']:+.2f} | {o['end_dy']:+.2f} | "
                     f"{o['start_dist']:.2f} | {o['end_dist']:.2f} |")
    (HERE / "results" / "encoder_compare.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
