"""候補の順位の変化を数え、一筆の文では同じ読みの実入力と合成で次の読みを予測する。"""
import argparse
from collections import Counter
import json
from pathlib import Path

import jaconv
import numpy as np
import torch

from lm_adjacent_model import OUT, SWIFT, adapt, restore, saved_arms
from eval_adjacent import SETS, WORK, kata
from feats import featurize
from onestroke import synth_form
from swipe_llm import collate_sents


def rank_shifts(run, dataset):
    """同じ入力ごとに 1 位・下位・候補外の間の遷移を記録する。"""
    gold = json.loads((WORK / f"{dataset}.json").read_text())
    arms = saved_arms(run)
    dirs = {"mixed": SWIFT, **{k: run / f"swift/{k}_mean" for k in arms}}
    pred = {}
    for key, path in dirs.items():
        rows = json.loads((path / f"{dataset}.json").read_text())
        pred[key] = {r["id"]: [c[0] for c in r["cands"]] for r in rows}
        if len(pred[key]) != SETS[dataset] or pred[key].keys() != {r["id"] for r in gold}:
            raise ValueError("入力 ID が不一致です")
    result = {}
    for row in gold:
        g = kata(row["reading"])
        group = "one" if len(row["strokes"]) == 1 else "multiple"
        ranks = {}
        for k, items in pred.items():
            choices = items[row["id"]]
            ranks[k] = "first" if choices[0] == g else "lower" if g in choices else "absent"
        for name in ("all", group):
            counts = result.setdefault(name, {k: Counter() for k in arms})
            for k in counts:
                counts[k][ranks["mixed"] + "_to_" + ranks[k]] += 1
    return result


def corresponding(tok):
    examples = {"real": [], "synthetic": []}
    for i, row in enumerate(json.loads((WORK / "golden_real.json").read_text())):
        if len(row["strokes"]) != 1:
            continue
        text = kata(row["reading"])
        y = tok(text, add_special_tokens=False).input_ids
        s = {"chunks": [{"reading": jaconv.kata2hira(text)}]}
        rng = np.random.default_rng([20261220, i])
        # 読み全体を一筆でなぞる。開発用の線を学習には回さない。
        paths, _ = synth_form(s, rng, "one", spelling="hepburn", synth="stitcho", layout="iphone")
        examples["real"].append(([featurize(row["strokes"][0])], y))
        examples["synthetic"].append(([featurize(paths[0])], y))
    return examples


@torch.no_grad()
def measure(model, tok, rows):
    hg = tok("ハガ", add_special_tokens=False).input_ids
    if len(hg) != 2:
        raise ValueError("対象のかなを確認してください")
    totals = Counter()
    for i in range(0, len(rows), 6):
        embeds, att, lab = model.build(*collate_sents(rows[i:i+6]))
        y = lab[:,1:]
        out = model.lm(inputs_embeds=embeds, attention_mask=att, use_cache=False).logits[:,:-1]
        valid = y >= 0
        pred = out.argmax(-1)
        totals.update(lines=len(y), tokens=int(valid.sum()), correct=int((pred == y).sum()),
                      exact=int(((pred == y) | ~valid).all(1).sum()),
                      nll=float(torch.nn.functional.cross_entropy(out[valid], y[valid], reduction="sum")))
        for k, name in enumerate(("ha","ga")):
            target = y == hg[k]
            totals[name] += int(target.sum())
            totals[name + "_rival"] += int((target & (pred == hg[1-k])).sum())
    return totals


def diagnose(run):
    torch.set_num_threads(4)
    results = {}
    for key in ("mixed", *saved_arms(run)):
        m, tok = restore()
        if not results:
            data = corresponding(tok)
        if key != "mixed":
            ck = torch.load(run / f"{key}_mean.pt", map_location="cpu")
            adapt(m,ck["rank"])
            m.lm.load_state_dict(ck["adapter"], strict=False)
            m.eval()
            m.lm = m.lm.merge_and_unload()
        results[key] = {k:measure(m,tok,v) for k,v in data.items()}
        print(key,results[key],flush=True)
    results["rank_shifts"] = {d: rank_shifts(run, d) for d in SETS}
    (run/"transfer.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="kana")
    args = ap.parse_args()
    if Path(args.run).name != args.run or args.run in ("", ".."):
        ap.error("実験名を確認してください")
    diagnose(OUT/args.run)
