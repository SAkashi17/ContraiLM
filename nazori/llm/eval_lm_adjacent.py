"""開発用の再生結果と、混合版で「は／が」だけを取り違えた同じ 6 文の点差を集計。"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import subprocess

import torch

import diag_ha_ga
from eval_adjacent import SETS, WORK, ha_ga_only, kata, swift_scores
from lm_adjacent_model import BASE, KL_ARMS, OUT, PHONE, SWIFT, digest, saved_arms


def comparisons(run):
    arms = saved_arms(run)
    dirs = {"mixed_mean": BASE}
    if arms == KL_ARMS:
        dirs["focus_mean"] = OUT / "kana"
    dirs.update({k + "_mean": run for k in arms})
    return dirs


def fixed_pairs(run):
    cases = diag_ha_ga.inputs()
    result = {}
    for name, folder in comparisons(run).items():
        model = folder / "swift" / name
        for key in ("reader.bin", "vocab.bin"):
            if digest(SWIFT/key) != digest(model/key):
                raise ValueError("読み取り部または語彙が一致しません")
        cmd = [run/"probe", model, PHONE.parent/"Model/lexicon.bin", "--fixed-pair"]
        proc = subprocess.run(cmd, input=json.dumps(cases, ensure_ascii=False), text=True, check=True, stdout=subprocess.PIPE)
        values = json.loads(proc.stdout)
        if [r["number"] for r in values] != [r["number"] for r in cases]:
            raise ValueError("文の順序が違います")
        differences = []
        for i,r in enumerate(values):
            a, b = r["correct"], r["wrong"]
            if not a["exactKana"] or not b["exactKana"] or abs(a["before"]-b["before"]) > 1e-5:
                raise ValueError(f"トークンの位置を確認 {name}, {r['number']}, {a['before']-b['before']}")
            delta = {k: a[k]-b[k] for k in ("before","during","after","lm","weighted","surface","total")}
            if abs(delta["lm"]+delta["weighted"]+delta["surface"]-delta["total"]) > 1e-6:
                raise ValueError("点数の内訳が一致しません")
            if name != "mixed_mean" and abs(result["mixed_mean"][i]["weighted"] - delta["weighted"]) > 1e-6:
                raise ValueError("CTC の点数が変わっています")
            differences.append(dict(number=r["number"], **delta))
        result[name] = differences
        print(name, "対象の 1 文字の点差", [round(r['during'], 3) for r in differences], flush=True)
    with (run/"fixed_pairs.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)


def evaluate(run):
    dirs = {"X": BASE.parent/"paired", **comparisons(run)}
    results = {}
    control, treatment = saved_arms(run)
    for dataset in SETS:
        results[dataset] = swift_scores(dirs, dataset)
        gold = json.loads((WORK/f"{dataset}.json").read_text())
        cands = {k: {r["id"]: [c[0] for c in r["cands"]]
                     for r in json.loads((d/"swift"/k/f"{dataset}.json").read_text())} for k,d in dirs.items()}
        errors = []
        for number, row in enumerate(gold,1):
            g, ix = kata(row["reading"]), row["id"]
            if not any(ha_ga_only(g, cs[ix][0]) for cs in cands.values()):
                continue
            def kind(p):
                return "correct" if p == g else "ha_ga" if ha_ga_only(g, p) else "other"
            errors.append(dict(number=number, models={
                k: dict(status=kind(cs[ix][0]), rank=cs[ix].index(g)+1 if g in cs[ix] else None)
                for k,cs in cands.items()}))
        results[dataset]["ha_ga_cases"] = errors
        if (control, treatment) == KL_ARMS:
            a, b = (cands[arm + "_mean"] for arm in KL_ARMS)
            results[dataset]["kl_comparison"] = {
                "different_top1": sum(a[i][0] != b[i][0] for i in a),
                "different_ranking": sum(a[i] != b[i] for i in a),
            }
    cases = [r for r in results["golden_real"]["ha_ga_cases"] if r["models"]["mixed_mean"]["status"]=="ha_ga"]
    pairs = json.loads((run/"fixed_pairs.json").read_text())
    for k in comparisons(run):
        if [r["number"] for r in cases] != [r["number"] for r in pairs[k]]:
            raise ValueError("混合版の 6 文が一致しません")
    results["fixed_pairs"] = pairs
    config = torch.load(run / f"{treatment}_mean.pt", map_location="cpu")["args"]
    if torch.load(run / f"{control}_mean.pt", map_location="cpu")["args"] != config:
        raise ValueError("比較する 2 条件の学習設定が一致しません")
    counts = Counter()
    tail = {control: [], treatment: []}
    for seed in config["seeds"]:
        path = run / f"train_{seed}.json"
        log = json.loads(path.read_text())
        counts.update(log["counts"])
        first = log["history"][0]
        if (len(log["history"]) != config["steps"] or
                any(not math.isclose(a, b, abs_tol=1e-6) for a, b in
                    zip(first[control], first[treatment], strict=True))):
            raise ValueError("学習回数または初期値を確認してください")
        if (control, treatment) == KL_ARMS:
            col = log["columns"].index("kl")
            for arm in tail:
                tail[arm].extend(row[arm][col] for row in log["history"][-10:])
    if (control, treatment) == KL_ARMS:
        results["training_kl_last10"] = {k: sum(v) / len(v) for k, v in tail.items()}
    results["training_targets"] = counts
    with (run/"summary.json").open("x") as f:
        json.dump(results,f,ensure_ascii=False,indent=2,allow_nan=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="kana")
    ap.add_argument("mode", choices=("build","pairs","summary"))
    args = ap.parse_args()
    if Path(args.run).name != args.run or args.run in ("", ".."):
        ap.error("実験名を確認してください")
    {"build":diag_ha_ga.build,"pairs":fixed_pairs,"summary":evaluate}[args.mode](OUT/args.run)
