"""diag_key_motion.py の保存結果を集計する。比較単位は同じ文の同じ位置・同じ隣接キー。"""
from collections import Counter
import json

import numpy as np

from diag_key_motion import OUT, PAIRS, SEED, ha_ga_cases

KINDS = ("real", "normal", "focused")
FIELDS = ("entry", "entry20", "turn_out", "turn_distance", "turn_far", "turn_neighbor",
          "brake_lead", "brake_distance", "slow_along", "slow_ms", "slow_distance",
          "slow_neighbor", "slow_left", "slow_rival", "ratio", "slow_edge", "turn_edge")
RATES = {"entry20", "turn_far", "slow_rival", "slow_edge", "turn_edge"}


def samples(rows, field, kind):
    data, indices = [], []
    for i, row in enumerate(rows):
        for m in ([row[kind]] if kind == "real" else row[kind]):
            if field == "slow_left" and row["pair"] == "hg":
                data.append(m["slow_neighbor"] * (1 if row["key"] == "h" else -1))
            elif field in m:
                data.append(m[field])
            else:
                continue
            indices.append(i)
    return np.array(data), np.array(indices, dtype=int)


def bootstrap(values, blocks, draws, rate):
    """各文の抽出回数を重みとして利用。合成の繰り返しを独立した文として扱わない。"""
    order = np.argsort(values)
    x, b = values[order], blocks[order]
    if rate:
        n = draws.shape[1]
        return (draws @ np.bincount(b, weights=x, minlength=n)) / (draws @ np.bincount(b, minlength=n))
    results = []
    for i in range(0, len(draws), 100):
        w = np.cumsum(draws[i:i+100, b], axis=1, dtype=np.int32)
        n = w[:, -1:]
        left = (w > (n - 1) // 2).argmax(1)
        right = (w > n // 2).argmax(1)
        results.extend((x[left] + x[right]) / 2)
    return np.array(results)


def summarize(rows, intervals=()):
    groups, block = np.unique([r["block"] for r in rows], return_inverse=True)
    res = dict(n=len(rows), blocks=len(groups), lines=len({r["line"] for r in rows}),
               positions=len({(r["line"], r["site"]) for r in rows}), labels=Counter(r["label"] for r in rows))
    if intervals:
        draws = np.random.default_rng(SEED).multinomial(len(groups), np.full(len(groups), 1 / len(groups)), 2000)
    for metric in FIELDS:
        record, boot = {}, {}
        for kind in KINDS:
            vals, ids = samples(rows, metric, kind)
            if not len(vals):
                continue
            record[kind] = {"n": len(vals), "quartiles": np.percentile(vals, [25, 50, 75]).round(5).tolist(),
                            "mean": round(float(vals.mean()), 5)}
            if metric in intervals:
                boot[kind] = bootstrap(vals, block[ids], draws, metric in RATES)
        if boot:
            record["minus_real_ci95"] = {
                k: np.percentile(boot[k] - boot["real"], [2.5, 97.5]).round(5).tolist() for k in KINDS[1:]}
        if record:
            res[metric] = record
    return res


def split(rows):
    dev = [r for r in rows if r["source"] not in ("word", "practice")]
    words = [r for r in rows if r["source"] in ("word", "practice")]
    straight = lambda r: r["pair"] == "hg" and "turn_out" not in r["real"]
    hg = [r for r in dev if straight(r)]
    sets = {
        "dev": dev, "words": words, "no_gap_over_50ms": [r for r in dev if r["real"]["gap_ms"] <= 50],
        "unique_spelling": [r for r in dev if r["unique_spelling"]],
        "unique_positions": list({(r["line"], r["site"]): r for r in dev}.values()),
        "hg_straight": hg, "hg_word_straight": [r for r in words if straight(r)],
        "hg_no_gap_over_50ms": [r for r in hg if r["real"]["gap_ms"] <= 50],
        "hg_turn": [r for r in dev if r["pair"] == "hg" and "turn_out" in r["real"]],
        "turn": [r for r in dev if "turn_out" in r["real"]]}
    for key in ("h", "g"):
        sets[key + "_straight"] = [r for r in hg if r["key"] == key]
    for label in ("error", "hit"):
        sets[label] = [r for r in dev if r["label"] == label]
    for pair in PAIRS:
        sets[pair] = [r for r in dev if r["pair"] == pair]
    for source in sorted({r["source"] for r in rows}):
        sets[source] = [r for r in rows if r["source"] == source]
    return sets


def main():
    raw = json.loads((OUT / "measurements.json").read_text())
    intervals = {"dev": ("entry", "entry20", "turn_out", "turn_far", "brake_lead", "slow_neighbor", "slow_rival"),
                 "h_straight": ("slow_left",), "g_straight": ("slow_left",),
                 "hg_straight": ("slow_left", "slow_ms", "slow_distance", "slow_rival", "ratio")}
    result = {k: summarize(rows, intervals.get(k, ())) for k, rows in split(raw["rows"]).items()}
    sensitivity = []
    for width in (.20, .25, .35):
        for radius in (1., 1.25, 1.5, 1.75):
            cases = ha_ga_cases(width, radius)
            sensitivity.append(dict(width=width, radius=radius, n=len(cases),
                                    rival=sum(r["slow_rival"] for r in cases), edge=sum(r["slow_edge"] for r in cases)))
    result["six_cases"] = {"sensitivity": sensitivity,
                           "encoder_errors": sum(r["encoder_confusion"] for r in raw["cases"]),
                           "gaps_over_50ms": sum(r["gap_ms"] > 50 for r in raw["cases"]),
                           "near_boundary": sum(abs(r["slow_neighbor"] - .5) < .05 for r in raw["cases"])}
    (OUT / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
