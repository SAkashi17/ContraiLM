"""開発データのみ。比較の単位を保ち、候補文字列や軌跡は出力しない。"""

import json
from pathlib import Path
from statistics import mean, median

import jaconv
from scipy.stats import binomtest

phone = Path(__file__).resolve().parents[1]
work = phone / "work"
out = work / "ambiguity"


def read(path):
    return json.loads(path.read_text())


def by_id(rows, order):
    index = {x["id"]: x for x in rows}
    assert len(rows) == len(index) == len(order) and set(index) == set(order)
    return [index[k] for k in order]


def distance(a, b):
    prev = list(range(len(b) + 1))
    for i, c in enumerate(a, 1):
        row = [i]
        for j, d in enumerate(b, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (c != d)))
        prev = row
    return prev[-1]


def compare(old, new, paired_test=True):
    assert len(old) == len(new)
    gain = sum(a != b and b for a, b in zip(old, new))
    loss = sum(a != b and a for a, b in zip(old, new))
    if not paired_test:
        return f"{sum(old)} → {sum(new)} (+{gain} / −{loss})"
    p = binomtest(gain, gain + loss).pvalue if gain + loss else 1.0
    return f"{sum(old)} → {sum(new)} (+{gain} / −{loss}, p={p:.4g})"


def ablate(group):
    gold = read(work / f"{group}.json")
    ids = [g["id"] for g in gold]
    answers = [jaconv.hira2kata(g["reading"]) for g in gold]
    print(group, len(ids), "文字数", sum(map(len, answers)))
    pred = {}
    base = group == "golden_real"
    for flag in ("full", "noctc", "input_notime", "time", "notime", "time_s6", "notime_s6"):
        path = work / f"ablation/X_{flag}.json" if base else out / f"{group}_{flag}.json"
        results = by_id(read(path), ids)
        if flag == "full" and group != "pairs":
            saved = by_id(read(work / f"cur_{group}.json"), ids)
            assert all(x["cands"] == y["cands"] for x, y in zip(results, saved))
        pred[flag] = [(x["cands"] or [[""]])[0][0] for x in results]
        if flag in ("full", "noctc"):
            name = "nolex" if flag == "full" else "neither"
            if base:
                src = "X_nolex" if flag == "full" else "X_noctc_nolex"
                pred[name] = [
                    (x["cands"] or [[""]])[0][0] for x in by_id(read(work / f"ablation/{src}.json"), ids)
                ]
            else:
                pred[name] = [(x["before"] or [[""]])[0][0] for x in results]
    if base:
        for name in ("reader_only", "kkc", "lm_text", "lm_emb"):
            rows = read(phone.parents[1] / f"nazori/llm/results/ablation/hits_{name}.json")["rows"]
            assert set(ids) == set(rows)
            pred[name] = [jaconv.hira2kata(rows[k]["pred"] or "") for k in ids]
    hits = {name: [a == b for a, b in zip(answers, vals)] for name, vals in pred.items()}
    print("誤り文字数", {k: sum(distance(a, b) for a, b in zip(answers, p)) for k, p in pred.items()})
    comps = [
        ("noctc", "full"),
        ("nolex", "full"),
        ("neither", "nolex"),
        ("neither", "noctc"),
        ("input_notime", "full"),
        ("notime", "time"),
        ("notime_s6", "time_s6"),
    ]
    if base:
        comps += [("reader_only", "full"), ("kkc", "full"), ("lm_text", "lm_emb")]
    for a, b in comps:
        print(a, b, compare(hits[a], hits[b]))


def probes():
    rows = read(out / "scores.json")
    tests = read(out / "probes.json")
    assert len(rows) == len(tests) and all(
        all(r[k] == x[k] for k in r if k not in ("ctc", "lm")) for r, x in zip(rows, tests)
    )

    def logit(r):
        return r["lm"] + 0.25 * r["ctc"]

    table = {(r["pair"], r["trial"], r["context"], r["speed"]): r for r in rows}
    assert len(table) == len(rows)
    originals = [r for r in rows if r["context"] == "alone" and r["speed"] == "original"]

    def paired(sample, ctx="alone", speed="original"):
        return [table[r["pair"], r["trial"], ctx, speed] for r in sample]

    glob = paired(originals, speed="global")
    print("一律2倍の点差変化の絶対最大値", max(abs(logit(a) - logit(b)) for a, b in zip(glob, originals)))
    for group in ("全て", "促音", "母音", "ん"):
        sub = [r for r in originals if group == "全て" or r["group"] == group]
        print(group, len(sub), "重なり正解数", sum(r["repeated"] for r in sub))
        for a, b in (("fast", "slow"), ("otherFast", "otherSlow")):
            x, y = paired(sub, speed=a), paired(sub, speed=b)
            print(
                a,
                "重なり優勢",
                compare([logit(r) > 0 for r in x], [logit(r) > 0 for r in y], paired_test=False),
                "点差増加 平均・中央値",
                round(mean(logit(v) - logit(u) for u, v in zip(x, y)), 3),
                round(median(logit(v) - logit(u) for u, v in zip(x, y)), 3),
            )
        if group == "全て":
            for s in ("fast", "original", "slow", "global"):
                r = paired(sub, speed=s)
                print(
                    s,
                    "重なり優勢 CTC/LM/合算",
                    *[sum(f(x) > 0 for x in r) for f in (lambda x: x["ctc"], lambda x: x["lm"], logit)],
                    "同点",
                    sum(logit(x) == 0 for x in r),
                    "元の正解と一致",
                    sum((logit(x) > 0) == x["repeated"] for x in r),
                )
    matched = [r for r in originals if (r["pair"], r["trial"], "short", "original") in table]
    print("文脈", len(matched), "元の線", len({r["trial"] for r in matched}))
    for s in ("fast", "original", "slow"):
        x, y = paired(matched, "short", s), paired(matched, "long", s)
        print(
            s,
            compare([logit(r) > 0 for r in x], [logit(r) > 0 for r in y], paired_test=False),
            "重なり優勢 CTC",
            sum(r["ctc"] > 0 for r in x),
            sum(r["ctc"] > 0 for r in y),
            "文脈による点差変化 平均 LM・CTC×0.25",
            *[round(w * mean(b[k] - a[k] for a, b in zip(x, y)), 3) for k, w in (("lm", 1), ("ctc", 0.25))],
        )
    # 自由探索で、二択のどちらにも当たらない場合を別に数える。
    free = read(out / "free.json")
    expected = [
        str(i)
        for i, r in enumerate(rows)
        if (r["context"] == "alone" and r["speed"] in ("fast", "slow"))
        or (r["context"] != "alone" and r["speed"] == "original")
    ]
    for ctx, s in (("alone", "fast"), ("alone", "slow"), ("short", "original"), ("long", "original")):
        options = []
        for r in by_id(free, expected):
            x = tests[int(r["id"])]
            if (x["context"], x["speed"]) != (ctx, s):
                continue
            p = (r["cands"] or [[""]])[0][0]
            options.append(x["options"].index(p) if p in x["options"] else 2)
        print(ctx, s, "通常探索 短い方/重なり/それ以外", *[options.count(i) for i in range(3)])


if __name__ == "__main__":
    for name in ("golden_real", "short_all", "pairs"):
        ablate(name)
    probes()
