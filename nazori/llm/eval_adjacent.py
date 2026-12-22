"""隣接置換、文字誤り、Swift の読み 1 位を同じ入力で比較。出力は集計値のみ。

python eval_adjacent.py --encoder-only
python eval_adjacent.py  # replay_adjacent.py で 3 モデルを読み終えてから
python eval_adjacent.py --run focused --previous paired  # 同じ X、前回の対照学習と比較
python eval_adjacent.py --run timing --previous paired --timing --focused focused
python eval_adjacent.py --run mixed --previous paired --timing --focused focused --mix-from timing
"""
import argparse
from collections import Counter
from itertools import combinations
import json
from math import comb
from pathlib import Path

import numpy as np
import torch

from diag_adjacent import pairs
from diag_doubles import run as frame_scores
from diag_lm import edit, kata
from encoder import Corpus, load_encoder
from eval_pilot import spellings
from eval_stitch import lines, read
from feats import encode_raw, featurize
from kana_romaji import kana_to_romaji
from replay_adjacent import SETS, WORK
from synth_adjacent import FocusedSamples, SCHEDULE, pair_pool
from train_adjacent import NEIGHBORS, OUT, accepted_spellings, fits, nll, substitutions as alternatives


def model_dirs(run, previous=None, timing=False, focused=None, mix_from=None):
    if timing:
        dirs = {"X": previous, "contrast_mean": previous}
        if focused is not None:
            dirs["previous_targeted"] = focused
        source = mix_from if mix_from is not None else run
        dirs.update(targeted_mean=source, timed_mean=source)
        if mix_from is not None:
            dirs["mixed_mean"] = run
        return dirs
    if previous is not None:
        return {"X": previous, "contrast_mean": previous, "matched_mean": run, "targeted_mean": run}
    return {"X": run, "ctc_mean": run, "contrast_mean": run}


def saved_name(name):
    return "targeted_mean" if name == "previous_targeted" else name


def checkpoint(name, directory):
    return OUT / "frozen_X.pt" if name == "X" else directory / (saved_name(name) + ".pt")


def verify_control(run, previous):
    """混合の比較用に再学習した従来版を確認してから、前回の Swift の結果を再利用する。"""
    control = sorted(run.glob("targeted_*.pt"))
    if (run / "targeted_mean.pt" not in control or
            {p.name for p in control} != {p.name for p in previous.glob("targeted_*.pt")}):
        raise ValueError("比較用の重みのファイルがそろっていません")
    for path in control:
        a, b = [torch.load(p, map_location="cpu")["model"] for p in (path, previous / path.name)]
        if a.keys() != b.keys() or any(not torch.equal(a[k], b[k]) for k in a):
            raise ValueError(f"前回の従来版と重みが異なります {path.name}")
    return [p.name for p in control]


def substitutions(g, h):
    return Counter(g[j] + "→" + h[i] for j, i in pairs(h, g)
                   if i is not None and h[i] in NEIGHBORS[g[j]])


def diffs(a, b):
    """組・文単位でまとめた表の行を、同じ乱数で抽出する。"""
    def delta(x, y):
        return np.stack((y[..., 0] - x[..., 0],
                         100 * (y[..., 1] / y[..., 2] - x[..., 1] / x[..., 2])), axis=-1)
    rng = np.random.default_rng(0)
    ids = rng.integers(len(a), size=(10000, len(a)))
    samples = delta(a[ids].sum(1), b[ids].sum(1))
    q = np.percentile(samples, [2.5, 97.5], axis=0)
    return {key: [round(float(v), 3) for v in (d, lo, hi)]
            for key, d, (lo, hi) in zip(("adjacent", "cer_pp"), delta(a.sum(0), b.sum(0)), q.T)}


def encoder_scores(dirs):
    data = lines()
    groups = sorted({(r[0], r[1]) for r in data})
    index = {k: i for i, k in enumerate(groups)}
    models = {}
    for name, directory in dirs.items():
        if name.endswith("_mean"):
            pattern = name.removesuffix("_mean") + "_[0-9]*.pt"
            models.update({p.stem: p for p in sorted(directory.glob(pattern))})
        models[name] = checkpoint(name, directory)
    tables, scores = {}, {}
    for name, path in models.items():
        predictions = read(str(path), data)
        table = np.zeros((len(groups), 3), dtype=int)
        counts = Counter()
        exact = 0
        for (group, sid, kana, _), pred in zip(data, predictions, strict=True):
            gold = min(spellings(kana), key=lambda s: edit(s, pred))
            sub = substitutions(gold, pred)
            counts.update(sub)
            table[index[group, sid]] += [sum(sub.values()), edit(gold, pred), len(gold)]
            exact += int(pred == gold)
        n, errors, size = map(int, table.sum(0))
        scores[name] = dict(lines=len(data), groups=len(groups), adjacent=n, edits=errors, chars=size,
                            cer=errors / size, exact=exact, pairs=dict(counts.most_common()))
        tables[name] = table
        print(name, "隣接", n, "編集", errors, "/", size, "一致", exact, flush=True)
    changes = {a + " → " + b: diffs(tables[a], tables[b]) for a, b in combinations(dirs, 2)}
    return {"scores": scores, "delta_with_ci95": changes}


def single_neighbor(gold, pred):
    """読み全体がローマ字の隣接 1 置換だけで違っている場合。"""
    g, h = (kana_to_romaji(s, "hepburn") for s in (gold, pred))
    if len(g) == len(h) and sum(a != b for a, b in zip(g, h)) == 1:
        return next((a + "→" + b for a, b in zip(g, h) if b in NEIGHBORS[a]), None)
    return None


def ha_ga_only(gold, pred):
    """かなの読みが「は」と「が」の 1 文字だけ違う。"""
    return len(gold) == len(pred) and [g + p for g, p in zip(gold, pred) if g != p] in (["ハガ"], ["ガハ"])


def compare_hits(hits_a, hits_b):
    wins = len(hits_b - hits_a)
    losses = len(hits_a - hits_b)
    n = wins + losses
    p = min(1., 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)
    return dict(gained=wins, lost=losses, mcnemar_p=round(p, 5))


def forced_choice(dirs):
    """正解の綴りも候補に与えた場合、隣接 1 置換の中の最高点に勝てるか。"""
    data = lines()
    features = [featurize(row[3]) for row in data]
    hits = {}
    for name, directory in dirs.items():
        path = checkpoint(name, directory)
        scores = frame_scores(load_encoder(path), features)
        hits[name] = set()
        for i, (row, lp) in enumerate(zip(data, scores, strict=True)):
            allowed = set(spellings(row[2]))
            positive = sorted(g for g in allowed if fits(g, len(lp)))
            negative = sorted({s for g in allowed for s, _ in alternatives(g, allowed, len(lp))})
            if not positive or not negative:
                raise ValueError("比較可能な綴りがありません")
            batch = positive + negative
            costs = []
            for j in range(0, len(batch), 128):
                seqs = batch[j:j+128]
                x = torch.from_numpy(lp).expand(len(seqs), -1, -1)
                y = torch.tensor([v for s in seqs for v in encode_raw(s)])
                costs.extend(nll(x, torch.full((len(seqs),), len(lp)), y, torch.tensor(list(map(len, seqs)))).tolist())
            if min(costs[:len(positive)]) < min(costs[len(positive):]):
                hits[name].add(i)
    return {"n": len(data), "wins": {k: len(v) for k, v in hits.items()},
            "changes": {a + " → " + b: compare_hits(hits[a], hits[b]) for a, b in combinations(dirs, 2)}}


def synthetic_check(dirs, timing=False):
    """同じ 2 択で合成の難しさを確認する。語は学習用で、実入力の採点とは別。"""
    seed = 93172
    mix = "mixed_mean" in dirs
    synth = FocusedSamples(pair_pool(Corpus("train")), seed, timing=timing, mix=mix)
    rows = [row for _ in range(60) for row in synth.batch(fits, accepted_spellings)]
    # batch は隣接 1 文字違いを必ず 2 行続けて返す。各行について正解と相方を採点。
    candidates, groups = [], []
    for i, (keys, allowed, *_) in enumerate(rows):
        other = rows[i ^ 1][0]
        group = SCHEDULE[(i // 2) % len(SCHEDULE)]
        direction = group if i % 2 == 0 else group[::-1]
        changes = [a + b for a, b in zip(keys, other, strict=True) if a != b]
        if keys not in allowed or other in allowed or changes != [direction]:
            raise ValueError("正解と比較対象が予定した隣接 1 置換の組になっていません")
        candidates.append(torch.tensor([encode_raw(keys), encode_raw(other)]))
        groups.append(group)
    results = {"seed": seed, "n": len(rows), "synthesis": synth.stats, "wins": {},
               "pair_counts": Counter(groups), "pair_wins": {}}
    for name, directory in dirs.items():
        model = load_encoder(checkpoint(name, directory))
        counts, pairs = {}, {}
        kinds = ("normal", "targeted", "timed") if timing else ("normal", "targeted")
        if mix:
            kinds += ("mixed",)
        for k, kind in enumerate(kinds, 2):
            scores = frame_scores(model, [r[k] for r in rows])
            wins = Counter()
            for lp, targets, group in zip(scores, candidates, groups, strict=True):
                cost = nll(torch.from_numpy(lp).expand(2, -1, -1), torch.full((2,), len(lp)),
                           targets, torch.full((2,), targets.size(1)))
                wins[group] += int(cost[0] < cost[1])
            counts[kind] = sum(wins.values())
            pairs[kind] = wins
        results["wins"][name] = counts
        results["pair_wins"][name] = pairs
        print("合成の 2 択", name, counts, flush=True)
    return results


def passage_scores(dirs):
    """前回の形の診断と同じ実線の位置で h/g の正誤を比較。許容綴りと対象の位置は X で固定。"""
    from diag_doubles import align
    from diag_key_motion import Stroke, sites
    from synth2 import runs
    from timing_adjacent import passage

    data = lines()
    preds = {name: read(str(checkpoint(name, d)), data) for name, d in dirs.items()}
    scores = {name: Counter() for name in dirs}
    changes, new_rivals = Counter(), []
    transitions = Counter()
    for i, (_, _, kana, path) in enumerate(data):
        gold = min(spellings(kana), key=lambda s: align(preds["X"][i], s)[0])
        for j, k, pair, other in sites(gold):
            if pair != "hg" or not passage(gold, j):
                continue
            measure = Stroke(path, runs(gold)[0]).measure(k, other)
            if measure is None:
                continue
            status = {}
            for name, predictions in preds.items():
                pred = predictions[i]
                pos = dict(pairs(pred, gold))[j]
                c = pred[pos] if pos is not None else None
                status[name] = "hit" if c == gold[j] else "rival" if c == other else "other"
                scores[name][gold[j] + "_" + status[name]] += 1
            changes[status["targeted_mean"] + " → " + status["timed_mean"]] += 1
            if "mixed_mean" in status:
                history = " → ".join(status[c] for c in ("targeted_mean", "timed_mean", "mixed_mean"))
                transitions[gold[j] + " " + history] += 1
            if status["targeted_mean"] == "hit" and status["timed_mean"] == "rival":
                new_rivals.append(dict(key=gold[j], toward_a=float(measure["slow_neighbor"]) *
                                       (1 if gold[j] == "h" else -1), slow_ms=float(measure["slow_ms"])))
    result = dict(n=sum(changes.values()), scores=scores, changes=changes, new_rivals=new_rivals)
    if transitions:
        result["targeted_then_timed_then_mixed"] = transitions
    return result


def swift_scores(dirs, dataset):
    gold = {r["id"]: kata(r["reading"]) for r in json.loads((WORK / (dataset + ".json")).read_text())}
    scores, hits, near, ha_ga = {}, {}, {}, {}
    gold_ranks = {}
    for name, run in dirs.items():
        rows = json.loads((run / "swift" / saved_name(name) / (dataset + ".json")).read_text())
        readings = {r["id"]: [c[0] for c in r["cands"]] for r in rows}
        if readings.keys() != gold.keys() or len(rows) != len(gold) or len(gold) != SETS[dataset]:
            raise ValueError("開発データの件数または ID が一致しません")
        hits[name] = {i for i, g in gold.items() if readings[i][0] == g}
        gold_ranks[name] = {i: str(readings[i].index(g)+1) if g in readings[i] else "missing"
                            for i, g in gold.items()}
        near[name] = {i: p for i, g in gold.items() if (p := single_neighbor(g, readings[i][0]))}
        ha_ga[name] = {i for i, g in gold.items() if ha_ga_only(g, readings[i][0])}
        errors = sum(edit(g, readings[i][0]) for i, g in gold.items())
        size = sum(map(len, gold.values()))
        scores[name] = dict(n=len(gold), top1=len(hits[name]),
                            any_rank=sum(g in readings[i] for i, g in gold.items()),
                            edits=errors, chars=size, cer=errors / size, single_adjacent=len(near[name]),
                            ha_ga_gold_in_candidates=sum(gold[i] in readings[i] for i in ha_ga[name]),
                            ha_ga_only=len(ha_ga[name]), pairs=Counter(near[name].values()))
        print(dataset, name, scores[name])
    changes = {}
    for a, b in combinations(dirs, 2):
        changes[a + " → " + b] = dict(**compare_hits(hits[a], hits[b]),
                                      adjacent_fixed=len(near[a].keys() & hits[b]),
                                      adjacent_introduced=len(near[b].keys() & hits[a]),
                                      ha_ga_fixed=len(ha_ga[a] & hits[b]),
                                      ha_ga_unchanged=len(ha_ga[a] & ha_ga[b]),
                                      ha_ga_introduced=len(ha_ga[b] & hits[a]))
    result = {"scores": scores, "changes": changes}
    if dataset == "golden_real" and "mixed_mean" in dirs and "timed_mean" in dirs:
        # 前回「は／が」だけを誤った同じ文に絞り、候補落ちと順位の変化を区別する。
        result["timed_ha_ga_cases_ranks"] = {
            k: Counter(ranks[i] for i in ha_ga["timed_mean"]) for k, ranks in gold_ranks.items()}
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="paired")
    ap.add_argument("--previous", help="重点合成で比較元にする前回の実験名")
    ap.add_argument("--timing", action="store_true", help="重点合成の時刻変更前後を比較")
    ap.add_argument("--focused", help="再学習前の重点合成の実験名。減速の変更時に比較する")
    ap.add_argument("--mix-from", help="混合版と比較する、従来と変更後の両方の減速を学習した実験名")
    ap.add_argument("--encoder-only", action="store_true")
    args = ap.parse_args()
    if any(Path(v).name != v or v in ("", "..")
           for v in (args.run, args.previous, args.focused, args.mix_from) if v is not None):
        ap.error("出力名を確認してください")
    run = OUT / args.run
    if args.previous == args.run:
        ap.error("比較元と出力先は分けてください")
    if args.timing and not args.previous:
        ap.error("--timing には --previous で対照学習の比較元を指定してください")
    if args.focused and (not args.timing or args.focused == args.run):
        ap.error("--focused は --timing と一緒に使い、再学習前の実験名を指定してください")
    if args.mix_from and (not args.timing or args.mix_from == args.run):
        ap.error("--mix-from は --timing と一緒に使い、混合前の実験名を指定してください")
    dirs = model_dirs(run, OUT / args.previous if args.previous else None, args.timing,
                      OUT / args.focused if args.focused else None, OUT / args.mix_from if args.mix_from else None)
    torch.set_num_threads(4)
    results = {}
    if args.mix_from:
        results["identical_control"] = verify_control(run, OUT / args.mix_from)
    results.update(encoder=encoder_scores(dirs), forced=forced_choice(dirs))
    if args.previous:
        results["synthetic_check"] = synthetic_check(dirs, args.timing)
    if args.timing:
        results["passages"] = passage_scores(dirs)
    if not args.encoder_only:
        results.update({s: swift_scores(dirs, s) for s in SETS})
    name = "encoder.json" if args.encoder_only else "summary.json"
    (run / name).write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
