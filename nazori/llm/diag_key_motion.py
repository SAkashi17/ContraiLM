"""同じキー列で、本人・通常合成・重点合成の進入、折り返し、減速を比較する。

python diag_key_motion.py --workers 3
座標と綴りは保存せず、位置ごとの測定量と集計値だけを results/ に置く。
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from encoder import POS
from synth2 import runs
from synth_adjacent import SCHEDULE, render

HERE = Path(__file__).resolve().parent
OUT = HERE / "results/adjacent_geometry"
PAIRS = tuple(dict.fromkeys(SCHEDULE))
SEED = 261219
STEP = .05


def unit(v):
    return v / np.linalg.norm(v)


def angle(a, b):
    return np.degrees(np.arctan2(abs(a[0] * b[1] - a[1] * b[0]), a @ b))


def align_centers(xy, seq):
    """順序を保ち、キー中心までの二乗距離の合計が最小の点を選ぶ。速度・予測は使わない。"""
    gap = round(.30 / STEP)
    if len(xy) < gap * (len(seq) - 1) + 1:
        return None
    cost = cdist([POS[c] for c in seq], xy, "sqeuclidean")
    for j in range(1, len(seq)):
        cost[j, :gap] = np.inf
        cost[j, gap:] += np.minimum.accumulate(cost[j-1, :-gap])
    at = [int(cost[-1].argmin())]
    for row in cost[-2::-1]:
        at.append(int(row[:at[-1] - gap + 1].argmin()))
    return at[::-1]


class Stroke:
    """道のりを 0.05 キー幅刻みにそろえ、速度を元の時刻から求める。"""
    def __init__(self, path, seq, width=.25):
        p, t = path[:, :2], path[:, 2]
        if not np.all(np.isfinite(path)) or np.any(np.diff(t) <= 0):
            raise ValueError("座標と時刻を確認してください")
        s = np.r_[0., np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
        # 完全に静止した間は、その位置を通った時刻を区間の中央とする。
        first = np.r_[0, np.flatnonzero(np.diff(s) > 0) + 1]
        ts = (t[first] + t[np.r_[first[1:] - 1, len(t) - 1]]) / 2
        grid = np.arange(0., s[-1], STEP)
        self.xy = np.column_stack([np.interp(grid, s[first], col[first]) for col in p.T])
        self.ix = align_centers(self.xy, seq)
        self.seq = seq
        self.s, self.dt = s, np.diff(t)
        # 窓の中央の位置を測り、点数が少ない区間でも同じ長さで速さを比較する。
        self.ms = 1000 * (np.interp(grid + width/2, s[first], ts) - np.interp(grid - width/2, s[first], ts))
        pad = int(np.ceil(width / (2 * STEP)))
        self.median = np.median(self.ms[pad:-pad]) if len(grid) > 2 * pad else np.nan

    def measure(self, k, neighbor, radius=1.25):
        if self.ix is None:
            return None
        prev, at, nxt = self.ix[k-1:k+2]
        if min(at - prev, nxt - at) < 12:
            return None
        p, c, q = [POS[x] for x in self.seq[k-1:k+2]]
        incoming, outgoing = unit(c - p), unit(q - c)
        axis = unit(POS[neighbor] - c)
        turn = angle(incoming, outgoing) >= 110
        # 前後のキーから 0.5 幅以上離れ、最接近点の前後 1.25 幅に入る区間。
        side = round(radius / STEP)
        lo, hi = max(at - side, prev + 10), min(at + side, nxt - 10)
        xy = self.xy
        ref = at
        result = {}
        if turn:
            outward = unit(incoming - outgoing)
            ref = lo + int((xy[lo:hi+1] @ outward).argmax())
            offset = xy[ref] - c
            result.update(turn_out=offset @ outward, turn_distance=np.linalg.norm(offset),
                          turn_neighbor=offset @ axis, turn_far=float(offset @ outward > .5),
                          turn_edge=float(ref in (lo, hi)))
        # 直前 0.25 幅は丸めの影響が大きいので、進入はその手前の弦で測る。
        if ref - prev >= 20:
            chord = xy[ref - 5] - xy[ref - 20]
            if np.linalg.norm(chord) > .25:
                result["entry"] = angle(chord, incoming)
                result["entry20"] = float(result["entry"] > 20)
        peak = lo + int(self.ms[lo:hi+1].argmax())
        # 時刻の長い空白・停留で最大値が平らになる場合は台地の中央を使う。
        left = right = peak
        while left > lo and self.ms[left - 1] >= .98 * self.ms[peak]:
            left -= 1
        while right < hi and self.ms[right + 1] >= .98 * self.ms[peak]:
            right += 1
        slow = (left + right) // 2
        delta = xy[slow] - c
        threshold = 2 * self.median
        result.update(slow_distance=np.linalg.norm(delta), slow_neighbor=delta @ axis,
                      slow_rival=float(delta @ axis > np.linalg.norm(POS[neighbor] - c) / 2),
                      slow_center=float(np.linalg.norm(delta) <= .35),
                      slow_along=(slow - ref) * STEP, slow_ms=self.ms[peak],
                      ratio=self.ms[peak] / self.median, clear=float(self.ms[peak] >= threshold),
                      slow_edge=float(peak in (lo, hi)))
        if self.ms[peak] >= threshold:
            # 峰を含む連続した低速区間の開始をさかのぼる。左端から低速なら開始不明。
            start = peak
            while start > lo and self.ms[start-1] >= threshold:
                start -= 1
            if start > lo:
                result["brake_lead"] = (ref - start) * STEP
                result["brake_distance"] = np.linalg.norm(xy[start] - c)
        i, j = np.searchsorted(self.s, [(lo-3) * STEP, (hi+3) * STEP])
        result["gap_ms"] = self.dt[max(0, i - 1):j].max(initial=0) * 1000
        return result


def sites(keys):
    seq, double = runs(keys)
    starts = [0] + [j for j in range(1, len(keys)) if keys[j] != keys[j-1]]
    for k in range(1, len(seq) - 1):
        p, c, q = seq[k-1:k+2]
        if double[k] or min(np.linalg.norm(POS[c] - POS[x]) for x in (p, q)) < 1.5:
            continue
        for pair in PAIRS:
            if c not in pair or (pair == "hg" and q != "a"):
                continue
            yield starts[k], k, pair, pair.replace(c, "")


def measure_line(job):
    index, block, source, path, keys, unique_spelling, predicted, repeats = job
    seq = runs(keys)[0]
    real = Stroke(path, seq)
    out, skipped = [], Counter()
    for j, k, pair, neighbor in sites(keys):
        obs = real.measure(k, neighbor)
        if obs is None:
            skipped["anchor"] += 1
            continue
        rng = np.random.default_rng([SEED, index, j, PAIRS.index(pair)])
        synthetic = []
        for _ in range(80):
            sample = render(keys, j, neighbor, rng, raw=True)
            if sample is None:
                continue
            a, b, mode = sample[:3]
            normal = Stroke(a, seq).measure(k, neighbor)
            focused = Stroke(b, seq).measure(k, neighbor)
            if normal is None or focused is None:
                continue
            synthetic.append((normal, focused))
            if len(synthetic) == repeats:
                break
        if len(synthetic) != repeats:
            skipped["synth"] += 1
            continue
        label = "error" if predicted.get(j) == neighbor else "hit" if predicted.get(j) == keys[j] else "other"
        out.append(dict(line=index, block=block, site=j, source=source, pair=pair, key=keys[j],
                        mode=mode, unique_spelling=unique_spelling, label=label, real=obs,
                        normal=[v[0] for v in synthetic], focused=[v[1] for v in synthetic]))
    return out, skipped


def jobs(repeats):
    import torch
    from diag_adjacent import pairs
    from diag_doubles import ENC, align
    from eval_stitch import lines, read
    from eval_pilot import spellings
    from finetune_personal import items_of

    torch.set_num_threads(3)
    dev = lines()
    words = items_of("words")
    groups = {"文章": "chunk", "一筆": "whole", "続けて・練習文": "continuous", "続けて・評価文": "continuous"}
    rows = dev + [("word" if i < 217 else "practice", str(i), r["reading"], r["traj"])
                  for i, r in enumerate(words)]
    predictions = read(str(ENC), rows)
    blocks, todo = {}, []
    for i, ((source, sid, reading, path), pred) in enumerate(zip(rows, predictions, strict=True)):
        choices = spellings(reading)
        gold = min(choices, key=lambda g: align(pred, g)[0])
        matched = {j: pred[h] for j, h in pairs(pred, gold) if h is not None}
        block = blocks.setdefault((source, sid), len(blocks))
        todo.append((i, block, groups.get(source, source), path, gold, len(choices) == 1, matched, repeats))
    return todo


def ha_ga_cases(width=.25, radius=1.25):
    """180 文で「は／が」だけ違った箇所。正解が線をまたぐため X の予測で線の境を推定。"""
    import torch
    from diag_adjacent import pairs
    from diag_doubles import ENC, align
    from diag_lm import kata
    from eval_adjacent import ha_ga_only
    from eval_pilot import spellings
    from eval_stitch import read
    from replay_adjacent import WORK
    from train_adjacent import OUT as EXP

    torch.set_num_threads(3)
    gold = json.loads((WORK / "golden_real.json").read_text())
    pred = {r["id"]: r["cands"][0][0] for r in
            json.loads((EXP / "focused/swift/targeted_mean/golden_real.json").read_text())}
    cases = []
    for row in gold:
        val, answer = kata(row["reading"]), pred[row["id"]]
        if not ha_ga_only(val, answer):
            continue
        paths = [np.array(t, float) for t in row["strokes"]]
        parts = read(str(ENC), [(None, None, None, t) for t in paths])
        h = "".join(parts)
        keys = min(spellings(val), key=lambda g: align(h, g)[0])
        alt = set(spellings(answer))
        swap = {"h": "g", "g": "h"}
        indices = [i for i, a in enumerate(keys) if a in swap and keys[i+1:i+2] == "a"
                   and keys[:i] + swap[a] + keys[i+1:] in alt]
        if len(indices) != 1:
            raise ValueError("対象の綴りを決められません")
        j = indices[0]
        mapping = dict(pairs(h, keys))
        ends = np.cumsum(list(map(len, parts)))
        segment = {pos: int(np.searchsorted(ends, t, side="right"))
                   for pos, t in mapping.items() if t is not None}
        if j not in segment or any(segment.get(u) != segment[j] for u in (j-1, j+1)):
            raise ValueError("対象が線の境にあります")
        sid = segment[j]
        positions = [u for u, x in segment.items() if x == sid]
        seq = runs(keys[min(positions):max(positions)+1])[0]
        k = len(runs(keys[min(positions):j])[0])
        c = keys[j]
        measurement = Stroke(paths[sid], seq, width=width).measure(k, swap[c], radius=radius)
        cases.append(dict(key=c, encoder_confusion=h[mapping[j]] == swap[c],
                          short_approach=np.linalg.norm(POS[c] - POS[seq[k-1]]) < 1.5, **measurement))
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()
    todo = jobs(args.repeats)
    skipped, rows = Counter(), []
    OUT.mkdir(parents=True, exist_ok=True)
    print("線", len(todo), "合成の繰り返し", args.repeats, flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (results, counts) in enumerate(pool.map(measure_line, todo, chunksize=3)):
            rows.extend(results)
            skipped.update(counts)
            if (i + 1) % 100 == 0:
                print(i + 1, len(rows), skipped, flush=True)
    print("計測", len(rows), "除外", skipped, flush=True)
    (OUT / "measurements.json").write_text(json.dumps(dict(repeats=args.repeats, skipped=skipped, rows=rows,
                                                           cases=ha_ga_cases()),
                                                       allow_nan=False, default=float))


if __name__ == "__main__":
    main()
