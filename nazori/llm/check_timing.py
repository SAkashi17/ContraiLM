"""時刻以外の変更がないことと、実測に合わせた減速を確認する。"""
import argparse
from collections import Counter
import json

import numpy as np

from diag_key_motion import OUT, PAIRS, SEED, Stroke
from encoder import Corpus
from feats import featurize
from synth2 import runs
from synth_adjacent import FocusedSamples, pair_pool, render
from timing_adjacent import passage, retime
from train_adjacent import accepted_spellings, fits


def summarize(rows, kinds):
    stats = {}
    for i, kind in enumerate(kinds, 1):
        stats[kind] = dict(n=len(rows), slow_ms=np.median([r[i]["slow_ms"] for r in rows]),
                           ratio=np.median([r[i]["ratio"] for r in rows]),
                           rival=sum(int(r[i]["slow_rival"]) for r in rows),
                           gap50=sum(int(r[i]["gap_ms"] > 50) for r in rows))
        for key, d in (("h", 1), ("g", -1)):
            pos = [d*r[i]["slow_neighbor"] for r in rows if r[0] == key]
            stats[kind][key] = dict(n=len(pos), toward_a=np.percentile(pos, [25, 50, 75]).tolist(),
                                    before_center=int(np.count_nonzero(np.array(pos) < 0)))
    return stats


def check(seed=93172, batches=60, *, mix=False):
    rows, counts = [], Counter()

    def observe(keys, j, original, timed):
        counts["all"] += 1
        if not passage(keys, j):
            np.testing.assert_array_equal(original, timed)
            return
        if original is timed:
            counts["unchanged"] += 1
            if not mix:
                return
        assert np.all(np.diff(timed[:, 2]) > 0)
        # すべての頂点の位置と、時間を無視した読み取り部の全特徴量を照合する。
        def arc(p):
            return np.r_[0., np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1).cumsum()]
        s, u = arc(original), arc(timed)
        np.testing.assert_allclose(u[-1], s[-1], rtol=1e-12)
        for col in (0, 1):
            np.testing.assert_allclose(timed[:, col], np.interp(u, s, original[:, col]), atol=1e-10, rtol=0)
        np.testing.assert_allclose(featurize(original, True), featurize(timed, True), atol=1e-5, rtol=0)
        if original is not timed:
            counts["changed"] += 1
        seq, k = runs(keys)[0], len(runs(keys[:j])[0])
        key = keys[j]
        pair = [Stroke(path, seq).measure(k, "g" if key == "h" else "h") for path in (original, timed)]
        if all(pair):
            rows.append((key, *pair))

    synth = FocusedSamples(pair_pool(Corpus("train")), seed, timing=True, mix=mix, observe=observe)
    for _ in range(batches):
        synth.batch(fits, accepted_spellings)
    stats = {"seed": seed, "batches": batches, "checks": counts, "synthesis": synth.stats}
    return stats | summarize(rows, ("targeted", "mixed" if mix else "timed"))


def matched():
    """開発用の語順で前回の測定を再現し、同じ線の時刻だけ変える。学習には使わない。"""
    import torch
    from diag_doubles import ENC, align
    from eval_pilot import spellings
    from eval_stitch import lines, read

    torch.set_num_threads(3)
    data = lines()
    preds = read(str(ENC), data)
    measurements = json.loads((OUT / "measurements.json").read_text())
    real, synthetic = [], []
    for row in measurements["rows"]:
        i, j = row["line"], row["site"]
        if i >= len(data) or row["pair"] != "hg" or "turn_out" in row["real"]:
            continue
        keys = min(spellings(data[i][2]), key=lambda g: align(preds[i], g)[0])
        assert passage(keys, j) and keys[j] == row["key"]
        seq, k = runs(keys)[0], len(runs(keys[:j])[0])
        other = "hg".replace(keys[j], "")
        real.append((keys[j], row["real"]))
        seed = [SEED, i, j, PAIRS.index("hg")]
        rng, clock = np.random.default_rng(seed), np.random.default_rng(seed+[2])
        n = 0
        for _ in range(80):
            times = []
            pair = render(keys, j, other, rng, raw=True, times=times)
            if pair is None or Stroke(pair[0], seq).measure(k, other) is None:
                continue
            old = Stroke(pair[1], seq).measure(k, other)
            if old is None:
                continue
            assert old == row["focused"][n], "前回の合成と不一致"
            timed = retime(pair[1], keys, j, times, clock)
            new = Stroke(timed, seq).measure(k, other)
            synthetic.append((keys[j], old, new))
            n += 1
            if n == measurements["repeats"]:
                break
        assert n == measurements["repeats"]
    return summarize(real, ("real",)) | summarize(synthetic, ("targeted", "timed"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--matched", action="store_true", help="前回の開発用の綴りで位置を合わせて比較")
    mode.add_argument("--mix", action="store_true", help="従来と変更後を混ぜたときの配分と形を確認")
    mode.add_argument("--mix-training", action="store_true", help="学習の 3 回分すべてで混合を検査")
    args = ap.parse_args()
    if args.mix_training:
        stats = {seed: check(seed, 120, mix=True) for seed in (41, 42, 43)}
    else:
        stats = matched() if args.matched else check(mix=args.mix)
    print(json.dumps(stats, ensure_ascii=False, indent=2, allow_nan=False))
