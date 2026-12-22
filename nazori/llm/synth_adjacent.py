"""同じ文脈で隣接キーだけが違う 2 通りを、通常の線と紛らわしい線で合成する。"""
from collections import Counter

import numpy as np

from encoder import POS
from feats import featurize
from synth2 import random_style, runs, synth_stroke
from timing_adjacent import TimingMix, passage, retime

# 1 バッチで 6 組 12 本。どの組も左右（上下）の両方向を同数にする。
SCHEDULE = ("hg", "hg", "io", "ui", "nm", "mk")


def pair_pool(corpus):
    """訓練語・文節で両方とも出現する綴りに限定。対象と前後のキーを分ける。"""
    words = {c[style]: c["reading"]
             for rows in (corpus.sents, corpus.words) for s in rows for c in s["chunks"]
             for style in ("hepburn", "kunrei") if 4 <= len(c[style]) <= 14}
    pool = {pair: [] for pair in SCHEDULE}
    for keys, reading in words.items():
        for a, b in pool:
            for j in range(1, len(keys) - 1):
                if keys[j] != a or keys[j - 1] in (a, b) or keys[j + 1] in (a, b):
                    continue
                if a == "h" and keys[j + 1] != "a":
                    continue
                other = keys[:j] + b + keys[j + 1:]
                if other in words and words[other] != reading:
                    pool[a + b].append((j, keys, reading, other, words[other]))
    return pool


def aim_for(seq, k, neighbor, rng):
    """進入・退出の向きで、隣を通る、行き過ぎて戻る、境界寄りの 3 ケースを分ける。"""
    center = POS[seq[k]]
    axis = POS[neighbor] - center
    unit = axis / np.linalg.norm(axis)
    rays = [POS[seq[i]] - center for i in (k - 1, k + 1)]
    before, after = [float(np.dot(v, unit) / np.linalg.norm(v)) for v in rays]
    if max(before, after) > .86:
        mode, shift = "pass", rng.uniform(.10, .35)
    elif before < -.70 and after < -.20:
        mode, shift = "overshoot", rng.uniform(.68, .84)
    else:
        mode, shift = "boundary", rng.uniform(.32, .49)
    side = np.array([-unit[1], unit[0]]) * rng.uniform(-.12, .12)
    return mode, center + shift * axis + side


def draw(keys, k, neighbor, seed, style, aim=None, *, raw=False, times=None):
    """同じ乱数から描き、前後のキーの間だけで実際に通った位置を測る。"""
    if times is None:
        times = []
    path = synth_stroke(keys, POS, np.random.default_rng(seed), key_times=times, aim=aim, **style)
    t = path[:, 2]
    local = path[(times[k - 1] <= t) & (t <= times[k + 1]), :2]
    seq, _ = runs(keys)
    p, q = POS[seq[k]], POS[neighbor]
    nearest = path[np.abs(t - times[k]).argmin(), :2]
    fraction = float(np.dot(nearest - p, q - p) / np.dot(q - p, q - p))
    both = all(np.linalg.norm(local - x, axis=1).min(initial=np.inf) < .5 for x in (p, q))
    return (path if raw else featurize(path)), both, fraction


def render(keys, j, neighbor, rng, *, raw=False, times=None):
    """診断時の raw=True では特徴量への変換前の時刻つきの線を返す。"""
    # 促音などの同一キーの連続をまとめた後の位置。対象自体は前後と異なる。
    seq, _ = runs(keys)
    k = len(runs(keys[:j])[0])
    style, seed = random_style(rng), rng.integers(2**32)
    mode, point = aim_for(seq, k, neighbor, rng)
    targeted, both, fraction = draw(keys, k, neighbor, seed, style, aim=(k, point), raw=raw, times=times)
    # 平滑化し、60 Hz に取り直した後にも意図した形が残ったものだけを使う。
    if mode != "boundary" and not both:
        return None
    if mode == "overshoot" and fraction <= .5:
        return None
    if mode == "boundary" and not .20 <= fraction <= .5:
        return None
    if mode == "pass" and not -.1 <= fraction < .5:
        return None
    normal, both_normal, _ = draw(keys, k, neighbor, seed, style, raw=raw)
    return normal, targeted, mode, both_normal, both


class FocusedSamples:
    def __init__(self, pool, seed, *, timing=False, mix=False, observe=None):
        self.pool = pool
        self.rng = np.random.default_rng([seed, 194])
        self.clock = np.random.default_rng([seed, 194, 2]) if timing or mix else None
        self.mix = TimingMix(seed) if mix else None
        self.observe = observe
        self.stats = Counter()

    def batch(self, fits, accepted_spellings):
        """合成用の乱数は独立させ、元の単語、本人の線、英語の線の抽選を変えない。"""
        examples = []
        for pair in SCHEDULE:
            choices = self.pool[pair]
            for _ in range(100):
                j, left, lr, right, rr = choices[self.rng.integers(len(choices))]
                rows = []
                for keys, reading, other in ((left, lr, right), (right, rr, left)):
                    allowed = accepted_spellings(reading)
                    if keys not in allowed or other in allowed:
                        break
                    times = []
                    sample = render(keys, j, other[j], self.rng, raw=True, times=times)
                    if sample is None:
                        break
                    plain, path, mode, before, after = sample
                    normal, targeted = featurize(plain), featurize(path)
                    if any(len(f) > 512 or not fits(keys, (len(f) + 1) // 2)
                           or not fits(other, (len(f) + 1) // 2) for f in (normal, targeted)):
                        break
                    rows.append((keys, allowed, normal, targeted, mode, before, after, path, times, other))
                if len(rows) == 2:
                    use_new = self.mix is not None and self.mix.use_new((left, right), j)
                    for keys, allowed, normal, targeted, mode, before, after, path, times, other in rows:
                        row = (keys, allowed, normal, targeted)
                        # 2 本とも元の条件で採択した後に時刻を変更。抽選をやり直さない。
                        if self.clock is not None:
                            changed = retime(path, keys, j, times, self.clock)
                            timed = targeted if changed is path else featurize(changed)
                            steps = (len(timed) + 1) // 2
                            if len(timed) > 512 or not fits(keys, steps) or not fits(other, steps):
                                changed, timed = path, targeted
                            if passage(keys, j):
                                self.stats["eligible"] += 1
                                self.stats["retimed_" + keys[j]] += int(changed is not path)
                            row += (timed,)
                            selected = changed
                            if self.mix is not None:
                                # 従来を使う回も変更後の線を作り、後続の時刻の乱数をずらさない。
                                selected = changed if use_new else path
                                row += (timed if use_new else targeted,)
                                if passage(keys, j):
                                    kind = "mix_old_" if selected is path else "mix_new_"
                                    self.stats[kind + keys[j]] += 1
                            if self.observe is not None:
                                self.observe(keys, j, path, selected)
                        examples.append(row)
                        self.stats.update([mode, keys[j] + "→" + (pair[1] if keys[j] == pair[0] else pair[0])])
                        self.stats["both_normal"] += int(before)
                        self.stats["both_targeted"] += int(after)
                    break
            else:
                raise RuntimeError(f"{pair} の合成に失敗しました")
        return examples
