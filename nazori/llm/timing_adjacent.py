"""重点合成の折れ線を固定し、通過する h/g の減速だけを a の方向に移す。"""
import numpy as np
from scipy.special import ndtr

from encoder import POS
from synth2 import runs


def passage(keys, j):
    """対象の前後での進行方向の変化が 45 度以内。a は h/g と同じ段の左側。"""
    if not 0 < j < len(keys)-1 or keys[j:j+2] not in ("ha", "ga") or keys[j-1] == keys[j]:
        return False
    dx, dy = POS[keys[j-1]] - POS[keys[j]]
    return dx > 0 and abs(dy) <= dx


class TimingMix:
    """同じ文脈の h/g を一緒に抽選し、対象のキーの組ごとに従来と変更後を半分ずつ使う。"""
    def __init__(self, seed):
        self.rng = np.random.default_rng([seed, 194, 3])
        self.pending = {}

    def use_new(self, spellings, j):
        eligible = tuple(word[j] for word in spellings if passage(word, j))
        if not eligible:
            return False
        # 各組の 1 回目は無作為、2 回目はもう一方。バッチをまたいで数える。
        if eligible in self.pending:
            return self.pending.pop(eligible)
        choice = bool(self.rng.integers(2))
        self.pending[eligible] = not choice
        return choice


def retime(path, keys, j, times, rng):
    """元の全頂点を残して線分上に時刻の補間点を足す。times は runs 後の通過時刻。"""
    if not passage(keys, j):
        return path
    k = len(runs(keys[:j])[0])
    xy, t = path[:, :2], path[:, 2]
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    prev, via, nxt = np.interp(times[k-1:k+2], t, s)
    lo, hi = max(prev+.5, via-1.25), min(nxt-.5, via+1.25)
    if hi-lo < .5 or np.any(np.diff(s) <= 0):
        return path

    # 旧版の狙いは隣側にずれている。新しい基準は正解キーの中心から a 側への距離。
    x = POS[keys[j]][0] - np.clip(rng.normal(.27, .36), -.5, .9)
    target = np.clip(rng.lognormal(np.log(.082), .4), .04, .16)
    grid = np.arange(lo, hi, .025)
    peak = grid[np.abs(np.interp(grid, s, xy[:, 0]) - x).argmin()]

    # 60 Hz のサンプル間隔が 0.25 幅より広い所でも、線分上で減速位置を指定できる。
    a, b = max(prev+.2, min(peak, via)-1.), min(nxt-.2, max(peak, via)+1.)
    extra = peak + .025 * np.arange(-np.floor((peak-a)/.025), np.floor((b-peak)/.025)+1)
    ix = np.searchsorted(s, extra)
    keep = np.minimum(extra-s[ix-1], s[ix]-extra) > 1e-8
    u = np.sort(np.r_[s, extra[keep]])
    points = np.column_stack([np.interp(u, s, col) for col in xy.T])
    mid = (u[1:] + u[:-1]) / 2
    ds = np.diff(u)
    # もとの減速を近傍だけ平常の速度に戻し、両端で元の時間配分につなぐ。
    typical = np.median(np.diff(np.interp(np.arange(0., s[-1], .25), s, t))) / .25
    local = np.clip(np.minimum(mid-a, b-mid) / .3, 0., 1.)
    dt = (1-local) * np.diff(np.interp(u, s, t)) + local * typical * ds
    # 正規分布の積分で遅れを配る。目標は 0.25 幅の合計所要時間。
    window = np.abs(mid-peak) < .125
    density = np.diff(ndtr((u-peak) / .11)) * local
    dt += density * max(0., target-dt[window].sum()) / density[window].sum()
    return np.column_stack([points, t[0] + np.r_[0., dt.cumsum()]])
