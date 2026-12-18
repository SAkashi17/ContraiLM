"""合成したなぞり軌跡（研究計画書の合成データ (a)：最小躍度＋ノイズ）。

生成の手順:
  1. ローマ字列の重複を縮め、各キーの中心にばらつき（σ = target_sigma キー幅）を加えた目標点を作る。
     ジェスチャ全体のずれ（shift_sigma）も1回だけ加える（人ごと・1回ごとの癖）。
  2. 目標点の間を、Fitts の法則の時間（SHARK2 の a = 83 ms, b = 127 ms）で、
     最小躍度（なめらかな加減速）の直線運動で結ぶ。60 Hz でサンプルする。
  3. 時間方向のガウス平滑化で曲がり角を丸め、細かい揺れ（jitter）を加える。

返り値は (n, 3) の配列 [x, y, t]（座標はキー幅単位、t は秒）。

参考: Conway & Sangaline（キー中心のガウス制御点、σ = 0.25√A_key）、
      Quinn & Zhai（最小躍度モデル）、SHARK2（Fitts の法則の係数）。
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from keyboard import collapse

FITTS_A, FITTS_B = 0.083, 0.127     # 秒（SHARK2）
RATE = 60.0                         # Hz

NOISE_PRESETS = {
    # 名前: (target_sigma, shift_sigma, jitter)
    "low": (0.15, 0.05, 0.015),
    "mid": (0.25, 0.10, 0.02),
    "high": (0.35, 0.15, 0.03),
}


def _min_jerk(s: np.ndarray) -> np.ndarray:
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def synth_trajectory(keys: str, pos: dict, rng: np.random.Generator,
                     target_sigma: float = 0.25, shift_sigma: float = 0.10,
                     jitter: float = 0.02, smooth_s: float = 0.035) -> np.ndarray:
    seq = collapse(keys)
    centers = np.stack([pos[c] for c in seq])
    targets = centers + rng.normal(0, shift_sigma, 2) + rng.normal(0, target_sigma, centers.shape)

    if len(targets) == 1:                     # 1キーだけの語：その場で短く触れる
        n = max(3, int(0.12 * RATE))
        xy = targets[0] + rng.normal(0, jitter, (n, 2))
        return np.column_stack([xy, np.arange(n) / RATE])

    pieces, times, t0 = [], [], 0.0
    for a, b in zip(targets[:-1], targets[1:]):
        d = float(np.linalg.norm(b - a))
        dur = FITTS_A + FITTS_B * np.log2(d + 1.0)
        n = max(2, int(np.ceil(dur * RATE)))
        s = _min_jerk(np.linspace(0.0, 1.0, n, endpoint=False))
        pieces.append(a + np.outer(s, b - a))
        times.append(t0 + np.arange(n) / RATE)
        t0 += n / RATE
    pieces.append(targets[-1:])
    times.append(np.array([t0]))
    xy = np.vstack(pieces)
    t = np.concatenate(times)

    if smooth_s > 0:                          # 曲がり角を丸める（両端は固定に近い mode="nearest"）
        xy = gaussian_filter1d(xy, sigma=smooth_s * RATE, axis=0, mode="nearest")
    xy = xy + rng.normal(0, jitter, xy.shape)
    return np.column_stack([xy, t])


def synth_with_preset(keys: str, pos: dict, rng: np.random.Generator, preset: str = "mid") -> np.ndarray:
    ts, ss, jt = NOISE_PRESETS[preset]
    return synth_trajectory(keys, pos, rng, target_sigma=ts, shift_sigma=ss, jitter=jt)
