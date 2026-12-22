"""なぞり→文モデルの特徴量（研究計画書 15.2）。

decoder/ctc_data.py の特徴量（道のり 0.25 キーごと、位置・向き・27キーへの近さ の 31 次元）に、
「止まり」を足して 32 次元にする。

  - 止まり r：その点から次の点（0.25 キー先）に進むまでにかかった時間を、このストロークの中央値で割り、
    対数にしたもの（-2〜4 に切る）。指が止まっても道のりは増えないので、止まりはこの特徴にしか残らない。
    中央値で割るので、なぞる速さそのものには左右されない。
  - 長く止まった点には、同じ点の複製を最大 MAX_EXTRA 個足す（向きは 0）。CTC が重なる文字
    （t・空白・t）を出せるだけのフレームを確保するため。音声で「時間が経つとフレームが増える」のと同じ。

no_dwell=True にすると、止まりの情報を消した特徴量になる（反実仮想テスト用）。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from keyboard import key_positions  # noqa: E402

SYMBOLS = "abcdefghijklmnopqrstuvwxyz-"
SYM2ID = {c: i + 1 for i, c in enumerate(SYMBOLS)}
N_CLASSES = len(SYMBOLS) + 1
SPACING = 0.25
MAX_EXTRA = int(os.environ.get("NAZORI_MAX_EXTRA", "4"))     # 既定は 4。環境変数は、上限を変えて比べる実験（run_cap.sh）だけで使う
NO_DWELL_ALL = os.environ.get("NAZORI_NO_DWELL") == "1"     # アブレーション（滞在時間なし、2026-12-20）だけで使う。既定は今まで通り
_POS = key_positions()
KEY_XY = np.stack([_POS[c] for c in SYMBOLS]).astype(np.float32)
FEAT_DIM = 2 + 2 + len(SYMBOLS) + 1


def encode_raw(keys: str) -> list[int]:
    """CTC の目標：重複を縮めない綴りそのまま（kitte）。"""
    return [SYM2ID[c] for c in keys]


def featurize(traj: np.ndarray, no_dwell: bool | None = None) -> np.ndarray:
    """traj: (n, 3) [x, y, t]（キー幅単位・秒）→ (T, 32)。no_dwell を省くと、環境変数 NAZORI_NO_DWELL=1 のときだけ止まりの情報を消す。"""
    if no_dwell is None:
        no_dwell = NO_DWELL_ALL
    traj = np.asarray(traj, dtype=float)
    xy, t = traj[:, :2], traj[:, 2] - traj[0, 2]
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])

    # 道のりが増えた点だけを残す（同じ道のりの間に経った時間は、次に動いた点の時刻に含まれる）
    keep = [0]
    for i in range(1, len(cum)):
        if cum[i] - cum[keep[-1]] > 1e-6:
            keep.append(i)
    keep = np.asarray(keep)

    if total > 0 and len(keep) >= 2:
        n = max(3, int(total / SPACING) + 1)
        grid = np.linspace(0.0, total, n)
        gx = np.interp(grid, cum[keep], xy[keep, 0])
        gy = np.interp(grid, cum[keep], xy[keep, 1])
        gt = np.interp(grid, cum[keep], t[keep])
        stay = np.diff(gt, append=t[-1])                       # 次の点に進むまでの時間（最後は終点での滞在）
        stay[-1] = max(stay[-1], 0.0)
    else:                                                       # ほとんど動かない（1キーだけ）
        gx = np.full(3, xy[:, 0].mean()); gy = np.full(3, xy[:, 1].mean())
        stay = np.full(3, max(t[-1], 1e-3) / 3)
    g = np.stack([gx, gy], axis=1).astype(np.float32)

    pos = np.stack([(g[:, 0] - 4.75) / 5.0, (g[:, 1] - 1.0) / 1.5], axis=1)
    vel = np.diff(g, axis=0, prepend=g[:1]) / SPACING
    d2 = ((g[:, None, :] - KEY_XY[None, :, :]) ** 2).sum(-1)
    near = np.exp(-d2 / (2 * 0.4 ** 2))
    med = float(np.median(stay[stay > 0])) if np.any(stay > 0) else 1.0
    ratio = stay / max(med, 1e-4)
    r = np.clip(np.log(np.maximum(ratio, 1e-3)), -2.0, 4.0)
    if no_dwell:
        r = np.zeros_like(r)
    base = np.concatenate([pos, vel, near, r[:, None]], axis=1).astype(np.float32)
    if no_dwell:
        return base

    rows = []
    for k in range(len(base)):
        rows.append(base[k])
        extra = int(np.clip(np.floor(ratio[k]) - 2, 0, MAX_EXTRA))
        if extra:
            dup = base[k].copy()
            dup[2:4] = 0.0
            rows.extend([dup] * extra)
    return np.stack(rows).astype(np.float32)
