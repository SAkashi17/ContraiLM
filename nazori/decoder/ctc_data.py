"""CTC の推定モデル用の特徴量と、学習データ（合成軌跡）の生成。

特徴量（なぞった道のり 0.25 キーごとに1フレーム、31 次元。モデルの中でさらに 1/2 に間引く）:
  - 位置 x, y（キーボード中央を原点にした正規化座標）
  - 向き dx, dy（1フレームあたりの移動量 ÷ 0.25。ほぼ単位ベクトル）
  - 27 個のキー（a〜z と長音 "-"）への近さ exp(-d²/(2·0.4²))
  道のりで等間隔に取り直すので、なぞる速さによらず同じ特徴量になる
  （最初は時間で等間隔にしていたが、Web アプリで速くなぞると推定が崩れたため変更した）。

出力の記号: 0 = CTC の空白、1〜27 = "abcdefghijklmnopqrstuvwxyz-"
学習の目標:
  - "collapsed"（提案手法）: 重複を縮めたキー列。重複は辞書側で展開する
  - "raw"（補正なしの比較用）: 綴りそのまま（重複文字を含む）
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from keyboard import collapse, key_positions  # noqa: E402
from synth import synth_trajectory  # noqa: E402

SYMBOLS = "abcdefghijklmnopqrstuvwxyz-"
SYM2ID = {c: i + 1 for i, c in enumerate(SYMBOLS)}
N_CLASSES = len(SYMBOLS) + 1
SPACING = 0.25                # キー幅単位
_POS = key_positions()
KEY_XY = np.stack([_POS[c] for c in SYMBOLS]).astype(np.float32)     # (27, 2)
FEAT_DIM = 2 + 2 + len(SYMBOLS)


def encode(keys: str, target: str = "collapsed") -> list[int]:
    s = collapse(keys) if target == "collapsed" else keys
    return [SYM2ID[c] for c in s]


def featurize(traj: np.ndarray) -> np.ndarray:
    """traj: (n, 3) [x, y, t] → (T, 31)。道のり SPACING ごとに取り直してから特徴量を作る（時刻は使わない）。"""
    xy = np.asarray(traj[:, :2], dtype=float)
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-6])          # 動いていない点を除く
    xy, seg = xy[keep], seg[seg > 1e-6]
    total = float(seg.sum())
    if len(xy) >= 2 and total > 0:
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        n = max(3, int(total / SPACING) + 1)
        grid = np.linspace(0.0, total, n)
        xy = np.stack([np.interp(grid, cum, xy[:, 0]), np.interp(grid, cum, xy[:, 1])], axis=1)
    if len(xy) < 3:
        xy = np.repeat(xy[:1], 3, axis=0)
    xy = xy.astype(np.float32)
    pos = np.stack([(xy[:, 0] - 4.75) / 5.0, (xy[:, 1] - 1.0) / 1.5], axis=1)
    vel = np.diff(xy, axis=0, prepend=xy[:1]) / SPACING
    d2 = ((xy[:, None, :] - KEY_XY[None, :, :]) ** 2).sum(-1)
    near = np.exp(-d2 / (2 * 0.4 ** 2))
    return np.concatenate([pos, vel, near], axis=1).astype(np.float32)


class SynthGestures(IterableDataset):
    """語彙から語を選び、合成軌跡を毎回作り直して返す（無限に続く）。

    語の選び方: 半分は頻度どおり、半分は均等（珍しい語も学習するため）。
    綴り: 日本語はヘボン式・訓令式を半々。ばらつき: 連続値で幅広く（σ 0.10〜0.40 キー幅）。
    """

    def __init__(self, entries, target: str = "collapsed", seed: int = 0):
        self.entries = entries
        self.target = target
        self.seed = seed
        f = np.array([e.freq for e in entries], dtype=float)
        self.p = f / f.sum()

    def __iter__(self):
        wi = get_worker_info()
        rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0) + 12345)
        n = len(self.entries)
        while True:
            i = rng.choice(n, p=self.p) if rng.random() < 0.5 else rng.integers(n)
            e = self.entries[i]
            kinds = list(e.spellings.keys())
            keys = e.spellings[kinds[rng.integers(len(kinds))]]
            traj = synth_trajectory(keys, _POS, rng,
                                    target_sigma=rng.uniform(0.10, 0.40),
                                    shift_sigma=rng.uniform(0.0, 0.20),
                                    jitter=rng.uniform(0.01, 0.035))
            yield featurize(traj), encode(keys, self.target)


def collate(batch):
    feats, targets = zip(*batch)
    feats = [torch.as_tensor(f, dtype=torch.float32) for f in feats]   # DataLoader がテンソルに変換する場合もある
    targets = [[int(s) for s in t] for t in targets]
    lens = torch.tensor([len(f) for f in feats])
    x = torch.zeros(len(feats), int(lens.max()), FEAT_DIM)
    for k, f in enumerate(feats):
        x[k, : len(f)] = f
    tl = torch.tensor([len(t) for t in targets])
    y = torch.tensor([s for t in targets for s in t], dtype=torch.long)
    return x, lens, y, tl
