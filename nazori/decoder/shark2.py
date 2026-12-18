"""SHARK2（Kristensson & Zhai, UIST 2004）型の、学習不要のなぞり推定器。

手順（先行研究まとめ・調査メモ 01 の Q1 に基づく）:
  1. 枝刈り : 入力の始点・終点が、見本（テンプレート）の始点・終点から prune_radius キー以内のものだけ残す
              （論文は正規化後の座標で比較。ここではキーボード上の絶対座標で比較する）
  2. 形状   : 入力と見本を N 点に取り直し、外接矩形の長辺を 1 にそろえ、重心を原点に移して
              対応点の平均距離 x_s を求める（proportional shape matching）
  3. 位置   : 入力の全点が見本の折れ線から半キー幅（トンネル）以内なら x_l = 0。
              外れる点があれば、両端を重くした重み α で対応点距離の重み付き和をとる
  4. 統合   : log p = -x_s²/(2σ_s²) - x_l²/(2σ_l²)。x > prune_sigma·σ の候補は捨てる
              （全部捨てられたときは捨てない）。これに λ·log P(語)（単語の頻度）を足して並べ替える
省略したもの: 速度による位置チャネルの重み調整（Fitts の法則）、bigram（単語単位の入力なので unigram のみ）。

効率のため、距離の計算（raw_distances）と、σ・λ での採点（score）を分けている。
σ・λ は評価とは別の合成データ（開発用）で調整する。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from keyboard import collapse, polyline, resample  # noqa: E402

N_POINTS = 50
TUNNEL = 0.5


def _alpha(n: int) -> np.ndarray:
    """両端で大きく、中央で小さい線形の重み（和が1）。"""
    mid = (n - 1) / 2
    a = 1.0 + np.abs(np.arange(n) - mid) / max(mid, 1e-9)
    return a / a.sum()


ALPHA = _alpha(N_POINTS)


def _shape_normalize(p: np.ndarray) -> np.ndarray:
    """(…, N, 2) の点列を、外接矩形の長辺 1・重心原点にそろえる。"""
    c = p.mean(axis=-2, keepdims=True)
    span = (p.max(axis=-2) - p.min(axis=-2)).max(axis=-1)
    span = np.where(span < 1e-6, 1.0, span)
    return (p - c) / span[..., None, None]


@dataclass
class Raw:
    """1回の入力に対する、枝刈り後の候補ごとの距離。"""
    tmpl: np.ndarray      # 候補の見本の番号
    xs: np.ndarray        # 形状チャネルの距離
    xl: np.ndarray        # 位置チャネルの距離


class Shark2:
    def __init__(self, entries, pos: dict, spelling_keys=("hepburn", "kunrei"), prune_radius: float = 1.5):
        """entries: lexicon.Entry のリスト。spelling_keys: 見本に使う綴りの種類。"""
        self.entries = entries
        self.pos = pos
        self.prune_radius = prune_radius
        loc, owner, kind, seen = [], [], [], set()
        for i, e in enumerate(entries):
            for k in spelling_keys:
                if k not in e.spellings:
                    continue
                keys = collapse(e.spellings[k])
                if (i, keys) in seen:        # 綴りが同じなら1つにまとめる
                    continue
                seen.add((i, keys))
                loc.append(resample(polyline(keys, pos), N_POINTS))
                owner.append(i)
                kind.append(k)
        self.loc = np.stack(loc).astype(np.float32)               # (T, N, 2)
        self.shape = _shape_normalize(self.loc).astype(np.float32)
        self.owner = np.array(owner)
        self.kind = np.array(kind)
        self.start = self.loc[:, 0, :]
        self.end = self.loc[:, -1, :]
        freq = np.array([e.freq for e in entries], dtype=float)
        self.log_prior = np.log(freq / freq.sum())

    # ------------------------------------------------------------ 距離の計算
    def raw_distances(self, traj: np.ndarray, template_mask: np.ndarray | None = None) -> Raw:
        u = resample(traj[:, :2], N_POINTS).astype(np.float32)
        ok = (np.linalg.norm(self.start - u[0], axis=1) <= self.prune_radius) & \
             (np.linalg.norm(self.end - u[-1], axis=1) <= self.prune_radius)
        if template_mask is not None:
            ok &= template_mask
        idx = np.nonzero(ok)[0]
        if len(idx) == 0:                               # 枝刈りで全部消えたら全候補で探す
            idx = np.nonzero(template_mask)[0] if template_mask is not None else np.arange(len(self.loc))
        us = _shape_normalize(u)
        xs = np.linalg.norm(self.shape[idx] - us, axis=2).mean(axis=1)

        T = self.loc[idx]                                # (c, N, 2)
        # トンネル判定：入力の各点から見本の最も近い点までの距離
        d = np.linalg.norm(T[:, None, :, :] - u[None, :, None, :], axis=3)   # (c, N_in, N_t)
        inside = d.min(axis=2).max(axis=1) <= TUNNEL
        pointwise = np.linalg.norm(T - u, axis=2)        # (c, N)
        xl = np.where(inside, 0.0, (pointwise * ALPHA).sum(axis=1))
        return Raw(idx, xs, xl)

    # ------------------------------------------------------------ 採点
    def score(self, raw: Raw, sigma_s: float, sigma_l: float, lm_weight: float,
              prune_sigma: float = 2.0, topk: int = 5,
              allowed: np.ndarray | None = None) -> list[tuple[int, float]]:
        """allowed: 見本ごとの使用可否（綴りの種類を絞る比較に使う）。"""
        base = np.ones(len(raw.tmpl), dtype=bool) if allowed is None else allowed[raw.tmpl]
        lp = -(raw.xs ** 2) / (2 * sigma_s ** 2) - (raw.xl ** 2) / (2 * sigma_l ** 2)
        keep = base & (raw.xs <= prune_sigma * sigma_s) & (raw.xl <= prune_sigma * sigma_l)
        if not keep.any():
            keep = base
        if not keep.any():
            return []
        owners = self.owner[raw.tmpl[keep]]
        # 同じ語の複数の綴りは、最も良いものを採用
        best = np.full(len(self.entries), -np.inf)
        np.maximum.at(best, owners, lp[keep])
        cand = np.nonzero(best > -np.inf)[0]
        total = best[cand] + lm_weight * self.log_prior[cand]
        k = min(topk, len(cand))
        part = np.argpartition(-total, k - 1)[:k]
        order = part[np.argsort(-total[part])]
        return [(int(cand[j]), float(total[j])) for j in order]

    def decode(self, traj: np.ndarray, sigma_s: float, sigma_l: float, lm_weight: float,
               template_mask: np.ndarray | None = None, topk: int = 5) -> list[tuple[str, float]]:
        raw = self.raw_distances(traj, template_mask)
        return [(self.entries[i].reading, s) for i, s in self.score(raw, sigma_s, sigma_l, lm_weight, topk=topk)]
