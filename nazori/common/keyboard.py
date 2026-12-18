"""スマホの QWERTY キーボード上の「理想軌跡」（キーの中心を結ぶ折れ線）を扱う。

座標の単位はキー幅（横のキー間隔 = 1）。
既定の配置はスマホのキーボード（iOS / Gboard）に近い段のずれ:
  1段目 q..p : x = 0..9
  2段目 a..l : x = 0.5..8.5、"-"（長音）を L の右 x = 9.5 に置く
  3段目 z..m : x = 1.5..7.5
縦のキー間隔 row_pitch は既定 1.0（感度分析で変える）。
"""

from __future__ import annotations

import numpy as np

ROWS = ["qwertyuiop", "asdfghjkl-", "zxcvbnm"]
PHONE_OFFSETS = (0.0, 0.5, 1.5)      # スマホのキーボードに近い段のずれ
PHYSICAL_OFFSETS = (0.0, 0.25, 0.75)  # 物理キーボードに近い段のずれ（感度分析用）


def key_positions(offsets=PHONE_OFFSETS, row_pitch: float = 1.0) -> dict[str, np.ndarray]:
    pos = {}
    for r, (row, off) in enumerate(zip(ROWS, offsets)):
        for c, ch in enumerate(row):
            pos[ch] = np.array([c + off, r * row_pitch], dtype=float)
    return pos


def collapse(keys: str) -> str:
    """同じキーが続く部分を1つに縮める（なぞりの軌跡では区別できないため）。"""
    out = []
    for ch in keys:
        if not out or out[-1] != ch:
            out.append(ch)
    return "".join(out)


def polyline(keys: str, pos: dict[str, np.ndarray]) -> np.ndarray:
    """キー列（縮約済み）を、キー中心の折れ線（n×2）にする。"""
    return np.stack([pos[ch] for ch in keys]) if keys else np.zeros((0, 2))


def simplify(points: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """前後の点を結ぶ線分の上にある中間点を取り除く（軌跡の形が変わらない点）。

    例: or と our は、u が o と r の間の直線上にあるので同じ折れ線になる。

    注意: a→b→a のように行って引き返す軌跡（the と there の e→r→e）は、
    a と c が同じ点になるので「線分の上」には当たらない。b を残す（別の軌跡として扱う）。
    """
    pts = [p for p in points]
    changed = True
    while changed:
        changed = False
        # 連続する同じ点をまとめる
        dedup = [pts[0]] if pts else []
        for p in pts[1:]:
            if np.linalg.norm(p - dedup[-1]) > eps:
                dedup.append(p)
        if len(dedup) != len(pts):
            pts, changed = dedup, True
        for i in range(1, len(pts) - 1):
            a, b, c = pts[i - 1], pts[i], pts[i + 1]
            ab, ac = b - a, c - a
            l2 = float(np.dot(ac, ac))
            if l2 < eps:                     # a と c が同じ点（行って引き返す軌跡）
                continue
            cross = ab[0] * ac[1] - ab[1] * ac[0]
            if abs(cross) < eps:
                t = float(np.dot(ab, ac)) / l2
                if 0.0 <= t <= 1.0:          # b が線分 a-c の上にある
                    del pts[i]
                    changed = True
                    break
    return np.stack(pts) if pts else points


def signature(points: np.ndarray) -> tuple:
    """同一軌跡の判定に使う、丸めた座標の列。"""
    return tuple(np.round(points, 4).ravel().tolist())


def resample(points: np.ndarray, k: int = 50) -> np.ndarray:
    """折れ線を、弧長で等間隔な k 点に取り直す。1点だけの語は同じ点を k 回繰り返す。"""
    if len(points) == 1:
        return np.repeat(points, k, axis=0)
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    if total == 0:
        return np.repeat(points[:1], k, axis=0)
    targets = np.linspace(0.0, total, k)
    x = np.interp(targets, cum, points[:, 0])
    y = np.interp(targets, cum, points[:, 1])
    return np.stack([x, y], axis=1)


def path_length(points: np.ndarray) -> float:
    if len(points) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
