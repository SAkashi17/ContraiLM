"""比べるための線を、iOS の画面の座標（pt）に直す。線の中身（座標）は、出力先に書くだけで、画面には出さない。

  python lines.py machine <綴り,綴り…> --out x.json          機械の直線（動作の確かめ用）
"""
from __future__ import annotations
import json, sys
import numpy as np

# iOS 27 標準のローマ字キーボード（iPhone 18 Pro Max、横 440 pt）の、キーの中心。keys.json（実測）から作る
PITCH_X, PITCH_Y = 440 * 130 / 1320, 56.0
POS = {ch: (c + o, r) for r, (row, o) in enumerate(zip(["qwertyuiop", "asdfghjkl-", "zxcvbnm"], [0, 0, 1.5])) for c, ch in enumerate(row)}


def to_screen(points, origin) -> list[list[float]]:
    """キーの中心が整数の単位（iPhone の配置）→ 画面の pt。origin は q の中心。"""
    return [[round(origin[0] + PITCH_X * p[0], 3), round(origin[1] + PITCH_Y * p[1], 3), round(float(p[2]), 6)] for p in points]


def machine_line(keys: str, speed: float = 0.09, dwell: float = 0.05) -> np.ndarray:
    """キーの中心を直線で結ぶ。60 Hz、キーごとに dwell 秒止まる。重なる文字では 0.15 秒長く止まる。"""
    t, knots = 0.0, []
    prev = None
    for ch in keys:
        p = np.array(POS[ch], float)
        if prev is None: knots.append((*p, t))
        elif np.allclose(p, prev): t += 0.15; knots.append((*p, t)); continue
        else: t += max(0.06, speed * np.hypot(p[0] - prev[0], (p[1] - prev[1]) * 1.3)); knots.append((*p, t))
        t += dwell; knots.append((*p, t)); prev = p
    k = np.array(knots); g = np.arange(0, k[-1, 2] + 1e-9, 1 / 60)
    return np.column_stack([np.interp(g, k[:, 2], k[:, 0]), np.interp(g, k[:, 2], k[:, 1]), g])


if __name__ == "__main__":
    out = sys.argv[sys.argv.index("--out") + 1]
    origin = (25.0, 682.6)
    items = [{"id": w, "strokes": [to_screen(machine_line(w), origin)]} for w in sys.argv[2].split(",")]
    json.dump(items, open(out, "w"))
