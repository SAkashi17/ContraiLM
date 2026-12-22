"""2 つのデータの読み方の例。線を、キーの上に描いた絵 preview.png を作る。  python load_example.py    （numpy と matplotlib）"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROWS = (("qwertyuiop", 0.0), ("asdfghjkl", 0.5), ("zxcvbnm", 1.5))          # qwerty-v1 の、段ごとの文字と横のずれ（キー幅）


def load_real(layout: str | None = None) -> list[dict]:
    """本物のなぞり。使える線（受理され、なぞったもの）だけ。points は (n, 3) の配列 [x, y, t]。"""
    rows = [json.loads(line) for line in (HERE / "japanese-swipe-p01/strokes.jsonl").open(encoding="utf-8")]
    rows = [r for r in rows if r["status"] == "accepted" and not r["tap"] and (layout is None or r["layout"] == layout)]
    return [{**r, "points": np.array(r["points"], dtype=float)} for r in rows]


def load_stitched() -> list[dict]:
    """継ぎ合わせのなぞり。1 件が 1 文で、strokes が線のリスト、romaji がそれぞれの線の綴り。"""
    z = dict(np.load(HERE / "japanese-swipe-stitched/strokes.npz"))          # 先に全部読む（そのまま z["t"] と書くと、毎回展開されて遅い）
    points = np.stack([z["x"] / 1000, z["y"] / 1000, z["t"] / 10000], axis=1)
    out = []
    for line in (HERE / "japanese-swipe-stitched/sentences.jsonl").open(encoding="utf-8"):
        s = json.loads(line)
        ends = z["offsets"][s["first_stroke"]:s["first_stroke"] + s["n_strokes"] + 1]
        out.append({**s, "strokes": [points[a:b] for a, b in zip(ends, ends[1:])]})
    return out


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    real, stitched = load_real("qwerty-v1"), load_stitched()
    print(f"本物 {len(real)} 本（qwerty-v1 の配置）、継ぎ合わせ {len(stitched)} 文・{sum(s['n_strokes'] for s in stitched)} 本")
    pick = next(r for r in real if r["set"] == "onestroke_first" and r["phase"] == "trial")
    fake = next(s for s in stitched if s["n_strokes"] == 1 and 14 <= len(s["romaji"][0]) <= 20)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    for ax, p, title in ((axes[0], pick["points"], "Real stroke (P01)"), (axes[1], fake["strokes"][0], f"Stitched stroke: {fake['romaji'][0]}")):
        for y, (row, shift) in enumerate(ROWS):
            for i, c in enumerate(row):
                ax.add_patch(plt.Rectangle((i + shift - 0.46, y - 0.46), 0.92, 0.92, facecolor="#f1f1ef", edgecolor="#d5d5d1", linewidth=0.8))
                ax.text(i + shift, y, c, ha="center", va="center", color="#8a8a85", fontsize=10)
        ax.plot(p[:, 0], p[:, 1], color="#1f7a6d", linewidth=2, alpha=0.85)
        ax.plot(*p[0, :2], "o", color="#1f7a6d", markersize=8)
        ax.plot(*p[-1, :2], "s", color="#d9622b", markersize=7)
        ax.set(title=title, xlim=(-1.1, 10.1), ylim=(2.7, -0.8), aspect=1.35)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(HERE / "preview.png", dpi=110)
    print("左の線の文：", pick["surface"], pick["reading"], " 右の線の文：", fake["surface"], fake["reading"])


if __name__ == "__main__":
    main()
