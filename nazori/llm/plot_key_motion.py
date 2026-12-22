"""位置や入力文を含まない集計値から図を作る。summarize_key_motion.py の後で実行。"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


def main():
    here = Path(__file__).resolve().parent
    stats = json.loads((here / "results/adjacent_geometry/summary.json").read_text())
    output = here.parents[1] / "reports/なぞり入力_キー周辺の動き.png"
    jp = font_manager.FontProperties(family=["Hiragino Sans", "Noto Sans CJK JP", "Yu Gothic"])
    plt.rcParams.update({"font.family": font_manager.FontProperties(
        fname=font_manager.findfont(jp)).get_name(), "axes.unicode_minus": False})
    ink, faint = "#172f45", "#49647a"
    fig = plt.figure(figsize=(13.4, 8.1), facecolor="#f7f9fb")
    fig.text(.048, .921, "隣接キー付近での指の動き", fontsize=23, fontweight="bold", color=ink)
    fig.text(.05, .87, "本人の文入力と、同じ綴りから合成した線の比較　　● 中央値　━ 中央 50% の範囲",
             fontsize=12.5, color=faint)
    panels = [
        ("dev", "entry", "進入方向のずれ", "前のキーから中心を結ぶ方向との差（度）", (-.7, 17), [0, 5, 10, 15], ".1f"),
        ("dev", "turn_out", "折り返す位置", "キー中心より手前が負、外側が正（キー幅）", (-.55, .62), [-.4, -.2, 0, .2, .4, .6], "+.2f"),
        ("hg_straight", "slow_ms", "「は／が」を通過するときの減速", "最も遅い 0.25 キー幅を通る時間（ミリ秒）", (-4, 122), [0, 30, 60, 90, 120], ".1f"),
        ("g_straight", "slow_left", "「が」を通過するときの最遅点", "g の左（a 側）が正、右（h 側）が負（キー幅）", (-.65, .85), [-.6, -.3, 0, .3, .6], "+.2f"),
    ]
    colors = ["#006b68", "#607792", "#c34d19"]
    for i, (subset, field, title, note, bounds, ticks, fmt) in enumerate(panels):
        x = .05 + .482 * (i % 2)
        y = .555 - .39 * (i // 2)
        fig.text(x, y+.224, title, color=ink, fontsize=15, fontweight="bold")
        fig.text(x, y+.18, note, color=faint, fontsize=11)
        ax = fig.add_axes([x + .086, y-.025, .302, .17], facecolor="none")
        ax.set(xlim=bounds, ylim=(-.52, 2.52), yticks=[], xticks=ticks)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, labelcolor=faint, labelsize=10)
        ax.grid(axis="x", color="#d9e2e9")
        ax.axvline(0, color="#a1b1c0", lw=1.2)
        for j, (kind, label) in enumerate(zip(("real", "normal", "focused"), ("本人", "通常合成", "重点合成"))):
            a, b, c = stats[subset][field][kind]["quartiles"]
            v = 2 - j
            ax.text(-.036, v, label, transform=ax.get_yaxis_transform(), va="center", ha="right",
                    fontsize=11, color=colors[j])
            ax.plot([a, c], [v, v], lw=6, color=colors[j], alpha=.55, solid_capstyle="round")
            ax.plot(b, v, "o", color=colors[j], markersize=11, markeredgecolor="white")
            value = "0.00" if fmt == "+.2f" and abs(b) < .005 else format(b, fmt)
            ax.text(1.042, v, value, va="center", color=colors[j], fontsize=12,
                    fontweight="bold", transform=ax.get_yaxis_transform())
        assert np.isfinite(ax.get_xlim()).all()
    fig.text(.05, .043, "本人 1 人の開発用記録。進入は 1,244 件、折り返しは 877 件、通過する「は／が」は 72 件、うち「が」は 31 件。合成は各条件で 5 回。", fontsize=10, color=faint)
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
