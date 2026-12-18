"""shark2_synth.json から、結果の表（shark2_summary.md）と図（shark2_synth.png）を作る。"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
R = json.loads((RES / "shark2_synth.json").read_text(encoding="utf-8"))
NOISES = ("low", "mid", "high")
NOISE_JA = {"low": "小", "mid": "中", "high": "大"}

SURFACE, TEXT1, TEXT2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
EN_COLOR, JA_COLOR, BASE_COLOR = "#2a78d6", "#eb6834", "#a8a69f"


def figure() -> None:
    plt.rcParams.update({"font.family": "Hiragino Sans", "font.size": 11,
                         "axes.edgecolor": GRID, "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.0), facecolor=SURFACE)
    w = 0.36
    xt = [f"ばらつき{NOISE_JA[n]}" for n in NOISES]

    def panel(ax, series, title):
        for k, (label, color, vals) in enumerate(series):
            xs = [x + (k - 0.5) * w for x in range(len(vals))]
            bs = ax.bar(xs, vals, w, color=color, edgecolor=SURFACE, linewidth=2, label=label, zorder=3)
            r = bs[1]
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.8, f"{vals[1]:.1f}",
                    ha="center", va="bottom", fontsize=10, color=TEXT1)
        ax.set_xticks(range(len(xt))); ax.set_xticklabels(xt)
        ax.set_ylim(0, 100)
        ax.set_title(title, color=TEXT1, fontsize=12, loc="left")
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2,
                  fontsize=10, labelcolor=TEXT1)

    def acc(lang, how, cond="variants_on"):
        return [R[lang]["test"][f"{n}/{how}"][cond]["top1"] * 100 for n in NOISES]

    panel(axes[0], [("英語", EN_COLOR, acc("en", "freq")), ("日本語（ローマ字）", JA_COLOR, acc("ja", "freq"))],
          "(a) 頻度どおりに選んだ語：1位の正解率（%）")
    panel(axes[1], [("英語", EN_COLOR, acc("en", "uniform")), ("日本語（ローマ字）", JA_COLOR, acc("ja", "uniform"))],
          "(b) 語彙から均等に選んだ語：1位の正解率（%）")
    panel(axes[2], [("綴り揺れの統合なし", BASE_COLOR, acc("ja", "uniform", "variants_off")),
                    ("統合あり", JA_COLOR, acc("ja", "uniform", "variants_on"))],
          "(c) 日本語・均等：綴り揺れの統合の効果（%）")
    fig.suptitle("SHARK2 の合成データでの評価（語彙1万語、入力の綴りはヘボン式・訓令式が半々）",
                 x=0.01, ha="left", color=TEXT1, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(RES / "shark2_synth.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def main() -> None:
    figure()
    ja, en = R["ja"], R["en"]
    rows = ["| ばらつき | 語の選び方 | 英語 1位 | 英語 3位以内 | 日本語 1位（統合あり） | 日本語 3位以内（統合あり） | 日本語 1位（統合なし） | 日本語 3位以内（統合なし） |",
            "|---|---|---|---|---|---|---|---|"]
    for n in NOISES:
        for how, hname in (("freq", "頻度どおり"), ("uniform", "均等")):
            e, j = en["test"][f"{n}/{how}"], ja["test"][f"{n}/{how}"]
            rows.append(f"| {NOISE_JA[n]} | {hname} | {pct(e['variants_on']['top1'])} | {pct(e['variants_on']['top3'])} | "
                        f"{pct(j['variants_on']['top1'])} | {pct(j['variants_on']['top3'])} | "
                        f"{pct(j['variants_off']['top1'])} | {pct(j['variants_off']['top3'])} |")
    cats = ["その他", "促音", "撥音(nn)", "長音・母音の連続", "拗音"]
    crow = ["| ばらつき | " + " | ".join(cats) + " |", "|---" * (len(cats) + 1) + "|"]
    for n in NOISES:
        bc = ja["test"][f"{n}/uniform"]["by_category"]
        crow.append(f"| {NOISE_JA[n]} | " + " | ".join(f"{pct(bc[c]['top1'])}（{bc[c]['n']}語）" for c in cats) + " |")
    erow = ["| 言語 | ばらつき | 語の選び方 | 誤り数 | うち重複を縮めると正解と同じキー列 |", "|---|---|---|---|---|"]
    for lang, lname in (("ja", "日本語"), ("en", "英語")):
        for n in NOISES:
            for how, hname in (("freq", "頻度どおり"), ("uniform", "均等")):
                t = R[lang]["test"][f"{n}/{how}"]
                erow.append(f"| {lname} | {NOISE_JA[n]} | {hname} | {t['errors']} | {t['errors_same_collapsed_keys']} |")

    md = f"""# SHARK2 の合成データでの評価

自動生成: `python report_shark2.py`（計算: `python eval_shark2.py`、元データ: `results/shark2_synth.json`）

![SHARK2 の評価](shark2_synth.png)

## 条件
- 語彙：田中コーパスの上位1万語（日本語はかな読み、英語は単語）。日本語の見本は、ヘボン式と訓令式の両方（統合あり）か、ヘボン式だけ（統合なし）。
- 入力：合成した軌跡（最小躍度＋ノイズ）。ばらつき小・中・大は、キー中心のずれ σ = 0.15・0.25・0.35 キー幅。日本語の入力の綴りは、ヘボン式と訓令式を半々にした。
- 語の選び方：頻度どおり（実際の入力に近い）と、語彙から均等（珍しい語も同じ重み）を、各 {R['settings']['n_test_each']} 回。
- パラメータは、別の乱数で作った開発用の合成データで、格子探索で決めた（言語ごと）。
  - 日本語：σ_s = {ja['params']['sigma_s']}、σ_l = {ja['params']['sigma_l']}、言語モデルの重み = {ja['params']['lm_weight']}、σ による枝刈りなし
  - 英語：σ_s = {en['params']['sigma_s']}、σ_l = {en['params']['sigma_l']}、言語モデルの重み = {en['params']['lm_weight']}、σ による枝刈りなし
- 処理時間（Mac の CPU、1回あたり）：日本語 平均 {ja['latency_ms']['mean']:.0f} ms（95%点 {ja['latency_ms']['p95']:.0f} ms）、英語 平均 {en['latency_ms']['mean']:.0f} ms（95%点 {en['latency_ms']['p95']:.0f} ms）

## 正解率

{chr(10).join(rows)}

## 日本語の種類別の1位の正解率（均等、統合あり）

{chr(10).join(crow)}

## 誤りの内訳

{chr(10).join(erow)}

## 分かったこと
- **日英の差は、語の選び方で変わる。** 均等に選んだ語では、日英の差は4ポイント以内でほぼ同じ。頻度どおりに選んだ語では、ばらつきが中・大のとき日本語が英語より5〜6ポイント低い。
- **綴り揺れの統合は効く。** 入力の綴りが半々のとき、訓令式の見本を加えると、均等に選んだ語の1位の正解率が5〜10ポイント上がる（ばらつき小で +10.0、中で +7.0、大で +4.7）。ただし、半々という設定が効果を大きく見せているので、実際の綴りの分布での評価が必要。
- **促音を含む語は、ほかより正解率が低い。** ばらつき大で 59.5%（その他は 63.6%）。
- **誤りの大半は、重複文字ではなくばらつきによる取り違え。** 正解と重複を縮めたキー列が同じになる誤りは、日本語でも誤り全体の1割程度まで（多くの条件では数%）。重複文字による同形の語は、頻度（言語モデル）でほぼ正しく選べている。
- 処理時間は、日本語でも平均 40 ms 程度で、デモには十分。

## 限界
- 合成データでの評価で、人のなぞりの代わりにはならない。パラメータも同じ生成器のデータで調整しているので、実データでは精度が下がる見込み。
- 論文の、速度による位置チャネルの重み調整（Fitts の法則）は省略した。言語モデルは単語の頻度（unigram）だけ。
- 実データ（Web アプリで収集）で同じ評価をやり直す。
"""
    (RES / "shark2_summary.md").write_text(md, encoding="utf-8")
    print("saved", RES / "shark2_summary.md", RES / "shark2_synth.png")


if __name__ == "__main__":
    main()
