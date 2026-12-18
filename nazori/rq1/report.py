"""rq1_results.json から、結果の表（rq1_summary.md）と図（rq1_identical.png）を作る。

使い方:  python report.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
R = json.loads((RES / "rq1_results.json").read_text(encoding="utf-8"))
M, S = R["main"], R["sensitivity"]
SIZES = (5000, 10000, 20000)

# 配色（dataviz の参照パレット、ライトモード。2系列で検証済み）
SURFACE, TEXT1, TEXT2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
EN_COLOR, JA_COLOR = "#2a78d6", "#eb6834"


def pct(x: float) -> str:
    return f"{x * 100:.2f}%"


# ---------------------------------------------------------------- 図
def make_figure() -> None:
    plt.rcParams.update({"font.family": "Hiragino Sans", "font.size": 11,
                         "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), facecolor=SURFACE)
    width = 0.36
    labels = ["5千語", "1万語", "2万語"]

    def bars(ax, en_vals, ja_vals, xt, title, label_idx):
        xs = range(len(en_vals))
        b1 = ax.bar([x - width / 2 for x in xs], en_vals, width, color=EN_COLOR,
                    edgecolor=SURFACE, linewidth=2, label="英語", zorder=3)
        b2 = ax.bar([x + width / 2 for x in xs], ja_vals, width, color=JA_COLOR,
                    edgecolor=SURFACE, linewidth=2, label="日本語（ローマ字）", zorder=3)
        for bs, vals in ((b1, en_vals), (b2, ja_vals)):
            for i in label_idx:
                r = bs[i]
                ax.text(r.get_x() + r.get_width() / 2, r.get_height(), f"{vals[i]:.1f}",
                        ha="center", va="bottom", fontsize=10, color=TEXT1)
        ax.set_xticks(list(xs)); ax.set_xticklabels(xt)
        ax.set_title(title, color=TEXT1, fontsize=12, loc="left")
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(0, max(max(en_vals), max(ja_vals)) * 1.22)

    en_u = [M[f"en_tanaka@{n}"]["identical"]["unweighted"] * 100 for n in SIZES]
    ja_u = [M[f"ja_tanaka_hepburn@{n}"]["identical"]["unweighted"] * 100 for n in SIZES]
    en_w = [M[f"en_tanaka@{n}"]["identical"]["weighted"] * 100 for n in SIZES]
    ja_w = [M[f"ja_tanaka_hepburn@{n}"]["identical"]["weighted"] * 100 for n in SIZES]
    bars(axes[0], en_u, ja_u, labels, "(a) 語の種類で数えた同一軌跡率（%）", [1])
    bars(axes[1], en_w, ja_w, labels, "(b) 出現頻度で重み付けした同一軌跡率（%）", [1])

    e10, j10 = M["en_tanaka@10000"], M["ja_tanaka_hepburn@10000"]
    bars(axes[2],
         [e10["dup_collision"]["unweighted"] * 100, e10["collinear"]["unweighted"] * 100],
         [j10["dup_collision"]["unweighted"] * 100, j10["collinear"]["unweighted"] * 100],
         ["重複文字を縮めて一致", "直線上を通過して一致"], "(c) 1万語での原因の内訳（語の種類、%）", [0, 1])

    handles, lbls = axes[0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="upper right", frameon=False, ncol=2, fontsize=11,
               labelcolor=TEXT1, bbox_to_anchor=(0.99, 1.0))
    fig.suptitle("なぞり軌跡が他の語と完全に同じになる語の割合（田中コーパス、スマホ QWERTY）",
                 x=0.01, ha="left", color=TEXT1, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(RES / "rq1_identical.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------- 表
def main_table() -> str:
    rows = ["| 語彙 | 語数 | 頻度カバー率 | 同一軌跡率（種類） | 同一軌跡率（頻度重み） | 重複文字で一致 | 直線上の通過で一致 | 最近傍までの平均距離 | 距離0.5キー未満の語 | 平均キー数（縮約後） | 重複文字を含む語 |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in SIZES:
        for key, name in ((f"en_tanaka@{n}", "英語"), (f"ja_tanaka_hepburn@{n}", "日本語・ヘボン式"),
                          (f"ja_tanaka_kunrei@{n}", "日本語・訓令式")):
            r = M[key]
            rows.append(f"| {name} | {r['n']:,} | {pct(r['coverage'])} | {pct(r['identical']['unweighted'])} | "
                        f"{pct(r['identical']['weighted'])} | {pct(r['dup_collision']['unweighted'])} | "
                        f"{pct(r['collinear']['unweighted'])} | {r['nn_mean']:.3f} | {pct(r['nn_lt_0.5']['unweighted'])} | "
                        f"{r['mean_collapsed_keys']:.2f} | {pct(r['frac_with_repeat']['unweighted'])} |")
    return "\n".join(rows)


def unit_table() -> str:
    rows = ["| 語彙 | 単位 | 語数 | 同一軌跡率（種類） | 同一軌跡率（頻度重み） | 最近傍までの平均距離 | 平均キー数（縮約後） |",
            "|---|---|---|---|---|---|---|"]
    for n in SIZES:
        for key, name, unit in ((f"en_wf@{n}", "英語 wordfreq", "単語"),
                                (f"ja_wf_hepburn@{n}", "日本語 wordfreq", "形態素（断片を除く）"),
                                (f"ja_tanaka_hepburn@{n}", "日本語 田中", "活用語尾つきの単語")):
            r = M[key]
            rows.append(f"| {name} | {unit} | {r['n']:,} | {pct(r['identical']['unweighted'])} | "
                        f"{pct(r['identical']['weighted'])} | {r['nn_mean']:.3f} | {r['mean_collapsed_keys']:.2f} |")
    return "\n".join(rows)


def homophone_table() -> str:
    rows = ["| 語彙 | 語数 | 複数の表記がある読み（種類） | 同（頻度重み） | 最頻の表記を選んだときの正解率（上限の目安） |",
            "|---|---|---|---|---|"]
    for n in SIZES:
        r = M[f"ja_tanaka_hepburn@{n}"]["homophone"]
        rows.append(f"| 日本語 田中 | {n:,} | {pct(r['readings_with_multiple_surfaces']['unweighted'])} | "
                    f"{pct(r['readings_with_multiple_surfaces']['weighted'])} | {pct(r['unigram_top1_conversion_upper'])} |")
    return "\n".join(rows)


def sensitivity_table() -> str:
    rows = ["| キー配置 | 言語 | 同一軌跡率（種類） | 最近傍までの平均距離 | clarity（頻度重み） |", "|---|---|---|---|---|"]
    names = {"phone_pitch1.0": "スマホ型・縦間隔1.0（既定）", "phone_pitch1.4": "スマホ型・縦間隔1.4",
             "physical_pitch1.0": "物理キーボード型・縦間隔1.0"}
    for g, gname in names.items():
        for lang, lname in (("en_tanaka", "英語"), ("ja_tanaka_hepburn", "日本語")):
            r = S[f"{lang}@10000/{g}"]
            rows.append(f"| {gname} | {lname} | {pct(r['identical']['unweighted'])} | {r['nn_mean']:.3f} | {r['clarity_weighted']:.3f} |")
    return "\n".join(rows)


def examples(key: str, k: int = 12) -> str:
    return "\n".join(f"- {' ／ '.join(g)}" for g in M[key]["examples_identical"][:k])


def main() -> None:
    make_figure()
    v = M["en_wf@40000"]
    e10, j10 = M["en_tanaka@10000"], M["ja_tanaka_hepburn@10000"]
    lc = R["letter_correlation_tanaka_en_vs_ja"]
    dup_share = j10["dup_collision"]["unweighted"] / j10["identical"]["unweighted"]
    md = f"""# RQ1 結果：日本語ローマ字と英語の、なぞり軌跡の曖昧さ

自動生成: `python report.py`（元データ: `results/rq1_results.json`、計算: `python ambiguity.py`）

![同一軌跡率](rq1_identical.png)

## 1. 方法の検証（先行研究との照合）

英語 wordfreq 上位4万語で計算した同一軌跡率は **{pct(v['identical']['unweighted'])}** で、Smith ら（CHI 2015）が報告した **6.4%** とほぼ一致した。

gesture clarity は、頻度で重み付けした値が {v['clarity_weighted']:.3f}、重み付けなしの平均が {v['nn_mean']:.3f} で、報告値 0.391 は後者に近い。重み付けした値がずれるのは、wordfreq の語彙に thee・aa・iii などの珍しい語が含まれ、高頻度語（the・a・i）と同じ軌跡になるためと考えられる。そのため、日英の比較は重み付けなしの指標を主に使う。

## 2. 主な結果（田中コーパス：同じ対訳文から作った日英の語彙）

{main_table()}

- **語の種類で数えると、日本語は英語より曖昧。** 1万語で、同一軌跡率は英語 {pct(e10['identical']['unweighted'])}、日本語 {pct(j10['identical']['unweighted'])} で、約{j10['identical']['unweighted'] / e10['identical']['unweighted']:.1f}倍。
- **主な原因は重複文字（促音・長音など）。** 日本語の同一軌跡のうち約{dup_share * 100:.0f}%は、重複文字を縮めると一致する組（した／しった、とても／とっても）。重複文字を含む語の割合も、日本語 {pct(j10['frac_with_repeat']['unweighted'])}、英語 {pct(e10['frac_with_repeat']['unweighted'])} と日本語が多い。
- **頻度で重み付けすると逆転する。** 英語は高頻度の機能語どうし（to／too、of／off、for／four）が同じ軌跡になる。日本語の高頻度語（は、を、の）は他の語と重なりにくい。そのため、出現頻度で重み付けした同一軌跡率は、英語 {pct(e10['identical']['weighted'])}、日本語 {pct(j10['identical']['weighted'])} になる。
- **書き方の違い（ヘボン式・訓令式）の影響は小さい。** 訓令式（si、ti、tu）のほうがわずかに曖昧。

## 3. 入力の単位の影響

{unit_table()}

形態素単位（短い）の日本語は、活用語尾つきの単語単位より曖昧さが大きい。**入力の単位を長くする（文節単位）と曖昧さが減る**可能性を示しており、RQ3 の文節単位の検討につながる。

## 4. かな→漢字の層の曖昧さ（参考）

{homophone_table()}

複数の表記がある読みは多いが、最も頻度の高い表記を選ぶだけで、出現の約95%は正しくなる。ただし、田中コーパスの「表記」には同じ語のかな表記と漢字表記（こと／事）も含まれるので、同音異義の割合は多めに出ている。

## 5. 感度分析（キー配置を変えた場合、1万語）

{sensitivity_table()}

同一軌跡率は配置によらず同じ。距離の指標は配置で値が変わるが、日英の大小関係は変わらない。

## 6. 文字の出現頻度の相関（英語 対 日本語ローマ字、田中コーパス）

1文字の頻度の相関 r = {lc['unigram_pearson']:.2f}、2文字の並びの頻度の相関 r = {lc['bigram_pearson']:.2f}。英語で学習したモデルの事前分布をそのまま日本語に使うと、特に2文字の並びでずれが大きい（RQ2 の注意点。参考：ピンインと英語は 0.48・0.36、Bi ら 2012）。

## 7. 同じ軌跡になる語の例（頻度の高い組）

**日本語（田中、1万語）**
{examples('ja_tanaka_hepburn@10000')}

**英語（田中、1万語）**
{examples('en_tanaka@10000')}

## 8. 限界

- 理想軌跡（キー中心を結ぶ折れ線）だけでの分析で、人のなぞりのばらつきは入っていない。実データでの誤り率と対応するかは、今後確かめる。
- 日本語の語の単位は、田中コーパスの区切り方に依存する。読みは単語単独で UniDic から付けたので、文脈によっては実際の読みと違うものがある（高頻度語の一部は手で補正）。
- 長音「ー」のキーは L の右にある前提。
- 頻度で重み付けした指標は、語彙に含まれる珍しい語に左右されやすい。
"""
    (RES / "rq1_summary.md").write_text(md, encoding="utf-8")
    print("saved", RES / "rq1_summary.md", RES / "rq1_identical.png")


if __name__ == "__main__":
    main()
