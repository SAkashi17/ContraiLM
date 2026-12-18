"""ctc_synth.json と shark2_synth.json から、比較の表（ctc_summary.md）と図（ctc_vs_shark2.png）を作る。"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
C = json.loads((RES / "ctc_synth.json").read_text(encoding="utf-8"))
S = json.loads((RES / "shark2_synth.json").read_text(encoding="utf-8"))["ja"]
NOISES = ("low", "mid", "high")
NJ = {"low": "小", "mid": "中", "high": "大"}
HOWJ = {"freq": "頻度どおり", "uniform": "均等"}

SURFACE, TEXT1, TEXT2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COLORS = {"shark2": "#2a78d6", "ctc_raw_hep": "#1baf7a", "ctc_collapsed_both": "#eb6834"}
LABELS = {"shark2": "SHARK2（学習不要）", "ctc_raw_hep": "CTC・補正なし", "ctc_collapsed_both": "CTC・提案（日本語の補正あり）"}


def top1(method: str, key: str) -> float:
    if method == "shark2":
        return S["test"][key]["variants_on"]["top1"] * 100
    return C[method]["test"][key]["top1"] * 100


def figure() -> None:
    plt.rcParams.update({"font.family": "Hiragino Sans", "font.size": 11,
                         "axes.edgecolor": GRID, "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0), facecolor=SURFACE)
    methods = ["shark2", "ctc_raw_hep", "ctc_collapsed_both"]
    w = 0.26
    for ax, how in zip(axes, ("freq", "uniform")):
        for k, m in enumerate(methods):
            vals = [top1(m, f"{n}/{how}") for n in NOISES]
            xs = [x + (k - 1) * w for x in range(3)]
            bs = ax.bar(xs, vals, w, color=COLORS[m], edgecolor=SURFACE, linewidth=2, label=LABELS[m], zorder=3)
            for r, v in zip(bs, vals):
                ax.text(r.get_x() + r.get_width() / 2, v + 0.8, f"{v:.0f}", ha="center", va="bottom",
                        fontsize=9, color=TEXT1)
        ax.set_xticks(range(3)); ax.set_xticklabels([f"ばらつき{NJ[n]}" for n in NOISES])
        ax.set_ylim(0, 105)
        ax.set_title(f"{'(a)' if how == 'freq' else '(b)'} {HOWJ[how]}に選んだ語：1位の正解率（%）",
                     color=TEXT1, fontsize=12, loc="left")
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=11, labelcolor=TEXT1)
    fig.suptitle("日本語なぞり入力：SHARK2 と CTC の推定モデルの比較（合成データ、語彙1万語）",
                 x=0.01, ha="left", color=TEXT1, fontsize=13)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(RES / "ctc_vs_shark2.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def pct(x: float) -> str:
    return f"{x:.1f}%"


def main() -> None:
    figure()
    rows = ["| ばらつき | 語の選び方 | SHARK2 1位 | SHARK2 3位以内 | CTC・補正なし 1位 | 3位以内 | CTC・提案 1位 | 3位以内 |",
            "|---|---|---|---|---|---|---|---|"]
    for n in NOISES:
        for how in ("freq", "uniform"):
            k = f"{n}/{how}"
            s = S["test"][k]["variants_on"]
            a, b = C["ctc_raw_hep"]["test"][k], C["ctc_collapsed_both"]["test"][k]
            rows.append(f"| {NJ[n]} | {HOWJ[how]} | {pct(s['top1']*100)} | {pct(s['top3']*100)} | {pct(a['top1']*100)} | "
                        f"{pct(a['top3']*100)} | {pct(b['top1']*100)} | {pct(b['top3']*100)} |")
    abl = ["| 条件 | 学習の目標 | 辞書の綴り | λ | ばらつき中・頻度どおり | ばらつき中・均等 | ばらつき大・均等 | 処理時間（平均） |",
           "|---|---|---|---|---|---|---|---|"]
    names = {"ctc_raw_hep": "補正なし", "ctc_raw_both": "綴り揺れの統合のみ",
             "ctc_collapsed_hep": "重複の展開のみ", "ctc_collapsed_both": "提案（両方）"}
    for c, nm in names.items():
        r = C[c]
        abl.append(f"| {nm} | {'重複を縮めたキー列' if r['target'] == 'collapsed' else '綴りそのまま'} | "
                   f"{'・'.join('ヘボン式' if s == 'hepburn' else '訓令式' for s in r['spellings'])} | {r['lm_weight']} | "
                   f"{pct(r['test']['mid/freq']['top1']*100)} | {pct(r['test']['mid/uniform']['top1']*100)} | "
                   f"{pct(r['test']['high/uniform']['top1']*100)} | {r['latency_ms']['mean']:.0f} ms |")
    cats = ["その他", "促音", "撥音(nn)", "長音・母音の連続", "拗音"]
    crow = ["| 手法 | ばらつき | " + " | ".join(cats) + " |", "|---" * (len(cats) + 2) + "|"]
    for n in ("mid", "high"):
        sc = S["test"][f"{n}/uniform"]["by_category"]
        crow.append(f"| SHARK2 | {NJ[n]} | " + " | ".join(pct(sc[c]['top1'] * 100) for c in cats) + " |")
        for c_name, label in (("ctc_raw_hep", "CTC・補正なし"), ("ctc_collapsed_both", "CTC・提案")):
            bc = C[c_name]["test"][f"{n}/uniform"]["by_category"]
            crow.append(f"| {label} | {NJ[n]} | " + " | ".join(pct(bc[c]['top1'] * 100) for c in cats) + " |")
    free = C["collapsed_greedy_exact_keys"]
    md = f"""# CTC の推定モデルの評価（合成データ）

自動生成: `python report_ctc.py`（評価: `python eval_ctc.py`、元データ: `results/ctc_synth.json`）

![SHARK2 と CTC の比較](ctc_vs_shark2.png)

## 条件
- 評価データ：SHARK2 の評価と同一の合成データ（日本語、語彙1万語、各条件1000回。入力の綴りはヘボン式・訓令式が半々）。
- モデル：畳み込み＋Transformer エンコーダ（4層、約62万パラメータ）＋CTC。合成データで8000ステップ学習（Apple M3 の GPU）。
- 特徴量：なぞった道のり 0.25 キーごとに取り直す（なぞる速さによらない）。最初の版は時間（30 Hz）で取り直していたが、Web アプリで速くなぞると推定が崩れたため変更した。旧版の結果は `results/models_timebased/` にある（合成データでの精度はほぼ同じ。ばらつき中・均等で 96.4% → 96.1%）。
- 推定：始点・終点で見本を絞り込み、CTC の対数尤度＋λ·log P(語) で並べ替える。λ は開発用データで条件ごとに決めた。
- SHARK2 は、ヘボン式・訓令式の両方の見本を持つ条件の値。

## 正解率

{chr(10).join(rows)}

## 日本語の補正の内訳（アブレーション）

{chr(10).join(abl)}

## 種類別の1位の正解率（均等に選んだ語）

{chr(10).join(crow)}

## 参考：辞書なし（キー列の完全一致）

重複を縮めたモデルの出力が、正解のキー列と完全に一致した割合：
""" + "、".join(f"{NJ[k.split('/')[0]]}・{HOWJ[k.split('/')[1]]} {v*100:.1f}%" for k, v in free.items()) + f"""

## 分かったこと
- **CTC のモデルは SHARK2 を大きく上回る。** 均等に選んだ語の1位の正解率は、ばらつき中で SHARK2 {S['test']['mid/uniform']['variants_on']['top1']*100:.1f}% → CTC・提案 {C['ctc_collapsed_both']['test']['mid/uniform']['top1']*100:.1f}%、ばらつき大で {S['test']['high/uniform']['variants_on']['top1']*100:.1f}% → {C['ctc_collapsed_both']['test']['high/uniform']['top1']*100:.1f}%。同じ綴りの条件（両方の綴り）でも、SHARK2 {S['test']['mid/uniform']['variants_on']['top1']*100:.1f}% に対し CTC・綴りそのまま {C['ctc_raw_both']['test']['mid/uniform']['top1']*100:.1f}%。処理時間も、SHARK2 の約 {S['latency_ms']['mean']:.0f} ms に対し約 {C['ctc_collapsed_both']['latency_ms']['mean']:.0f} ms と短い。
- **日本語の補正の効果は、ほぼ綴り揺れの統合によるもの。** 補正なし → 統合のみで、ばらつき中・均等が {C['ctc_raw_hep']['test']['mid/uniform']['top1']*100:.1f}% → {C['ctc_raw_both']['test']['mid/uniform']['top1']*100:.1f}%。重複を縮めて学習する工夫（重複の展開）は、辞書と照合する推定ではほとんど差が出なかった（{C['ctc_raw_both']['test']['mid/uniform']['top1']*100:.1f}% → {C['ctc_collapsed_both']['test']['mid/uniform']['top1']*100:.1f}%）。綴りそのままで学習したモデルでも、CTC の空白で重複文字を表せ、辞書と頻度で正しい語を選べるためと考えられる。
- **重複文字に関わる語（促音、長音・母音の連続）は、提案手法でも正解率が低い。** ばらつき中・均等で、""" + "、".join(f"{c} {v['top1']*100:.1f}%" for c, v in sorted(C['ctc_collapsed_both']['test']['mid/uniform']['by_category'].items(), key=lambda kv: kv[1]['top1'])) + f"""。RQ1 の「日本語の同一軌跡の約7割は重複文字（促音など）」という結果と合っている。残りの誤りのうち、正解と重複を縮めたキー列が同じ語（きって／きて など）との取り違えは {C['ctc_collapsed_both']['test']['mid/uniform']['errors_same_collapsed_keys']} / {C['ctc_collapsed_both']['test']['mid/uniform']['errors']} 件で、頻度だけで選んでいる今の方法では解けない。
- **綴り揺れの統合の効果は、評価データの設定（入力の綴りがヘボン式・訓令式で半々）で大きく見えている。** 実際の綴りの分布での評価が必要。

## 限界
- 学習も評価も同じ生成器の合成データなので、CTC に有利な条件になっている。人のなぞり（実データ）では差が縮む可能性が高い。
- 語彙は閉じている（評価する語はすべて学習の語彙に含まれる）。学習に使わなかった語での評価はまだ。
"""
    (RES / "ctc_summary.md").write_text(md, encoding="utf-8")
    print("saved", RES / "ctc_summary.md", RES / "ctc_vs_shark2.png")


if __name__ == "__main__":
    main()
