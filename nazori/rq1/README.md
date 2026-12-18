# RQ1：日本語ローマ字と英語の、なぞり軌跡の曖昧さの比較

研究計画書（`../../自由課題_なぞり入力_研究計画.md`）の実験1。学習は不要で、Mac の CPU で数十秒で終わる。

## 結果
- 表と考察：[results/rq1_summary.md](results/rq1_summary.md)
- 図（発表用）：[results/rq1_identical.png](results/rq1_identical.png)
- 全数値：`results/rq1_results.json`

## 実行方法

```bash
python3 -m venv ~/venvs/nazori
source ~/venvs/nazori/bin/activate
pip install -r ../requirements.txt
cd nazori/rq1
python build_vocab.py    # 語彙を作る → results/vocab/*.csv
python ambiguity.py      # 指標を計算 → results/rq1_results.json
python report.py         # 表と図 → results/rq1_summary.md, rq1_identical.png
```

田中コーパスは授業の教材（`nlp rl/nlp/dataset/data_full.txt`）を使う。

## ファイル
| ファイル | 内容 |
|---|---|
| `../common/kana_romaji.py` | かな → IME で打つローマ字（ヘボン式・訓令式）。促音は子音を重ね、撥音は nn/n、長音は `-` |
| `../common/keyboard.py` | スマホ QWERTY のキー座標、理想軌跡（キー中心の折れ線）、重複文字の縮約、直線上の中間点の除去、等間隔の取り直し |
| `build_vocab.py` | 語彙を作る（英語 wordfreq・田中、日本語 田中・wordfreq）。日本語は読みで集約し、表記の数も記録 |
| `ambiguity.py` | 指標を計算（同一軌跡率、重複文字・直線上の通過による一致、gesture clarity、同音異義、文字頻度の相関、キー配置の感度分析） |
| `report.py` | 表と図を作る |

## 指標の定義
- **同一軌跡率**：重複文字を縮め、直線上の中間点を除いた折れ線が、他の語と完全に同じになる語の割合（Smith ら 2015）。行って引き返す軌跡（the と there の e→r→e）は別の軌跡として扱う。
- **重複文字で一致**：重複文字を縮めたキー列が他の語と同じになる語の割合（した／しった など）。
- **直線上の通過で一致**：重複文字以外の理由（or と our の u のように、直線上を通過する文字）で同じ軌跡になる語の割合。
- **最近傍までの距離**：各語の理想軌跡を50点に取り直し、最も近い別の語との平均点間距離（キー幅単位）。頻度で重み付けした平均が gesture clarity。

## 前提と限界
- キー配置はスマホ型（2段目を0.5キー、3段目を1.5キーずらす。縦の間隔は1.0）。長音 `-` は L の右。
- 理想軌跡だけの分析で、人のなぞりのばらつきは入っていない。
- 日本語の読みは単語単独で UniDic から付けた（私・日本・何・時は手で補正）。
