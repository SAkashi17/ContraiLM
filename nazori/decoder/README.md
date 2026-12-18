# なぞりの推定器（デコーダ）

研究計画書（`../../自由課題_なぞり入力_研究計画.md`）の実験2の部品。SHARK2（学習不要の比較手法）と、CTC の推定モデル（提案手法）。

## 結果
- **CTC と SHARK2 の比較**：[results/ctc_summary.md](results/ctc_summary.md)、図 [results/ctc_vs_shark2.png](results/ctc_vs_shark2.png)
- SHARK2 の合成データでの評価：[results/shark2_summary.md](results/shark2_summary.md)、図 [results/shark2_synth.png](results/shark2_synth.png)
- 全数値：`results/ctc_synth.json`、`results/shark2_synth.json`。学習のログ：`results/models/*.log`

## 実行方法

```bash
source ~/venvs/nazori/bin/activate
cd nazori/decoder
# SHARK2
python eval_shark2.py     # パラメータの調整と評価（Mac の CPU で約5分）→ results/shark2_synth.json
python report_shark2.py   # 表と図 → results/shark2_summary.md, shark2_synth.png
# CTC（Apple M3 の GPU で1モデル約15分）
python train_ctc.py --target collapsed --steps 8000   # 提案手法 → results/models/ctc_ja_collapsed.pt
python train_ctc.py --target raw --steps 8000         # 補正なしの比較用 → results/models/ctc_ja_raw.pt
python eval_ctc.py        # 辞書つき推定の評価（約5分）→ results/ctc_synth.json
python report_ctc.py      # 表と図 → results/ctc_summary.md, ctc_vs_shark2.png
```

評価用・開発用の合成データは `testsets.py` が SHARK2 の評価と同じ乱数の手順で作り、`results/testsets/` に保存する（どの手法も同じデータで比べる）。

前提：先に `../rq1/build_vocab.py` で語彙（`../rq1/results/vocab/`）を作っておく。

## ファイル
| ファイル | 内容 |
|---|---|
| `shark2.py` | SHARK2 型の推定器。始点・終点による枝刈り、形状チャネル、位置チャネル（トンネル）、単語頻度の言語モデル。距離の計算（`raw_distances`）と採点（`score`）を分けてある |
| `eval_shark2.py` | 開発用の合成データでの格子探索と、評価用の合成データでの評価（日英、ばらつき3段階、語の選び方2通り、綴り揺れの統合あり・なし） |
| `report_shark2.py` | 表と図を作る |
| `testsets.py` | 評価用・開発用の合成データ（全手法で共通） |
| `ctc_data.py` | 特徴量（30 Hz、位置・速度・27キーへの近さ）と、学習用の合成データを毎回作るデータセット |
| `ctc_model.py` | 畳み込み＋Transformer エンコーダ（4層、約62万パラメータ）＋CTC |
| `train_ctc.py` | 学習（目標は重複を縮めたキー列か綴りそのまま）。開発用データで最良のモデルを保存 |
| `eval_ctc.py` | 辞書つき推定（始点・終点で絞り込み → CTC 対数尤度＋λ·log P(語)）と評価。補正の内訳も比べる |
| `report_ctc.py` | SHARK2 との比較の表と図を作る |
| `../common/synth.py` | 合成した軌跡（最小躍度＋ノイズ、Fitts の法則の時間） |
| `../common/lexicon.py` | 語彙の読み込みと、綴りの候補（ヘボン式・訓令式）、重複文字の種類による分類 |

## 使い方（ほかのコードから）

```python
import sys; sys.path.insert(0, "../common")
from keyboard import key_positions
from lexicon import load_ja
from shark2 import Shark2

dec = Shark2(load_ja(10000), key_positions())
# traj: (n, 3) の [x, y, t]（キー幅単位）
print(dec.decode(traj, sigma_s=0.03, sigma_l=0.25, lm_weight=0.25))
```

## 実データでの評価
Web アプリ（`../webapp/`）で集めたなぞりで、SHARK2 と CTC を評価する：

```bash
python eval_real.py      # → results/real_eval.json と画面への要約（全体・種類別・参加者別、なぞりの時間と速さ）
```

## 次にやること
- Web アプリで実データを集め、合成データとの差を確かめる（SHARK2 のパラメータと CTC の λ も実データで見直す）
- 学習に使わなかった語での評価（語彙を分けて学習し直す）
- かな漢字変換（zenz）とつなぐ
