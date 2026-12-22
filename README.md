# ContraiLM でローマ字をなぞって日本語の文を入力する

スマホのキーボードでローマ字をなぞると、指の軌跡から読みと漢字かな交じり文を推定します。文の途中で指を離しても、続けてなぞれます。推論は iPhone 内で完結します。2026 年度「人工知能演習」の自由課題です。

**[iPhone で使う](nazori-ios/README.md)　[性能と改善案を見る](reports/なぞり入力の性能診断.md)　[学習と評価の手順を読む](nazori/llm/README.md)**

## iPhone 高速化版と最終評価版の性能

iPhone 高速化版は予測した読みが 15 文字以上のときに辞書の検索と再採点を省きます。iPhone 17 Pro Max で、対象になった合成 3 文の指離し時の推論が平均 **438 → 271 ms（38.2% 短縮）** になりました。[最終評価版（X）](nazori-ios/compare/README.md) は従来の辞書設定を維持しています。下の開発データでは両版の 1 位がすべて一致しました。

本人 1 人の開発用データを、キーボードと同じモデル・Swift の読み取り処理で再生しました。読みの全体が一致した件数です。漢字の選び方まで含めた成績は[性能診断](reports/なぞり入力の性能診断.md)にあります。

| 入力 | 読みが 1 位で正解 | 上位 3 件に正解 | かなの文字誤り率 |
|---|---:|---:|---:|
| 文 | 132 / 180（73.3%） | 144 / 180 | 4.13% |
| 短い入力 | 211 / 250（84.4%） | 227 / 250 | 6.41% |

短い入力には、文から切り出した線や文節を使っています。文と一部の線が重なります。どちらも繰り返し開発に使っており、新しい利用者や初めて見る入力での性能は未確認です。

## 認識の仕組み

1. **線を読む。** 指の位置、向き、キーまでの距離、止まった時間から、ローマ字の確率と軌跡の特徴を求めます。
2. **読みと表記を作る。** 軌跡の特徴を日本語の言語モデル（zenz-v2.5 ベース）に渡します。読みを探す際に、ローマ字の確率から求めた線との一致度（CTC スコア）も使います。指を離した時の探索幅は 16 で、最大 4 通りの読みに漢字かな交じりの表記を付けます。
3. **候補を並べる。** 辞書を使う場合は線に合う言葉を最大 12 件探します。言語モデルと線の点数、辞書の加点・減点を合わせて順位を決めます。

ContraiLM は CONtinuous TRAjectory Interpretation Language Model の略です。実験記録の「一体型」やコードの `SwipeLLM` は、軌跡から読みと文を生成するこの方式です。比較した「カスケード型」は、読み取り部・辞書・言語モデル・かな漢字変換を順に使います。

## モデル名の対応表

本文では役割で呼び、過去の結果と突き合わせるときは実験 ID を使います。重みのフォルダは `nazori-ios/onphone/work/models/` にあります。**同じ重みでも探索設定を変えると結果が変わります。**

| 呼び名 | 実験 ID | 重みのフォルダ | 何が違うか |
|---|---|---|---|
| **iPhone 高速化版** | 端末用設定 | `Mall_EC1` | 最終評価版と同じ重み。読みが 15 文字以上なら辞書を省略 |
| **最終評価版** | `X` | `Mall_EC1` | 会話を追加学習した読み取り部と 4 モデル平均。探索幅 16、点差 6、長い文も辞書あり |
| 探索を広げた版 | `X_wide` | `Mall_EC1` | 現行版と同じ重み。探索幅 32、点差による絞り込みを実質解除 |
| 比較用の旧版 | `S` | `S_phone` | 12 月 16 日時点の基準モデルを端末用に変換 |
| 初期の端末版 | `R3_G` ＋ `LL1` | `R3_G` | 12 月 17 日の実機検証で使った組み合わせ |
| 読み取り部の長期学習版 | `EC2` | `X_EC2` | 現行版の読み取り部をさらに 38,400 ステップ学習 |
| 個人データ追加版 | `EC1_pr` | `X_EC1pr` | 本人の練習用の線 297 本を追加して読み取り部を調整 |

部品名の **`EC1` は読み取り部**、**`Mall` は言語モデルとつなぎ部の重みの平均**です。通常の文を使った 2 モデル（`R3_G`・`R4_G`）と、会話を加えた 2 モデル（`C1`・`C1w`）を各 25% で平均し、端末では言語モデルを 1 つ動かします。フォルダ名が `Mall` だけの場合は、旧読み取り部 `LL1` との組み合わせです。

Mac では日本語名で保存先の確認や合成データの結果比較ができます。ツールの「現行キーボード版」は両版に共通の重みを指します。保存済みの合成データ比較は、ID の末尾に `+b16` などと書かれたものを除いて探索幅 12 です。現行キーボードの幅 16 での実入力の結果は上の表を参照してください。

```bash
python3 nazori-ios/onphone/model_names.py
python3 nazori-ios/onphone/model_names.py --path 現行キーボード版
bash nazori-ios/onphone/sel.sh
python3 nazori-ios/onphone/hits.py 初期の端末版 現行キーボード版
```

## フォルダ

| 場所 | 中身 |
|---|---|
| [`nazori/rq1/`](nazori/rq1/) | 日本語ローマ字と英語のなぞりの線の曖昧さを比較する実験（RQ1） |
| [`nazori/decoder/`](nazori/decoder/) | SHARK2（学習なしの比較手法）と CTC のモデル |
| [`nazori/webapp/`](nazori/webapp/) | なぞりを集める Web アプリと、推定のデモ |
| [`nazori/llm/`](nazori/llm/) | ContraiLM の学習と評価（カスケード型・一筆入力・合成の線の作り方を含む） |
| [`nazori/common/`](nazori/common/) | キー配置、かなとローマ字の変換、合成の線を扱う共通部品 |
| [`nazori-ios/`](nazori-ios/) | iPhone の他社製キーボード。読み取りは iPhone の中だけで行う（通信なし） |
| [`datasets/`](datasets/) | **公開データ**：本物の日本語のなぞり 1,496 本（発表者 1 人分）と、英語の本物のなぞりを継ぎ合わせて作った日本語のなぞり 1 万文 |
| [`reports/`](reports/) | 実験の報告書と、先行研究の調べ |

使い方は、それぞれのフォルダの README にあります。

## 公開リポジトリに含まれないもの

- 学習用の文と英語のなぞり、学習済みのモデル、計算結果（各フォルダの `data/`・`results/`）、iOS のビルド結果。
- 発表者本人のなぞりは、線と出題だけを [`datasets/`](datasets/) に載せました。評価のコードは元の記録（日時や端末の情報を含む）を読むので、そのままでは動きません。
- そのため、各 README の `results/…` へのリンクは、このリポジトリでは開けません。コードも、モデルと学習用のデータがないとそのままでは動きません。iOS のアプリは `nazori-ios/Model/` の重みがないと組み立てられません。

過去の [iOS 標準との比較](nazori-ios/compare/README.md) は、シミュレータに本人の線を送って測ったものです。比較した自作モデルと入力の組は実験ごとに異なります。

## 動かすための準備

```bash
python3.12 -m venv ~/venvs/nazori
source ~/venvs/nazori/bin/activate
pip install -r nazori/requirements.txt
```

VM（GPU）で学習するときの手順は [`nazori/llm/README.md`](nazori/llm/README.md) にあります。

## ライセンス

| 対象 | ライセンス |
|---|---|
| コードと説明の文書 | [MIT](LICENSE) |
| 本物のなぞりの線（`datasets/japanese-swipe-p01/`） | [CC BY 4.0](datasets/japanese-swipe-p01/LICENSE-CC-BY-4.0.txt) |
| 継ぎ合わせて作った線（`datasets/japanese-swipe-stitched/`）、出題の文、同梱の llama.cpp | 下の表の、元のライセンスに従う |

## 使ったデータとソフトウェア

| もの | ライセンス | 使い方 |
|---|---|---|
| 田中コーパス・Tatoeba の日本語の文（[tatoeba.org](https://tatoeba.org)） | CC BY 2.0 FR | 出題の文と学習の文。`nazori/webapp/sentences*.json` と `datasets/` の文は、ここから選んだ |
| [zenz-v2.5](https://huggingface.co/Miwa-Keita/zenz-v2.5-small) | CC BY-SA 4.0 | 日本語 LLM の元のモデル（このリポジトリには入れていない） |
| [FUTO Swipe](https://huggingface.co/datasets/futo-org/swipe.futo.org) | MIT | 英語の本物のなぞり。読み取り部の事前学習と、`datasets/japanese-swipe-stitched/` の線の元（許諾文は [`LICENSE-FUTO-swipe.txt`](datasets/japanese-swipe-stitched/LICENSE-FUTO-swipe.txt)） |
| [RealPersonaChat](https://github.com/nu-dialogue/real-persona-chat) | CC BY-SA 4.0 | 会話の文。読み取り部などの追加学習と、`datasets/japanese-swipe-p01/` の出題の一部 |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) b4846 | MIT | iPhone の中での言語モデルの計算。`nazori-ios/Frameworks/` に同梱（許諾文は [`LICENSE-llama.cpp.txt`](nazori-ios/Frameworks/LICENSE-llama.cpp.txt)） |
