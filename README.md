# ContraiLM：ローマ字のなぞりから日本語の文へ

人工知能演習（2026 年度）の自由課題。スマホのキーボードでローマ字をなぞった線から、日本語の文（読みと漢字かな交じり文）を直接出すモデル **ContraiLM**（CONtinuous TRAjectory Interpretation Language Model）と、それを iPhone の中だけで動かす他社製キーボードの試作です。

```
なぞりの線 → 読み取り部（CTC で事前学習）→ つなぎ部 → 日本語 LLM（zenz-v2.5 ＋ LoRA）→ 読み・漢字かな交じり文
```

なぞりから文までを 1 つのモデルで行う End-to-End 型です。比べる相手として、読み取り部・辞書・言語モデル・かな漢字変換を順につなぐカスケード型も作りました（コードの中では、End-to-End 型を「一体型」や `SwipeLLM` と書いている所があります）。

## フォルダ

| 場所 | 中身 |
|---|---|
| [`nazori/rq1/`](nazori/rq1/) | RQ1：日本語ローマ字と英語の、なぞりの線の曖昧さの比較（学習なし） |
| [`nazori/decoder/`](nazori/decoder/) | 推定器：SHARK2（学習なしの比較手法）と CTC のモデル |
| [`nazori/webapp/`](nazori/webapp/) | なぞりを集める Web アプリと、推定のデモ |
| [`nazori/llm/`](nazori/llm/) | ContraiLM の学習と評価（カスケード型・一筆入力・合成の線の作り方を含む） |
| [`nazori/common/`](nazori/common/) | 共通部品：キー配置、かなとローマ字、合成の線 |
| [`nazori-ios/`](nazori-ios/) | iPhone の他社製キーボード。読み取りは iPhone の中だけで行う（通信なし） |
| [`reports/`](reports/) | 実験の報告書と、先行研究の調べ |

使い方は、それぞれのフォルダの README にあります。

## 載せていないもの

- 学習と評価のデータ（発表者本人のなぞりの記録を含む）、学習済みのモデル、計算結果（各フォルダの `data/`・`results/`）、iOS のビルド結果。
- そのため、各 README の `results/…` へのリンクは、このリポジトリでは開けません。コードも、データとモデルがないとそのままでは動きません。iOS のアプリは `nazori-ios/Model/` の重みがないと組み立てられません。

## 結果について

数字は [`reports/`](reports/) と各フォルダの README にあります。本物のなぞりでの評価と iOS 標準のキーボードとの比較は、どれも**発表者 1 人分**のなぞりで、iOS 標準との比較はシミュレータで測ったものです。

## 動かすための準備

```bash
python3.12 -m venv ~/venvs/nazori
source ~/venvs/nazori/bin/activate
pip install -r nazori/requirements.txt
```

VM（GPU）で学習するときの手順は [`nazori/llm/README.md`](nazori/llm/README.md) にあります。

## 使ったデータとソフトウェア

| もの | ライセンス | 使い方 |
|---|---|---|
| 田中コーパス・Tatoeba の日本語の文（[tatoeba.org](https://tatoeba.org)） | CC BY 2.0 FR | 出題の文と学習の文。`nazori/webapp/sentences*.json` は田中コーパスから選んだ文 |
| [zenz-v2.5](https://huggingface.co/Miwa-Keita/zenz-v2.5-small) | CC BY-SA 4.0 | 日本語 LLM の元のモデル（このリポジトリには入れていない） |
| [FUTO Swipe](https://huggingface.co/datasets/futo-org/swipe.futo.org) | MIT | 英語の本物のなぞり。読み取り部の事前学習（入れていない） |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) b4846 | MIT | iPhone の中での言語モデルの計算。`nazori-ios/Frameworks/` に同梱（許諾文は [`LICENSE-llama.cpp.txt`](nazori-ios/Frameworks/LICENSE-llama.cpp.txt)） |
