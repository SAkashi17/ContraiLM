# ContraiLM の学習と評価

ContraiLM は、ローマ字をなぞった線から日本語の読みと漢字かな交じり文を出します。ここでは学習と評価の手順を説明します。精度や速度、誤りの内訳は[なぞり入力の性能診断](../../reports/なぞり入力の性能診断.md)にまとめています。

## 最終評価版（X）と iPhone 高速化版

| 役割 | 構成とコード |
|---|---|
| 線を読み取る | 会話文を加えて学習し、本人の単語の線で仕上げた読み取り部（EC1）を使います。採用版の学習手順は [run_night15.sh](run_night15.sh) の「① 読み取り部 EC1」です。 |
| 読みと文を出す | [make_model.py](../../nazori-ios/onphone/make_model.py) で 4 モデルの言語モデルとつなぎ部の重みを平均し（Mall）、言語モデルを 8 ビットに変換します。 |
| 候補を選ぶ | [iPhone 側の実装](../../nazori-ios/OnDevice/SentenceReader.swift)では、幅 16 で読みを探し、上位 4 件までの読みを文にします。最終評価版は長い文も辞書を使い、iPhone 高速化版は 1 位の読みが 15 かな以上なら辞書を省きます。 |

実験で使う略号は[モデル名の対応表](../../README.md#モデル名の対応表)、端末での使い方は[iPhone 版の README](../../nazori-ios/README.md)を参照してください。

## 隣接キーの取り違えを減らす実験

[隣接キーの対照学習の結果](../../reports/なぞり入力_隣接キーの対照学習.md)に、最終評価版と通常の追加学習を含む比較をまとめました。実験用の重みと集計値は `results/adjacent_contrast/` に分けています。iPhone のモデルは更新しません。

同じローカルの学習データ、開発用の記録と実行ファイルがある Mac で、次のように再現できます。`--run` には未使用の名前を指定します。初回の実験名は `paired` です。

```bash
cd nazori/llm
source ~/venvs/nazori/bin/activate
python -m unittest test_adjacent
python train_adjacent.py --device mps --run repeat01
python replay_adjacent.py --run repeat01 X ctc_mean contrast_mean
python eval_adjacent.py --run repeat01
```

読み取り部だけなら Swift の再生を省き、最後に `--encoder-only` を付けます。各実験の `ctc_mean.pt` が通常の追加学習、`contrast_mean.pt` が隣接キーの対照学習です。それぞれ単独で推論できる重みです。

### 隣接キーを取り違えやすい軌跡の合成

[重点合成と対照学習の結果](../../reports/なぞり入力_隣接キーの重点合成.md)では、前回の対照学習と、同じ文脈で隣接キーが 1 字だけ違う語を使う 2 条件を比べています。[合成器](synth_adjacent.py) は 1 バッチにつき 6 組の綴りを引き、同じ語を通常の軌跡と、通過・行き過ぎ・境界へのずれを含む軌跡で描きます。両条件とも X のコピーから同じ対照損失で学習します。

上の手順で作った `repeat01` の結果を再利用する場合は、`nazori/llm` で次を実行します。初回の実験名は `focused`、比較元は `paired` です。

```bash
python train_adjacent.py --device mps --focus --run repeat02
python replay_adjacent.py --run repeat02 targeted_mean matched_mean
python eval_adjacent.py --run repeat02 --previous repeat01
```

`matched_mean.pt` は語の選び方をそろえた通常合成版、`targeted_mean.pt` は重点合成版です。前回と同じ開発用の線、辞書、言語モデル、Swift の実行ファイルを使います。実際の入力の集計は `summary.json` の `encoder`、`golden_real`、`short_all` にあります。合成した線の 2 択テストは `synthetic_check` に分けています。

### 隣接キー周辺の動きの測定

[実際の指の動きと合成の差](../../reports/なぞり入力_実際の指の動きと合成の差.md)では、本人の線と同じ綴りから通常合成・重点合成の線を各 5 回作って比較しました。手元の開発用の記録、X の重み、`focused` の Swift の結果を使います。次の順で `nazori/llm` から実行できます。

```bash
python -m unittest test_key_motion test_adjacent
python diag_key_motion.py --workers 3
python summarize_key_motion.py
python plot_key_motion.py
```

測定量と集計値は `results/adjacent_geometry/`、図は `reports/なぞり入力_キー周辺の動き.png` に出力します。入力した文や生の座標を集計ファイルに保存しません。

<a name="adjacent-timing"></a>

### h・g から a へ通過するときの減速位置と時間

[減速を変えた場合の結果](../../reports/なぞり入力_減速位置と時間の合成.md)では、前回の重点合成と同じ語、同じ折れ線を使います。[時刻の合成器](timing_adjacent.py)は前後の進行方向の差が 45° 以内の h・g だけで、最も遅くなる位置と 0.25 キー幅にかける時間を変えます。対照損失は両条件で共通です。

上の実験の `repeat01` と `repeat02` を比較元にする場合は、次のように実行します。初回の実験名は順に `paired`、`focused`、`timing` です。

```bash
python -m unittest test_key_motion test_adjacent
python check_timing.py
python check_timing.py --matched
python train_adjacent.py --device mps --focus --timing --run repeat03
python replay_adjacent.py --run repeat03 timed_mean targeted_mean
python eval_adjacent.py --run repeat03 --previous repeat01 --timing --focused repeat02
```

`check_timing.py` は学習用の語で線の形と減速を検査します。`--matched` は前節の測定記録があるときに使い、開発用の綴りで同じ折れ線の変更前後を比べます。学習結果は新しい実験名の下に保存します。`targeted_mean.pt` が前回と同じ方法で再学習した重み、`timed_mean.pt` が減速を変えた重みです。`--focused` を指定すると、前回保存した重点合成版（`previous_targeted`）の成績も併記します。

<a name="mixed-timing"></a>

### 従来と変更後の減速を半分ずつ混ぜる

[混合版の結果](../../reports/なぞり入力_減速パターンの混合.md)では、前節と同じ線を使い、対象の通過の約半分だけに新しい時間配分を適用しました。両方とも通過になる h・g の組には同じ種類の時間配分を選びます。片方だけが通過になる場合は別に数えます。実験名は `mixed` です。

```bash
python -m unittest test_key_motion test_adjacent
python check_timing.py --mix
python check_timing.py --mix-training
python train_adjacent.py --device mps --focus --timing --mix --run repeat04
python replay_adjacent.py --run repeat04 mixed_mean
python eval_adjacent.py --run repeat04 --previous repeat01 --timing --focused repeat02 --mix-from repeat03
```

上の例では、前節までの実験を `repeat01`、`repeat02`、`repeat03` としています。`--mix-training` は学習する 3 回分の重点合成を再生成し、配分と形を検査します。混合版の重みは `mixed_mean.pt` に保存されます。集計時は `--mix-from` で指定した前回の従来版と今回の比較用モデルの重みが一致することを確認し、前回の両条件の Swift の結果を再利用します。

<a name="ha-ga-scores"></a>

### 「は／が」だけを誤った 6 文の採点

[6 文のスコア分析](../../reports/なぞり入力_はとがの6文のスコア分析.md)では、混合版の開発用 180 文から該当例を抽出し、軌跡と読み、表記、辞書の点差を分けました。手元の `mixed/swift/mixed_mean` の重みと結果、Mac 用の llama フレームワーク、開発用の記録を使います。Swift の一時コピーに計測処理を追加します。

```bash
python diag_ha_ga.py build
python diag_ha_ga.py run
python diag_ha_ga.py summarize
```

結果は `results/adjacent_contrast/ha_ga/` に保存されます。`scores.json` の順位 0 は候補外です。`summary.json` の差は正解から元の 1 位を引いた値で、`forced_pair` は両方の読みを固定して再採点した比較です。

### 言語モデルで隣接キーの 1 文字に対照損失を加える

[今回の結果と 6 文の変化](../../reports/なぞり入力_言語モデルの隣接キー対照学習.md)をまとめました。混合版の読み取り部を固定し、同じ合成入力で通常の追加学習と対照損失を加えた追加学習を比べます。読みの 1 位正解は学習前 135 文、通常学習 105 文、対照学習 107 文でした。最終評価用の重みはそのままです。

手元の Mac 用環境で、このディレクトリから実行します。前節の混合版、`paired/swift/X` の開発用再生結果、[元の 4 モデル](lm_adjacent_model.py)、Mac 用の Swift の採点プログラムと量子化ツールを使います。保存した実験名は `kana` です。再実行時は未使用の名前を指定します。

```bash
python -m unittest test_lm_adjacent test_adjacent test_key_motion
python lm_adjacent_model.py
python train_lm_adjacent.py --device mps --run repeat_kana
python export_lm_adjacent.py --run repeat_kana
python export_lm_adjacent.py --run repeat_kana --replay
python eval_lm_adjacent.py build --run repeat_kana
python eval_lm_adjacent.py pairs --run repeat_kana
python eval_lm_adjacent.py summary --run repeat_kana
python verify_lm_adjacent.py --run repeat_kana
python diag_lm_transfer.py --run repeat_kana
```

`results/lm_adjacent/<実験名>/` の `ce_mean.pt` が通常学習、`focus_mean.pt` が対照学習の LoRA 差分です。`swift/` 以下に統合後のモデルと再生結果、`summary.json` に正解数と 6 文の点差、`verification.json` に再変換の検算、`overlap.json` に学習例と開発用の読みの一致件数、`transfer.json` に順位の変化と一筆での次トークン予測を保存します。

### 学習前の言語モデルを教師にした KL 制約

[KL 制約の結果](../../reports/なぞり入力_言語モデルのKL制約.md)では、前節と同じ混合版から、最大の学習率を 1/10、ステップ数を 1/3 にした対照学習を 2 条件で行います。`gentle_mean` は学習率とステップ数を変えた対照学習、`kl_mean` はさらに対象の 1 文字以外で教師の予測に近づける条件です。前節の `kana` の結果を比較に使います。

保存した実験名は `teacher_kl` です。以下の再実行では、空いている実験名を指定してください。

```bash
python -m unittest test_lm_adjacent test_adjacent test_key_motion
python train_lm_adjacent.py --device mps --run repeat_kl --lr 1e-5 --steps 40 --kl-weight 2
python export_lm_adjacent.py --run repeat_kl
python export_lm_adjacent.py --run repeat_kl --replay
python eval_lm_adjacent.py build --run repeat_kl
python eval_lm_adjacent.py pairs --run repeat_kl
python eval_lm_adjacent.py summary --run repeat_kl
python verify_lm_adjacent.py --run repeat_kl
python diag_lm_kl.py --run repeat_kl
python diag_lm_kl.py --run repeat_kl --training-pairs
python diag_lm_transfer.py --run repeat_kl
```

`results/lm_adjacent/<実験名>/` に学習結果を保存します。`--kl-weight` を正にすると、両条件に同じ対照損失を適用し、後者にだけ KL 制約を加えます。値を省くと前節の実験になります。`train_*.json` の最後の列は更新直前の学習入力で測った KL です。`drift.json` では開発用の実入力と正しい読みの接頭辞を使い、量子化前の予測分布が教師からどれだけ変わったかを集計します。通常の認識での正解数は `summary.json` で確認します。

## 実験記録の読み方

- 学習の流れは[初期の事前検証](#precheck)と [VM での学習](#vm)にまとめています。
- 文節ごとに指を離す制約をどう外したかは、[一筆入力の実験](#onestroke)と[合成の線の見直し](#synthesis)で説明しています。
- [ファイル一覧](#ファイル)には各プログラムの役割を、[12 月 16 日以降の実験](#recent)には個人に合わせた学習や誤りの分析に使うコードを載せています。

以下の「今のモデル」や所要時間は各実験当時のものです。初期のコマンドで作るのは事前検証用のモデルです。実行に必要な学習データ、重み、`results/` の記録は公開リポジトリに含まれません。

<a name="precheck"></a>

# なぞり→文モデル（事前検証）

研究計画書（`../../自由課題_なぞり入力_研究計画.md`）の 15 章「なぞり→文モデル」の事前検証（15.8）。
なぞりの軌跡を、音声 LLM と同じ構造で日本語 LLM（zenz-v2.5）に入れ、読み（カタカナ）と漢字かな交じり文を直接出す。

```
文節ごとのなぞり → 読み取り部（CTC で事前学習、止まりの特徴あり）→ つなぎ部（2点連結＋2層MLP）
  → [文節1][区切り][文節2]…  → zenz-v2.5（＋LoRA）→ 読み  漢字かな交じり文 </s>
```

**用語**：一体型（エンドツーエンド型）は、なぞりから文までを 1 つのモデルで行う方式。カスケード型は、読み取り部・辞書・言語モデル・かな漢字変換を順につなぐ方式（2026-12-11 の途中までは「つなぎ合わせ型」と書いていた）。なお「つなぎ部」は一体型の中の部品（読み取り部の出力を LLM に入る形に直す）で、カスケード型とは別のもの。

## 結果
`results/precheck_summary.md`（`python report_precheck.py` で作る）。
読み取り部どうしの比較（英語の実データでの事前学習）は `results/encoder_compare.md`（`python compare_encoders.py` で作る）。
文章モードの実データでの評価は `python eval_llm.py --ckpt results/llm_s3_small_long.pt --only_sentences`。
読み取り部を入れ替えて学習し直した なぞり→文モデル どうしの比較は `results/llm_compare.md`（`python compare_llm.py` で作る。CPU で約10分）。

## 実行方法（Mac の GPU。メモリが 16GB なので、GPU のメモリに上限を付ける）

```bash
source ~/venvs/nazori/bin/activate
cd nazori/llm
python corpus.py                       # 文の学習・評価データ（data/）。約10秒
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
python train_encoder.py --steps 10000  # 段階① 読み取り部（約40分）→ results/encoder.pt
python eval_encoder.py                 # 読み取り部＋辞書で P01 を推定（止まりあり・なし）
python train_llm.py --stage 2 --size small --steps 1500                                   # 段階②
python train_llm.py --stage 3 --size small --steps 4000 --init results/llm_s2_small.pt    # 段階③
python eval_llm.py --ckpt results/llm_s3_small.pt
python report_precheck.py
# まとめて実行: nohup bash run_precheck.sh > results/precheck.out 2>&1 &
```

上限を付けないと、長さの違うバッチごとに GPU のキャッシュがたまり、スワップで極端に遅くなった（2026-12-11）。

## 英語の実データでの事前学習（研究計画書 15.3）

FUTO Swipe（[futo-org/swipe.futo.org](https://huggingface.co/datasets/futo-org/swipe.futo.org)、MIT、英語 QWERTY の実際のなぞり 約94万件）で
読み取り部を先に学習し、日本語の合成で追加学習する。キー配置は webapp と同じ（段のずれ 0・0.5・1.5 キー）。

```bash
# 1. data/futo_raw/ に train.jsonl（5.16GB）・dev.jsonl（304MB）を置く（Hugging Face から）
python -I prep_futo.py                 # → data/futo_{train,dev}_*（約0.9GB, 約1分）。変換後は元の jsonl を消してよい
nohup bash run_pretrain_en.sh > results/pretrain_en.out 2>&1 &   # 約2時間
```

`train_encoder.py --data futo|mix|synth --init <読み取り部>` で、学習データと初期値を選ぶ。
`eval_encoder.py --ckpt <読み取り部>` で P01 を測る（→ `results/<名前>_real.json`）。
P01 は 217 回分しかないので、2〜3 ポイントの差は誤差の範囲（学習率がほぼ 0 の 20 ステップでも、全体の1位が 66.8% → 68.2% に動いた）。

## なぞり→文モデルを、別の読み取り部で学習し直す

```bash
nohup bash run_retrain_llm.sh > results/retrain_llm.out 2>&1 &   # 読み取り部1つにつき約2時間（段階② → ③ → 長い文 → 評価）
python compare_llm.py                                             # 基準（合成だけの読み取り部）と並べる
```

`train_llm.py --encoder <読み取り部>` で読み取り部を選ぶ（場所は学習結果のファイルに記録され、評価のときも同じものが使われる）。
`VARIANTS="名前:読み取り部のファイル名 …"` で対象を変えられる（既定は `enmix:enc_en_mix enft:enc_en_ft`）。
`eval_rescore.py` は、辞書の候補を出す CTC にも、そのモデルの読み取り部を使う。

## 少量の日本語の実データで、読み取り部を追加学習する

```bash
nohup bash run_finetune_real.sh > results/finetune_real.out 2>&1 &   # 3つの読み取り部 × 2方向で約1時間半
python compare_finetune.py                                           # 前後の比較 → results/finetune_compare.md（CPU で約10秒）
```

- `finetune_real.py --init <読み取り部> --train chunks|words --replay synth|mix --name <名前>`。`chunks` は文章モードの文節で学習して単語モードで測る。`words` はその逆。
- 1回のバッチは、実データ 25% と、もとの学習データ 75%（`--replay`。英語も混ぜて学習した読み取り部は `mix`）。
- ステップ数は、学習側の 2 割を取り分けて決める（測る側は見ない）。`--steps` で固定もできる。25 ステップでほぼ頭打ちになる。
- `eval_llm.py --only_sentences --encoder <読み取り部>` で、学習済みのなぞり→文モデルの読み取り部だけを差し替えて、文章モードを測る（つなぎ部と LoRA はそのまま）。
- 結果（P01）: 辞書ありの全体の1位が 66.8% → 73.7〜74.7%。組の2語の判定は 60〜66% のまま。差し替えた文モデルは実際の文で 15% → 25%。

## 復号：候補を複数出す、読み取り部の答えで暴走を抑える

```bash
python decode.py                                               # CTC の計算の自己検査
nohup bash run_decode.sh > results/decode.out 2>&1 &           # 合成の文と実データで比べる（約50分）
```

- `decode.py` の `beam_decode(model, tok, feats, device, beams=8, alpha=…, nbest=3)` が、読み＋文の候補を上位 3 件返す。
- `alpha` は、読み取り部（CTC）の点数の重み。読みを書いている間は「ローマ字の出だしが、なぞりに合っている度合い」、書き終えたら「読み全体の尤度」を足す。0 ならふつうのビーム探索。
- `eval_decode.py` は、α を合成の文で決めてから、合成の文と文章モードの実データで、貪欲法（これまで）と比べる。結果は `results/<モデル名>_decode.md`。
- 結果（P01 の文章モード 40 文、読みの一致）: 追加学習なしの読み取り部で 15.0% → 37.5%、P01 の単語モードで追加学習した読み取り部で 25.0% → 42.5%（α = 0.3）。効いたのは CTC の併用で、ビーム探索だけではほとんど変わらない。

## カスケード型を文で測る（一体型と比べる相手）

```bash
nohup bash run_cascade.sh > results/cascade.out 2>&1 &      # CPU で約40分（読み取り部 2 種類）
```

- `eval_cascade.py --encoder <読み取り部> --compare <eval_decode.py の json>`。読み取り部＋文節の辞書＋文節の 2-gram で文の読みの候補を 20 件作り、zenz（もとの重み）で変換して並べ直す。重みは合成の文で決める。
- 結果（P01 の文章モード 40 文、読みの一致）: カスケード型 45.0%／一体型 42.5%（追加学習あり）、35.0%／37.5%（追加学習なし）。互角。結果は `results/<読み取り部名>_cascade.md`。

## 組み合わせ（カスケード型の候補を、一体型で採点する）

```bash
nohup bash run_combine.sh > results/combine.out 2>&1 &      # 約30分（読み取り部 2 種類）
```

- `eval_combine.py --ckpt <一体型のモデル> --cascade <eval_cascade.py の json> --e2e <eval_decode.py の json>`。カスケード型の候補 20 件に、一体型の対数尤度を重み g で足して選び直す。
- 結果（P01 の文章モード 40 文、読みの一致）: 55.0%（追加学習あり）、52.5%（追加学習なし）。カスケード型だけ 45.0%／35.0%、一体型だけ 40.0〜42.5%／37.5%。設定をそろえたときの一体型の点数の上乗せは 2〜3 文で、40 文では偶然と区別できない（`results/combine_matched.json`）。

## 大きい日本語 LLM に候補を採点させる（学習なし）

```bash
nohup bash run_biglm.sh > results/biglm.out 2>&1 &      # 約35分。llm-jp-3 の 150m・440m・980m（Hugging Face、合計 約 3.2GB）が要る
```

- `eval_biglm.py --ckpt <一体型のモデル>`。カスケード型の候補 20 件の文に、大きい LLM の log P(文) を重み u で足す。候補と点数は `results/<モデル名>_cands.pkl` に保存して使い回す。
- 結果（P01 の文章モード 40 文、読みの一致）: カスケード型 45.0% → 55〜57.5%、一体型の点数も足すと最高 65.0%。LLM の大きさ（1.5 億〜10 億）はほとんど効かない。

## 学習の手順の無駄を直した学習し直しと、夜の間の実験

```bash
nohup bash run_retrain_fix.sh > results/retrain_fix.out 2>&1 &   # 約2時間45分（学習 1時間37分＋評価）
nohup bash run_night.sh > results/night.out 2>&1 &               # 前の実験が終わるのを待って始まる
nohup bash run_night2.sh > results/night2.out 2>&1 &
```

- `run_retrain_fix.sh`: 段階③を、最初から長い文も含めて 7500 ステップ回す（これまでは 4000 ステップのうち 1500 ステップ分しか使われていなかった）。できるモデルは `results/llm_s3_small_en_mix_rw_fix.pt`。
- 結果（P01 の文章モード 40 文、読みの一致）: 一体型だけで 40.0% → 45.0%（カスケード型と同じ値。差は偶然と区別できない）。組み合わせは 57.5%。
- `run_night.sh`: つなぎ部と LoRA に、本物のなぞり（P01 の単語モード 217 件）を混ぜて追加学習する（`finetune_llm_real.py`、約 52 分）。そのあと復号の比較と組み合わせを測る。できるモデルは `results/llm_s3_small_en_mix_rw_fix_real.pt`。
- 結果: 効果は見えなかった（一体型だけで 45.0% → 37.5%、+1／−4、p=0.38。組み合わせは 57.5% のまま）。主のモデルは `_fix` のままにする。
- `run_night2.sh`: 一体型が自分で出した候補を、大きい日本語 LLM で選び直す（`eval_decode_biglm.py`。カスケード型の候補も辞書も使わない）。
- 結果: 一体型だけで 45.0% → 55.0%（+4／−0、p=0.125。合成の 200 文では 58.5% → 74.0〜75.5%、p<0.001）。候補の中に正解の読みがある 22 文はすべて当たり、上限は候補の側にある。
- `eval_decode_biglm.py` の `--batch`（既定 16）は、大きい LLM に一度に入れる文の数。48 だと、長い候補があるときに Mac のメモリが足りなくなった。

## 読みを先に決める復号（2 段のビーム探索）

```bash
nohup bash run_decode2.sh > results/decode2.out 2>&1 &      # 約35分。保存済みのモデルだけを使う（通信しない）
```

- `decode2.py`: 段 1 で読みだけを探して、読みの違う候補を 8 件まで集める。段 2 で、読みごとに文を付ける。`python decode2.py` で、2 文だけ動かして、これまでの候補と見比べられる。
- `eval_decode2.py --ckpt <一体型のモデル>`: これまでのビーム探索＋CTC と、同じ文どうしで比べる。α と候補の並べ方（読みの点数だけ／読み＋文の点数）は合成の 100 文で決める。候補は `results/<モデル名>_e2e2_cands.pkl` に保存する。
- `eval_decode_biglm.py --ckpt <モデル> --cands results/<モデル名>_e2e2_cands.pkl`: その候補を大きい LLM で選び直す（結果は `*_decode2_biglm`）。
- 結果（`_fix`）: 1位は変わらない（合成 58.5%、P01 の 40 文で 45.0%）。合成の文では上位3件に正解の読みが入る割合が 72.0% → 80.5%。実際の文では候補の中の正解が 22 → 23 文で、ほとんど増えない（残りの誤りは読み取り部の読み違い）。大きい LLM で選び直すと 55.0〜57.5%。

## 文章モードの本物のなぞりが、読み取り部に効くか（文ごとの交差検証）

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python cv_sentence_adapt.py      # 約13分。results/cv_sentence_adapt.{json,md}
```

- P01 の 40 文を 5 つに分け、測る文以外の文節を単語モードの 217 件に足して読み取り部を追加学習し、残りの文で測る。対照は、単語モードだけで同じステップ数。
- 結果: 読み取り部だけなら、文節の文字誤り率が確かに下がる（200 ステップで 0.155 → 0.134、p=0.001）。一体型に差し替えただけでは、文の読みの一致は良くならない（37.5〜40.0%）。差し替えの値はステップ数で 35.0〜45.0% と動くので、効果を文で確かめるには、つなぎ部と LoRA の学習し直しが要る。
- プロセスの終了を `pgrep -f <スクリプト名>` で待つと、待っているシェル自身に一致して終わらないことがある。ログの「書き出し:」の行を待つ方が確実。
- モデルの読み込みで止まるとき（CPU が 0% のまま進まない）は、Hugging Face への通信待ち。保存済みのモデルだけを使うには、先頭に `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` を付けて実行する（例：`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 nohup bash run_night2.sh > results/night2.out 2>&1 &`）。

## 文章モードの実データの確認（なぞりが途中で切れている文）

```bash
python check_real_sentences.py      # results/real_sentence_check.{json,md}（共通の 40 文）
python check_real_sentences.py --which eval2   # 測るための追加の 100 文（集めたあと）。train も同じ
```

- 文章モードの収集アプリは、指を離すたびに次の文節へ進む。文節の途中で指が離れると、残りが記録されない。
- P01 の 40 文のうち 7 文が該当し、ほとんど当たらない（7 文のうち、最後の 1 文字だけが切れた 1 文は、のちに大きい LLM の選び直しで当たった。残りの 6 文はどの方式でも当たっていない）。なぞりがそろっている 33 文に限ると、一体型 54.5%、カスケード型 54.5%、組み合わせ 69.7%。
- 主な結果は全 40 文の値で報告する。33 文の値は参考。

<a name="vm"></a>

## VM（Azure の T4）で学習する

LLM を大きくする実験（zenz-v2.5-medium、310M）は VM で行う。Mac での準備は済み。VM の起動と停止は Azure Portal で本人が行う。

```bash
# 1. Mac で：コードと小さなデータを VM に送る（VM を起動してから）
bash vm_sync.sh
# 2. VM で（ssh aiexp）：最初の 1 回だけ、環境を作る（PyTorch など約 3GB をダウンロード）
cd ~/nazori/llm && bash vm_setup.sh
# 3. VM で：まず速さとメモリだけを測る（約 10 分。LLM の重み 約 0.8GB をダウンロード）
tmux new -s nazori
BENCH_ONLY=1 bash run_vm.sh 2>&1 | tee -a results/vm.out
# 4. VM で：本番（small と medium を、同じ読み取り部・同じ手順で学習して評価）
bash run_vm.sh 2>&1 | tee -a results/vm.out        # Ctrl-b d で離れる。戻るときは tmux attach -t nazori
# 5. Mac で：結果を回収する。そのあと Azure Portal で VM を「停止済み（割り当て解除）」にする
bash vm_fetch.sh
```

- CUDA では混合精度（fp16 の autocast と GradScaler）を使い、勾配チェックポイントは切る（`train_llm.py --amp`、`--grad_ckpt`）。読み取り部は fp32 のまま計算する。Mac での動作は変わらない。
- 学習結果には読み取り部の場所が記録されるが、別のマシンで学習した結果でも、同じ名前のファイルを `results/` から探す（`swipe_llm.resolve_encoder`）。
- `bench_vm.py` は、1 ステップの時間、GPU メモリ、データ作りの速さを測り、本番の時間を見積もる。混合精度で飛ばされたステップが多いときは、そのモデルは fp16 に向かない。
- 利用上限は月ごと（2026 年 12 月は $1,294.4）。数時間使ったら Azure Portal で利用額の増え方を確かめる。

### VM で言語モデルの大きさを比べる（`run_vm_size.sh`。2026-12-14）

本物の一筆では、読み取り部が同じキーの連続をほとんど読めない。言語モデルを大きくすると文脈で直せるかを、zenz-v2.5 の small と medium で、同じ読み取り部（`os1_enc_rw`）・同じ手順（今のモデル `_fix` と同じ：段階② 1,500 回 → 段階③ 7,500 回）で比べる。
評価は、合成の文（`eval_onestroke.py run`）、本物の文章モード 40 文（`eval_decode.py`）、本物の一筆 24 文（`eval_pilot.py`）、合成の文での比較（`compare`）。

```bash
# 1. Mac で（VM を起動してから）：コード・データ・zenz-small の重みを送る（約 440MB。DEST=<フォルダ> で、この Mac の中に写して確かめられる）
bash vm_sync_os.sh
# 2. VM で（ssh aiexp）：最初の 1 回だけ、環境を作る（PyTorch など約 3GB をダウンロード）
cd ~/nazori/llm && bash vm_setup.sh
# 3. VM で：まず速さとメモリだけ（約 10 分）
tmux new -s nazori
BENCH_ONLY=1 bash run_vm_size.sh 2>&1 | tee -a results/vm_size.out
# 4. VM で：本番（初回に zenz-v2.5-medium の重み 約 0.8GB をダウンロード）
bash run_vm_size.sh 2>&1 | tee -a results/vm_size.out
# 5. Mac で：結果を results/vm/ に回収する。そのあと Azure Portal で VM を「停止済み（割り当て解除）」にする
bash vm_fetch_os.sh
```

- 2026-12-14 に、VM の代わりに Mac の中のフォルダへ写し、`MINI=1`（数ステップ・数文・CPU）で、写す → 測る → 学習 → 合成の文で測る → 本物の一筆 → 比較 まで通ることを確かめた（本物の文章モード 40 文の段は、文の数を減らせないので MINI では回さない）。
- small と medium は、どちらも VM で学習・評価する（Mac の結果とは比べない。計算の細かい違いが混ざるため）。
- 結果の名前：`llm_s2_<大きさ>_os1encrw_vm`・`llm_s3_<大きさ>_os1encrw_vmfix`、`os1_eval_sz_<大きさ>_os1encrw`、`os1_pilot_P01ab_size_os1encrw`、`os1_compare_size_os1encrw`。

**medium の再挑戦（2026-12-15）**：先頭の記号（`LEAD=ctx`）を置いた medium は学べるようになったが、small 用の学習率（3e-4）では開発用の値が途中で揺れ、small より良くならなかった。段階③ の学習率だけを 1e-4 にして、small と medium を VM で回す。

```bash
bash vm_sync_os.sh                                   # Mac で：Mac で学習した段階② の重み（results/projfix/llm_s2_*_leadctx_mac.pt）も送る
LEAD=ctx LR3=1e-4 S2FROM=mac BENCH=0 bash run_vm_size.sh 2>&1 | tee -a results/vm_size.out   # VM で（tmux の中で）
bash vm_fetch_os.sh                                  # Mac で回収
```

- 足した設定（既定はどれもこれまでと同じ）：`LR3`（段階③ の学習率。既定 3e-4）、`S2FROM=mac`（段階② を回さず、Mac の段階② の重みから始める。既定 vm）、`BENCH=0`（速さの測定を飛ばす。既定 1）。
- 名前には印が付く（例 `llm_s3_medium_os1encrwleadctxlr1e4s2mac_vmfix`、`os1_eval_sz_medium_os1encrwleadctxlr1e4s2mac`）。
- 学習率の選び方は、測る前に決めた：大きさごとに、開発用の文の読みの一致（いちばん良かった値）が高い方（Mac の 3e-4 か、VM の 1e-4）を選び、その組み合わせで大きさを比べる。本物のなぞりの成績を見てから選び直さない。Mac と VM の違いは残る。
- 2026-12-15 に、Mac の中のフォルダへ写し、`MINI=1 LEAD=ctx LR3=1e-4 S2FROM=mac BENCH=0 SIZES=small` で最後まで通ることを確かめた（段階③ の重みに lr 1e-4・lead ctx・Mac の段階② が記録され、段階② の重みは全部読めた）。

<a name="onestroke"></a>

## 一筆入力の実験 1（文節の区切りなしで、一文を 1 本でなぞる。合成だけ）

この節は準備時点の記録です。実施後の数値は[一筆入力 実験 1 の結果](../../reports/一筆入力%20実験1%20の結果.md)にあります。

これまでは、文節ごとに指を離してなぞる入力だった。一筆入力は、一文を最後まで 1 本でなぞる。実験 1 は、合成の軌跡だけで、読み取り部と一体型を一筆に合わせて学習し直し、今のモデルと比べる（研究計画書 `../../自由課題_なぞり入力_研究計画_第2版.md`）。このフォルダには、その準備（プログラムと検査）が入っている。長い学習と、測る文の評価は、まだ回していない。

作るときの仕様、点検と検査の記録、所要時間の実測、下見の結果は `../../reports/一筆入力 実験1 準備の記録/` にある。

下見（2026-12-13。学習なし。監視用の 100 文、合成、α=0.5）: 今のモデル（`_fix`）の読みの一致は、文節ごと 57/100 → 一筆 27/100（+6／−36、p < 0.001）、途中で 1 回離す 23/100、2 回離す 27/100。文字誤り率は 4.1% → 15.9%。今のモデルは一筆では大きく落ちる（本番の測る文 `m1`・`m2` には触れていない）。

何が違うか:
- 綴りは、文全体の読みをつないでから、1 回だけローマ字にする（文節ごとに直すと、文節の終わりの「ん」「っ」で綴りが変わる）。
- 合成は、合成器（`synth_stroke`）を 1 回だけ呼ぶ。`../common/synth2.py` は変えていない。
- 途中で指が離れた形も作る。文全体の綴りを 1〜2 か所で切り、切れ端ごとに合成する（切る位置は、文節の境目とは限らない）。
- 長さの上限は 1,024 フレーム（1 本・1 文）。超えた例は、切り詰めずに外して、数える。評価では外さない（印を付ける）。
- 区切りの埋め込みは「指が離れた」印として使う。一筆では 0 個、離れた形では離れた回数だけ入る。モデルのコードは変えていない。

### 条件

| 条件 | 読み取り部 | 一体型の重み |
|---|---|---|
| A | 今の読み取り部（`results/enc_en_mix_rw.pt`） | 今のモデル（`results/llm_s3_small_en_mix_rw_fix.pt`） |
| B0 | 新しい読み取り部 | A と同じ（読み取り部を差し替えただけ） |
| B-llm（`Bllm`） | A と同じ | `_fix` から、形を混ぜて N 更新 |
| 対照（`ctrl`） | A と同じ | `_fix` から、文節ごとだけで N 更新（上限も種も B-llm と同じ） |
| B-both（`Bboth`） | 新しい読み取り部 | `_fix` から、形を混ぜて N 更新 |
| 新しい読み取り部の対照（`ctlnew`） | 新しい読み取り部 | `_fix` から、文節ごとだけで N 更新 |

- 新しい読み取り部は、`enc_en_mix`（P01 で調整する前）から、長いなぞりを混ぜて K 更新し、そのあと今と同じ P01 の 50 ステップ（`finetune_real.py`）をかけたもの。
- P01 の 50 ステップは、長いなぞりを 1 本も見ない。そこで、長いなぞりを忘れたかどうかを、前もって決めた基準で判定する（段 `encmon`）。忘れていたら、代わりの手段（長いなぞりを復習に入れた 50 ステップ。段 `rwl`）の読み取り部を使う。どちらを使うかは `os1_enc_choice.json` に残る。B0・B-both・`ctlnew` は、必ず同じ読み取り部を使う。
- 形の割合の既定は、一筆 50%・1 か所で離れる 15%・2 か所 10%・文節ごと 25%（`one:0.5,lift1:0.15,lift2:0.1,chunk:0.25`）。単語（3 割）は今のまま。
- 任意の条件: `noise`（軌跡の種を変えた A。雑音の床）、`seeds`（対照を別の種でもう 1 回）、`ctrl_old`（これまでの道の対照）、`encctl`（長いなぞりを入れない読み取り部）、`real40`（P01 の実際の 40 文）。

評価の条件（入力の形）:

| 条件 | 中身 |
|---|---|
| `chunk` | 文節ごと（これまでと同じ軌跡。`eval_decode.py` と同じ） |
| `one` | 一筆 |
| `lift1`・`lift2` | 途中で 1 回・2 回、指が離れる（続きは、次のキーから始める） |
| `lift1r`（参考） | 離れたあと、前の切れ端の最後のキーに置き直して続ける |
| `cut1`（参考） | 一筆の軌跡そのものを、途中で 2 本に切る（動いている途中で離れ、同じ場所から続ける） |
| `onep`（参考） | 一筆の軌跡に、後から 1〜3 か所の止まり（0.2〜0.8 秒）を入れる |

参考の条件は、評価だけに使う（学習には入れない）。測る文は、評価用の 800 文を重ならない組に分けて使う: 主 `m1`（0〜199）、副 `m2`（400〜599）、α を決める `alpha`（700〜799）、監視 `mon`（200〜299 と 600〜699）、予備（300〜399）。設定を決めるときに見るのは `mon` だけ。

### 実行方法

```bash
cd nazori/llm
bash run_onestroke.sh                  # 使い方を表示する（何も回さない）
bash run_onestroke.sh test             # 自己検査と後方互換の検査（CPU で 12 分ほど）
bash run_onestroke.sh smoke            # モデルを使う検査と、全部の段の小さい実行（CPU で 25 分ほど）
bash run_onestroke.sh bench            # 1 ステップの時間とメモリ、所要時間の見積もり（QUICK=1 なら入口の確認だけ）
bash run_onestroke.sh plan             # 決めごとを固定する（測る文を見る前に 1 回だけ）→ results/onestroke/os1_plan.json
bash run_onestroke.sh A                # 今のモデルを測る（学習なし）
bash run_onestroke.sh enc rw encmon rwl enceval      # 新しい読み取り部を作って、選んで、測る
bash run_onestroke.sh Bllm ctrl                      # 読み取り部は今のまま、一体型を学習して測る
bash run_onestroke.sh B0 Bboth ctlnew                # 新しい読み取り部で
bash run_onestroke.sh compare          # 対応のある比較 → results/onestroke/os1_compare_exp1.md
# まとめて（bench と A を先に通してから）: nohup caffeinate -i bash run_onestroke.sh all >> results/os1_all.out 2>&1 &
# 変数は前に書く（plan を作ったあとの段にも、同じ値を付ける）: K=6000 TAG=k6000 bash run_onestroke.sh plan
```

- 時間の目安（2026-12-13 に `bench` で測った値。Mac M3・16GB。K=4,000、N=2,500）: 読み取り部 約 26 分、一体型 1 本 約 40 分 × 4 本、評価 1 モデル 44〜56 分 × 6、合わせて 7.6〜8.7 時間。`CORE=1` なら 5.4〜6.4 時間（一体型 3 本、評価 5 モデル）。幅の上の値は、共通の α での測り直し（`--also_alpha`）を最大に見たもの。読み取り部の学習の MPS のメモリは、最大 6.3GB だった。K や N を変えたら、`bench` で測り直す。
- `test`・`smoke`・`bench`・`plan` 以外の段は、始めに、変数（K・N・学習率・形の割合・種・札）が plan と同じことを確かめる。違えば止まる。plan がなければ動かない。
- 段ごとに、出力がすでにあれば飛ばす（上書きしない）。飛ばす前に、残っている出力の設定が plan と同じことを確かめる。違えば止まる。
- `TAG=<札>`: この実行が作る全部の名前の終わりに `_<札>` が付く。**plan を作り直すとき（K や N を変えるなど）は、必ず札を変える**。前の出力は消さない。**出力先 `OUT` を変えるときも、札を変える**（P01 の追加学習の出力 `results/os1_enc_rw<札>.pt` の名前は、札だけで決まる。同じ札の出力が別の出力先の実行のものなら、どの段も始めに止まる）。
- `CORE=1`: `ctlnew` と参考の条件を外した形。plan を `CORE=1` で作ったときだけ使える。
- `MINI=1`: 全部の段を数分で通す小さい形（3 更新・3 文・CPU。測る文は `mon`）。出力は `$SCRATCH/mini/onestroke`。道が通ることを見るためのもので、値に意味はない。
- `DRY=1`: コマンドを表示するだけで、実行しない。長い実行の前に、引数を目で確かめる。
- 変数の渡し方: コマンドの前に書く（`K=6000 TAG=k6000 bash run_onestroke.sh plan`）。plan に入る変数（`K`・`N`・`LR_ENC`・`LR_LLM`・`FORMS`・`JA_MIX`・`SEED`・`SETS`・`TAG`・`CORE`）と `OUT`（出力先）は、**plan を作ったあとのどの段にも、同じ値を付ける**（違えば止まる）。`K`・`N`・`OUT`・`TAG`・`SEED` は短い名前なので、シェルに別の用途の値が残っていないことを確かめる（段 `plan` が、既定と違う変数を表示する）。
- `SEED`（既定 1）: 学習の種。`SEED2`（既定 2）: 任意の段 `seeds` で、対照をもう 1 回学習するときの種（`SEED` と同じなら止まる）。
- `CMP=<名前>`（既定 `exp1`）: 比較の名前（`os1_compare_<名前>`）。途中で 1 回比べたあと、結果が増えてから比べ直すときは、名前を変える（`CMP=exp1b`）。残っている比較が、今ある結果と違う組み合わせを比べたものなら、段 `compare` は飛ばさずに止まる。
- `RETRY=1`: 学習が途中で止まった段（終わりの記録がなく、`.pt`・`.log` が残っている）を、その段だけ回し直す。残りは消さずに `$OUT/broken_<時刻>/` に移し、同じ設定で `_fix`（読み取り部は `enc_en_mix`）から学習し直す（途中の重みは使わない）。付けなければ、その段は止まる。**前の実行が動いていないことを確かめてから付ける**（同じ名前の学習が動いていれば止まる）。P01 の追加学習（段 `rw`）には効かない: `results/os1_enc_rw<札>.pt` があるのに `_finetune.json` がないとき（記録を書く前に止まった）は、その `.pt` を人が別の場所に移してから回し直す。
- `SCRATCH`（既定 `${TMPDIR:-/tmp}/nazori_onestroke`）: `test`・`smoke`・`bench` と `MINI=1` の出力先。既定の場所は、macOS が数日で片づける。見積もり（`bench`）の結果を残したいときは、`SCRATCH=<残す場所>` を付ける（`results/` の下は不可）。
- 長い実行の前に: `bench`（`QUICK` なし）でメモリと時間を見る → `plan` → `A` だけを回して、これまでの値との突き合わせ（`--check_against`）が通ることを確かめる → `all`。例の `>>` は、止まったあとに同じ行で回し直しても前のログを消さないため。`caffeinate -i` は、操作しない時間が続いても Mac がスリープしないようにする。**ふたを閉じるとスリープして止まるので、実行中はふたを閉じない。電源につないでおく。**
- 見積もりで K や N を変えるのは、plan を作る前。plan を作ったあとで変えるなら、新しい札の plan を作り、学習はどの条件も最初から回し直す。
- 学習率は余弦で 0 まで下がるので、学習の曲線は終わりで必ず平らになる。「終わりでまだ下がっているか」では、更新数が足りているかを判断できない。中ほど（更新の 4〜6 割）の `mon` の成績の傾きか、N を変えた 2 本の `mon` の値で判断する。

### 出力の場所

- `results/onestroke/` の下に、`os1_` で始まる名前で書く（これまでの結果と混ざらない）。同じ名前があれば、始める前に止まる。
  - `os1_plan.json`（決めごと）、`os1_eval_<名前>.json`・`.md`（評価）、`os1_enceval_<名前>.json`・`.md`（読み取り部だけの評価）、`os1_compare_<名前>.json`・`.md`（比較）
  - `os1_enc.pt`・`os1_llm_<条件>_s<種>.pt`（重み）と、その横の `.log`・`_history.json`・`_lengths.jsonl`（長さの記録）・`_manifest.json`（実験の記録）
  - `os1_enc_rw_inputs.json`（P01 の追加学習が読んだ実データの記録）、`os1_enc_choice.json`（選んだ読み取り部）、`os1_eval_access.log`
- 例外は、出力先を選べない既存のスクリプトが書くもの。どれも `results/os1_*` という新しい名前になる: `finetune_real.py` の `os1_enc_rw*.pt`・`_finetune.json`、任意の段 `encctl` の `os1_encctl_rw*`、任意の段 `real40` で `eval_decode.py` が書く `os1_llm_…_decode.json`・`.md`。
- 重みのファイルの形式は変えていない。実験の記録（引数、初期の重みと読み取り部の sha256、コードの sha256、外した数など）は、横の `_manifest.json` に入る。

### 引数の意味

`train_llm.py`（足した 5 つ。付けなければ、これまでと同じ動き）:

| 引数 | 既定 | 意味 |
|---|---|---|
| `--forms` | 空 | 文の入力の形の割合（例 `one:0.5,lift1:0.15,lift2:0.1,chunk:0.25`）。空なら、これまでの道 |
| `--max_stroke_frames` | 256 | なぞり 1 本のフレーム数の上限。`--forms` のときだけ使う。一筆の実験では `--max_stroke_frames 1024 --max_sent_frames 1024` |
| `--save` | `best` | `last` なら、最後の更新の重みを保存する |
| `--out_dir` | 空 | 出力先。空なら `results/` |
| `--overwrite` | なし | `--forms` のとき、同じ名前の出力があっても上書きする |

`train_encoder_os.py`（読み取り部を、長いなぞりを混ぜて学習する）: `--init`（もとの読み取り部）、`--name`、`--steps`、`--lr`・`--warmup`・`--sched`、`--p_futo`（英語の実データの割合）、`--ja_mix`（日本語の合成の中の割合。`short`＝今と同じ単語・文節、`span`＝続いた 2〜3 文節、`whole`＝文全体、`piece`＝離れた形の切れ端）、`--max_frames`（既定 1,024）、`--cost`・`--max_batch`（バッチは「件数 × 長さ² ≤ 128×384²」で区切る）、`--real words`（P01 の単語モードを各バッチに混ぜる。代わりの手段）。`--ja_mix short:1 --max_frames 256` にすると、これまでの `train_encoder.py --data mix` と同じ学習になる。

`eval_onestroke.py`:
- `run`: 一体型を測る。`--ckpt`（重み）、`--encoder`（読み取り部を差し替える）、`--tag`（名前）、`--plan`。評価の設定（文の組、条件、種、α の候補、ビーム幅）は plan から読む。コマンドで別の値を書くと止まる（`--offplan` を付けると進むが、結果に「plan と違う設定」の印が付く）。`--check_against` は、これまでの `eval_decode.py` の結果と突き合わせる。`--pilot` は、試し画面の記録を読む。
- `enc`: 読み取り部だけを測る（LLM を使わない）。`--encoders`、`--sets`（既定は `mon`）。
- `compare`: 対応のある比較。`--runs A=…,Bboth=…`、`--plan`。比べる前に、各結果の設定を plan と照合する。役の名前（`A`〜`ctlnew`）で渡す結果・読み取り部だけの評価・選んだ記録は、**渡した plan そのもので測ったもの**でなければ止まる（判定の幅・文の範囲・主な比較の表を、測ったあとに作った plan で差し替えられないようにする）。新しい読み取り部を使う役があれば、`--enc_runs` がなくても、`--enc_choice` から読み取り部の学習の記録を照合する。
- `--check_against` は、最初の組が `m1`（`eval_decode.py` が測った、評価用の文の先頭 200 文）で、ビーム幅が同じ（8）ときだけ意味がある。文の番号とビーム幅そのものは照合していない（照合するのは、文の数と読みの一致）。`run_onestroke.sh` は、段 `A`（`_fix` と、その `_decode.json`）でだけ使う。
- `plan`: 決めごとを固定する。`guard`: 設定の照合（`run_onestroke.sh` が呼ぶ）。

### 注意

- `train_llm.py --forms` では、`--encoder` を必ず書く（`--init` は読み取り部を引き継がない）。名前（`--name`）と学習率（`--lr`）も必ず書く。書かなければ、モデルを読み込む前に止まる。
- 種は 0 以外にする（既定は 1）。再現するには、`--workers`（子プロセスの数）も同じにする。
- 評価するのは、最後の更新の重み（`--save last`）。途中で止まった学習の重みは、評価の入口で止まる。学習が途中で止まったら、`RETRY=1` を付けてその段だけ回し直す（残りは `broken_<時刻>/` に移る）か、札を変えて最初から回し直す。
- plan を作り直したら、札（`TAG`）を変える。同じ名前の出力は、設定が違えば止まる。
- 既存のモデルに `eval_decode.py`・`eval_llm.py` を当てると、既存の結果を上書きする。`run_onestroke.sh` は、既存のモデルにはこの 2 つを呼ばない。
- 一筆の記録を `../webapp/data/traces/` に置かない（既存の読み込みが、単語モードの記録として拾う）。
- `../webapp/data/traces/` に記録が増えていると、P01 の追加学習（段 `rw`）は止まる（`enc_en_mix_rw` を作ったときと同じ 217 件で調整するため）。
- 英語の実データで外した数は、数えていない（256 フレームを超える割合だけを、1 回測って記録している）。
- 測る文（`m1`・`m2`）に触る入口は、plan がなければ動かない。検査と見積もりは、測る文を復号しない。

### 結果の読み方の注意

- 主の 200 文（`m1`）は、最小対の語を含む文だけ。短い文（6〜10 かな）は 5 文だけ。学習は 1 回ずつ。
- 文節ごとの条件は、綴りの食い違い（文節の終わりの「ん」と、まれに「っ」）で少し不利になる。食い違う文を除いた値も並べてある。
- 一筆の合成は、ためらいと書き始めの押さえが少ない（1 文あたり 0.86 → 0.2 回、3.0 → 0.7 回）。実際の一筆では、次の語を思い出す所で止まるかもしれない。`onep` の値で、止まりに弱くなっていないかを見る。
- 離れた形は仮定つき（次のキーから続ける、きれいに区切り直した入力）。離れるほど 1 本が短くなり、今の読み取り部が見てきた長さに戻る。**読み取り部が今のままのモデルで `lift` ＞ `one` になっても、「離れに強い」という意味ではない。** 「最長の 1 本が 256 フレーム以下／超」で分けた表と、`cut1`・`lift1r` の値を見る。
- 評価用の文の約 2 割は、学習用の文と文節 1 つだけ違う。条件どうし・モデルどうしの比較は偏らないが、絶対の値（学習に使っていない文で ○%）は甘く出る。`near_train` を除いた値も並べてある。
- H1（B-both 対 A）は、読み取り部・更新数・入力の形の 3 つが同時に違う「合計の差」。一筆に合わせた学習の効果は、H2（B-llm 対 対照）と H5（B-both 対 `ctlnew`）で見る。
- `m1` の文節ごとの値は、`_fix` と復号の方法を選ぶときに何度も見た値で、A が少し良く出ている側にある。「文節ごとが落ちない」（H4）は、`m1` と `m2` を分けた値も見る。
- 文字誤り率は 2 通り出る: 合計（編集の数の合計 ÷ かなの数の合計）と、文ごとの平均（これまでの `eval_decode.py` と同じ。α を決めるのはこちら）。
- `os1_compare_*.md` の「事後」は、測る前に plan に書いていなかった比較（または、設定が plan と違う結果を使った比較、`--allow_diff_traj` で進めた、軌跡が違う文のある比較）。
- 「モデルどうし」の表の向きは「新 対 基準」（+a は新だけ正解）。plan の表にある組は plan の向き（`Bllm 対 ctrl`、`Bboth 対 ctlnew`）、ほかは役の並びで前が基準・後が新。「主な比較」の印は、向き・条件・組（`m1`／`m2`）が plan の表の行と合うものだけに付く。
- 「共通の α」は、どのモデルも同じ α（`--also_alpha 0.5`）で測った値（参考。判定にも Holm の補正にも使わない）。主な比較 H1・H2・H5 と「モデルどうし」に並ぶ。測るのは最初の組だけなので、H4（`m1`＋`m2`）では、値のある組だけの値になる。
- H4 の「どちらとも言えない」は、落ちたとも落ちていないとも言えない、という意味。幅（既定 −5 ポイント）は plan で固定する。区間の半幅は、およそ 1.96×√(入れ替わる文の数)÷文の数。400 文で入れ替わる文が 80 文なら約 4.4 ポイントで、本当の差が 0 でも「落ちていない」と出るのは 6 割ほど（120 文なら約 5.4 ポイントで 4〜5 割）。幅を変えるなら、測る文を見る前に、`mon` の文で入れ替わる文の数の見当を付けてから、`python -B eval_onestroke.py plan --margin <ポイント> …`（ほかの引数は、段 `plan` が表示するものと同じ）で plan を作る。入れ替わる文が 10 未満なら「区間なし」（+0／−0 でもこうなる。+a／−b の数そのものを見る）。

### 検査

```bash
python -B test_onestroke.py --out_dir <書いてよい場所>                 # 速い自己検査（モデルなし。CPU で 5 分ほど）
python -B test_onestroke.py --with_model --out_dir <書いてよい場所>    # モデルを使う検査（M1〜M5）も
python -B test_backcompat.py --backup ~/Downloads/人工知能演習_控え_2026-12-13/nazori --work <書いてよい場所>   # 後方互換（控えと比べる）
```

- どれも pytest は使わない、ふつうのスクリプト。1 つでも不合格なら終了コード 1。出力は、渡した場所にだけ書く（`results/` には書かない）。
- `test_backcompat.py` は、変えないはずのファイルが控えと同じこと、`train_llm.py` と、この README が「足しただけ」であること、データ生成の指紋が同じこと、これまでの道の学習が同じ重みになることを確かめる。
- `bash run_onestroke.sh smoke` は、モデルを使う検査のあと、`run_onestroke.sh` の全部の段を、表示だけの形（`DRY=1`）と小さい形（`MINI=1`）で通す。

<a name="synthesis"></a>

## 本物の線に近づけた合成（`realsynth.py`・`run_realsynth.sh`。2026-12-14）

一筆入力の実験 0（P01 の本物の一筆 24 文）で、本物の線は合成からの見込みより読めず、実験 1 で効いた「一筆を混ぜた学習」の効きも見えなかった。
本物と合成の線を、読み取り部が見る形（0.25 キーごとの格子）で比べると、合成の「時間の作り方」が本物と違っていた
（本物はほとんどのキーで少し止まり、最後のキーでも止まる。重なる文字だけが長く止まるのは単語モードだけ。キーの間のためらいが合成の約 2 倍）。

- `realsynth.py`：道のりは `common/synth2.py` と同じ作り方で、時間だけを作り直した合成器（`synth_stroke_real`・`random_style_real`・`synth_sentence_real`）。
  数（`RealConfig`）は、P01 の単語モード 217 本と文章モードの文節 133 本に合わせた。一筆の 24 文は、合わせるのには使わず、確かめにだけ使った。
  `common/synth2.py` は変えていない。
- 学習のプログラムに `--synth real` を足した（`train_encoder_os.py`、`train_llm.py --forms`）。既定は `v1`（これまでの合成）で、
  既定のままなら、これまでと同じ学習になる（`test_backcompat.py` の BC3〜BC5 で、重みが完全に同じことを確かめた）。
  `onestroke.py` の `synth_form`・`LongStrokeSamples`・`MixLongSamples`・`MixedFormSamples` にも `synth` を足した（既定は `v1`）。
- `run_realsynth.sh`：実験 1 と同じ手順・設定で、合成器だけを `real` にして学習し直し、本物のなぞりで測る（段 `enc`・`rw`・`B0r`・`Breal`・`pilot`・`real40`・`compare`）。
  出力は新しい名前（`os2_*`、`os1_eval_B0r`・`os1_eval_Breal_s1`、`os1_pilot_P01ab_real`、`os1_compare_real1`）。
  段 `real40` は `eval_decode.py --n_test 20` で、`results/<重みの名前>_decode.json` に書く（`run_onestroke.sh` の段 `real40` と同じ名前になる。合成の文の数だけが違う）。

```bash
DRY=1 bash run_realsynth.sh all        # コマンドだけを表示
nohup bash run_realsynth.sh all > results/os2_all.out 2>&1 &
```

## つなぎ部の出口で大きさをそろえる（`--proj ln`、`projnorm.py`・`run_projfix.sh`。2026-12-14）

VM で medium を small と同じ手順で学習したら、読みを学べなかった（学習中の文の読みの一致 61%、small 95%）。
回収した重みで測ると、つなぎ部が出すベクトルの 1 個あたりの長さが、言葉の埋め込みの約 118 倍（段階② の後。small は約 7.6 倍）に膨らんでいた。
`--proj ln` は、つなぎ部の最後に LayerNorm を置き、言葉の埋め込みの要素の標準偏差を掛けて、大きさを言葉の埋め込みにそろえる。

```bash
python train_llm.py --stage 2 --size medium --proj ln ...              # 段階②
python train_llm.py --stage 3 --size medium --proj ln --init <段階② の重み> ...   # 段階③（--init と --proj の形が違うと止まる）
bash run_projfix.sh 2>&1 | tee -a results/projfix/run.out             # Mac で段階② だけ比べる（STAGES="ml sl"、出力は results/projfix/）
python projnorm.py <重み> …                                            # つなぎ部が出すベクトルの大きさを測る
```

- 既定の `--proj plain` は、これまでと同じ（後方互換の検査で、重みが完全に同じことを確かめた）。
- 重みのファイルには、引数として形が残る（`ck["args"]["proj"]`）。`eval_llm.load` がそれを見て、同じ形に組み立ててから重みを読む。評価のスクリプトには何も足さなくてよい。
- 掛ける値は、LLM の言葉の埋め込みから毎回計算する（重みのファイルには入れない）。
- **結果（2026-12-15、Mac の段階②）：効かなかった。** medium の開発用の文の読みの一致は 33.6%（これまで、VM）→ 29.9%、small は 48.8% → 41.8%。使わないこと（記録として残す）。詳しくは `reports/一筆入力 言語モデルの大きさ VM の結果.md` の追記。

## 文の先頭に決まった記号を置く（`--lead ctx`、`projnorm.py`・`run_lead_night.sh`。2026-12-15）

これまでは、なぞりのベクトルが文の先頭（位置 0）に来ていた。`--lead ctx` は、その前に zenz の文脈の記号（U+EE02。3 個のトークン）の埋め込みを置く。
並びは [文脈の記号][なぞり…][入力の記号] 読み [変換の記号] 文 となり、zenz の「文脈つき」の入力の形で、文脈の場所になぞりが入る形になる。
`--lead bos` は、先頭に `<s>` を 1 個置く（比べるために用意しただけで、まだ回していない）。

```bash
python train_llm.py --stage 2 --size medium --lead ctx ...                       # 段階②
python train_llm.py --stage 3 --size medium --lead ctx --init <段階② の重み> ...   # 段階③（--init と --lead の形が違うと止まる）
bash run_projfix.sh 2>&1 | tee -a results/projfix/run.out                       # 段階② の比較（STAGES="mc sc mp"）
nohup bash run_lead_night.sh >> results/projfix/night.out 2>&1 &                # 段階③ と評価（SIZES="small medium"）
LEAD=ctx bash run_vm_size.sh                                                    # VM で回すとき（名前に leadctx が付く）
```

- 既定の `--lead none` は、これまでと同じ（後方互換の検査で、重みが完全に同じことを確かめた）。
- 重みのファイルに `ck["args"]["lead"]` が残り、`eval_llm.load` がそれを見て同じ形に組み立てる。評価のスクリプト（`eval_decode.py`・`eval_onestroke.py`・`eval_pilot.py` など）には何も足さなくてよい。
- 置く埋め込みは LLM の言葉の埋め込みそのもの（学習しない。重みのファイルにも入れない）。
- **結果（2026-12-15）**：段階②（つなぎ部だけ 1,500 回）で、開発用の文の読みの一致が medium 37.7% → 48.6%（同じ Mac）、small 48.8%（VM）→ 77.4% と大きく上がった。ただし small は段階③（7,500 回）まで学ぶと差が消えた（95.2% 対 95.5%。本物の文章モード 40 文 17 対 16、本物の一筆 24 文 12 対 11）。medium の段階③ の結果は報告の追記を見る。詳しくは `reports/一筆入力 言語モデルの大きさ VM の結果.md`。

## 読みを直した学習の文と、文節をまとめてなぞる形（`fix_readings.py`・`--forms merge`・`run_merge.sh`。2026-12-15）

**読みの間違い**：学習の文（田中コーパス）の読みは、`corpus.py` が単語を 1 つずつ、前後を見ずに辞書（UniDic）で引いて付けていた。そのため「お父さん → おちちさん」「言う → ゆう」「日曜日 → にちようひ」「外国人 → がいこくにん」「六時 → ろくとき」などの間違いが、無作為に読んだ文の 7〜8% にあった。
`fix_readings.py` が、規則と語の表で直した版を新しいファイル（`data/sentences_train_r2.jsonl`・`words_r2.jsonl`）に作る。直した文は 6,308／112,501（5.6%）。直したあとに無作為の 300 文を読むと、残りは 6 文（2.0%、95% の範囲 0.7〜4.3%。この 6 つも規則に足した）。
元のファイルと評価の文（`sentences_test.jsonl`。直すと変わるのは 800 文中 43 文）は変えていない。変えた組の一覧は `data/fix_readings_r2.md`。収集の見本で読みが間違っていた pool の 14 文は `webapp/sentences_skip.json` に書き、今後は出題しない。

**文節をまとめる形**：本物の記録（続けてなぞる 40 文）では、離した 64 か所のうち 63 か所が文節の切れ目で、線 1 本は平均 1.70 文節だった。`--forms` に `merge` を足した：文ごとに「切れ目で離す割合」を 0.1〜0.9（`--merge_p`）から引き、文節の切れ目だけで離す（合成の平均は 1 本 1.63 文節）。
`--p_iphone 0.5` は、半分の例を iPhone の配置（2 段目を半キーずらさない）のキーをねらって合成し、`iphone_to_v1` で学習の配置に直して使う。どれも既定はこれまでと同じで、評価の決めごと（`FORMS`・`os1_plan.json`）も変えていない。

```bash
python fix_readings.py --tag r2                      # 直した文を作る（済み）
bash run_merge.sh                                    # merge と、対照の chunk を、同じ直した文で学習し直して測る（条件と比べ方はスクリプトの頭）
```

2026-12-15 に、CPU で 3 回だけの学習が最後まで通ることを確かめた。本番の学習はまだ。

## 英語の本物の線の継ぎ合わせと、言語モデルの学習し直し（2026-12-15）

英語の本物のなぞり（FUTO）をキーごとに切り出してつなぎ、ローマ字の線を作る（`stitch.py`）。読み取り部の誤りは、本物の文の線 281 本で 15.3% → 12.9% に減った（`results/stitch/結果.md`）。

```bash
python stitch.py build                         # 部品の表 data/stitch_units.npz（約 200MB、40 秒ほど）
python export_stitch_dataset.py                # 公開用に 1 万文分を固定して書き出す（../../datasets/japanese-swipe-stitched/）
bash run_stitch.sh                             # 読み取り部：今の合成・継ぎ合わせ・＋行き過ぎ の 3 条件（Mac）
python eval_stitch.py A=results/st_enc_v1_rw.pt C=results/st_enc_stitcho_rw.pt    # 本物の文の線 281 本での誤り
python eval_pairs.py C=results/stitch/st_enc_stitcho.pt                          # きて／きって のような組の区別
bash vm_sync_os.sh                             # 次の VM の準備（部品の表と読み取り部 C も送る）
bash run_stitch_lm.sh                          # VM：言語モデルの側を、継ぎ合わせの線で学習し直す（S 対 N、約 1 時間 40 分）
```

- 線の作り方の名前（`--synth`）：`stitch`＝継ぎ合わせ、`stitcho`＝＋折り返しの行き過ぎ、`stitchod`＝＋重なる文字での止まり。`train_encoder_os.py` と `train_llm.py --forms` で使える。
- 長音「-」を含む線などで部品が足りないときは、その線だけ今までの合成で作る（文節で約 1%、文全体で約 3%）。
- 決め方：`results/stitch/言語モデル_決め方.md`、`results/doubles/決め方.md`、`results/cap/決め方.md`。

## ファイル
| ファイル | 内容 |
|---|---|
| `../common/synth2.py` | 改良版の合成器。文節を1本の滑らかな軌跡にし、曲がり具合とキーごとの減速で速さを決める。重なる文字で確率的に止まる・減速する・何もしない。P01 の速さ（中央値 毎秒約15キー分）とキーの種類ごとの所要時間に合わせた |
| `feats.py` | 特徴量（31次元＋止まり）。止まりは「次の点に進むまでの時間 ÷ ストロークの中央値」の対数。長く止まった点は複製して、CTC が重なる文字を出せるようにする。`no_dwell=True` で止まりを消す（反実仮想テスト用） |
| `corpus.py` | 田中コーパスから文（文節に分割、読みとローマ字つき）と単語を作る。文章モードの出題文は除く |
| `encoder.py` | 読み取り部のモデル（畳み込み＋Transformer 6層、約230万パラメータ）と学習データ |
| `train_encoder.py` | 段階①（CTC、目標は重複を縮めない綴り） |
| `eval_encoder.py` | 読み取り部＋辞書で P01 を推定（比較の基準） |
| `swipe_llm.py` | なぞり→文モデル（つなぎ部・区切り・zenz・LoRA）、学習データ、生成と採点 |
| `train_llm.py` | 段階②（つなぎ部だけ）・段階③（＋LoRA） |
| `eval_llm.py` | 事前検証の評価（P01、合成の評価用の文、止まりの反実仮想、別の文の軌跡を入れる検査） |
| `report_precheck.py` | 表と図 |
| `run_precheck.sh` | 全部を順に実行 |
| `prep_futo.py` | FUTO Swipe（英語の実データ）を、キー単位の座標と秒の時刻に直して小さな形式にする |
| `compare_encoders.py` | 読み取り部どうしを、辞書なしの綴りの一致・文字誤り率・誤りの型・基準との対応のある比較で比べる |
| `run_pretrain_en.sh` | 英語の実データで事前学習 → 日本語の合成で追加学習（半々の混合／合成だけ）→ P01 で比べる |
| `eval_rescore.py` | 読み取り部＋辞書の上位 20 語を、なぞり→文モデルの点数で並べ直す（カスケード型） |
| `run_retrain_llm.sh` | 英語で事前学習した読み取り部で、なぞり→文モデルを学習し直して評価する |
| `compare_llm.py` | 学習し直した なぞり→文モデル を P01 の単語モード・文章モードで基準と比べる（対応のある検定つき） |
| `finetune_real.py` | P01 の実データで読み取り部を追加学習する（学習と測るデータは別の課題。ステップ数は学習側の取り分けで決める） |
| `run_finetune_real.sh` | 3つの読み取り部を2方向で追加学習し、文モデルに差し込んで測るところまで |
| `compare_finetune.py` | 追加学習の前後を比べる（最小対の内訳、組の2語の判定、読み取り部どうしの差、文章モード） |
| `decode.py` | 復号。ビーム探索で候補を上位 N 件出す。読み取り部（CTC）の出だしの確率を足して、なぞりに合わない読みを途中で落とす |
| `eval_decode.py` | 貪欲法／ビーム探索／ビーム探索＋CTC を、合成の文と文章モードの実データで比べる（1位と上位3件） |
| `run_decode.sh` | 上の比較を、追加学習した読み取り部を差し込んだモデルと、差し込まないモデルで実行する |
| `eval_cascade.py`・`run_cascade.sh` | カスケード型（読み取り部＋文節の辞書＋文節の 2-gram＋LLM の並べ直し）を文で測り、一体型と対応のある比較をする |
| `run_retrain_rw.sh` | P01 の単語モードで追加学習した読み取り部で、なぞり→文モデル（small）を学習し直して評価する |
| `eval_combine.py`・`run_combine.sh` | 組み合わせ（カスケード型の候補を一体型で採点）を測り、単独の方式と対応のある比較をする |
| `eval_biglm.py`・`run_biglm.sh` | 大きい日本語 LLM（学習なし）に候補の文の自然さを採点させ、大きさ違いで比べる |
| `finetune_llm_real.py` | つなぎ部と LoRA に、本物のなぞり（P01 の単語モード）を混ぜて追加学習する |
| `run_retrain_fix.sh`・`run_night.sh`・`run_night2.sh` | 手順の無駄を直した学習し直しと、そのあとに続けて回す実験 |
| `eval_decode_biglm.py` | 一体型が自分で出した候補を、大きい日本語 LLM の点数で選び直す |
| `decode2.py`・`eval_decode2.py`・`run_decode2.sh` | 読みを先に決める復号（読みの違う候補を集めてから、読みごとに文を付ける）と、その評価 |
| `cv_sentence_adapt.py` | 文章モードの本物のなぞりを読み取り部の追加学習に足すと、同じ人のほかの文で良くなるかを、文ごとの交差検証で確かめる |
| `check_real_sentences.py` | 文章モードの実データで、なぞりが文節の途中で切れている文を見つける（モデルは使わない） |
| `bench_vm.py` | 学習の速さ・GPU メモリ・データ作りの速さを測り、本番の時間を見積もる |
| `vm_sync.sh`・`vm_setup.sh`・`run_vm.sh`・`vm_fetch.sh` | VM への転送、環境づくり、学習と評価、結果の回収 |
| `requirements-vm.txt` | VM に入れるライブラリ（torch は別に CUDA 版を入れる） |
| `onestroke.py` | 一筆入力の実験 1 の部品：文全体の綴り、一筆・離れた形の合成、長さの上限と文脈の長さ、評価用の軌跡（参考の条件 `cut1`・`onep` を含む）、学習データ（形を混ぜる）、読み取り部のバッチ（件数 × 長さ²）、試し画面の JSON の読み込み |
| `runlog.py` | 実験の記録：ファイルと重みの sha256、実行の記録（`_manifest.json`）、フォルダの控え |
| `train_encoder_os.py` | 読み取り部を、長いなぞり（文全体・続いた文節・切れ端）を混ぜて学習する。`--real words` は、P01 の単語モードを混ぜた短い追加学習（代わりの手段） |
| `eval_onestroke.py` | 一筆入力の評価：測る（`run`）、読み取り部だけ（`enc`）、対応のある比較（`compare`）、決めごとの固定（`plan`）、設定の照合（`guard`） |
| `bench_onestroke.py` | 一筆入力の実験 1 の、1 ステップの時間とメモリを測り、所要時間を見積もる |
| `run_onestroke.sh` | 一筆入力の実験 1 を、段ごとに回す（検査 `test`・`smoke`、見積もり `bench`、`plan`、各条件、`compare`。小さい形 `MINI=1`、表示だけの形 `DRY=1`） |
| `vm_sync_os.sh`・`run_vm_size.sh`・`vm_fetch_os.sh` | VM で言語モデルの大きさ（small・medium）を比べる：転送、学習と評価、回収（2026-12-14） |
| `realsynth.py`・`run_realsynth.sh` | 本物の線に近づけた合成器と、それで学習し直して本物のなぞりで測る実行スクリプト（2026-12-14） |
| `eval_pilot.py` | 一筆の試し（実験 0。`webapp/server.py --pilot` の記録）をまとめる：初回で最後までなぞれた数（2 通りの数え方）、線そのものでの確かめ、やり直しの理由、時間、途中で終わった線がどこまで進んでいたか。実験 1 の各条件のモデルにも読ませる（重み・読み取り部・α は、実験 1 の結果に書いてあるものをそのまま使う）。`--synth N` は、同じ 12 文の合成の一筆を N 回ぶん作って読ませる（比べる相手） |
| `projnorm.py`・`run_projfix.sh` | つなぎ部の出口で大きさをそろえる形（`train_llm.py --proj ln`）と、その大きさを測る道具。Mac で段階② だけを比べる実行スクリプト（2026-12-14） |
| `run_lead_night.sh` | 先頭に文脈の記号を置いた形（`train_llm.py --lead ctx`。部品は `projnorm.py`）を、Mac で段階③ まで学習し、VM の small と同じ評価で測る（2026-12-15） |
| `eval_multi.py` | 続けてなぞる収集（webapp の `--collect_os --os_multi`、記録の形式 v2・iPhone の配置）の記録をまとめる：線の本数・消した線・やり直し・時間・つなぎ目の続け方・モデルの読み（2026-12-15） |
| `fix_readings.py`・`run_merge.sh` | 学習の文の読みの間違いを直した版を作る道具と、それを使って「文節をまとめてなぞる形」で学習し直す実行スクリプト（2026-12-15） |
| `eval_gboard_type.py` | Gboard と同じ作りの方式（読み取り部＋文節の辞書＋n-gram）を、ContraiLM と同じ読み取り部・同じ 40 文で測る（2026-12-17） |
| `test_onestroke.py`・`test_backcompat.py` | 一筆入力の実験 1 の自己検査と、後方互換の検査（控えのプログラムと比べる） |

<a name="recent"></a>

### 2026-12-16 からあとに足したもの

どれも、結果を見る前に決め方を `results/<名前>/決め方.md` に書いてから動かした（`results/` はこのリポジトリに入っていない）。使い方は各ファイルの先頭にある。

| ファイル | 内容 |
|---|---|
| **現行キーボード版の分析と比較実験** | |
| `diag_lm.py`・`diag_alpha.py` | 正解の読みが候補に残ったかを調べ、線の点数の重みを変えた効果を交差検証する |
| `diag_adjacent.py`・`diag_doubles.py`・`diag_ctc_pairs.py` | 隣のキーの取り違えと同じ文字の読み落としを調べ、綴りを 1 文字変えたときの CTC の点を比べる |
| `finetune_personal.py`・`run_mac_ec2.sh` | 本人の練習用の線を追加した読み取り部（EC1_pr）と、学習時間を延ばした読み取り部（EC2）をそれぞれ作る |
| `rerank_eval.py` | 現行版の候補を別の言語モデルで並べ直す。合成の線で重みを決め、効果がなければそこで終える |
| `nazori-ios/compare/final_run.py` | 最終評価用の 100 文と短い言葉 50 個で、現行版・比較用の旧版・iOS 標準を比べる。以下の「新しい 100 文」はそれ以前に集めた開発用の文 |
| **新しい 100 文と、本物の線での確かめ** | |
| `eval_new100.py` | 新しい 100 文（`nazori-ios/compare/new_data`）で、モデルどうしと iOS 標準の読みを比べる（`check`・`run`・`judge`） |
| `enc_new100.py`・`why_wrong.py` | 同じ 100 文を、読み取り部だけで読んだときの文字の誤りと、外れた文の最初の原因 |
| `rerank_new100.py` | S の候補を、大きい LLM（llm-jp-3-150m）で選び直す |
| `eval_real.py`・`wide.py` | iPhone で集めた本物の線（続けて・一筆）を読んで並べる。`wide.py` は新しい読み方（幅 32）で本物の 180 文を読む |
| **大きい LLM の選び直しを覚えさせる（蒸留）** | |
| `distill.py`・`distill_judge.py` | 選び直しの力をモデルに覚えさせる学習と、その採点 |
| `distill_r2.py`・`distill_x.py`〜`distill_x4.py` | `distill.py` を、2 周目・別の読み取り部・別の学習の文・前の文つきで使うための薄い入口 |
| `teacher_size.py` | 先生（大きい LLM）の大きさで、選び直しの伸びしろが変わるか |
| **読み取り部の学習の工夫** | |
| `train_pairs.py` | 止まった時間だけが違う線の組を混ぜて学習する |
| `train_joint.py`・`joint_x.py` | 読み取り部の固定をはずし、言語モデルの側と一緒に学習する |
| `train_enc_more.py`・`train_enc_corpus.py` | `train_encoder_os.py` の入口：大きい読み取り部や、学習の線を広くずらす試し（`NAZORI_AUG=wide`）／別の学習の文で学習する |
| `finetune_sent.py`・`person_eval.py` | 本人の文の線で読み取り部を少しだけ追加学習し、学習に使っていない文で測る |
| `soup.py`・`ens_eval.py` | 重みの平均と、読み取り部を複数使う読み方 |
| **読み方（探し方）の設定** | |
| `tune_T.py`・`verify_T.py` | 読み方の設定を合成の文で選び、別の文で確かめる |
| `tune2.py`・`tune2_hit.py`・`tune_demo.py`・`bench_demo.py` | 速い探し方の試しと、デモ用の設定・速さ |
| `words2.py` | 単語での物差し |
| **止まりと、指の位置のずれ** | |
| `dwell_rescore.py` | 止まった時間を、候補を選ぶときに直接使う（学習なし） |
| `shift_check.py`・`shift_sent.py` | 隣のキーへの読み違いが、指の位置の決まったずれのせいかを調べる |
| **日常の文・会話・前の文** | |
| `day_judge.py` | 日常の文を混ぜた学習（D1）を S と比べる |
| `conv_eval.py`・`conv_judge.py` | 短い言葉と会話の文の物差しと、会話の文を混ぜた学習の判定 |
| `ctx_model.py`・`ctx_eval.py` | 前の文（入力欄のカーソルより前）をモデルに渡す部品と、それが手がかりになるかの物差し |
| `kkc_eval.py` | なぞりの学習をしたモデルが、もとの「かな → 漢字かな交じり文」の変換にも使えるか（iPhone のふつうのローマ字入力のため） |
| **道具** | |
| `cmp.py` | 読んだ結果どうしを並べて比べる |
| `run_night3.sh`〜`run_night15.sh`、`run_pairs.sh`・`run_distill*.sh`・`run_day.sh`・`run_ctx.sh`・`run_dwell.sh`・`run_cap.sh`・`run_enc_vm.sh`、`vm_sync_distill.sh` | VM や Mac で続けて回した実験の手順。先頭の数行に、何のための計算か・決め方の場所・動かし方がある |
| `run_precheck2.sh`・`run_precheck3.sh` | 事前検証（`run_precheck.sh`）の続き |

zenz-v2.5 は CC BY-SA 4.0。LoRA の重みを配布する場合は同じライセンスを継承する。
