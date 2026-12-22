# iOS 標準のローマ字キーボードとの比較

## どのモデルと入力を比べたか

ここでの iOS 標準の値は、本人 1 人の線をシミュレータに送った結果です。[現行キーボード版の性能診断](../../reports/なぞり入力の性能診断.md)とは、モデルと評価に使った線の組み合わせが違います。

| 実験 | 自作モデル | 状況 |
|---|---|---|
| 12 月 15 日の 104 文・16 日の追加 100 文 | 初期の Mac 版（`ours.py`） | 下記の比較結果。追加 100 文は後に開発用の 180 文に含めた |
| 12 月 18 日の短い入力 250 件 | 初期の端末版（`R3_G` ＋ `LL1`、幅 12） | [判定と注意点](設計_短い言葉.md)。読みの 1 位が iOS 148 件、自作 205 件 |
| 最終評価用の別の 100 文と短い言葉 50 件 | [最終評価版と比較用の旧版](../../README.md#モデル名の対応表)（`X` と `S`） | 2026 年 12 月 19 日の診断時点で未収集。探索を広げた版（`X_wide`）は参考比較 |

**最終評価の設定は固定しています。** 12 月 19 日に iPhone で有効にした長い文の辞書省略は、`final_run.py` が使う `onphone/work/check` では無効です。`X` と `X_wide` は同じ `Mall_EC1` を使い、両方とも長い文にも辞書を適用します。

## 初期の Mac 版での結果

2026-12-15 に測り終えた。結果：文の読みが全部合ったのは、104 文のうち **iOS 18、一体型 41**。決めておいた判定では「一体型が上」。意味と弱い所は [報告書の 2.1](../../reports/iPhone%20キーボード%20実現の下調べ.md) に書いた。比べ方は [設計.md](設計.md)（iOS の結果を見る前に固定。印は `results/固定した時の印.txt`）。

2026-12-16 に、新しい 100 文で確かめ直した。結果：**iOS 25、一体型 35**（p＝0.12）。決めておいた判定では「**この文の数では分からない**」。文集の文では 7 対 17、日常の文では 18 対 18。報告書の 2.2 に書いた。比べ方は [設計_新しい文.md](設計_新しい文.md)（印は `results/固定した時の印_新しい文.txt`）。**104 文の結果だけを取り出して使わない。**

## ファイル
- 道具：`linesend.m`（線を時刻どおりにシミュレータへ送る）、`LineHarness/` と `ios.py`（読み・候補を取り出す）、`run_main.py`（本番）。
- 読み：`results/ios_run1.jsonl`（本番 104 文）、`ios_run2.jsonl`（全 124 文を逆の順番で）、`ios_shift.jsonl`（m2 を上下 5 pt）、`ios_loss.jsonl`（合成 120 本）、`ours*.jsonl`（一体型。`ours`＝決めた α、`ours_alpha05`＝全部 0.5、`ours_noP01`＝本人に合わせる前の読み取り部）。線の座標は入っていない。
- 採点：`score.py`（`results/score_*.json`）、`confirm.py`（揺れ・ずれ・変換の損）。`flags.json` と `variants.json` は先に固定した印と表記の表。
- `results/確かめ_*.jsonl`：読みが途中で切れた文（m2 の 2013）を調べた記録。線の始まりで約 0.65 秒止まったため、iOS が「o」の長押しとみなしていた。
- 新しい 100 文：`new_sentences.json`（文。`new_set.py` で作った）、`collect_server.py`（iPhone で集める画面）、`new_run.py`（読ませる・判定）、`new_data/`（**線の座標が入っている。外に出さない**）、`results/new_ios.jsonl`（判定に使った 1 回）、`new_ios_run2.jsonl`（逆の順番。揺れを見るだけ）、`new_ours.jsonl`・`new_ours_noP01.jsonl`（一体型）、`new_score.json`（採点）。
- まだ入れていない：`probes.py`（iOS の仕組みを外から探る線。約 3 時間）。

## もう一度動かすとき
測る間は、Mac でほかの重い計算をしない（線の再生が遅れる）。
1. `clang -O2 -fobjc-arc -framework Foundation -framework CoreGraphics linesend.m -o <場所>/linesend`
2. `DEVICE`（測定用シミュレータ nazori-compare の UDID）と `LINESEND` を環境変数に入れ、`./setup_device.sh`、`BUILD=1 ./run_ui.sh testInspect /dev/null <出力>`
3. 決めごとのファイルの sha256 を `results/固定した時の印.txt` に残す
4. `python run_main.py run1`（104 文、約 25 分）・`run2`（約 32 分）・`shift`（約 10 分）・`loss`（約 33 分）。**結果のファイルは上書きされる。**
5. `python score.py results/ios_run1.jsonl results/ours.jsonl --out results/score_ours.json`、`python confirm.py`

Python は全部 `~/venvs/nazori/bin/python3`（torch・transformers・jaconv・fugashi・scipy が入っている）。`nlp rl/.venv` には fugashi と jaconv がなく、動かない。

新しい 100 文の手順：`new_run.py status` → `ours <出力>`（2 通り）→ `ios <出力>` → `judge`。**判定は済んだので、やり直して上書きしない。**

`linesend.m` は Xcode の非公開の関数（SimulatorKit）を使う。引数の形は、その関数の命令の並びを読んで確かめた。iOS のキーボードの中身は読んでいない。
