# なぞり文入力（iPhone の他社製キーボードの試作）

ローマ字をなぞって文を入れるキーボード。**読み取りは、すべて iPhone の中で行う**（段階③、2026-12-17）。通信もフルアクセスも使わない。
モデルは「なぞり→文」の R3_G＋LL1 を 8 ビットに縮めたもの（アプリ全体で約 120 MB）。確かめの数字は [onphone/結果.md](onphone/結果.md)。

## シミュレータで動かす

Xcode で `NazoriInput.xcodeproj` を開き、iPhone のシミュレータを選んで実行する。または：

```bash
xcodebuild -project nazori-ios/NazoriInput.xcodeproj -scheme NazoriInput -destination 'platform=iOS Simulator,name=iPhone 18 Pro Max' test
```

キーボードを使うには、シミュレータの中で「設定 → 一般 → キーボード → キーボード → 新しいキーボードを追加 → なぞり文入力」。文字を打つ所で、地球儀のキーを長押しして選ぶ。作り直して入れると標準のキーボードに戻るので、選び直す。

## 使い方
- **なぞる**：ローマ字をなぞる。指を離すたびに読み直す。**打つ**：キーを 1 つずつ押すと、ふつうのローマ字入力（動きがキー半分より小さければ「押した」とみなす）。1 つの文の中で混ぜてよい。
- 空白のキーで変換の候補を選び、改行のキーで決定。削除は 1 文字ずつ。
- **右寄せ・左寄せ**：「123」か顔のキーを長押しして選ぶ（押したまま指をすべらせてもよい）。空いた側の矢印で標準に戻る。形は次に開いたときも残る。
- かな漢字変換は、なぞりと同じモデルに zenz のもとの頼み方で頼む（`OnDevice/KanaConverter.swift`）。

## 実機に入れる（2026-12-17、本人の iPhone 17 Pro Max で文が出た）

1. iPhone を USB で Mac につなぎ、「このコンピュータを信頼」。iPhone の「設定 → プライバシーとセキュリティ → デベロッパモード」をオンにして再起動する（項目は、Xcode とつながるまで出てこない）。
2. Mac で `bash 実機に入れる.sh`（組み立てて入れる。20 秒ほど。失敗したら `build_device.log`）。
3. iPhone の「設定 → 一般 → VPN とデバイス管理」で、自分の Apple ID を信頼する。
4. 「設定 → 一般 → キーボード → キーボード」で「なぞり文入力」を追加する。
5. 帯の右端の ⌄ を長押しすると、使っているメモリと上限、直前の 1 文にかかった時間が出る（開発用のビルドだけ）。

**無料の Apple ID では 7 日で切れる。** 発表の前日か当日に、2 をもう一度動かす。

**実機では、メモリの上限と速さをまだ測っていない。** 上限を超えると、iOS がキーボードを止めて標準のキーボードに戻す。そのときは `OnDevice/SentenceReader.swift` の memory（512）を小さくする。

速さを測る（iPhone をつなぎ、ロックを外しておく。画面には何も出ない。1 分ほど）：

```bash
xcrun devicectl device process launch --console --device <端末の ID> dev.nazori.NazoriInput --bench
```

## 使い方

見た目と操作は、iOS 27 の標準のローマ字キーボードに合わせてある（標準を録画して、色・太さ・寸法を測った。比べた写真は `screenshots/6_標準との比較.png`）。

| 操作 | 動き |
|---|---|
| 文字のキーからなぞる | なぞっている間も候補が変わる。指を離しても続けられる。線が増えるたびに、文の最初から読み直す |
| 候補を押す | その候補に決まる |
| 空白のキー（確定前の文があるとき） | 次の候補に替える。改行のキーで決まる |
| ⌄ | 候補の一覧を広げる |
| 削除のキー（確定前の文があるとき） | 最後の 1 文字を消す（長押しで続けて消える）。残った文は変えずに、続きをなぞれる |
| 確定前の文がないとき | 帯に「。、？！」などが並ぶ。空白・改行・削除は、ふつうのキー（削除は長押しで続く） |
| 123、#+=、顔文字、シフト | 数字・記号・顔文字・大文字（1 文字だけ）を入れる |
| 123 を長押し | 横いっぱい → 右寄せ → 左寄せ |

標準と違う所：確定前の文は、ひらがなではなく、1 位の候補の漢字かな交じりで出る。顔文字は、よく使うものだけ。キーを押したときの吹き出しと音はない。

## 中身

| 場所 | 役割 |
|---|---|
| `Shared/KeyboardGeometry.swift` | 配置（iphone-ja-v1）と座標の換算。寸法は `nazori/webapp/build_onestroke_pilot.py` と同じ |
| `Shared/StrokeSession.swift` | 線の記録。点は [x, y, t] で、x・y はキーの中心が整数、t は秒。項目の名前は Web の収集画面に合わせた |
| `Shared/Conversion.swift` | 候補・選んでいる候補・読み取り中か、の状態 |
| `OnDevice/` | 読み取り。`Features`（線 → 特徴）→ `GestureEncoder`（読み取り部とつなぎ部）→ `SentenceReader`（文の探し方。`LanguageModel`・`CTCGuide`・`Romaji` を使う）。`DeviceReader` が別のスレッドで動かす |
| `Model/` | 重み：`model.gguf`（言語モデル、8 ビット）、`reader.bin`（読み取り部とつなぎ部）、`vocab.bin`（文字の表）、`lexicon.bin`（よく使う言葉の辞書。`onphone/lexicon.py` で作る。決まり文句は `onphone/phrases.tsv` に足せる） |
| `Frameworks/llama.xcframework` | llama.cpp b4846 の公式の部品（MIT）から、iPhone とシミュレータの分だけを取り出したもの |
| `onphone/` | Mac での確かめ。**モデルを替えるときは**、`merge.py` → `convert.py` → `llama-quantize` → `export.py` の順に動かし、出てきた 3 つを `Model/` に置く |
| `Keyboard/KeyboardViewController.swift` | 本体 |
| `Keyboard/KeyCanvasView.swift`、`TrailLayer.swift` | キーの画面と、指のあとを追う線 |
| `Keyboard/CandidateBar.swift`、`CandidateList.swift` | 候補の帯と、広げた一覧 |
| `Keyboard/DebugTools.swift` | 開発用だけ。帯の ⌄ を長押しすると、メモリの使用量（実機では上限も）が出る |
| `App/` | 入れ物のアプリ（有効にする手順と試し書き）。`Bench.swift` は、開発用の速さの測定 |
| `Tests/` | 寸法・座標・記録・候補の状態の試験 |
| `控え_段階1_2026-12-17/`、`控え_段階2_Mac方式_2026-12-17/` | モデルなしの試作（段階①）と、Mac のサーバーで読む形（段階②、サーバーも）のコード |

Web の収集画面との違い：2 本目の指は無視する（Web は線を中断する）。文字以外のキーから触り始めたら、線ではなくボタンとして扱う（Web は線として記録する）。

## なぞった内容の扱い

通信しない。線も文も残さない。シミュレータの開発用のビルドだけ、確かめるために最後の 1 回分を `last_input.json` に書く（毎回上書き）。
