# なぞり文入力（iPhone の他社製キーボードの試作）

ローマ字をなぞって文を入れるキーボード。**今は読み取りのモデルが入っていない。** 確定すると、線が通ったキーの並びがそのまま入る。
背景と次の段の計画は [reports/iPhone キーボード 実現の下調べ.md](../reports/iPhone%20キーボード%20実現の下調べ.md)。

## シミュレータで動かす

Xcode で `NazoriInput.xcodeproj` を開き、iPhone のシミュレータを選んで実行する。または：

```bash
xcodebuild -project nazori-ios/NazoriInput.xcodeproj -scheme NazoriInput -destination 'platform=iOS Simulator,name=iPhone 18 Pro Max' test
```

キーボードを使うには、シミュレータの中で「設定 → 一般 → キーボード → キーボード → 新しいキーボードを追加 → なぞり文入力」。文字を打つ所で、地球儀のキーを長押しして選ぶ。作り直して入れると標準のキーボードに戻るので、選び直す。

## 実機に入れる（まだ試していない）

Xcode の Signing & Capabilities で、`NazoriInput` と `NazoriKeyboard` の両方に自分の Team を選び、Bundle Identifier を自分だけのものに変える（キーボードの方は、アプリの ID に `.Keyboard` を付けた形）。無料の Apple ID では 7 日で切れる。

## 使い方

| 操作 | 動き |
|---|---|
| 文字のキーからなぞる | 線がたまる。指を離しても続けられる |
| 「最後の 1 本を消す」、または線があるときの削除キー | 最後の線だけ消す |
| 「確定」（上の帯、または右下のキー） | 文字が入る |
| 線がないときの削除・空白・改行 | ふつうのキー（削除は長押しで続く） |
| 左上のキーボードの印 | 横いっぱい → 右寄せ → 左寄せ |
| シフト・123 | 見た目だけ |

## 中身

| 場所 | 役割 |
|---|---|
| `Shared/KeyboardGeometry.swift` | 配置（iphone-ja-v1）と座標の換算。寸法は `nazori/webapp/build_onestroke_pilot.py` と同じ |
| `Shared/StrokeSession.swift` | 線の記録。点は [x, y, t] で、x・y はキーの中心が整数、t は秒。項目の名前は Web の収集画面に合わせた |
| `Shared/PlaceholderText.swift` | 仮の文字 |
| `Keyboard/KeyboardViewController.swift` | 本体。**モデルを入れるときは `recognize` を差し替える** |
| `Keyboard/KeyCanvasView.swift`、`TopBarView.swift` | キーと線の画面、上の帯 |
| `Keyboard/DebugTools.swift` | 開発用だけ。上の帯の文字を長押しすると、メモリの使用量（実機では上限も）が出る |
| `App/` | 入れ物のアプリ（有効にする手順と試し書き） |
| `Tests/` | 寸法・座標・記録・仮の文字の試験 |

Web の収集画面との違い：2 本目の指は無視する（Web は線を中断する）。文字以外のキーから触り始めたら、線ではなくボタンとして扱う（Web は線として記録する）。

## なぞった内容の扱い

フルアクセスを求めず、外へ送らない。実機ではファイルにも残さない。シミュレータの開発用のビルドだけ、確かめるために最後の 1 回分を `last_input.json` に書く（毎回上書き）。
