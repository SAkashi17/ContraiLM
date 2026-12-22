# なぞり文入力（iPhone の他社製キーボードの試作）

ローマ字をなぞって文を入れるキーボード。**なぞった線を、同じ Wi-Fi の Mac に送り、「なぞり→文」モデルが漢字かな交じりの文にする**（段階②、2026-12-17）。
Mac でサーバーが動いていない間は、文字は入らない。背景と、端末の中だけで動かす段階③の計画は [reports/iPhone キーボード 実現の下調べ.md](../reports/iPhone%20キーボード%20実現の下調べ.md)。

## Mac のサーバー

最初に 1 回だけ、合言葉と Mac の名前をキーボードのコードに書き込む（`Shared/ServerAddress.swift` ができる。そのあとキーボードを作り直す）：

```bash
~/venvs/nazori/bin/python ~/Downloads/人工知能演習/nazori-ios/server/serve.py --setup
```

使うときは、毎回これを動かしておく（「準備ができました。」と出るまで 20 秒ほど。終わったら Ctrl+C）：

```bash
~/venvs/nazori/bin/python ~/Downloads/人工知能演習/nazori-ios/server/serve.py
```

モデルを替えるときは `--model` と `--enc` に重みのファイルを書く（既定は R3_G と LL1）。シミュレータだけなら `--local`。

## シミュレータで動かす

Xcode で `NazoriInput.xcodeproj` を開き、iPhone のシミュレータを選んで実行する。または：

```bash
xcodebuild -project nazori-ios/NazoriInput.xcodeproj -scheme NazoriInput -destination 'platform=iOS Simulator,name=iPhone 18 Pro Max' test
```

キーボードを使うには、シミュレータの中で「設定 → 一般 → キーボード → キーボード → 新しいキーボードを追加 → なぞり文入力」。文字を打つ所で、地球儀のキーを長押しして選ぶ。作り直して入れると標準のキーボードに戻るので、選び直す。

シミュレータは `localhost` につなぐ。キーボードの設定で「フルアクセスを許可」を入れるのを忘れない。

## 実機に入れる（まだ試していない）

1. iPhone を USB で Mac につなぎ、`NazoriInput.xcodeproj` を Xcode で開く。iPhone 側は「設定 → プライバシーとセキュリティ → デベロッパモード」を入れる。
2. Signing & Capabilities で、`NazoriInput` と `NazoriKeyboard` の両方に自分の Team を選ぶ。Bundle Identifier を自分だけのものに変える（キーボードの方は、アプリの ID に `.Keyboard` を付けた形）。
3. 実行の先を自分の iPhone にして ▶。無料の Apple ID では 7 日で切れるので、**発表の前日か当日に入れ直す**。
4. iPhone の設定で「なぞり文入力」を追加し、「フルアクセスを許可」を入れる。
5. Mac のサーバーを動かし、アプリの「接続を試す」を押す。「ローカルネットワーク」の許可を聞かれたら、許可する。

**会場の Wi-Fi では、端末どうしの通信が止められていることがある。** そのときは、iPhone の「インターネット共有」に Mac をつなぐ（Mac の名前でつなぐ作りなので、設定は変えなくてよい見込み。未確認）。

## 使い方

| 操作 | 動き |
|---|---|
| 文字のキーからなぞる | 指を離すたびに、そこまでの線から文を読み直し、下線つきで出す。離しても続けられる |
| 上の帯の候補、または「次の候補」（空白のキー） | 別の候補に替える |
| 線があるときの削除キー | 最後の 1 本だけ消して、読み直す |
| 「確定」（上の帯、または右下のキー） | 文が決まる。読み取り中に押すと、終わりしだい決まる。読めなかったときは、もう一度送る |
| 線がないときの削除・空白・改行 | ふつうのキー（削除は長押しで続く） |
| 左上のキーボードの印 | 横いっぱい → 右寄せ → 左寄せ |
| シフト・123 | 見た目だけ |

## 中身

| 場所 | 役割 |
|---|---|
| `Shared/KeyboardGeometry.swift` | 配置（iphone-ja-v1）と座標の換算。寸法は `nazori/webapp/build_onestroke_pilot.py` と同じ |
| `Shared/StrokeSession.swift` | 線の記録。点は [x, y, t] で、x・y はキーの中心が整数、t は秒。項目の名前は Web の収集画面に合わせた |
| `Shared/ReaderClient.swift` | Mac のサーバーとの通信 |
| `Shared/Conversion.swift` | 候補・選んでいる候補・返事を待っているか、の状態 |
| `Shared/ServerAddress.swift` | サーバーの場所と合言葉（`serve.py --setup` が書く。人に渡さない。リポジトリには入れていないので、使う前に作る） |
| `server/serve.py`、`server/check.py` | Mac のサーバーと、その確かめ（本人の線 180 文） |
| `Keyboard/KeyboardViewController.swift` | 本体。端末の中で読む形にするときは、`ReaderClient` を差し替える |
| `Keyboard/KeyCanvasView.swift`、`TopBarView.swift` | キーと線の画面、上の帯 |
| `Keyboard/DebugTools.swift` | 開発用だけ。上の帯の文字を長押しすると、メモリの使用量（実機では上限も）が出る |
| `App/` | 入れ物のアプリ（有効にする手順と試し書き） |
| `Tests/` | 寸法・座標・記録・候補の状態の試験 |
| `控え_段階1_2026-12-17/` | モデルなしの試作（段階①）のコード |

Web の収集画面との違い：2 本目の指は無視する（Web は線を中断する）。文字以外のキーから触り始めたら、線ではなくボタンとして扱う（Web は線として記録する）。

## なぞった内容の扱い

なぞった線だけを、自分の Mac に送る（同じネットワークの中だけ。暗号化はしていない）。打った文字は送らない。Mac でも実機でも、線も文も残さない。フルアクセスは、Mac と通信するためだけに使う。シミュレータの開発用のビルドだけ、確かめるために最後の 1 回分を `last_input.json` に書く（毎回上書き）。
