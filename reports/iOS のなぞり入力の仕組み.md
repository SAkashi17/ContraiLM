# iOS のなぞり入力の仕組み：公開資料で分かることと、重なる文字の扱い

調べた日：2026-12-15

**書き方の約束**
- 印のない文は、出典のページや公報を開いて確かめたもの。【推測】はこちらの解釈、【計算】は班の語彙表での計算、【未確認】は出典を開けなかったもの。
- 「重なる文字」は、綴りの中で同じキーが続く所（kitte の tt）。用語集では「同一文字の連続」。「止まり」は用語集の「停留」。
- 特許は「そう作れる」という主張で、製品に入っている証拠ではない。どの公報にも、QuickPath との対応は書かれていない。

## 1. 結論

1. **Apple は、なぞり入力（QuickPath）の中身をほとんど公開していない。** 製品の説明として確認できたのは、「端末の中の機械学習が線を認識して文字に変える」という趣旨の 1 文だけ。日本語ローマ字版の作りの説明は見つからなかった。
2. **研究と特許からは、「線を神経回路網で文字や語の確率に変え、言語モデルと合わせて決める」構成を Apple が研究・出願していたことが分かる。** ただし論文の実験は英語だけで、今の iOS がその通りだとは書かれていない。
3. **iOS が重なる文字をどう決めているかは、公開資料では分からない。** 確かめられたのは、キーの中心を結んだ理想の線では「きて（kite）」と「きって（kitte）」が同じ形になり、形だけでは分けられないこと。
4. 【推測】iOS は、足りない文字を辞書や言語モデルの側で補っていると考えると筋が通る。日本語では「きて／きって」のように両方が普通の語になる組が多く、補い方が外れやすい。「区別できない」という利用者 1 人の実感は、この見方と合う。
5. ただし、**「iOS は止まりや輪を見ていない」とまでは言えない。** 利用者の報告が食い違い、条件をそろえて試した資料もない。シミュレータで測れば、外からの動きは確かめられる（6 章）。

## 2. 対応の歴史と、日本語ローマ字での動き方

### 2.1 歴史

**日本語ローマ字のなぞり入力は、iOS 27 からではなく iOS 18 から使える。**

| 時期 | できごと | 出典と注意 |
|---|---|---|
| 2019-06-03 | iOS 13 の機能として QuickPath を発表。全部の言語では使えないと注記 | [Apple](https://www.apple.com/newsroom/2019/06/apple-previews-ios-13/)。最初の 7 言語（日本語なし）は報道による（[MacRumors](https://www.macrumors.com/2019/06/03/ios-13-quickpath-swipe-keyboard-iphone/)） |
| 2024-09-17 | iOS 18 で「日本語 - ローマ字入力」が対応 | 報道 4 本が一致（[ITmedia NEWS](https://www.itmedia.co.jp/news/articles/2409/17/news197.html)、[MACお宝鑑定団](https://www.macotakara.jp/category-54/entry-47582.html)、[ITmedia Mobile](https://www.itmedia.co.jp/mobile/articles/2411/07/news005.html)、[東洋経済](https://toyokeizai.net/articles/-/844650?page=2)）。Apple 自身が書いたページは見つからない |
| 2026-06 | iOS 27 の変更一覧に、かなからの変換の改善と、画面の内容を使う候補（日本語・中国語）が載る | 報道による転載（[MacRumors](https://www.macrumors.com/2026/06/10/apple-lists-250-changes-ios-27-and-more/)、[9to5Mac](https://9to5mac.com/2026/06/12/ios-27-brings-new-keyboards-and-typing-improvements-across-multiple-languages/)）。なぞり入力の項目はベトナム語 VNI だけ |
| 2026-12-15 | Apple の機能一覧の QuickPath 欄は 52 項目で、日本語は載っていない | [米国版](https://www.apple.com/ios/feature-availability/)、[日本版](https://www.apple.com/jp/ios/feature-availability/)。見た範囲の過去の版にもない |

- 以前の報告にあった「報道は対応、Apple の一覧は記載なし」の食い違いは、シミュレータの iOS 27.0 で動いたので、「対応している」で決着した。
- 【推測】一覧の記載漏れかもしれない。変更一覧に載った VNI も、今の一覧にはない。

### 2.2 日本語ローマ字での動き方

| 項目 | 分かっていること | 根拠の範囲 |
|---|---|---|
| 基本の操作 | 1 文字目に触れて滑らせ、単語の最後の文字で離す。文の途中でもタップと切り替えられる | [iPhone ユーザガイド](https://support.apple.com/ja-jp/guide/iphone/iph3c50f96e/ios)（iOS 27、全言語に共通）。日本語や重なる文字の説明はない |
| 続けて入れられる長さ | 「だいこんのにもの」をひと筆で入れる例がある | [ITmedia Mobile](https://www.itmedia.co.jp/mobile/articles/2411/07/news005_2.html)（iOS 18）。上限や区切り方は不明 |
| 文のひと筆 | 「手紙を書いた」の線が「てがみをかいて」と読まれた | シミュレータの **1 例**（iOS 27.0、機械の直線） |
| 表示 | 確定前の読みがかなで出て、候補欄に漢字が並ぶ。なぞる途中で候補が変わり、タップで確定する | 前半はシミュレータの画面、後半は[東洋経済](https://toyokeizai.net/articles/-/844650?page=2)（iOS 18） |
| 空白と削除 | 自動の空白は入らない。「単語単位で削除」も働かない | [note](https://note.com/voice_of_i/n/n82d1daf1a26a)、[MACお宝鑑定団](https://www.macotakara.jp/category-54/entry-47582.html)（iOS 18。空白の件は note だけ） |
| 速さと止まり | 止めた所に強く反応する。遅いと途中のキーも入る | [Lifehacking.jp](https://lifehacking.jp/2024/09/ios18-glide-input/)、[ITmedia NEWS](https://www.itmedia.co.jp/news/articles/2409/17/news197.html)、[GoodsPress](https://www.goodspress.jp/howto/628864/2/)（iOS 18 の体感） |

**「てがみをかいて」の例の注意**
- tegamiwokaita と tegamiwokaite の違いは最後の a と e で、**重なる文字の例ではない**。
- 画面写真では、入力欄に前の試しの文字（「手紙」など）が残っていた。前の文字が読みに影響した可能性は除けない。

## 3. 仕組み：線から文字へ

### 3.1 研究・特許・製品の説明を分けた表

| 段 | 研究（Apple の論文 2 本、英語だけ） | 特許・出願 | 製品の説明 |
|---|---|---|---|
| 線の特徴 | (x, y) の点の列。時間・速さ・止まりを使うとは書いていない [論文1] | 座標に、キーの文字、前のなぞりからの経過時間、動作の種類（置く・通る・離す）を足してよい [特許A]。座標、一番近いキー、触れ方の種類 [特許B]。キーの上で止まった時間は、どちらにも挙がっていない | 記載なし |
| モデル | 「型の照合に統計的な言語モデルを足したもの」と説明。合成の線を確かめる認識部は、双方向 LSTM を CTC で学習したもの。精度を測ったモデル本体の構成は書いていない [論文1] | 双方向 LSTM で、語彙の各単語の確率を出す形と、CTC で文字の列を出す形 [特許A]。LSTM や Transformer に注意の層を続ける形 [特許B] | 「端末の中の機械学習」だけ（[MacRumors が引用](https://www.macrumors.com/2019/06/03/ios-13-quickpath-swipe-keyboard-iphone/)） |
| 学習データ | 665 人、6 配列、本物の線 220 万本、5.5 万語。GAN で本物らしくした合成の線も足す [論文1] | 合成の線を GAN で直して学習に使う [特許A] | 記載なし |
| 言語モデル | 外すと 1 位の正解率 62.2%（合成を足して 66.8%）[論文1]。入れると 91.9%、学習した語だけなら 94.8% [論文2] | 文字のまとまりを単位にした言語モデル 1 つを、候補探しと並べ直しの両方に使う。固定の単語表に頼らない [特許B] | iOS 17 の自動修正に Transformer 型の言語モデル（[Apple](https://www.apple.com/newsroom/2023/06/ios-17-makes-iphone-more-personal-and-intuitive/)）。**なぞり入力に使うとは書いていない** |
| 出力の単位 | 英語の単語 | 英語は文字、中国語は音節。途中で離れた線や、なぞりとタップの混ぜ打ちも 1 語として読む [特許B] | 説明の単位は「単語」 |
| 日本語 | 記述なし | かな・ローマ字からの変換と次の単語の予測を 1 つの再帰型ネットワークにまとめる [特許C]。なぞりの話はない | なぞり入力については記載なし |
| 重なる文字 | 説明も評価もない | 画面のなぞりについては見つからない（4.2） | 記載なし |

- [論文1] Mehra ら、ICASSP 2020：[Apple の研究サイト](https://machinelearning.apple.com/research/leveraging-gans-continuous-path-keyboard)、[本文](https://ar5iv.labs.arxiv.org/html/2004.07800)
- [論文2] Mehra ら、EUSIPCO 2021：[PDF](https://eurasip.org/Proceedings/Eusipco/Eusipco2021/pdfs/0001396.pdf)
- [特許A] [US 2020/0379640 A1](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/20200379640)、[特許B] [US 2022/0391585 A1](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/20220391585)、[特許C] [US 10,282,416 B2](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/10282416)

**表の読み方**
- **言語モデルの役目が大きい。** 著者は、1 位の正解率が約 65% から約 95% になったのは言語モデルの影響が大きいと書いている。ただし 2 本の論文はテストの組が違うので、差の全部が言語モデルの効果ではない。
- 見つかった Apple のなぞり入力の論文は、この 2 本だけ。2022 年以降の続きは見つからなかった。
- 2 本の PDF の図には、紙面に見えない下書きの文字が残っていて、そこに QuickPath の名前がある。QuickPath のための研究だったことをうかがわせるが、見える本文には出ないので、論文の根拠には使わないほうがよい。
- 【未確認】iOS 27 の日本語の候補は Neural Engine で動く Transformer だ、という LinkedIn の投稿がある。ページを開けず、Apple の資料でも見つからなかった。根拠には使わない。

### 3.2 外から測った結果（英語だけ）

| 測った人 | 結果 | 注意 |
|---|---|---|
| [FUTO](https://github.com/futo-org/android-keyboard/releases/tag/0.1.29)（2026） | 本物のなぞり 2 万件で、1 位の誤りは iOS 10.82%、Gboard 11.05%、FUTO 7.38% | 競合製品の作者の測定。iOS の版や文脈の有無は不明 |
| [Hex の issue](https://github.com/anomalyco/hex/issues/2235)（2026） | 本物のなぞり 1,222 語で、iOS 27.0 は 93.9% 正解 | 個人の測定。Hex の辞書にある語だけ。文の順に流すので、前の語の助けも入る |
| [Auri](https://auri.ai/research/iphone-keyboard-benchmark-2026/)（2026） | 人工の線 40 本で、iOS 27.0 は 36 本正解 | 競合の開発元の測定。重なる文字の語は week だけで、[2 回とも well になった](https://github.com/Feanor-Labs/auri-keyboard-benchmark-2026/blob/2026-08-28/case-results.json) |

- **重なる文字だけの誤り率は、どの資料にもない。**
- iOS 27 の英語では、後から入れた語とのつながりで、前に入れた語まで書き換わる例がある（[Swipeblocked](https://swipeblocked.com/)）。ただしこれは、禁止された語の並びに当たったときの動き。

## 4. 重なる文字の扱い

### 4.1 理想の線には、区別する情報がない

- キーの中心を結ぶ線では、同じキーが 2 回続いても線は伸びない。kite と kitte は同じ線になる。
- これは昔から知られている。
  - SHARK2（2004）は、2 万語の中に、形も両端の位置も同じ語の組を 537 組数えた（例：refuge／refugee）（[論文](https://pokristensson.com/pubs/KristenssonZhaiUIST2004.pdf)）。重なる文字以外の原因も含む数。
  - Google の論文（2022）は、referred と誤綴りの reffered は線の点数が同じで、分けるのは言語モデルだと書く（[論文](https://arxiv.org/pdf/2201.06469)）。
  - Swype の特許は、特別な動きがなければ feel と fell は区別できないと書く（[US 7,098,896](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/7098896)）。
- **CTC を使っても、自動では解けない。**
  - CTC は、同じ文字が続くとき間に空白記号を挟めば「tt」を表せる（[Distill](https://distill.pub/2017/ctc/)）。
  - 合成の線で学習した研究では、空白記号があっても mashhuur が mashuur と読まれた（[Biju ら](https://arxiv.org/pdf/2203.14049)）。
  - 【推測】学習に使う線に差がなければ、どこに空白記号を出すかを学べない。
- 以上は理想の線の話。人の線には、止まりや輪の差が出ることがある。そこが手がかりになる（4.4）。

### 4.2 Apple の資料に書いてあること

| 資料 | 重なる文字について |
|---|---|
| 論文 2 本、特許A、特許B | 扱い方の説明がない |
| [US 2018/0349346 A1](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/20180349346) | 打たれた「te」に、t の打ち忘れを直した「tte」を候補として足し、言語モデルなどの点数で選ぶ。**「きて→きって」を言語の側で補う形に最も近い**。ただし例はタップで、なぞりに使うとは書いていない |
| [US 2024/0184441 A1](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/20240184441) | キーの上に一定時間いることを、そのキーを選ぶ条件の例に挙げる（値の例は 0.0003 ミリ秒だが、単位が疑わしい）。長くいれば 2 回と読む、とは書いていない |
| [US 2026/0376975 A1](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/20260376975) | 視線の線で入力するとき、指を 2 回動かすと同じ文字の繰り返しとみなす（請求項 5・6）。**ヘッドセットの話で、iPhone ではない** |

画面のなぞりで、止まり・輪・時間から重なる文字を読む Apple の特許は見つからなかった。特許の検索は途中で使えなくなったので、「ない」とは言い切れない。

### 4.3 iOS を使った人の報告

**英語**
- 多くの解説は「1 回通るだけでよく、予測が補う」と書く（[MacRumors](https://www.macrumors.com/how-to/use-quickpath-swipe-keyboard-iphone-and-ipad)、[Macworld](https://www.macworld.com/article/3432168/how-to-use-the-quickpath-swipe-keyboard.html)、[OS X Daily](https://osxdaily.com/2019/12/12/how-use-quickpath-swipe-keyboard-iphone/)）。
- **いちばん参考になるのは [How-To Geek](https://www.howtogeek.com/509020/how-to-swipe-to-type-on-an-iphone-or-ipad/)（2020、iOS 13）。** too は to になりやすいが、「it hurts to」の次に much を入れると前の to が too に直り、walk なら直らないという。重なりを前後の語で決めている例と読める。ただし記者 1 人の説明。
- 反対に、キーの上で指を少し動かせば 2 回と読む、という解説もある（[iDownloadBlog](https://www.idownloadblog.com/2019/08/16/iphone-swipe-keyboard-tutorial/)）。
- 掲示板では、iPhone で輪が効くという人と、指示どおり試して feel・fell・grok などにばらついた人がいる（[Hacker News](https://news.ycombinator.com/item?id=48648619)）。消してやり直すと iPhone が別の語を出すせいかもしれない、という指摘もある。

**日本語**（下の 5 本は iOS 18 以降の記事で、どれも 1 人の体験。成功率の数字はない）

| 出典 | 報告 |
|---|---|
| [ITmedia NEWS](https://www.itmedia.co.jp/news/articles/2409/17/news197.html) | 「こんにちは」は n を 1 回通るだけで入った |
| [携帯総合研究所](https://mobilelaby.com/blog-entry-ios-18-swipe-vs-flick-speed-comparison.html) | iine（いいね）や ooi（多い）で迷った。指を離してタップするのが最も簡単 |
| [ITmedia Mobile](https://www.itmedia.co.jp/mobile/articles/2411/07/news005_2.html) | n から一瞬別の方向へ動かし、n に戻す |
| [Lifehacking.jp](https://lifehacking.jp/2024/09/ios18-glide-input/) | 「ハッピー」の pp は間違えやすい。p を 2 回踏むように動かす |
| [モバイルの泉](https://www.keitaihub.com/entry/iphone-nazori-nyuuryoku-nihongo-kotsu) | 「きって」の t で小さな輪を描く。**信頼性は低い**（食い違う記述があり、比べた試験もない） |
| 利用者 1 人の実感（iOS 27） | 「きて／きって」「いい／い」は区別できない |

「こんにちは」や「だいこんのにもの」は言葉の知識でも補えるので、戻す動きが効いたのかどうかは、記事からは分からない。

### 4.4 使える手がかりと、その根拠

| 手がかり | 使っている例 | 効果を示す数字 | iOS で効くか |
|---|---|---|---|
| **止まり** | SwiftKey は二重にしたい文字の上で長めに止まるよう案内（[Microsoft](https://support.microsoft.com/en-US/swiftkey-keyboard/what-is-flow-and-how-do-i-enable-it-with-microsoft-swiftkey-keyboard)）。Microsoft の特許も一時停止を挙げる（[US 9,740,399](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/9740399)） | 見つからない | 不明 |
| **時間を残した線＋CTC** | Compose Keyboard は時間で等間隔に点を取り、putt と put を分けると説明（[GitHub](https://github.com/xxparthparekhxx/keyboard)）。Grammarly は長くいた時間や輪で to／too を分けられると書く（[ブログ](https://www.grammarly.com/blog/engineering/deep-learning-swipe-typing/)） | 全部の語の成績だけで、重なる文字だけの数字はない | 不明 |
| **輪・波線** | Swype の特許（上記）と[手引き](https://www.lg.com/us/mobile-phones/VS840PP/Userguide/communication_swype_text_entry_tips.html)、Lenovo の特許（[US 7,250,938](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/7250938)）、[FlorisBoard](https://raw.githubusercontent.com/florisboard/florisboard/main/app/src/main/kotlin/dev/patrickgold/florisboard/ime/text/gestures/StatisticalGlideTypingClassifier.kt) | 見つからない | 報告が食い違う |
| **一度外して戻す** | ITmedia Mobile の説明 | 見つからない | 記者 1 人の例だけ |
| **指を離してタップ** | 携帯総合研究所。Apple のガイドも、文の途中の切り替えを認めている | なし | 切り替えは公式の操作 |
| **専用の合図** | 9 キーのなぞりで、文字を複製する専用キーが、指を揺らす方式より速い（7.42 対 5.84 語/分、高齢者 12 人）（[CHI 2023](https://arxiv.org/pdf/2303.03626)） | 左のとおり（QWERTY ではない） | iPhone にはその説明がない |
| **文脈・頻度** | Gboard は辞書の側で繰り返しのキーを省略可にできる（[論文](https://arxiv.org/abs/1704.03987)）。SwiftKey の特許は、辞書の木に繰り返しの綴りがあれば候補に残す（[US 10,613,746](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/10613746)） | 重なる文字だけの数字は見つからない | 英語の to／too の例が合う |

**止まりには、別の意味もありうる。** Google の特許では、止まりは「その文字を語に含める」合図や「次の単語へ移る」合図として書かれている（[US 9,134,906](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/9134906)）。【推測】文をひと筆でなぞると、「含める・区切る・重ねる」の 3 つがぶつかるおそれがある。

### 4.5 なぜ日本語で目立つのか

- 【計算】文脈なしで、同じ線になる語のうちいつも多い方を選ぶと、誤る割合（出現回数で）は**英語 0.44〜0.49%、日本語 0.87〜1.57%**。日本語は約 2〜3 倍（上位 1 万語、重なる文字だけが原因の分）。
- 【計算】英語は to 38,875 回に対し too 1,446 回と偏るので、多い方を選べば当たりやすい。日本語は kite 478・kiite 434・kitte 105 と散り、多い方を選んでも 47% しか当たらない。
- これは理想の線での計算で、iOS の誤り率でも、人のなぞりの誤り率でもない。
- 【推測】「こんにちは」はほかに紛らわしい語がないので補えるが、「きて／きって」は両方とも普通の語なので、文脈が弱いと決まらない。

## 5. この研究との違いと位置づけ

### 5.1 言えること・言えないこと

| 言えること（「調べた範囲では」を付ける） | 言えないこと |
|---|---|
| iOS の日本語ローマ字のなぞりの仕組みも、重なる文字の誤り率も、公開されていない | 「日本語初のなぞり入力」「日本語の文をひと筆で入れる初めての方式」（iOS 18 以降がある） |
| 重なる文字だけの正解率を、人の本物のなぞりで示した資料は見つからなかった（日本語でも英語でも） | 「iOS は重なる文字を区別できない」（1 人の実感だけ） |
| 中身を公開し、止まりと文脈の効き目を分けて測れる（iOS では外からの動きしか見えない） | 「iOS は止まりを使っていない」「iOS は言語モデルだけで決めている」 |
| iOS 標準は、誰でも手に入る強い比較相手になる | 「iOS より良い」（この調査には、比べた数字がない） |

「止まりで重なる文字を分ける」考え自体も、新しいとは言えない。SwiftKey、Microsoft の特許、Grammarly、Compose Keyboard があり、日本語でも sumire-glide が止まり・輪を仮定した合成の線で学習している（[GitHub](https://github.com/KazumaProject/sumire-glide)）。sumire-glide の促音の評価は、合成の線 24 件（8 語）だけ。

### 5.2 新しさの言い方の案

> iOS 18 以降の標準キーボードは、日本語ローマ字のなぞり入力に対応している。しかし、同じ文字が続く語（きて／きって など）をどう決めているかは公開されておらず、その正解率を人のなぞりで示した資料は、調べた範囲（2026 年 12 月 15 日時点）では見つからなかった。本研究は、停留と文脈のそれぞれがこの区別にどれだけ効くかを、人の実際のなぞりで分けて測る。

最後の文は、実際に行った実験に合わせて直す。

### 5.3 注意

- **この班のモデルでも、重なる文字は解けていない。** 実験 0（P01 の 1 人、一筆）では、読み取り部が同じキーの連続を残せたのは 16 か所のうち 1〜2 か所だった。「iOS はできないが、こちらはできる」とは書けない。
- iOS 標準と比べるときは、こちらが本人の線で追加学習している点を必ず書く。すでにある比較の設計（`nazori-ios/compare/設計.md`）にもこの条件がある。

### 5.4 以前の文書で直す所

| 文書 | 直す内容 |
|---|---|
| `reports/日本語 なぞり入力 先行研究.md`（37 行、61 行、65 行の表）、`reports/なぞり 精度向上 止まりと文脈.md`（21 行、77 行） | Google の特許 US 9,678,664 が「留まっているだけ」と「本当の二重文字」を空白記号で**区別すると書いている、は言い過ぎ**。書いてあるのは、空白記号の値が「同じ文字が複数の時点で続く確率」を含んでよい、まで（[公報](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/9678664) 23 欄） |
| `reports/日本語 なぞり入力 先行研究.md`（61 行） | Apple を「空白記号で重なる文字を分ける方式」に数えている。Apple の論文にその説明はない |
| 同（3 行、160〜168 行、280 行） | iOS の日本語対応の食い違いは解消した |
| `自由課題_なぞり入力_研究計画.md`（572 行） | 「3 条件を比べた研究はない」の横に、9 キーで揺らす操作と専用キーを比べた実験（CHI 2023）があることを足す |

## 6. 分からないことと、シミュレータで確かめられること

### 6.1 公開資料では分からないこと

- 今の iOS が線を読むモデルの種類と大きさ。論文の構成から変わったかどうか。
- なぞり入力に使う言語モデルが、自動修正の Transformer と同じものか。
- 日本語で、線からローマ字・かな・漢字へ、どの段階でどう候補を渡しているか。
- 止まり・速さ・輪を、重なる文字の手がかりに使っているか。
- 「区別できない」と感じたとき、もう一方の語が候補欄に出ていたか。
- iOS 18 から 27 までに、重なる文字の扱いが変わったか。
- 【未確認】QuickPath を比較条件にして速さと誤りを報告した査読論文は、Web 検索では見つからなかった。論文データベースの中は調べていない。

### 6.2 シミュレータでの測定の案

シミュレータの標準キーボードに線を流した例は、公開のものが 2 つある（[KeyVox](https://github.com/macmixing/keyvox/pull/322)、[wevm/lexical](https://github.com/wevm/lexical/pull/315)）。班でも、すでに線を入れて読ませている。

**変えるものを 1 つに絞る**のが要点。

| 測定 | 変えるもの | そろえるもの | 分かること |
|---|---|---|---|
| A 止まり | t の上の時間（例：0・0.1・0.2・0.3・0.5 秒） | 線の形、前の文字なし | 止まりで「きて」が「きって」に変わるか |
| B 形 | 通過だけ／小さな輪／外して戻す | 語、前の文字なし | 輪や往復が効くか |
| C 文脈 | 前に入れておく文（例：「はさみで」と「うちに」） | まったく同じ線 | 言語の側で決めているか |
| D 頻度 | 組（片方が多い組と、同じくらいの組） | 線の作り方 | いつも多い方を選ぶか |
| E 後からの直し | 後に続ける語 | 最初の線 | to／too のように、後から直るか |

**結果の読み方**

| 結果 | 言えること |
|---|---|
| A で変わる | 時間の情報が読みに効いている |
| A でも B でも変わらず、C で変わる | 試した範囲では線の差は効かず、言語の側で決まっている |
| どれでも変わらない | 試した範囲では変わらない、まで。「使っていない」とは言えない |
| もう一方の語が候補欄にある | 候補としては作っていて、順位で落ちている |

**手順の注意**
- 組の例：きて／きって、きた／きった、また／まった、とる／とおる、いえ／いいえ。**「い」は 1 つのキーなので線にならない**。「いい／い」は「いえ／いいえ」などで代える。
- 1 位だけでなく、かなの読みと候補欄を全部記録する。
- 学習の履歴がない端末を使い、毎回空の欄で始める。消してやり直さず、新しい欄で試す。
- 順番をばらばらにし、同じ線を何回か繰り返して揺れも見る。組と判定のしかたは、結果を見る前に決める。
- 今の道具 `nazori-ios/compare/lines.py` の機械の線は、重なる文字で 0.15 秒長く止まる作り。測定 A では、ここを変えられるようにする。

**測定しても分からないこと**
- 中のモデルの種類や、止まりを直接の入力にしているかどうか。
- 人が重なる文字で自然に止まるか（本物のなぞりの記録で別に調べる）。
- 実機でも同じか。シミュレータと実機の読みが同じかは未確認なので、一部は iPhone でも試す。

**別の道**：Hex の issue には、Apple のキーボードが打った結果入りとされる zip（約 1.2 MB）が付いている。説明どおりなら、英語の重なる文字の語だけの正解率を数えられる。第三者のファイルなので落としていない。使うかどうかは本人が決める。

## 7. 出典の一覧

どれも 2026-12-15 に開いて確かめた（【未確認】を除く）。

**Apple の公式**
- iOS 13 の発表：https://www.apple.com/newsroom/2019/06/apple-previews-ios-13/
- iOS 17 の発表：https://www.apple.com/newsroom/2023/06/ios-17-makes-iphone-more-personal-and-intuitive/
- iPhone ユーザガイド：https://support.apple.com/ja-jp/guide/iphone/iph3c50f96e/ios
- 機能一覧：https://www.apple.com/ios/feature-availability/ 、 https://www.apple.com/jp/ios/feature-availability/
- 機能一覧の過去の版の例：http://web.archive.org/web/20241002082125/https://www.apple.com/jp/ios/feature-availability/ 、 http://web.archive.org/web/20261002000951/https://www.apple.com/ios/feature-availability/

**Apple の論文**
- ICASSP 2020：https://machinelearning.apple.com/research/leveraging-gans-continuous-path-keyboard 、 https://ar5iv.labs.arxiv.org/html/2004.07800
- EUSIPCO 2021：https://eurasip.org/Proceedings/Eusipco/Eusipco2021/pdfs/0001396.pdf

**Apple の特許・出願**（https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/ の後に番号）
- 20200379640、20220391585、20180349346、10282416、20240184441、20260376975

**他社の特許**（同じ URL の形）
- 7098896（Swype）、7250938（Lenovo）、9740399（Microsoft）、9678664・9134906（Google）、10613746（SwiftKey）

**学術と解説**
- SHARK2：https://pokristensson.com/pubs/KristenssonZhaiUIST2004.pdf
- Gboard の復号（Ouyang ら）：https://arxiv.org/abs/1704.03987
- Kabel ら：https://arxiv.org/pdf/2201.06469
- Biju ら：https://arxiv.org/pdf/2203.14049
- 9 キーのなぞりの実験（CHI 2023）：https://arxiv.org/pdf/2303.03626
- CTC の解説：https://distill.pub/2017/ctc/

**報道・使い方の記事（日本語）**
- https://www.itmedia.co.jp/news/articles/2409/17/news197.html
- https://www.itmedia.co.jp/mobile/articles/2411/07/news005.html 、 https://www.itmedia.co.jp/mobile/articles/2411/07/news005_2.html
- https://www.macotakara.jp/category-54/entry-47582.html
- https://toyokeizai.net/articles/-/844650?page=2
- https://mobilelaby.com/blog-entry-ios-18-swipe-vs-flick-speed-comparison.html
- https://lifehacking.jp/2024/09/ios18-glide-input/
- https://www.goodspress.jp/howto/628864/2/
- https://note.com/voice_of_i/n/n82d1daf1a26a
- https://www.keitaihub.com/entry/iphone-nazori-nyuuryoku-nihongo-kotsu （信頼性は低い）

**報道・使い方の記事（英語）**
- https://www.macrumors.com/2019/06/03/ios-13-quickpath-swipe-keyboard-iphone/
- https://www.macrumors.com/how-to/use-quickpath-swipe-keyboard-iphone-and-ipad
- https://www.macrumors.com/2026/06/10/apple-lists-250-changes-ios-27-and-more/
- https://9to5mac.com/2026/06/12/ios-27-brings-new-keyboards-and-typing-improvements-across-multiple-languages/
- https://www.howtogeek.com/509020/how-to-swipe-to-type-on-an-iphone-or-ipad/
- https://www.macworld.com/article/3432168/how-to-use-the-quickpath-swipe-keyboard.html
- https://osxdaily.com/2019/12/12/how-use-quickpath-swipe-keyboard-iphone/
- https://www.idownloadblog.com/2019/08/16/iphone-swipe-keyboard-tutorial/

**第三者の測定・解析・掲示板**
- https://github.com/futo-org/android-keyboard/releases/tag/0.1.29
- https://github.com/anomalyco/hex/issues/2235
- https://auri.ai/research/iphone-keyboard-benchmark-2026/ 、 https://github.com/Feanor-Labs/auri-keyboard-benchmark-2026
- https://github.com/macmixing/keyvox/pull/322 、 https://github.com/wevm/lexical/pull/315
- https://swipeblocked.com/ （公開された逆解析の記事。読んだだけで、再現はしていない）
- https://news.ycombinator.com/item?id=48648619

**他社のキーボード**
- SwiftKey：https://support.microsoft.com/en-US/swiftkey-keyboard/what-is-flow-and-how-do-i-enable-it-with-microsoft-swiftkey-keyboard
- Swype（LG の手引き）：https://www.lg.com/us/mobile-phones/VS840PP/Userguide/communication_swype_text_entry_tips.html
- Grammarly：https://www.grammarly.com/blog/engineering/deep-learning-swipe-typing/
- FlorisBoard：https://raw.githubusercontent.com/florisboard/florisboard/main/app/src/main/kotlin/dev/patrickgold/florisboard/ime/text/gestures/StatisticalGlideTypingClassifier.kt
- Compose Keyboard：https://github.com/xxparthparekhxx/keyboard
- sumire-glide：https://github.com/KazumaProject/sumire-glide

**【未確認】根拠に使わないもの**
- LinkedIn の投稿：https://jp.linkedin.com/in/lajlal

**班の資料**（`~/Downloads/人工知能演習/` の中）
- シミュレータの 1 例：`nazori-ios/screenshots/参考_iOS27標準_手紙を書いたのひと筆.png`、`reports/iPhone キーボード 実現の下調べ.md`
- 実験 0：`reports/一筆入力 実験0 P01 の結果.md`
- 4.5 の計算：`nazori/llm/results/collect/ios_2026-12-15/doubles_stat.py`。主張ごとの検証の記録は同じフォルダの `claims.json`
