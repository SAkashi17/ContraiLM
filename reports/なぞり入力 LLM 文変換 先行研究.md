# なぞり→文の LLM 直結は未踏、勝敗はカスケードとの比較で決まる

調査日: 2026-12-11。対象は研究計画 15 章の「なぞり→文モデル」（CTC で事前学習した読み取り部 → 4 点をまとめる MLP のつなぎ部 → LoRA で調整した日本語 LLM → 漢字かな交じり文）。根拠は `research_notes/なぞり入力 LLM 文変換 先行研究/` の 6 本のノートと、前回の調査（`reports/日本語 なぞり入力 先行研究.md`、`reports/なぞり 精度向上 止まりと文脈.md`）。

なぞり軌跡を連続的な埋め込みとして LLM に入れ、文を生成する論文・特許・OSS は、**2026 年 12 月 11 日時点で調べた範囲では見つからなかった**。日本語でも中国語でも、LLM を使う入力法はキー列・かな・ピンインといった「テキスト」を入力にしている。ただし、空白は思ったほど広くない。タップ座標を線形層で言語モデルの埋め込みに写す実装は FUTO Keyboard（2023 年 12 月, OSS）にすでにある ([FUTO Keyboard](https://github.com/futo-org/android-keyboard/blob/master/native/jni/org_futo_inputmethod_latin_xlm_LanguageModel.cpp))。タッチ位置を LLM の注意機構に入れる手法も Tap&Say（CHI 2025）にある ([Tap&Say](https://par.nsf.gov/servlets/purl/10629317))。さらに「CTC で事前学習したエンコーダ → MLP → LoRA の小型 LLM」という構成そのものは、脳信号から文を出す BIT で試されている。BIT では、この一体型（WER 15.67%）が、CTC＋n-gram＋LLM 再採点のカスケード型（カスケード, 6.35%）に**負けたまま**だった ([BIT](https://arxiv.org/html/2511.21740v4))。音声でも、ドメイン内では「CTC＋LLM の後段融合」が一体型と同等以上という比較がある ([Schmitt ら](https://arxiv.org/html/2603.15045v3))。したがって新規性は「音声 LLM 型の構成をなぞりの軌跡と時間（止まり）に適用し、かな漢字変換を含む日本語の文を一段で出す。そのうえで、止まりと文脈の両方を本当に使っていることを実験で示す」点に絞るべきである。研究の勝敗は、**CTC の N-best を同じ LLM で並べ替える強いカスケードに対して、文脈だけでは決まらない最小対でどれだけ勝てるか**で決まる。設計は定石どおり（4 点連結＋2 層 MLP、段階学習、CTC の補助損失）でよい。ただし三つの注意が要る。止まりの情報を平均で消さないこと、CTC の目標を重複を縮めない綴りにすること、LLM が軌跡を無視していないかを雑音入力と止まりの差し替えで必ず確かめることである。最大のリスクは二つある。合成と実データのずれ（班の CTC は合成 96% → 実データ 66.8%）と、速く文章をなぞると止まりが消える可能性である。

## 軌跡を LLM に直結した例はないが、タッチを言語モデルに入れた先例は二つある

調査では、arXiv の API、Google Patents、英語・中国語・日本語の Web 検索で約 20 本の検索をした。arXiv の要旨に "gesture typing" などを含む論文は 23 件あったが、LLM や事前学習 LM を使うものは 0 件だった ([arXiv API](http://export.arxiv.org/api/query?search_query=(abs:%22gesture%20typing%22%20OR%20abs:%22swipe%20typing%22%20OR%20abs:%22word-gesture%22%20OR%20abs:%22gesture%20keyboard%22)&sortBy=submittedDate&sortOrder=descending&max_results=60))。特許も、なぞり×言語モデルの 1,578 件の上位を見た範囲では、埋め込みで統合するものは 0 件だった ([Google Patents](https://patents.google.com/xhr/query?url=q%3D(%22gesture%20typing%22%20OR%20%22swipe%20typing%22%20OR%20%22glide%20typing%22%20OR%20%22shape%20writing%22%20OR%20%22continuous%20path%22%20OR%20%22gesture%20keyboard%22%20OR%20%22swipe%20input%22)%20(%22language%20model%22%20OR%20transformer%20OR%20LLM)%26after%3Dpriority%3A20210101%26num%3D100&exp=))。大手の最も近い出願は、Google の「タッチ画像からキーを推定して言語モデルを適用する」もの（優先日 2024） ([US20260086712A1](https://patents.google.com/patent/US20260086712A1/en)) と、Apple の「タップとなぞりの統一入力モデル」（2021、放棄） ([US20220391585A1](https://patents.google.com/patent/US20220391585A1/en)) である。Google の対応論文を見ると、統合は空間モデルと文字 LM の**確率の掛け算**で、LLM の内部には入れていない ([Lertvittayakumjorn ら UIST 2024](https://arxiv.org/html/2410.02264))。

最も近い先例の一つ目は **FUTO Keyboard の言語モデル**である。タップごとに、キーボードの幅と高さで正規化した (x, y) を線形層で埋め込み次元に写し、特殊トークンの間にソフトトークンとして入れて、訂正後の単語を生成する。「座標 → 言語モデルの埋め込み」という発想は、2023 年 12 月にすでに OSS として実装されていた。ただし、2026-12-11 時点の本体のコードでは、なぞり入力のときは言語モデルを呼んでいない。つまり**タップ専用**である。軌跡のエンコーダも時間の情報もなく、精度の評価も公開されていない ([FUTO Keyboard .cpp](https://github.com/futo-org/android-keyboard/blob/master/native/jni/org_futo_inputmethod_latin_xlm_LanguageModel.cpp); [LanguageModel.kt](https://github.com/futo-org/android-keyboard/blob/master/java/src/org/futo/inputmethod/latin/xlm/LanguageModel.kt))。二つ目は **Tap&Say（CHI 2025）**である。打ち間違えた所の近くをタップし、正しい語句を声で言うと文が直る。タッチ位置を「触れたトークンの位置」に変え、FLAN-T5-Base の注意スコアに学習可能なバイアスを足す。Top-1 は 0.9610 で、タッチなしの微調整 LLM（0.7893）を大きく上回った ([Tap&Say](https://par.nsf.gov/servlets/purl/10629317))。こちらも座標を埋め込んではおらず、用途は入力のデコードではなく修正である。

なぞりを事前学習 LM に入れた既存研究は、どれも軌跡を**最寄りキーの文字列**にしてから入れている。PhraseSwipe（UIST 2022）は、BERT は言語のトークン用で、平面上の点の列はそのまま扱えないと明記した。そこで軌跡を文字列に直し、停止点を除いて 500 点に取り直している ([PhraseSwipe](https://www.sfu.ca/~xingdong/papers/PhraseSwipe.pdf))。Ma ら（CHI 2025）も 32 点の最寄りキー文字列を FLAN-T5-small に入れる ([Ma ら](https://pmc.ncbi.nlm.nih.gov/articles/PMC12723528/))。どちらの変換でも、**止まりの時間は LLM に届かない**。この「文字列にするしかなかった」という制約を、つなぎ部で外すことが提案の動機になる。

漢字圏でも、LLM 入力法の入力はテキストである。PinyinGPT は、ピンインを文脈に連結して中国語 GPT で変換する ([PinyinGPT](https://arxiv.org/html/2203.00249v2))。GeneInput はノイズを含むピンインのキー列を LLM で変換する ([GeneInput](https://arxiv.org/abs/2311.01166))。HuoziIME は端末内 LLM の入力法である ([HuoziIME](https://aclanthology.org/2026.acl-demo.32.pdf))。Zenzai はカタカナの読みを特殊トークンで条件にして、GPT-2 で漢字かな交じり文を出す ([Zenzai](https://www.anlp.jp/proceedings/annual_meeting/2025/pdf_dir/P1-19.pdf))。系譜としては、「ピンインを文脈に連結（PinyinGPT）」→「読みを特殊トークンで連結（Zenzai）」→「軌跡の埋め込みをソフトトークンで連結（提案）」と一本の線で説明できる。2026 年 4 月の日本語 IME ニュースのまとめにも、タッチ入力を LLM でデコードする項目はない ([IME news 2026-04](https://zenn.dev/komatsuh/articles/komatsuh_ime_news_2026_04))。

一方、「音声 LLM 型の構成を音声以外の時系列に使う」こと自体は新しくない。BIT（脳→文） ([BIT](https://arxiv.org/html/2511.21740v4))、Sign2GPT（手話→文） ([Sign2GPT](https://arxiv.org/html/2405.04164v1))、OpenTSLM（時系列 QA） ([OpenTSLM](https://arxiv.org/html/2510.02410v1)) が、エンコーダ → プロジェクタ → LoRA 付き LLM の形をすでにとっている。打鍵に近い筋電のタイピングでも、LLM はテキストの仮説を直す役（[EMNLP 2026](https://aclanthology.org/2026.emnlp-main.598/)）か、スコアを足す役（[Typing Matters](https://arxiv.org/html/2611.18464)）にとどまっている。

| 研究 | なぞり・タッチの表し方 | 言語モデルへの入れ方 | 出力 | 提案との違い |
|---|---|---|---|---|
| [FUTO Keyboard の LM](https://github.com/futo-org/android-keyboard/blob/master/native/jni/org_futo_inputmethod_latin_xlm_LanguageModel.cpp)（OSS, 2023-12） | タップ 1 回＝正規化した (x, y) の 1 点 | 線形層で埋め込みに写し、ソフトトークンとして挿入 | 訂正後の 1 語 | タップだけ。現行版ではなぞりは LM に入らない。軌跡エンコーダも時間もない |
| [Tap&Say](https://par.nsf.gov/servlets/purl/10629317)（CHI 2025） | 触れたトークンの位置（離散値） | FLAN-T5-Base（250M）の注意にバイアスを足す | 修正した文 | 入力のデコードではなく修正。座標は埋め込まない |
| [PhraseSwipe](https://www.sfu.ca/~xingdong/papers/PhraseSwipe.pdf)（UIST 2022） | 500 点 → 最寄りキーの文字列（停止点は除く） | BERT で初期化した seq2seq にテキストで | 最大 5 語の英語フレーズ | 区切りのない 1 本のなぞり。時間を捨てる。英語のみ |
| [Ma ら](https://pmc.ncbi.nlm.nih.gov/articles/PMC12723528/)（CHI 2025） | 32 点 → 最寄りキーの文字列 | FLAN-T5-small（77M）にテキストで | 英単語 1 語 | 時間を捨てる。単語単位。語彙外の出力を防ぐ仕組みがない |
| [sumire-glide](https://github.com/KazumaProject/sumire-glide)（OSS, 2026-12） | 軌跡 → 1D-TCN＋CTC | LLM なし。4-gram で連文節を並べ替え | 日本語ローマ字 → かな | 日本語の実データがない。促音の止まり方は仮定の割合で合成 |
| [PinyinGPT](https://arxiv.org/html/2203.00249v2)／[Zenzai](https://www.anlp.jp/proceedings/annual_meeting/2025/pdf_dir/P1-19.pdf) | ピンイン／カタカナ読み（テキスト） | 文脈に連結（Zenzai は特殊トークン） | 漢字の文 | 入力は確定したテキスト。軌跡は入らない |
| [BIT](https://arxiv.org/html/2511.21740v4)（脳→文, 2025–26） | 皮質内電極の信号 | CTC 事前学習エンコーダ → MLP → LoRA の 1.5B LLM | 英語の文 | 構成はほぼ同じ。対象が脳信号で、一体型はカスケードに負けた |

### 止まりの測定は、なぞり入力ではまだ誰もしていない

重なる文字（二重文字）でなぞりの指が止まるかを実測した研究は見つからなかった。Grammarly は、特定の文字で長くとどまったことを to／too の区別に使えるとブログに書いているが、数値はない ([Grammarly](https://www.grammarly.com/blog/engineering/deep-learning-swipe-typing/))。Google の特許は、キー上で止まると文字を確定できるとし ([US9134906](https://patents.google.com/patent/US9134906))、CTC の空白記号で「とどまっているだけ」と「本当の二重文字」を分けると書く ([US9678664B2](https://patents.google.com/patent/US9678664B2/en))。しかし、どちらも効果を測っていない。近い分野の結果は、止まりが「自然に起きる」とは限らないことを示す。熟練者の手書きでは、重複文字にむしろ余分な間が生じない ([Kandel ら 2013](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2013.00729/full))。視線入力では、同じ文字の再選択に 120 ms の待ち時間を足しても、多くの人には足りなかった ([Majaranta ら 2006](https://www.yorku.ca/mack/uais2006.html))。したがって、班の P01 パイロット（重なるキーの近くで中央値 +133 ms、組の中で中心化した止まりだけで AUC 0.88）を複数人に広げれば、それ自体が新しい測定になる。止まりが出なかったとしても、否定的な結果として報告する価値がある。

「文節ごとに指を離す」設計にも、はっきりした裏付けがある。Vertanen ら（CHI 2018）は、1 回の認識に渡す語数を増やすと、語の区切りが確実に分かる条件では誤りが減った（CER 2.3% → 1.8%）と報告した。区切りをデコーダに推定させる条件では、2.3% のまま変わらなかった ([Vertanen ら](https://www.keithv.com/pub/impact/vertanen-impact.pdf))。区切りのない PhraseSwipe でも、5 語を 1 本でなぞったときの Top-1 は 65.7% で、1 語ずつの理論値 55.8% を上回った ([PhraseSwipe](https://www.sfu.ca/~xingdong/papers/PhraseSwipe.pdf))。PinyinGPT では、頭文字だけの略記ピンインの P@1 が、文脈 0〜3 字の 30.11 から、10 字以上の 59.39 まで上がった ([PinyinGPT](https://arxiv.org/html/2203.00249v2))。文脈を長くするほど曖昧さが解けるという、文章モードの根拠になる。

### 新しさの書き方

以上から、主張は次の形に絞るのが安全である。「なぞりの軌跡（道のりで取り直した点の列と、各点での滞在時間）を、CTC で事前学習した系列エンコーダとフレーム連結の MLP で日本語 LLM の埋め込み空間に写し、LoRA で調整した LLM から漢字かな交じり文を直接生成する構成は、調べた範囲（論文・特許・主要 OSS、2026-12-11 時点）では報告がない。タッチを言語モデルの内部に入れた先例（タップ座標の線形射影の FUTO Keyboard、タッチ位置の注意バイアスの Tap&Say）とは、入力が連続した軌跡と時間であること、出力がかな漢字変換を含む文であることで異なる。さらに、日本語のなぞりで重なる文字での止まりを初めて実測し、止まりと文脈のどちらが効いたかを、最小対と入力の差し替えで切り分けた。」

逆に、次の言い方は避ける。「日本語初のなぞり入力」（KanaShark、sumire-glide、iOS 18 がある）。「タッチや座標を LLM に入れた初めての研究」（FUTO Keyboard、Tap&Say）。「LLM でなぞりをデコードした初めての研究」（Ma ら）。「文単位のなぞり入力の初めて」（PhraseSwipe）。「音声 LLM の構造を音声以外に使った初めて」（BIT、Sign2GPT）。「止まりを特徴量に使った初めて」（Grammarly、Google の特許）。なお、ACM DL の全文、J-STAGE、IPSJ 電子図書館、WISS・インタラクションの予稿集、J-PlatPat は直接は検索していない。投稿前にこれらを確認する必要がある。

## 同じ構造は脳→文で試され、強いカスケードに負けた

提案に最も近い構成の結果は、厳しいものだった。BIT は 367 時間の神経記録でエンコーダを自己教師ありで事前学習し、音素の CTC で調整したあと、Linear-ReLU-Linear のプロジェクタで LLM につなぎ、LoRA で文単位に学習した。最良の LLM は 1.5B の Aero1-Audio である。一体型の WER は 15.67% で、先行の一体型（24.69%）を大きく下回った。それでも、同じエンコーダに 5-gram と OPT の再採点を組み合わせたカスケードの **6.35% には届かなかった**。2025 年版のデータでも、一体型 11.06% に対してカスケード 4.06% だった。1 文の処理時間も、一体型 0.95 秒、カスケード 0.24 秒だった ([BIT](https://arxiv.org/html/2511.21740v4))。

音声の比較も同じ方向を示す。Schmitt ら（2026）は、約 2.5 万時間の英語で三つの方式を比べた。Qwen2-0.5B のとき、dev/test の WER は、一体型の音声 LLM が 5.76/6.64、一体型＋CTC 併用が 5.41/5.94、CTC＋LLM の後段融合（shallow fusion）が 5.30/5.82 だった。**後段融合はほぼ全設定で一体型と同等以上**だった。一体型が勝ったのはドメイン外のデータだけ（平均 10.29 対 11.06）である。著者は、音声 LLM は強い後段融合と比べるべきだと提言している ([Schmitt ら](https://arxiv.org/html/2603.15045v3))。「Phonemes vs. Projectors」（2026）では、CTC で音素列を出して LLM が書記素に直す方式と、MLP プロジェクタ方式が、LibriSpeech ではほぼ同点（2.78/6.75 対 2.85/6.79）だった。一方、約 20 時間しかない低資源のタタール語では、**プロジェクタ方式 33.58% に対して音素方式 17.44%** と、誤りがほぼ半分になった ([Phonemes vs. Projectors](https://arxiv.org/html/2604.09332v1))。なぞり入力に置き換えると、「CTC でローマ字やかなを出す → LLM でかな漢字変換する」方式がこれに当たる。合成データとのずれがあり、実データが少ない班の状況は、まさに低資源の側である。

一体型が勝った例は、テキストと埋め込みを**両方**使う混合型に多い。Li ら（Interspeech 2024）は、CTC の仮説をテキストのプロンプトとして LLM に入れつつ、音声の埋め込みも入れた。CER は 8.09 で、Qwen-Audio の 9.62 を下回った ([Li ら](https://www.isca-archive.org/interspeech_2024/li24t_interspeech.pdf))。Brain2Qwerty の第 2 版も、文字の仮説と単語ごとにまとめた埋め込みの両方を Qwen3-4B に渡すと報じられている ([The Batch](https://www.deeplearning.ai/the-batch/text-without-typing))。LLM を「上位の仮説を見て書き直す役」に置くだけで大きく伸びた例もある。無声発話の筋電では、WER が 28.8% から 12.2% に下がった ([MONA LISA](https://arxiv.org/html/2403.05583v1))。逆に、時系列予測の分野では、LLM を取り除いても、重みをランダムにしても性能が変わらなかった ([Tan ら](https://arxiv.org/abs/2406.16964))。LLM の寄与を主張するには、LLM なしの対照が要る。

この結果から、計画の実験 4 の「4（N-best を LLM で並べ替え）と 5（提案）の差」は、提案が勝つ前提で組むと危ない。4 は弱い比較対象ではなく、**主な対抗馬**である。N-best の数と重みを開発データで十分に調整しておかないと、「提案が勝った」という主張は査読で崩れる。比較表は次のように広げるとよい。

| # | 手法 | 何を確かめるか | 根拠 |
|---|---|---|---|
| B1 | SHARK2＋頻度 | 学習なしの下限 | 計画どおり |
| B2 | CTC＋頻度（単語ごと） | 今の仕組み | 計画どおり |
| B3 | CTC → 1 本のかな → zenz | 素朴なカスケード型 | [Zenzai](https://www.anlp.jp/proceedings/annual_meeting/2025/pdf_dir/P1-19.pdf) |
| B4 | CTC の N-best → 同じ LLM で変換・並べ替え（N と重みは開発データで調整） | **最強のカスケード**。提案の主な対抗馬 | [BIT](https://arxiv.org/html/2511.21740v4)、[Schmitt ら](https://arxiv.org/html/2603.15045v3) |
| B5 | B4＋止まりの点数（方法A） | 止まりは後段で足すだけで足りるか | 班の P01 で最小対 45.3% → 59.8% |
| B6 | 混合型：CTC の仮説テキスト＋軌跡の埋め込みを両方 LLM へ | 一体化の利点は埋め込みにあるのか、テキストで足りるのか | [Li ら](https://www.isca-archive.org/interspeech_2024/li24t_interspeech.pdf) |
| B7 | 同じ規模の Transformer デコーダ（事前学習した LLM なし） | LLM の事前知識の寄与 | [Tan ら](https://arxiv.org/abs/2406.16964) |
| B8 | 点ごとの (x, y, 時間) を線形層で直接 LLM へ（軌跡エンコーダなし） | 軌跡エンコーダの必要性 | [FUTO Keyboard](https://github.com/futo-org/android-keyboard/blob/master/native/jni/org_futo_inputmethod_latin_xlm_LanguageModel.cpp) |
| B9 | 文脈だけの LLM（重複を縮めた読み＋文脈、軌跡なし） | 言語の事前知識だけでどこまで当たるか。「文脈で決まらない組」の定義に使う | [EEG→文の雑音基準](https://arxiv.org/html/2405.06459v4) |
| 上限 | 正しい読みを同じ LLM に入れる | 変換に由来する誤りの下限 | 前回の調査 |
| 参考 | sumire-glide（公開モデル） | 動く公開システム | [sumire-glide](https://github.com/KazumaProject/sumire-glide) |

指標についても、先行研究から決まることがある。最小対の正解率は、B9 が正しく当てた「文脈で決まる組」と、当てられなかった「文脈で決まらない組」に分けて出す。止まりが効くのは後者のはずで、提案が B4・B5 に勝つ余地も主に後者にある。軌跡に対応しない語を出した割合（幻聴の率、次の節）と、辞書にない語を出した割合も載せる。LLM デコーダが存在しない語を出す率を測った論文は、調べた範囲にはない。ここは差別化になる。1 文の処理時間も必ず載せる。さらに、LLM を LoRA で調整した前後で、読みからの変換力が落ちていないかを AJIMEE-Bench（200 問）で確かめておくとよい ([AJIMEE-Bench](https://github.com/azooKey/AJIMEE-Bench))。ただし 200 問では 1 問が 0.5 ポイントに当たるので、細かい差は検定なしに論じられない。

計画 15.8 の事前検証の基準も見直したい。今の基準は「CTC＋頻度の最小対 45.3% を上回るか」だが、止まりを後段で足すだけの試作（方法A）が、P01 ですでに 59.8% を出している。**超えるべき線は 59.8% のほう**である。

## 設計は定石でよいが、止まりを消さず、LLM に軌跡を見させる工夫が要る

### つなぎ部と間引き：4 点連結＋2 層 MLP で十分、ただし LLM に渡す数は文字数を下回らせない

計画の「隣り合う 4 点を連結して 2 層の全結合層へ」は、音声 LLM の定石そのものである。SLAM-ASR は 5 フレームを連結して「線形 → ReLU → 線形」で写し、エンコーダと LLM を凍結したまま LibriSpeech で WER 1.94/3.81 を出した ([SLAM-ASR](https://arxiv.org/html/2402.08846v1))。Seed-ASR は 4 フレーム連結＋線形で、間引き方を変えても差がなかったので最も単純な方法を選んだ ([Seed-ASR](https://arxiv.org/html/2407.04675))。FireRedASR-LLM も 2 層の MLP である ([FireRedASR](https://arxiv.org/html/2501.14350))。5 種類のアダプタを比べた研究は、**エンコーダの選び方が最も効き、アダプタの違いの影響は中くらい**と結論した ([Verdini ら](https://arxiv.org/abs/2409.17044))。SLAM-ASR でも、エンコーダを Whisper-tiny から Whisper-large に変えると WER は 7.07 から 2.58 に下がった ([SLAM-ASR](https://arxiv.org/html/2402.08846v1))。Q-Former を試す時間があるなら、エンコーダとデータに回すほうがよい。

効いてくるのは間引きの強さである。中国語方言の比較では、Conv1d で LLM に渡す頻度を 25 Hz から 3.125 Hz まで下げると、CER が 16.48 から 38.97 に悪化した ([Xu ら](https://arxiv.org/html/2505.21138))。Schmitt らでも、間引き率 20 では単独の LLM 復号が悪化した（6.06 → 6.95）。ただし CTC と合わせて復号すれば、ほぼ劣化しなかった（6.11） ([Schmitt ら](https://arxiv.org/html/2603.15045v3))。一方、Fathullah らは 80 ms から 960 ms まで粗くしても、平均 WER が 9.7 から 11.1 に下がるだけで崩れなかった ([Fathullah ら](https://arxiv.org/html/2307.11795v1))。安全側の目安は、**LLM に渡すトークンの数が、出力するローマ字の文字数を下回らないこと**である。なぞりの特徴量は道のり 0.25 キーごとの点なので、4 点連結は「キー 1 個分の道のり＝1 トークン」に当たる。計画の「1 文約 60 トークン」は、ローマ字 30〜45 文字の文なら 1 文字あたり 1.3〜2 トークンで、下限に近い（自前の概算）。まず実データで 1 文字あたりのトークン数を数え、1 を割る文が多ければ連結数を 2 に下げる。

止まりについては、道のり基準の取り直しに特有の落とし穴がある。指が止まっても道のりは増えないので、**止まっている間に点は増えない**。止まりの情報は、各点に足す「その点にいた時間」という特徴量にしか残らない。4 点を**連結**する方式なら、この特徴量はそのまま次の層に届く。しかし、かなや文節ごとに埋め込みを**平均**してまとめる方式（Brain2Qwerty 第 2 版のような単語単位のプーリング ([The Batch](https://www.deeplearning.ai/the-batch/text-without-typing))）にすると、1 点だけの長い滞在は平均で薄まる。CTC の空白フレームを捨てて「ほぼ 1 文字 1 トークン」にする CTC 圧縮 ([Schmitt ら](https://arxiv.org/html/2603.15045v3); [CJST](https://arxiv.org/abs/2411.07607)) は、なぞりの離散的な性質に合うので比較の候補になる。ただしその場合も、二重文字が「t・空白・t」として CTC から出ていなければ、圧縮の時点で 1 つにまとめられてしまう。CTC の事後確率で LLM の埋め込みを重み付き平均する LegoSLM ([LegoSLM](https://arxiv.org/abs/2505.11352)) は、CTC の出力単位を LLM の語彙に合わせる必要があるので、ローマ字の CTC のままでは使えない。

ここから最も大事な注意が出てくる。**CTC の学習目標を、重複を縮めない綴り（kitte）にすること**である。重複を縮めた目標（kite）で学習すると、エンコーダは止まりを捨てるように学ぶ。そうなると、その上の LLM には区別の手がかりが届かない。インドの言語のなぞりでは、空白記号があっても、時間の手がかりのない合成データで学習した CTC が mashhuur を mashuur と、連続した同じ文字を落とした ([Biju ら](https://arxiv.org/abs/2203.14049))。

文節の区切りに専用の埋め込みを入れる案は、Vertanen らの「区切りが確実なら文脈が効く」という結果と合う。1 文節ずつ確定させる UI にするなら、単語境界を明示して途中結果を出す方策（[Sarhangzadeh & Watanabe, ACL Findings 2024](https://aclanthology.org/2024.findings-acl.479)）が参考になる。

zenz を使う場合の注意もある。zenz は、カタカナの読みと左右の文脈を特殊トークンで区切る入力形式を持つ ([zenzai.md](https://github.com/azooKey/AzooKeyKanaKanjiConverter/blob/main/Docs/zenzai.md))。読みの部分をつなぎ部の出力に置き換えれば、既存の条件付けをそのまま流用できる。ただし zenz は語彙 6000 の文字・バイト単位の GPT-2 なので、LoRA の対象になる層の名前は Qwen 系と違う。また、計画にある xsmall「22.5M」は、論文とモデルカードの 26M と食い違っている ([Zenzai](https://www.anlp.jp/proceedings/annual_meeting/2025/pdf_dir/P1-19.pdf); [zenz-v2.5-small](https://huggingface.co/Miwa-Keita/zenz-v2.5-small))。読みを別のエンコーダで符号化し、デコーダに交差注意で入れる 35M の変換モデルもある ([kanakanji-encdec-35m](https://huggingface.co/yuuki14202028/kanakanji-encdec-35m))。ソフトトークン方式の比較相手になる。

### 段階学習：エンコーダを凍らせて、つなぎ部を先に合わせる

計画の 3 段階（① CTC でエンコーダ、② つなぎ部だけ、③ つなぎ部＋LoRA）は、多くの音声 LLM と一致する ([Li ら](https://www.isca-archive.org/interspeech_2024/li24t_interspeech.pdf); [Seed-ASR](https://arxiv.org/html/2407.04675); [Xu ら](https://arxiv.org/html/2505.21138))。最も具体的な数値は SLAM-ASR にある。エンコーダを凍らせると、学習の途中で次トークンの正解率が急に跳ね上がる「整合」が約 1,000 ステップで起きた。エンコーダも学習させると約 25,000 ステップかかり、WER も 4.33/8.62 から 12.79/22.83 に大きく悪化した ([SLAM-ASR](https://arxiv.org/html/2402.08846v1))。手話でも、エンコーダと LLM を最初から一緒に学習すると性能が悪かったため、エンコーダを凍結している ([FLa-LLM](https://aclanthology.org/2024.lrec-main.620.pdf))。段階 ② ではエンコーダを凍らせ、次トークンの正解率の急上昇を「整合できた」合図として見るとよい。これは計画 15.8 の半日の事前検証で、そのまま確かめられる。Schmitt らでは、段階学習の効果は CTC を併用した復号のときにだけ出た ([Schmitt ら](https://arxiv.org/html/2603.15045v3))。評価では単独復号と CTC 併用復号の両方を報告する。

細かい設定も文献で決まる。プロンプトは短い固定文 1 種類にする。SLAM-ASR では、ランダムなプロンプトにすると WER が 2.58/6.47 から 5.90/10.02 に悪化した ([SLAM-ASR](https://arxiv.org/html/2402.08846v1))。LoRA は q/k/v/o の全部に r=16〜32 で入れるのを出発点にする。Fathullah らでは、平均 WER が rank 0（LLM 凍結）の 10.9 から、rank 8 で 10.5、16 で 9.7、32 で 9.5 と下がった ([Fathullah ら](https://arxiv.org/html/2307.11795v1))。0.5B 以下なら、LoRA ではなく全体を微調整するのも選択肢になる。Schmitt らでは全体の微調整のほうが LoRA より良かった（5.72 対 5.99）。どの LLM を選ぶかでも差が大きい。同じ 2B 前後でも、10 時間のデータで EuroLLM-1.7B は WER 14.0、Salamandra-2B は 33.6 だった ([Fong ら](https://arxiv.org/html/2508.05149))。日本語 LLM の候補 2〜3 個を段階 ② の短い試行で選別するのが効率的である。

「LLM を大きくするほど良くなる」と見せる計画（22.5M → 310M → 1.5B）には注意が要る。BIT では、ラベル付きのデータが少ないと、**小さい LLM のほうが WER が低い**傾向が出た ([BIT](https://arxiv.org/html/2511.21740v4))。後で述べるように、幻聴は LLM が大きいほど増えたという報告もある。大きさを変える実験は、「大きさと、入力への忠実さの関係」を測る実験として設計するほうが、どちらの結果が出ても使える。なお、音声 LLM で最も小さい成功例は 135M（SmolLM2） ([AudioSLM](https://arxiv.org/html/2610.25351)) で、22〜26M は文献の範囲外である。

### 幻聴対策：CTC を「ゲート・プロンプト・長さの上限」の三つで効かせる

計画が心配する「なぞりと関係ない、もっともらしい文」は、音声 LLM でよく調べられている。AudioSLM（Interspeech 2026）は、幻聴が起きた語では全層で注意がテキスト側に偏り、音声のトークンをほとんど見ていないことを示した。SmolLM2-135M を素朴につないだモデルは、幻聴の誤り率（参照にない挿入トークンの割合）が **52.01%** だった。CTC のロジットで音声トークンにゲートをかけ、交差注意を加えると **8.69%** まで下がった。この率は LLM が大きいほど上がった（360M で 10.64、1.7B で 12.76） ([AudioSLM](https://arxiv.org/html/2610.25351))。音声とテキストが食い違う刺激でも、GPT-4o は「音声に従え」と言われても 23.2% でテキストに従った ([ALME](https://arxiv.org/abs/2602.11488))。きって／きて は、どちらも日本語として自然な語なので、**LLM が文脈だけで選んで止まりを無視しやすい**、まさに危ない場面である。

効果が数値で出ている対策は三つある。一つ目はプロンプトとしての CTC 仮説である。Li らは CTC の貪欲解をテキストで LLM に渡し、ただし確率 0.5 で抜いて頼りすぎを防いだ。二つ目は長さの上限である。Li らは、LLM の出力が CTC 仮説の 1.5 倍を超えたら非自己回帰の結果に切り替えた。この混合復号で、挿入誤りは 4,160 から 2,251 に、文の繰り返しは 0 に減った ([Li ら](https://www.isca-archive.org/interspeech_2024/li24t_interspeech.pdf))。三つ目は CTC との合わせた復号である。Schmitt らでは、Qwen2-0.5B の削除誤りが 1.49 から 1.03 に減った。逆に、長さで正規化した幅 32 のビーム探索では、1 発話で 500 語以上が挿入されたこともあった ([Schmitt ら](https://arxiv.org/html/2603.15045v3))。Seed-ASR も、文脈なしのスコアで音響的にありえないトークンを先に刈り込むことが、幻聴を減らすうえで重要だったとしている ([Seed-ASR](https://arxiv.org/html/2407.04675))。一方、否定的な結果もある。32 本の候補を出してから CTC で並べ替えるだけでは、挿入はむしろ増えた（1.55% → 1.78%） ([Grounded in Sound](https://arxiv.org/html/2609.14455))。CTC は後から並べ替えに使うより、復号の途中で効かせるほうがよい。

ここに、なぞり特有の実装上の壁がある。CTC の単位はローマ字、LLM の出力は漢字かなのサブワードなので、**CTC の接頭辞スコアをそのままは計算できない**。解決策は二つ考えられる（どちらも文献での直接の前例は見つけていない）。一つは、LLM の候補を読み（かな → ローマ字）に戻してから CTC で採点する方法で、トークン化の違いを再トークン化で吸収する Delayed Fusion と同じ考え方である ([Delayed Fusion](https://arxiv.org/abs/2501.09258))。もう一つは、LLM に先にカタカナの読みを出させ、続けて漢字かな文を出させる 2 段の出力である。読みの部分は CTC で直接採点でき、長さの上限も読みで決められる。音節と文字の中間予測を交互に使う日本語 ASR の手法 ([Fujita ら](https://arxiv.org/abs/2204.00175)) とも整合し、zenz の「読み → 変換」の形にも近い。班の規模では後者のほうが実装しやすい。さらに、LoRA の倍率を推論時に下げると、入力への忠実さと LLM らしさの釣り合いを後から調整できる ([SALMONN](https://arxiv.org/html/2310.13289v2))。CTC の重みと合わせて、開発データで決める候補になる。

対策が効いたかは、別の検査で示す必要がある。脳波→文の研究では、本物の脳波と純粋な雑音で BLEU-1 がほぼ同じだった（教師強制ありで 39.31 対 39.69） ([EEG→文の検証](https://arxiv.org/html/2405.06459v4))。手話翻訳でも、偽の動画からもっともらしい文が出た ([Grounding or Guessing?](https://arxiv.org/html/2510.18439))。なぞりでは最低限、次の四つを載せたい。(a) 軌跡を雑音や別の文の軌跡に入れ替えたときの成績（ここで成績が落ちなければ、LLM は軌跡を見ていない）。(b) 正解の前の語を与えない（教師強制なしの）自己回帰での評価。(c) 最小対で止まりの特徴量だけを差し替え、出力が「きて ↔ きって」と入れ替わるかを見る反実仮想テスト。(d) B9（文脈だけの LLM）との差。特に (c) は、「止まりと文脈を 1 つのモデルで使う」という主張を、そのまま確かめる実験になる。

### T4 の fp16：Qwen 系は bf16 で学習されていて NaN を出しやすい

T4 は bf16 に対応していない。Qwen 系は bf16 で学習されているので、fp16 では値があふれて NaN になりうる。Qwen の担当者も「想定内の不安定さ」と答えている ([Qwen issue #868](https://github.com/QwenLM/Qwen3/issues/868))。2026 年 11 月には、Qwen2.5-0.5B を eager attention・fp16 で使い、左側のパディングが長いと、最後のトークンのロジットが NaN になる不具合が報告された。原因は、マスクに足す fp16 の最小値が -inf に丸められ、全部が隠された行の softmax が NaN になることである。学習時に勾配が NaN になる例もある ([transformers #51079](https://github.com/huggingface/transformers/issues/51079))。さらに、本体を fp16 で読んで AMP で学習すると、「fp16 の勾配を逆スケールできない」というエラーが出る ([PEFT](https://huggingface.co/docs/peft/developer_guides/troubleshooting))。

これらの事例から組み立てた手順は次のとおりである（検証済みの手順ではない）。凍結する LLM 本体は fp16 で読み込む。学習するパラメータ（エンコーダ、つなぎ部、LoRA）は fp32 のまま持つ（新しい PEFT は LoRA を自動で fp32 にする）。そのうえで autocast と GradScaler を使う。注意機構は `attn_implementation="sdpa"` を指定し、パディングは右側に寄せる。CTC の損失と最終ロジットの損失は fp32 に戻して計算する。GradScaler がステップを飛ばした回数を記録し、多ければその LLM を候補から外す。0.5B 以下なら fp32 のまま学習するのも手である。zenz（GPT-2）や、ほかの日本語小型 LLM の fp16 での安定性は今回調べていないので、15.8 の事前検証で確かめる。ライセンスも候補選びに関わる。zenz は CC BY-SA 4.0 で、派生モデルを配る場合は継承が要る ([zenz-v2.5-small](https://huggingface.co/Miwa-Keita/zenz-v2.5-small))。Qwen2.5-1.5B は Apache-2.0 ([Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B)) だが、TinySwallow-1.5B は研究開発用の試作と書かれている ([TinySwallow](https://huggingface.co/SakanaAI/TinySwallow-1.5B))。

計画の「1.5B の LoRA で 1 時間に約 10 万文」も見直しておきたい。1 文 100 トークンなら毎秒約 2,800 トークンになる。LoRA で本体を凍らせても、順伝播と逆伝播で 1 トークンあたり約 4×（パラメータ数）回の演算が要る。すると約 17 TFLOPS を出し続ける必要があり、T4 の fp16 の公称ピーク（65 TFLOPS）の約 4 分の 1 に当たる（自前の概算）。FlashAttention なしでは楽観的な値で、メモリ節約のために勾配チェックポイントを使えばさらに遅くなる。系列が長いほどメモリも増える ([OpenTSLM](https://arxiv.org/html/2510.02410v1))。まず 0.5B で実測し、1.5B は時間に余裕があれば、と位置づけるのが安全である。

## 合成 96%・実 66.8% のずれは既知の型で、英語の実データが近道になる

班の CTC は、合成データでは約 96%、P01 の実データでは 66.8% だった。合成の速さは毎秒 9.8 キー分で、実際は約 15 キー分だった。この構図は先行研究とよく一致する。Apple は、同じ 110 万件で比べると、手続き的な合成だけで学習したモデルは 35.0% で、実データだけのモデル（58.5%）の約 6 割にとどまったと報告した。スプライン合成を実データに混ぜると、精度は 62.2% から 59.5% に**下がった**。GAN で実データの癖を移した合成は、5:1 まで増やしても効き、66.8%（+4.6 ポイント）になった ([Apple ICASSP 2020](https://ar5iv.labs.arxiv.org/html/2004.07800))。FUTO は、約 100 万件の英語の実データに最小躍度の合成 17 万件を足しても、成績がほぼ動かないことを示した（93.13 → 93.22）。同じエンコーダが合成データの検証では 96.5% を出したので、合成は「易しすぎて学習に効かない」と結論している ([FUTO Swipe](https://arxiv.org/html/2606.25247v1))。**合成の検証精度は、実データでの性能の目安にならない。**

班にとって最も効く対策は、英語の実データでエンコーダを事前学習することである。日本語のローマ字入力は英語と同じ QWERTY を使うので、違うのは文字列の統計だけである。FUTO は、英語の実データだけで学習したモデルを、配列も言語も違うロシア語に使い、幾何的な拡張込みで 77.15%、長く学習して 83.11% を出した ([FUTO Swipe](https://arxiv.org/html/2606.25247v1))。同じ配列のローマ字なら、さらに転移しやすいはずである（未検証）。FUTO のデータ（約 104 万件）と How We Swipe（1,338 人）は MIT ライセンスで使える ([How We Swipe](https://osf.io/sj67f))。sumire-glide も、FUTO の英語の実データを反転・回転して学習している ([sumire-glide](https://github.com/KazumaProject/sumire-glide))。音声 LLM の結果（エンコーダの質が最も効く）を合わせて考えると、T4 の計算資源は LLM を大きくするより、**エンコーダを英語の実データで鍛えるほうに使うほうが効く**。

合成そのものの改善点も、文献から具体的に言える。区間ごとに最小躍度でつなぐ今の方式は、IndicSwipe とほぼ同じである。この方式では、各キーで速度がほぼ 0 まで落ち、点がキーの近くに密集する ([Biju ら](https://arxiv.org/abs/2203.14049))。実際のなぞりは、角を内側で丸めて速く通る。文節全体を 1 本の最小躍度軌跡にし、経由点をキー中心から確率的にずらす方法（Quinn & Zhai 型） ([Quinn & Zhai](https://research.google/pubs/modeling-gesture-typing-movements/)) や、速度のこぶを時間方向に重ねて動きを溶け合わせる ΣΛ 型 ([Leiva ら CHI 2017](https://mintviz.usv.ro/publications/CHI2017_2.pdf)) なら、角の丸めが自然に出る。速さは、P01 の実測（中央値 0.97 秒/語）や FUTO の英語の中央値（799 ms/回）に合わせた分布から取る。止まりは、実測した分布から入れる。ただし、毎回きれいに止まる合成にすると、モデルは止まりに頼りすぎる。**「止まらない」場合も一定の割合で混ぜる**べきである。その割合は仮定ではなく実測から決める。sumire-glide の「素通り 45%・減速 35%・小さな輪 20%」は仮定の値なので、実測に置き換えれば差別化になる。少量の実データで合成を本物らしくする方法としては、数百本の実データで約 20 分で学習できる GAN-Transfer がある ([Shen ら ISMAR 2021](https://www.pokristensson.com/pubs/ShenEtAlISMAR2021.pdf))。座標と時刻の両方を生成する WordGesture-GAN もある ([WordGesture-GAN](https://dl.acm.org/doi/fullHtml/10.1145/3544548.3581279))。手書きでは、書き手ごとの実例数十個から ΣΛ で増やすと、実例を複製するより誤りが 8.6% から 6.4% に減った ([Martín-Albo ら ICFHR 2014](https://iapr.org/archives/icfhr2014/wp-content/uploads/2015/02/ICFHR2014-Albo.pdf))。

拡張は控えめにする。FUTO の拡張（回転・反転・拡大縮小・時間反転）は、別配列への転移を 40.54% から 77.15% に伸ばしたが、同じ英語 QWERTY の中では 93.91% から 93.25% にわずかに下がった ([FUTO Swipe](https://arxiv.org/html/2606.25247v1))。配列が 1 つの班では、小さな回転と拡大縮小にとどめる。速さを変える拡張がいちばん直接的な対策だが、効果を個別に測った研究はない。

実データの使い方にも注意がある。追加学習に使うなら、参加者単位で分ける。P01 だけで追加学習すると、1 人の癖に合わせすぎる。筋電のタイピングでは、ユーザーごとの適応の効果（CER 55% → 11%）が、言語モデルの効果（約 4 ポイント）より桁違いに大きかった ([emg2qwerty](https://arxiv.org/html/2410.20081v1))。個人への適応を 1 つの結果として測る価値はある。

文の側のずれも見落とせない。PhraseSwipe は、学習と同じ Yelp では 5 語で 82.4% だったが、Amazon のレビューでは 64.5% まで落ちた ([PhraseSwipe](https://www.sfu.ca/~xingdong/papers/PhraseSwipe.pdf))。T5 のかな漢字変換でも、Wikipedia で学習したモデルを掲示板の文に使うと、1−CER が 0.966 から 0.860 に落ちた ([BlindX](https://www.sea.jp/ss2025/download/2-ss2025.pdf))。視線入力の LLM 補助は、シミュレーションで 0.657 だったキー削減率が、実際の打ち間違いのある入力では 0.32〜0.36 に下がった ([SpeakFaster](https://pmc.ncbi.nlm.nih.gov/articles/PMC11530652))。田中コーパスと Wikipedia で学習するなら、評価には別の文体の文も混ぜる。LLM の側は、テキストだけのデータでも鍛えられる。ローマ字の脱落・付加・隣接キー・順序入れ替えの 4 種類の誤り ([LREC 2026](https://aclanthology.org/2026.lrec-1.337.pdf)) をかな列に入れた「ノイズ入りの読み → 漢字かな文」で LoRA を予習させておくと、軌跡の誤りに強くなる。CTC プロンプト型の音声認識でも、テキストだけのデータで拡張できたと報告されている ([Tsunoo ら](https://arxiv.org/abs/2309.08876))。なお、3B の汎用 LLM にそのままローマ字の誤りを直させると、CER は 0.901 でほぼ失敗した ([LREC 2026](https://aclanthology.org/2026.lrec-1.337.pdf))。ノイズ入りの入力での微調整は必須である。

## 止まりの分析は、角・終点・速さを統制しないと読み違える

止まりの分析で最も危ないのは、二重文字の効果と、どのキーでも起こる減速を取り違えることである。最小躍度モデルでは、速度は経由点（キー）ごとに最小になる ([Biju ら](https://arxiv.org/abs/2203.14049))。CLC モデルでは、角の正味の時間は 40 ms 未満だが、角はストロークを 2 つに分けるので、加速と減速がもう一度起こる ([Cao & Zhai CHI 2007](https://perso.lisn.upsaclay.fr/anab/teaching/evaluation/papers/clc.pdf))。Google の特許も、遅い点や止まった点を、キーに対応する点の候補として重みづけている ([US9134906](https://patents.google.com/patent/US9134906))。kitte の t は、t → e で向きが変わる角であり、文節の最後なら終点の近くでもある。P01 の +133 ms は、二重文字のせいなのか、角や終点のせいなのかを、まだ分けられていない。

統制のしかたは次のとおりである。比較の相手を三つに分ける。(1) 向きが変わる単独のキー（角）、(2) まっすぐ通過する単独のキー、(3) 文節の始点と終点。角度と、文節の中での位置を共変量に入れる。同じキーどうしで比べる。速さは指や画面の大きさで変わるので ([How We Swipe](https://researchconnect.stonybrook.edu/en/publications/how-we-swipe-a-large-scale-shape-writing-dataset-and-empirical-fi/))、止まりは人ごと・語ごとの速さで割って正規化する。P01 では、全体の所要時間も 20 組すべてで長い方の語が長かった（中央値 +243 ms）。差が重なるキーの所に集中しているのか、語全体がゆっくりなだけなのかを、重なるキーとほかのキーの比で確かめる。語全体の速さだけを使うモデルと比べるのもよい。しきい値は、評価する組を除いた組で決める（P01 の試作と同じ）。複数人では、参加者を変量効果に入れるか、1 人を除いて学習する評価（LOSO）にする。

行動の条件も記録して分ける。第一に、丁寧に 1 語ずつなぞる単語モードと、速く文章をなぞる文章モードで比べる。P01 の結果は丁寧な条件のものである。熟練者の手書きで重複文字に余分な間がないこと ([Kandel ら 2013](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2013.00729/full)) を考えると、**速くなぞると止まりが消える**可能性は十分ある。第二に、教示を変える。「教示なし」「重なる所で止まって」「輪を描いて」の 3 条件を比べた研究はないので、比べれば新しい評価になる。第三に、出題の見せ方をそろえる。かなで「きって」と見せると「っ」が目に入るが、漢字の「切って」では入らない。この違いが止まりを変えるかもしれない（推論）。第四に、回数を重ねたときの変化を見る。慣れると止まりが減るかもしれない。第五に、端末と記録間隔を記録する。止まりは各点の時刻から測るので、端末ごとの記録間隔の違いが測定に混ざる（推論）。視線入力では、同じ文字のための待ち時間の足りる量に大きな個人差があった ([Majaranta ら 2006](https://www.yorku.ca/mack/uais2006.html))。固定のしきい値より、確率的な手がかりとして文脈と融合する計画の方針のほうが筋がよい。

公開データで、英語でも同じ分析をすると安く一般性を示せる。How We Swipe はキー間の経過時間を含み ([How We Swipe](https://osf.io/sj67f))、FUTO のデータにも too・off・coffee のような二重文字の語が多数あるはずである。英語でも止まりが出れば「言語を越えた現象」と言える。出なければ「日本語のローマ字入力者に特有」と言える。どちらでも結果になる。

## リスクは三つの山に集まる：カスケードの勝ち、止まりの消失、先を越されること

| リスク | 先行研究での根拠 | 起きたときの対応・見せ方 |
|---|---|---|
| 一体型がカスケード（B4・B5）に負ける | [BIT](https://arxiv.org/html/2511.21740v4)：15.67% 対 6.35%。[Schmitt ら](https://arxiv.org/html/2603.15045v3)：ドメイン内では後段融合が同等以上 | 「文脈で決まらない組」に絞った比較と、混合型（B6）を主張の中心にする。負けても「なぞりでも音声と同じ結論」は報告価値がある |
| LLM がなぞりを無視して流暢な文を書く | [AudioSLM](https://arxiv.org/html/2610.25351)：素朴な接続で幻聴率 52% | CTC のゲート・プロンプト・長さの上限。雑音入力と止まりの差し替えのテストを必ず載せる |
| 速く文章をなぞると止まりが消える | [Kandel ら](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2013.00729/full)：熟練の手書きでは重複文字に余分な間がない | 文章モードの実データで先に確かめる。消えたなら「速いときは文脈が主役」を結果として報告する |
| 合成と実データのずれ | [Apple](https://ar5iv.labs.arxiv.org/html/2004.07800)、[FUTO](https://arxiv.org/html/2606.25247v1) | 英語の実データで事前学習。速さと止まりを実測に合わせた合成。参加者単位の分割 |
| LLM を大きくしても良くならない | [AudioSLM](https://arxiv.org/html/2610.25351)：幻聴は大きいほど増加。[BIT](https://arxiv.org/html/2511.21740v4)：データが少ないと小さい LLM が有利 | 「大きさと入力への忠実さの関係」として報告する |
| 1 文の処理が遅い | [BIT](https://arxiv.org/html/2511.21740v4)：一体型 0.95 秒、カスケード 0.24 秒。[Ma ら](https://pmc.ncbi.nlm.nih.gov/articles/PMC12723528/)：77M で 59 ms/語 | 処理時間を必ず測る。端末向けは zenz 系、1.5B はサーバーと分けて論じる |
| T4 の fp16 で NaN | [Qwen #868](https://github.com/QwenLM/Qwen3/issues/868)、[transformers #51079](https://github.com/huggingface/transformers/issues/51079) | 上の手順で進め、半日の検証で不安定なモデルを外す |
| 先を越される | [Bi の CV](https://www3.cs.stonybrook.edu/~xiaojun/pdf/Full_CV_Xiaojun_Bi.pdf)：文字列＋LLM と、LLM 内部へのタッチ注入の 2 系統 | 早めに arXiv か国内の研究会で公開する |
| 評価が小さい | [AJIMEE-Bench](https://github.com/azooKey/AJIMEE-Bench)：200 問（1 問＝0.5 ポイント） | McNemar 検定や信頼区間をつける。最小対の数を増やす |
| 形態素解析で付けた読みの誤り | [BlindX](https://www.sea.jp/ss2025/download/2-ss2025.pdf) なども読みは MeCab の推定 | 評価用の文は人の目で確かめる（計画どおり） |

先を越されるリスクは、思ったより現実的である。Bi の研究室は、文字列を小型 LLM に入れる系統（Ma ら、KeySense）と、タッチを LLM の内部に入れる系統（Tap&Say）を、2025〜2026 年に並べて発表している ([Bi の CV](https://www3.cs.stonybrook.edu/~xiaojun/pdf/Full_CV_Xiaojun_Bi.pdf))。二つを組み合わせた「軌跡を直接 LLM へ」は自然な次の一手で、共著者の Zhai がいる Google 側も同じ位置にいる。ただし、どちらも英語で単語から数語までが対象である。日本語のかな漢字変換を含む文生成と、二重文字の止まりは、この系統の延長として手つかずである。国内では、sumire-glide が日本語のなぞりを公開しており ([sumire-glide](https://github.com/KazumaProject/sumire-glide))、同じ開発者の IME（Sumire）は zenz をオプション機能として持っている（F-Droid の Lite 版では除外） ([Sumire Lite](https://f-droid.org/en/packages/com.kazumaproject.markdownhelperkeyboard.lite.fdroid/))。つまり「なぞり → かな → zenz」という公開のカスケードは、すでに組める状態にある。

## 結論

先行研究を並べると、この案の新しさは「LLM を使うこと」ではなく、「信号と言語の事前知識のどちらが答えを決めたかを、日本語の最小対で切り分けられること」にある。音声・脳信号・手話の研究が繰り返し示したのは、一体型の LLM は流暢さでは勝つが、信号への忠実さでは強いカスケードに勝ちにくい、ということだった。なぞり入力のきって／きて は、文脈で決まる組と、止まりでしか決まらない組がはっきり分かれる珍しい題材である。止まりだけを差し替えて出力が入れ替わるかを見る反実仮想テストは、音声 LLM の分野でもまだ少ない、「モデルが入力を見ているか」の直接の検査になる。一体型が全体の精度でカスケードに負けても、この検査で「文脈で決まらない部分では軌跡を使っている」と示せれば、主張は成り立つ。

もう一つの含意は、計算資源の使いどころである。音声 LLM では、つなぎ部の方式より、エンコーダの質と間引きの強さが結果を決めた。なぞりでは、合成と実データのずれがすでに約 30 ポイントある。T4 の時間は 1.5B の LLM より、英語の実データで事前学習したエンコーダと、実測の速さ・止まりを入れた合成に使うほうが、最終的な精度に効く。さらに、速くなぞると止まりが減り、そのぶん文脈の重みが増すなら、二つの手がかりは「速さ」を軸に役割を交代していることになる。この交代を丁寧条件と文章条件で測れれば、それ自体が、日本語のなぞり入力の設計に向けた新しい知見になる。
