# 日本語ローマ字のなぞりのデータ

スマホの QWERTY キーボードで、日本語をローマ字でなぞった線のデータです。日本語ローマ字のなぞりの公開データは、調べた範囲では見つからなかったので、このプロジェクトで集めた線と、作った線を公開します。

| フォルダ | 中身 | 量 |
|---|---|---|
| [`japanese-swipe-p01/`](japanese-swipe-p01/) | **本物の線**。発表者本人 1 人（P01）が iPhone で、出された単語や文をなぞった記録 | 1,496 本（受理 1,298 本）、4.8 MB |
| [`japanese-swipe-stitched/`](japanese-swipe-stitched/) | **作った線**。英語の本物のなぞり（FUTO Swipe）をキーごとに切り出し、日本語ローマ字の順につないだもの | 10,000 文・26,611 本、35 MB |

![左が本物の線、右が継ぎ合わせて作った線](preview.png)

丸が線の始まり、四角が終わりです。この絵を作る [`load_example.py`](load_example.py) に、2 つのデータの読み方があります。

## 座標

- x と y は、**キーの中心が整数になる単位**です。q の中心が (0, 0)、右隣のキーが x＋1、1 段下が y＋1 です。t は、線の始まりからの秒です。
- `qwerty-v1`：1 段目・2 段目・3 段目の横のずれが 0・0.5・1.5 キー。例えば a は (0.5, 1)、z は (1.5, 2) です。長音「-」のキーは l の右の (9.5, 1) です。
- `iphone-ja-v1`：2 段目のずれが 0 で、ほかは同じです。a は (0, 1)、長音「-」は (9, 1) です。`nazori/llm/onestroke.py` の `iphone_to_v1` で `qwerty-v1` に直せます。
- 実際のキーは縦長です。本物の線には、キーの高さ÷幅を `key_aspect` に入れました。

## 本物の線（`japanese-swipe-p01/strokes.jsonl`）

1 行が 1 本の線です。指を離しながら 1 文をなぞったときは、同じ `item` の線が `piece` の順に並びます。

| 項目 | 意味 |
|---|---|
| `set` | 集めた回の名前（下の表） |
| `session`・`order` | その回の中の、何回目の収集の、何本目の線か |
| `item`・`surface`・`reading` | 出題の番号、表記、読み。`sentence` だけは文節ごとの表記と読みで、ほかは 1 本の線でも文全体 |
| `phase` | `practice`（練習）か `trial`（本番） |
| `piece`・`attempt` | 文の中の何本目か、やり直しの何回目か |
| `status`・`reason` | `accepted`（受理）、`retry`（やり直し）、`undone`（取り消し）と、その理由 |
| `tap` | なぞらずにキーを 1 回押しただけの線 |
| `layout`・`key_aspect`・`finger` | 配置、キーの高さ÷幅、使った指（`one_thumb` 片手の親指、`index` 人差し指） |
| `points` | `[x, y, t]` の並び |

| `set` | 出題 | 線 |
|---|---|---:|
| `word` | 単語 | 257 |
| `sentence` | 40 文を、文節ごとに 1 本 | 181 |
| `onestroke_first` | 24 文を、一筆で | 39 |
| `onestroke` | 60 文を、一筆か、途中で指を離しながら | 157 |
| `new100` | 100 文（iOS 標準のキーボードとの比較に使った） | 288 |
| `practice300` | 2〜10 文字の短い言葉 300 | 372 |
| `final` | 100 文と短い言葉 50（最後の確かめに使った） | 202 |

- **1 人分の線です。** ほかの人の指の動きや持ち方は入っていません。
- 出された文を写してなぞったもので、本人が考えて打った文ではありません。収集は 2026 年 12 月です。
- 受信した日時、端末とブラウザの名前、画面の大きさ、アンケートの答えは除きました（作り方は [`export_strokes.py`](../nazori/webapp/export_strokes.py)）。
- 評価に使うときは、`new100` と `final` が、このプロジェクトのモデルの比較に使った組であることに注意してください。

## 継ぎ合わせて作った線（`japanese-swipe-stitched/`）

英語の本物のなぞりには、「k から a」「s から h」のような動きが人の指で入っています。それを「前のキーとの中間から、次のキーとの中間まで」の部品に切り、日本語ローマ字の並びにつなぎました。行き過ぎ・止まり・角の丸まりが残るので、曲線の式で作る合成より本物に近い線になります。

このプロジェクトでは、この作り方に替えると、読み取り部の文字の誤りが、本物の文の線 281 本（P01）で 15.3% から 12.9% に減りました。

- `sentences.jsonl`：1 行が 1 文。`surface`（表記）、`reading`（読み）、`romaji`（線ごとの綴り）、`spelling`（`hepburn` か `kunrei`）、`first_stroke` と `n_strokes`（線の番号と本数）、`tanaka_line`（元の文集の行の番号）。
- `strokes.npz`：全部の線の点を 1 列につないだもの。`x`・`y` は 1/1000 キー幅、`t` は 0.1 ミリ秒の整数。k 番目の線は `offsets[k]` から `offsets[k + 1]` の手前まで。配置はすべて `qwerty-v1`。
- 指を離す所は文節の切れ目だけで、離す割合は文ごとに 10〜90% から選びました。

注意：

- **作った線です。** 日本語を打つときの迷い、文全体のリズム、線の途中での打ち直しは入っていません。
- 折り返しのキーに足した行き過ぎの大きさは、P01 の単語の線に合わせて決めました。
- 長音「-」など、英語の線に部品がない並びを含む文は入っていません。
- 学習では、この 1 万文に固定せず、約 11 万文から毎回新しい線を作りました。もっと要るときは、下の手順で作れます。

```bash
cd nazori/llm
python prep_futo.py                                   # FUTO Swipe の swipe-1（data/futo_raw/ に置く）を変換
python stitch.py build                                # 部品の表（約 200 MB）
python export_stitch_dataset.py --n 10000             # このデータ。学習の文 data/sentences_train_r2.jsonl も要る
```

## 出典とライセンス

| もの | 出典 | ライセンス |
|---|---|---|
| 継ぎ合わせの元の線 | [FUTO Swipe](https://huggingface.co/datasets/futo-org/swipe.futo.org)（Copyright (c) 2025 FUTO） | MIT（[許諾文](japanese-swipe-stitched/LICENSE-FUTO-swipe.txt)） |
| 文と単語（どちらのデータも。下の 2 行を除く） | 田中コーパス・[Tatoeba](https://tatoeba.org) | CC BY 2.0 FR。句点を取り、読みを付け、文節に分けた |
| `practice300` と `final` の短い言葉の一部 | [RealPersonaChat](https://github.com/nu-dialogue/real-persona-chat) によく出る 1〜2 文節 | CC BY-SA 4.0。話者の特定やなりすましに使わない |
| `onestroke_first` の文、`new100` の半分（日常の 50 文）、くり返し出る練習の 2 文 | このプロジェクトのために作った文（日常の 50 文は AI の Claude が書いた） | — |

**本物の線（`japanese-swipe-p01/`）は [CC BY 4.0](japanese-swipe-p01/LICENSE-CC-BY-4.0.txt) です。** 出典を書けば、変更も商用の利用もできます。例：

> 「日本語ローマ字のなぞりのデータ（P01）」SAkashi17、https://github.com/SAkashi17/ContraiLM 、CC BY 4.0

線と一緒に入っている出題の文と言葉には、上の表の元のライセンスがかかります。継ぎ合わせて作った線（`japanese-swipe-stitched/`）は、元の線（MIT）と文（CC BY 2.0 FR）のライセンスに従ってください。
