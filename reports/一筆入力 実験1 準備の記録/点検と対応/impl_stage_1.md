# 一筆入力・実験 1 の準備 — 実装の段 1 の引き継ぎ

作成: 2026-12-13。担当: 段 1（綴り・合成・長さ・評価用の軌跡）。
仕様: `/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/spec_final.md`（以下「仕様」）。

## 1. 作ったもの（新しいファイル 3 つ。既存のファイルは 1 バイトも変えていない）

| ファイル | 中身 |
|---|---|
| `~/Downloads/人工知能演習/nazori/llm/runlog.py` | `sha256_file`・`state_hash`・`code_hashes`・`manifest`・`write_json`・`snapshot_dir`（仕様 1.4）。ほかに `versions`・`file_entry`・`plain`。torch も transformers も読み込まない |
| `~/Downloads/人工知能演習/nazori/llm/onestroke.py` | 段 1 の部分だけ（下の表）。`train_llm.py`・`README.md` には、まだ触っていない |
| `~/Downloads/人工知能演習/nazori/llm/test_onestroke.py` | 骨組みと、T0（追加）・T1・T2・T3・T4 の (a)・T7・T9・T10・T11・T13 |

`onestroke.py` に入っているもの（仕様 1.3 の順）:

| 節 | 名前 |
|---|---|
| 定数 | 仕様の 12 個（`OS_MAX_FRAMES`〜`MAX_NEW`）と `LiftOpts`・`CutOpts`・`PauseOpts`。足した定数: `N_PROMPT`=3、`MAX_CTX`=1024、`CHUNK_SEED`=99、`CUT_TRIES`=20、`SPELLINGS`、`PILOT_SCHEMA`、`PILOT_LAYOUT`、`PAUSE_RATIO`=3.0 |
| 綴りと文の情報 | `sentence_reading`・`sentence_keys`・`span_keys`・`chunk_bounds`・`sentence_info`・`overlap_flags`・`parse_idx`。足した関数: `kana_band` |
| 合成 | `choose_cuts`・`synth_form` |
| 評価だけの加工 | `cut_traj`・`add_pauses` |
| 長さ | `embed_len`・`context_len`・`length_reason`・`ctc_fits` |
| 評価用の軌跡 | `fingerprint`・`make_eval_items` |
| 試し画面の JSON | `load_pilot`・`pilot_cut_stats`・`pilot_pause_stats`。足した関数: `stroke_pauses`（線 1 本の止まりのリスト） |

まだないもの（段 2・3 で足す）: `parse_mix`、`MixedFormSamples`、`out_dir_of`、`strip_meta`、`log_lengths`、`stats_*`、`dev_set_forms`、`check_trainable`、`precheck_train_llm`、`setup_train_llm`、`finish_train_llm`、`LongStrokeSamples`、`MixLongSamples`、`budget_batches`、`real_mix_batches`、`futo_over_rate`、`long_dev_items`、`dev_eval_long`。

## 2. テストの結果と所要時間

```
cd ~/Downloads/人工知能演習/nazori/llm
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ~/venvs/nazori/bin/python -B test_onestroke.py --out_dir /private/tmp/claude-501/s/624378577884/scratchpad/onestroke/test
```
すべて合格（終了コード 0）。CPU だけ。合計 86.4 秒。記録: `/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/stage1/test_run_full.log`

| 検査 | 結果 | 秒 | 確かめた数 | 覚え書き |
|---|---|---|---|---|
| T0 記録の道具（追加） | 合格 | 0.1 | 24 | 仕様にない検査。`runlog.py` をあとの段が使うので足した |
| T1 ローマ字の一貫性 | 合格 | 17.2 | 19 | 食い違い 4,399／22／m1 7、境目の重なり 16.27%／m1 40。ヘボン式・訓令式とも同じ数。m1 の 6〜24 かな 169・5 以下 1・25 以上 30 |
| T2 合成の再現性 | 合格 | 1.1 | 57 | 指紋の定数 `T2_FP`（numpy 2.5.5・scipy 1.18.1 で記録） |
| T3 離れた形 | 合格 | 39.8 | 34 | 8,000 例。境目に当たる割合 36.6%（p=0 のとき 5〜20% の中）。同じキーの連続の中で切れた 477 か所。切る数が減った例 0 |
| T4 の (a) | 合格 | 0.0 | 47 | `length_reason`・`ctc_fits` の基本の確認も入れた（(b)〜(f) は段 2） |
| T7 評価の軌跡と文の分け方 | 合格 | 23.8 | 37 | 指紋の定数 `T7_FP`（追加）。`make_eval_items` を 5 回呼ぶので長い |
| T9 試し画面の JSON | 合格 | 0.7 | 31 | |
| T10 CTCGuide と入力の形 | 合格 | 0.1 | 9 | 置き直しの点数（表示だけ）: 一筆 −4.83 → −9.74／−10.15 |
| T11 評価だけの加工 | 合格 | 3.4 | 18 | 指紋の定数 `T11_FP`。下の 3.1・3.2 を参照 |
| T13 学習用の文との近さ | 合格 | 0.2 | 5 | near_train 42／41／20／39、read_in_train 4（m1 に 1） |

検査が誤りを見つけるかも確かめた（関数を差し替えて 6 通り。どれも不合格になった。`stage1/mutants.py`）。

段の終わりの確認（BC0・BC7 にあたるもの。`stage1/bc_check.py`）:
- 控え `~/Downloads/人工知能演習_控え_2026-12-13/nazori` の 308 ファイル（`__pycache__`・`.DS_Store` を除く）が、今のフォルダに全部あり、sha256 も全部同じ（`train_llm.py`・`README.md` も、まだ同じ）。控えと違う既存ファイルは 0。
- 段 1 の前後で、今のフォルダ（323 → 326 個）は、増えたのが上の 3 ファイルだけ。消えた・変わったファイルは 0。`__pycache__` の中は 14 個のまま。`llm/results/` は 175 個のまま（`results/onestroke/` はまだない）。
- 控えのフォルダ（330 個）は、増えた・消えた・変わったファイル 0。`__pycache__` は 0 個のまま。

## 3. 仕様から変えた所・仕様に書いていなくて決めた所

### 3.1 T11 の (b)「止まりを入れた位置（道のりで最も近い点）の止まりの値が、もとより大きい」（仕様の文面の誤り）
- 合否は「止まりを入れた点を含む区間の、**手前の** 0.25 キーごとの点」で付けた。「道のりで最も近い点」は表示だけにした。
- 理由: `feats.featurize` の止まりの値は「その点から次の点に進むまでの時間」。止まりの時間は、止まった点の手前の点の値に入る。次の点の方が近いときは、最も近い点の値には出ない。
- 根拠（`stage1/explore3.py`。監視用 200 文・別の種）: 最も近い点で増えた 387/394、手前の点で増えた 394/394。
- 今の検査の 20 文（評価の `onep` と同じ乱数）では、最も近い点でも 36/36 で成り立っている。

### 3.2 T11 の (b)「特徴量のフレーム数が、もとより増える」（合否は仕様どおり。ただし一般には成り立たない）
- 検査は仕様どおり（評価の `onep` と同じ乱数の 20 文で、20 文とも増える）。
- ただし、止まりが「すでに複製が上限（`MAX_EXTRA`＝4 個）の点」に重なると、フレーム数は増えない（止まりの値は増える）。別の種では、監視用 200 文中 3 文、検査の 20 文中 1 文（文 212）で増えなかった（`stage1/explore4.py`）。評価の種では、監視用 200 文とも増える。
- 検査に (b') を足した: 別の種で「フレーム数は減らない。増えないのは、止まりが上限の点に重なったときだけ」。
- `onep` の結果を読むときの注意: 合成がもともと長く止まった所（重なる文字など）に重なった止まりは、入力をほとんど変えない。

### 3.3 仕様に定義がなくて決めたこと
| こと | 決めた中身 |
|---|---|
| `sentence_info` の `inner_double` | 文全体の綴りで、文節の境目以外に同じキーが続く所があるか（kitte の tt）。m1 で 138 文、m2 で 104 文 |
| `parse_idx` | 「,」と「+」は同じ（つなぐ）。`"5"` で 1 文。同じ番号が 2 回出たら ValueError。番号の上の端は見ない（`make_eval_items` が見る） |
| `choose_cuts` | 綴りが 1 文字以下なら、乱数を引かずに `[]`（文面どおりだと `rng.integers(1, 1)` で落ちる） |
| `cut_traj` | 切る点は 2 本目が 2 点以上になる所だけ。既定の `min_path`＝1.0 では、もとの条件と同じ。記録のキー: `n_lift`・`cut_index`・`cut_frac`・`drawn_frac`・`near_key`・`near_dist`・`speed_ratio`・`paths`・`tries` |
| `add_pauses` | 同じ点に 2 つ当たったら、両方入れる。記録のキー: `n_pauses`・`added_s`・`pauses`（`index`＝もとの軌跡での番号・`frac`・`drawn_frac`・`dur`・`n_dup`・`near_key`・`near_dist`） |
| 速さの比（`cut_traj`・`pilot_cut_stats`） | 終わりの 50 ms の間に動いた距離 ÷ 時間 を、その線の点の間の速さの中央値で割る（`checks/cut_real_check.py` と同じ式） |
| `load_pilot` | 確定した線で `end_type` が `up` でないもの・知らない `status`・項目の不足は ValueError（今の形式では起きない。形式のずれに気づくため）。フォルダを渡すと ValueError |
| `pilot_pause_stats` | 止まった場所は、その 0.25 キーの区間の中で、点の間の時間がいちばん長い所の手前の点。長さ `dur` は、次の 0.25 キーごとの点に進むまでの秒 |
| `runlog.manifest` の決めごと | `files` の中の `plan`。なければ、出力の重み `out` と同じフォルダの `os1_plan*.json` を全部（名前 → sha256）。装置は `extra["device"]`、なければ `args["device"]` |
| `runlog.plain` | numpy の数・Path を直す。テンソルなど直せない型は TypeError（黙って文字列にしない） |

### 3.4 足しただけのもの（仕様の名前・引数・既定は変えていない）
- `make_eval_items(..., keep_traj=False)`: True なら項目に `trajs`（軌跡）を入れる。T7・T11 が軌跡そのものを比べるため。
- `make_eval_items` の項目に `cond`。`meta` に `retouch`。`cut1` の `meta["cut"]`、`onep` の `meta["pause"]` に加工の記録。
- `load_pilot` の項目に `session_id`・`pid`・`file`（記録が 2 人分あると、同じ文の番号が 2 回出るため）。`retries` に `attempt`。
- `chunk_bounds` は `assert` ではなく `raise AssertionError`（`python -O` でも効く）。
- 検査: T0、T7 の指紋と「手順どおりに作り直した軌跡と同じ」、T10 の「`choose_cuts` が選んだ位置 80 例でも差 1.0 以内」（差は −0.21〜−0.42。離れた 1 回につき、blank のフレーム 2 つ分）。

## 4. 次の段への注意

### 4.1 段 2・3（`onestroke.py` に足す人へ）
- **乱数の順番を変えると、指紋の検査（`T2_FP`・`T7_FP`・`T11_FP`）が不合格になる。** `synth_form`・`choose_cuts`・`cut_traj`・`add_pauses`・`make_eval_items` の中身は、足すだけにする。
- 単語は `synth_form(sent, rt, "chunk", style=…, spelling=…)`。`synth_form` が受ける形は `FORMS` の 4 つだけ（`lift1r` は `lift=LiftOpts(retouch=True)` で `lift1`）。
- `synth_form` の `meta` の数は、もう Python の数（`int`・`bool`）。付け札には `int(meta["n_lift"])` をそのまま入れられる。
- `sentence_info` は単語の項目でも動く。`chunk_bounds` は 1 文節なら `[]`。
- `onestroke.py` は、まだ `runlog` を読み込んでいない（段 3 の `setup_train_llm` で `import runlog` を足す）。`MAX_FRAMES`・`MAX_SENT_FRAMES` の読み込みも、段 2 で足す。
- `runlog.manifest(args, files, extra)` の返り値: `created`・`argv`・`args`・`seed`・`workers`・`files`（名前 → `{path, exists, size, sha256}`。`init`・`encoder`・`out` などに加えて、`sentences_train.jsonl` などのデータも名前で入る）・`code`・`versions`・`device`・`platform`・`env`・`plan`・`extra`。保存された更新数や、読み取り部の重みの前後のハッシュは `extra` に入れる。
- `runlog.write_json` は、あれば FileExistsError。フォルダは作る。`runlog.snapshot_dir` は BC7・M6 に使える。
- 合成の速さ（1 プロセス）: 1 文 約 4 ms（一筆・文節ごと・離れた形とも）。

### 4.2 段 4（評価・実行スクリプトの人へ）
- **`import onestroke` は torch を読み込む**（`encoder`・`swipe_llm` 経由。約 1 秒）。仕様 1.1 の「`plan`・`compare`・`guard vars` などは torch も transformers も読み込まない」は、`onestroke` の定数（`SPLITS`・`EVAL_SEED`・`LiftOpts` の値など）を `import` で使うと守れない。段 2 で `IterableDataset` のクラスが入るので、`onestroke.py` の側では直せない。段 4 で決める（定数を `ast` で読む、など）。
- `make_eval_items` は 1 回 約 3.5 秒かかる（`chunk` の乱数が 1 本の流れなので、800 文を必ず全部作る）。監視用 200 文 × 7 条件で 8.2 秒。
- `overlap_flags(Corpus("test").sents, Corpus("train").sents)` は 0.2 秒ほど（学習用の文の読み込みは別に約 0.8 秒）。
- `cut1` の `meta["target_keys"]` は None、`meta["keys"]` は文全体の綴り 1 つ、`meta["n_lift"]` は実際に切れた数。監視用 200 文では 200 文とも切れた。
- `over_cap` は条件によって違う（監視用 200 文で `one` 1、`cut1` 1、`onep` 2、ほかは 0）。`ctx_over` は 0。文脈の長さの最大は 358。
- 監視用 200 文の切れ端の長さは、仕様 2.2 の表とほぼ同じ（1 本の中央値 `one` 572・`lift1` 256・`lift2` 152、256 以下の本の割合 1%・50%・74%）。

### 4.3 `test_onestroke.py` への足し方
- 検査は `def tN(c: Check, out: Path)`。`c.ok(条件, 説明)`・`c.eq(値, 期待, 説明)`・`c.raises(例外, 関数, 説明)`・`c.note(表示だけ)`。`TESTS` に 1 行足し、`PLANNED` から消す。
- モデルを使う検査は `MODEL_TESTS` に足す（`--with_model` のときだけ動く）。
- T4 は (a) だけ。`t4` に (b)〜(f) を足す。
- `--only T1,T7` で一部だけ動かせる。`--list` で一覧。
- 先頭で `sys.dont_write_bytecode = True` にしてある（`-B` を付け忘れても `__pycache__` を増やさない）。
- 指紋が変わる変更をしたときだけ、定数を書き直す（書き直す前に、なぜ変わったかを確かめる）。

### 4.4 `test_backcompat.py`（段 2）の下敷き
- `stage1/bc_check.py` が、BC0（控えと sha256 を突き合わせる）と BC7（前後の名前・大きさ・更新時刻）にあたる。`stage1/before.json` は段 1 を始める前の控え。

## 5. 残った問題
- 3.1・3.2 のとおり、T11 の (b) は仕様の文面と少し違う。コードは仕様どおりで、変えたのは検査の見る点だけ。
- `pilot_pause_stats` は、止まりの時間が 0.25 キーの区間の境をまたぐと、1 回の止まりを 2 個に数える（`featurize` が点を複製する位置の数と同じ数え方。仕様も「粗い数え方」としている）。
- 試し画面の実物の記録は、まだ 1 つもない。検査の作り物の JSON と同じ作り方の記録が、試し画面の点検プログラム（`~/.codex/visualizations/2026/12/12/01a26ae2-9d13-7330-a5fd-a51c9d639479/nazori-one-stroke/pilot/check_session.py` の `validate`）を通ることは、1 回確かめた（`stage1/explore5.py`。検査には入れていない。その場所はプロジェクトの外）。
- numpy・scipy の版が変わると、指紋は変わりうる（そのときは不合格にせず知らせる）。
