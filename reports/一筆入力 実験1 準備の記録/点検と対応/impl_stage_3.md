# 一筆入力・実験 1 の準備 — 実装の段 3 の引き継ぎ

作成: 2026-12-13。担当: 段 3（一体型の学習。既存ファイルの変更はここだけ）。
仕様: `/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/spec_final.md`（以下「仕様」）。
前の段の引き継ぎ: `/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/impl_stage_1.md`、`/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/impl_stage_2.md`。

**この段は 2 回動いた。** 1 回目（10:52〜12:00）が実装と検査をすべて終えて、このメモを書いた。2 回目（14:00〜14:40。このメモの今の版）は、同じ段をもう一度任され、始めた時点で実装がすでにあったので、**作り直さずに、別の目で確かめ直した**（仕様との突き合わせ、検査の通し直し、1 回目の記録の主な主張の確かめ直し、検査の足し増し）。プログラム（`onestroke.py`・`train_llm.py`・`test_backcompat.py`）は 1 回目のままで、2 回目に変えたのは `test_onestroke.py` の M2（検査を 8 つ足した）だけ。下の「0.2」に 2 回目でしたことをまとめた。

## 0. 始める前に確かめたこと

### 0.1 1 回目：段 1・2 の成果を確かめた（誤りなし。直した所なし）

- 段 1・2 の検査を、手を入れる前のコードで動かし直した: `test_onestroke.py --with_model` すべて合格（314.8 秒）、`test_backcompat.py` すべて合格（187.8 秒。BC5 の重みは完全に同じ）。記録: `/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/stage3/prev_test_rerun.log`、`/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/stage3/prev_bc_rerun.log`。
- 段 2 のコード（`MixedFormSamples`・`strip_meta`・`log_lengths`・`stats_*`・`out_dir_of`、読み取り部のデータとバッチ、`train_encoder_os.py`）を、仕様 1.3・1.5 と突き合わせて読んだ。食い違いは見つからなかった。
- 段 2 の「長さの記録の文脈の長さ」は、この段の M2 で、実際のモデルの `model.build` の出力の長さと突き合わせた（3 バッチとも同じ）。
- 段 1・2 のコードで変えたのは、`onestroke.py` の先頭（説明に 2 行、読み込みに `runlog`・`DataLoader`・`asdict`）だけ。関数の中身は変えていない（指紋の検査はそのまま合格）。

### 0.2 2 回目：段 1〜3 の成果を、別の目で確かめた（プログラムの誤りなし。検査を足した）

記録は `/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/stage3b/` の下。

1. **手を入れる前に、全部の検査を動かした**: `test_onestroke.py --with_model` すべて合格（360.1 秒。`/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/stage3b/test_run_pre.log`）、`test_backcompat.py` すべて合格（351.6 秒。`/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/stage3b/bc_run_pre.log`）。
2. **仕様と突き合わせて読んだ**: `train_llm.py` の差分（仕様 1.2 の (1)〜(7)）、`onestroke.py` の段 3 の 5 つの関数（仕様 1.3）、M2・M3・BC1・BC2・BC4 の検査（仕様 5.2・5.3）、段 1・2 の綴り・合成・読み取り部のデータとバッチ・`train_encoder_os.py`（仕様 1.3・1.5）。仕様との食い違いは、下の 3.1 に記録してあるもののほかには見つからなかった。
3. **`train_llm.py` は足しただけ**を、検査とは別の方法でも確かめた: 控えとの `diff -w`（空白を無視）で、消えた行 0・足した行 30。
4. **1 回目の主張「BC4 の ①② は、仕様の引数のまま（`--warmup` を足さない）でも重みが完全に同じ」を動かし直した**（`/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/stage3b/literal_bc4.py`。控えの写しと今の写しで 2 本ずつ）: 段階②・段階③とも差 0、履歴も同じ。段階③の重みの `_fix` からの動きは 8.13e-6（1 回目の記録の 8.1e-6 と同じ。合格の幅 1e-6 と同じ桁、という 3.1 の 1 の理由も合っている）。
5. **本番と同じ形の出力先（相対パス）で 3 ステップ**: 別のフォルダから `--forms chunk:1 … --out_dir sub/onestroke` で動かし、5 つの出力が「今いるフォルダ/sub/onestroke」にできることを見た（`run_onestroke.sh` は `OUT=results/onestroke` を `llm/` からの相対パスで渡す）。manifest の `files.out.path` などは、書いたままの相対パスで入る（下の 4.1）。
6. **検査の抜けを 3 つ見つけて、M2 に足した**（プログラムは正しかった。検査が見ていなかっただけ。書き換えて確かめると、どれも 1 回目の検査では見つからなかった）:
   - 記録（manifest）の「保存された更新数」`extra.step` が、重みのファイルの `step` から取られていること。1 回目の検査は、どの実行も「保存された更新数 ＝ 予定の更新数」だったので、`--steps` をそのまま書く誤りを見分けられなかった。`finish_train_llm` を、`step` が 2（予定は 3）の作り物の重みで直接呼ぶ検査を足した。
   - `--overwrite` を付けた 2 回目の実行が、最後（記録を書く所）まで動くこと。1 回目の検査は、`--overwrite` を入口の検査（`precheck_train_llm` を直接呼ぶ）でしか見ていなかった。記録を上書きしない誤りがあると、**学習が終わったあとで** `FileExistsError` になる。長さの記録を書き足しで開く誤り（6 行になる）も、ここで見つかる。
   - 学習の損失そのものが有限であること（仕様 M2 の「損失が有限」）。1 回目は、開発用の損失と重みで確かめていた（3.1 の 3）。50 ステップの実行の `step 50` の行（移動平均）が有限であることを足した。
   足した検査が誤りを見つけるかも確かめた（写しを書き換えて M2 を動かす。4 通りとも不合格になった。`/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/stage3b/mutants2.py`・`mutants2.log`）。
7. 最後のコードで、全部の検査を通し直した（下の 2）。

## 1. 作ったもの

| ファイル | 新規／変更 | 中身 |
|---|---|---|
| `~/Downloads/人工知能演習/nazori/llm/onestroke.py` | 段 2 のファイルに足した（1,321 → 1,544 行） | 節「一体型の学習（train_llm.py の --forms の分かれ道の中身）」。下の表 |
| `~/Downloads/人工知能演習/nazori/llm/train_llm.py` | **既存のファイルの変更（行を足すだけ）**。202 → 232 行 | 仕様 1.2 の (1)〜(7)。足した行 30、字下げだけ変わった行 4（控えの 142〜145 行目）。消した行・書き換えた行は 0 |
| `~/Downloads/人工知能演習/nazori/llm/test_onestroke.py` | 段 2 のファイルに足した（今は 2,112 行） | M2、M3（2 回目に、M2 に検査を 8 つ足した。確かめる数 72 → 80） |
| `~/Downloads/人工知能演習/nazori/llm/test_backcompat.py` | 段 2 のファイルに足した | BC1、BC2、BC4、BC6（`--slow`） |

`README.md` は、まだ控えと同じ（段 4 で節を足す）。

`onestroke.py` に足したもの（「一体型の学習データ」の節のあと、「読み取り部の学習データとバッチ」の前）:

| 名前 | 覚え書き |
|---|---|
| `dev_form_idxs(n_sent=100)`（追加） | 形ごとの開発用データに使う文の番号。100 なら 200〜249 と 600〜649。奇数なら前半が 1 文多い。200 を超えると ValueError |
| `dev_set_forms(tok, forms=("chunk","one","lift1"), n_sent=100, n_word=100, seed=7, *, n_prompt=3, max_ctx=1024)` | 返り値は `{"word": […], "chunk": […], "one": […], "lift1": […]}`。項目は `(なぞりごとの特徴量, 目標のトークン列)`（`train_llm.dev_eval` にそのまま渡せる）。`n_prompt`・`max_ctx` は足した引数 |
| `check_trainable(model, ckpt_path, mode="eval")` | `ckpt_path` は場所でも、読み込み済みの辞書でもよい。止まるときは、合わない名前を 3 つまで表示する |
| `precheck_train_llm(args, ap, here)` | だめなら `ap.error`（終了コード 2） |
| `setup_train_llm(args, tok, model, batches_from, name, here)` | `(items, dev_parts, dl, batches, stats)`。`stats["run"]` に、終わりの記録に書くもの（装置、読み取り部のハッシュ、形の割合、開発用データの中身、始めた時刻） |
| `finish_train_llm(args, name, out_dir, model, stats)` | `<名前>_manifest.json` を書く |
| 定数 | `DEV_FORMS`、`DEV_FORM_SEED`=7、`DEV_WORD_CODE`=9、`DEV_MAX`=100、`TRAIN_SUFFIXES` |

`train_llm.py --forms …` の出力（`--out_dir` の下。なければ `results/`）: `<名前>.pt`・`.log`・`_history.json`・`_lengths.jsonl`・`_manifest.json`。
`--forms` なしの出力は、これまでと同じ 3 つ（`.pt`・`.log`・`_history.json`。manifest と長さの記録はない）。

## 2. テストの結果と所要時間（最後のコードで動かした値。2 回目の 14:21〜14:34）

```
cd ~/Downloads/人工知能演習/nazori/llm
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ~/venvs/nazori/bin/python -B test_onestroke.py --with_model --out_dir /private/tmp/claude-501/s/624378577884/scratchpad/onestroke/test
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ~/venvs/nazori/bin/python -B test_backcompat.py --backup ~/Downloads/人工知能演習_控え_2026-12-13/nazori --work /private/tmp/claude-501/s/624378577884/scratchpad/onestroke/bc [--slow]
```
どちらもすべて合格（終了コード 0）。CPU だけ。記録: `/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/stage3b/test_run_full.log`、`/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/stage3b/bc_run_full.log`。

| 検査 | 結果 | 秒 | 確かめた数 | 覚え書き |
|---|---|---|---|---|
| M2 一体型の数ステップ | 合格 | 45.6 | 80 | 仕様の 3 ステップ（学習 8 秒）。足したもの：`--overwrite` での 2 回目（同じ引数の 2 回の学習は、重みの差 0）、50 ステップの実行（学習 25 秒）、`setup_train_llm`・`finish_train_llm` を直接呼ぶ検査、`dev_set_forms` の作り直しとの突き合わせ |
| M3 重みの照合 | 合格 | 8.3 | 38 | `check_trainable` の 2 つの mode、入口の検査（別のプロセスで 10 通り＋直接 9 通り） |
| 段 1・2 の検査（T0〜T7、T9〜T11、T13、M1） | 合格 | 325.3 | 464 | 通し直した |
| `test_onestroke.py --with_model` の合計 | 合格 | 379.4 | 582 | |
| BC0 変えないはずのファイルが控えと同じ | 合格 | 1.3 | 3 | 控えの 308 個のうち同じ 307 個。違うのは `llm/train_llm.py` だけ（変えてよいファイル） |
| BC1 足しただけ | 合格 | 0.0 | 8 | `train_llm.py`：控え 202 行 → 今 232 行。足した行 30、字下げだけ変わった行 4（控えの 142〜145 行目）。`README.md` は同じ |
| BC2 引数の既定 | 合格 | 0.0 | 24 | 控えの 20 個は、既定・型・選択肢・並びが同じ。足した 5 つの既定は「これまでの道」 |
| BC3 データ生成の指紋 | 合格 | 98.2 | 28 | 23 項目が控えと同じ（変えたあとの `train_llm.py` を読み込んでも、`dev_set`・`batches_from` の指紋は同じ） |
| BC4 `train_llm.py` を通しで比べる | 合格 | 159.6 | 48 | **①②とも、重みは完全に同じ（差の最大 0）**。履歴・ログも同じ。③ `--save last` は step 4（② の「最も良い時点」は step 2）。④ `--forms`、⑤ 控えの写しの `eval_llm.load` で読める |
| BC5 `train_encoder_os.py` を縮めると、既存の学習と同じ | 合格 | 90.7 | 14 | 重みは完全に同じ（段 2 と同じ） |
| BC7 触っていないこと | 合格 | 0.0 | 5 | |
| `test_backcompat.py` の合計（`--slow` なし） | 合格 | 349.9 | 130 | |
| BC6（`--slow`）`eval_decode.py` | 合格（1 回目） | 219.3 | 8 | **2 回目は動かしていない**（この段で通す検査の一覧にない。`test_backcompat.py` は 1 回目の最後の実行から変えていない）。1 回目の記録は `/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/stage3/bc_run_full.log`（`--slow` 付きで 565.9 秒）。合成の部分が同じ。文章モードの実データの部分も同じ（値は表示しない） |

仕様 7.2 の Q5（BC4・BC5 の「重みの差が 1e-6 以下」が実際に成り立つか）: **成り立った。どちらも完全に同じ（差 0）**。CPU・1 スレッド・子プロセス 2 個。記録に残っている 3 回の通しの実行（1 回目の最後の 1 回、2 回目の 2 回）で、毎回 0。

検査が誤りを見つけるかも確かめた（プログラムを scratch に写し、写しの 1 か所を書き換えてから、写しの検査を動かす）。**26 通りとも不合格になった**:
- 1 回目の 22 通り（`/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/stage3/mutants.py`、記録は同じフォルダの `mutants_m.log`・`mutants_bc.log`）:
  - M2（9 通り）：長さの記録に渡す印の長さが 1 多い／出力先のフォルダを作らない／形の割合を渡し忘れる／形ごとの dev の行を出さない／開発用データの乱数がどの形も同じ／50 ステップごとの記録の関数名の誤り／manifest に `--encoder` を入れ忘れる／読み取り部のハッシュを、学習する部分で取る／同じ名前の出力があっても止まらない。
  - M3（5 通り）：初期値の照合で、足りない名前をいつも通す／重みにあってモデルにない名前を見ない／`--encoder` が既定のままでも止まらない／入口の検査を、モデルを読み込んだあとで呼ぶ／段階②の重みの注意を表示しない。
  - BC1・BC2（4 通り）：既存の行を書き換える／2 行の順番を入れ替える／既存の引数の既定を変える／足した引数の既定が「これまでの道」でない。
  - BC4（4 通り）：これまでの道のデータの種が 1 ずれる／`--save last` でも最後の重みを保存しない／重みのファイルの `args` に引数の入れ物をそのまま入れる／これまでの道で、形ごとの開発用データも評価してしまう。
  - 「出力先のフォルダを作らない」は、1 回目は見つけられなかった（下の 3.1 の 4）。検査を足したあとは見つかる。
- 2 回目の 4 通り（M2。`/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/stage3b/mutants2.py`・`mutants2.log`）：記録の「保存された更新数」を `--steps` で書く／`--overwrite` を付けても記録を上書きしない／長さの記録を書き足しで開く／学習の損失の移動平均が NaN。

段の終わりの確認（2 回目。`/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/stage3b/end_check.log`）:
- 控えの 308 ファイルは、今のフォルダに全部ある。sha256 が違うのは `llm/train_llm.py` だけ（今の更新時刻 2026-12-13 10:58:53。1 回目に変えた）。`llm/README.md` も、webapp・llm のほかの既存ファイルも、控えと同じ。
- 今のフォルダにだけあるファイルは 5 つ（`onestroke.py`・`runlog.py`・`test_backcompat.py`・`test_onestroke.py`・`train_encoder_os.py`）。
- 2 回目の前後で、今のフォルダは 328 個のまま。変わったのは `llm/test_onestroke.py` だけ（更新時刻 14:21:30）。増えた・消えたファイルは 0。`__pycache__` の中は 14 個のまま。`llm/results` は 175 個のまま（`results/onestroke/` も `os1_` で始まるファイルも、まだない）。`webapp/data/traces/` は `P01.jsonl` だけ。
- 控えのフォルダ（330 個）は、増えた・消えた・変わったファイル 0。`__pycache__` は 0 個のまま。
- 1 回目の終わりの確認は `/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/stage3/end_check.log`（1 回目の前後で変わったのは `onestroke.py`・`test_onestroke.py`・`test_backcompat.py`・`train_llm.py` の 4 つ）。

検査のほかに動かしたもの（どれも出力は scratch）:
- 1 回目（`/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/stage3/` の下）: `train_llm.py --forms …` を MPS で 3 ステップ（`bench --quick` の 4 と同じ形：バッチ 8、子プロセス 6、`--dev_sent 4 --dev_word 2 --eval_every 100000`、`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6`・`LOW=0.5`。出力は `try_mps/`）。動いた。全体 42 秒（最初のバッチを待つ 3.6 秒）、2・3 ステップ目の計算は 0.67 秒・0.87 秒、MPS の確保は 1.10〜1.36GB（最長の 1 本 546 フレーム・文脈 187 トークンのバッチまで）。3 ステップだけなので、見積もりには使えない。CPU の 3 ステップと 50 ステップの試し（`try1/`・`try50/`。M2 と同じ形）。
- 2 回目（`/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/stage3b/` の下）: 上の 0.2 の 4（仕様の引数のままの BC4 ①②。CPU・4 ステップ × 4 本。出力は検査の写しの `results`＝scratch）と 5（相対パスの出力先で 3 ステップ。CPU。出力は `rel/`）。**2 回目は MPS を使っていない。**

## 3. 仕様から変えた所・仕様に書いていなくて決めた所

### 3.1 仕様と違う所（理由つき）

| # | こと | 変えた中身 | 理由 |
|---|---|---|---|
| 1 | BC4 の ①②③ の引数 | 両方の写しに `--warmup 1` を足した | 仕様の引数のまま（既定の `--warmup 100`）だと、4 ステップの学習率は 3e-6〜1.2e-5 で、② の重みの `_fix` からの動きは 8.1e-6 にしかならない（測った値。保存は step 2）。合格の幅 1e-6 と同じ桁で、データが違っても見分けにくい（仕様が BC5 で `--warmup 1` にしたのと同じ理由。C-L10）。`--warmup 1` なら動きは 1e-4 を超える（検査で確かめている）。**仕様の引数のままでも、①②とも重みは完全に同じ（差 0）だった**（1 回目に 1 回、2 回目にもう 1 回動かして確かめた。0.2 の 4） |
| 2 | BC4 の ④ の出力先 | `<work>/run/forms`（仕様は `<work>/forms`） | `run` は検査のたびに作り直す場所。`<work>/forms` だと、2 回目は「同じ名前の出力がある」で止まる |
| 3 | M2 の「損失が有限」 | 3 ステップの実行は、開発用の損失（dev と、形ごと）が有限で、保存した重みがすべて有限、で確かめる。学習の損失そのものは、50 ステップの実行の `step 50` の行で確かめる（2 回目に足した） | 学習の損失の行は 50 ステップごとにしか出ない（3 ステップでは 1 行も出ない） |
| 4 | M2 の「出力先は、まだないフォルダ」（C-L1） | `train_llm.py` を動かす検査に加えて、`setup_train_llm` を直接呼び、「呼ばれた時点でフォルダがある」を確かめる検査を足した | 段 2 の `log_lengths` は、最初のバッチを頼まれたときにファイルを開く。そのときには、`train_llm.py` の (4) がもうフォルダを作っている。だから、`setup_train_llm` がフォルダを作らなくても、`train_llm.py` は最後まで動いてしまい、仕様の形の検査では見つからない（書き換えて確かめた）。コードは仕様どおり（`setup_train_llm` の中で作る） |
| 5 | BC6 | この段で足した（仕様 6 章の表では、どの段にも入っていない。段 2 の引き継ぎの指摘） | `test_backcompat.py` を作る段は 2〜3（仕様 1.1）。写しのリンクは段 2 で入っている。`--slow` を付けたときだけ動く。1 回目に動かして合格（219 秒）。`m1` の先頭 3 文を、これまでと同じ文節ごとの条件で復号する（仕様 5 章の前書きの例外。値は表示しない） |

### 3.2 仕様に書いていなくて決めたこと

| こと | 決めた中身 |
|---|---|
| `dev_set_forms` の「形の番号」 | `FORMS` の中の位置（chunk 0・one 1・lift1 2・lift2 3）。軌跡の乱数は `default_rng([seed, 1 + 位置, 文の番号])`。`forms` の並びを変えても、同じ文・同じ形の軌跡は変わらない |
| `dev_set_forms` の文の選び方 | `dev_form_idxs(n_sent)`：前半（200〜）から `(n_sent+1)//2` 文、後半（600〜）から残り。200 を超えると ValueError |
| `dev_set_forms` の単語 | `rng = default_rng([seed, 9])` → `rng.choice(単語の数, n_word, replace=False)` → 選んだ順に、同じ `rng` で `synth_sentence(単語, rng)`（ばらつきと綴りは単語ごとに引く。`train_llm.dev_set` と同じ形）。`n_word` を変えると、選ばれる単語は変わる |
| `dev_set_forms` の「文脈の上限を超える項目だけ除く」 | `context_len(フレーム数, 目標のトークン数, n_prompt) > max_ctx` の項目を除く。`setup_train_llm` は、モデルの `n_positions` と印の長さを渡す。今の 100 文では 1 件も外れない（文脈の最大 307、一筆の最長 989 フレーム） |
| `setup_train_llm` の `dev_parts` | 空の形は入れない（`--dev_sent 0` のとき、`dev_eval` が 0 で割るのを防ぐ） |
| `setup_train_llm` の装置 | `next(model.parameters()).device.type`（`train_llm.py` は、この時点でモデルを装置に載せている）。`log_lengths` に `device=` で渡す |
| `setup_train_llm` の表示 | 始めに 1 行（形の割合、上限、開発用データの件数、長さの記録の場所）を表示する（ログのファイルは、まだ開いていないので、画面だけ） |
| `precheck_train_llm` の止める条件（仕様の 6 つに足したもの） | `--lr` が負／`--max_stroke_frames`・`--max_sent_frames` が 1 未満／`--seed` が負（`MixedFormSamples` が子プロセスの中で落ちる前に止める）／`--dev_sent`・`--dev_word` がどちらも 0／`--encoder`・`--init` のファイルがない |
| `precheck_train_llm` の「既定のまま」 | `args.encoder == ap.get_default("encoder")`（文字列が同じとき）。既定と同じ場所を、別の書き方（相対パスなど）で明示すれば通る |
| `check_trainable` の引数 | 場所のほかに、読み込み済みの辞書も受け取る。知らない `mode` は ValueError |
| `finish_train_llm` の manifest | `files`：`init`・`encoder`・`out`・`log`・`history`・`lengths`（＋ `runlog` が足すデータのファイル）。`extra`：`device`・`step`（保存された更新数。重みのファイルの `step`）・`steps`（予定の更新数）・`save`・`seconds`・`forms`・`p_word`・`lift`・`max_stroke_frames`・`max_sent_frames`・`max_ctx`・`n_prompt`・`emitted`・`skipped`・`n_lift`・`batches`・`max_stroke_all`・`max_ctx_all`・`encoder_hash_before`・`encoder_hash_after`・`trainable_hash`・`n_trainable`・`dev`（種・文の数・単語の数・文の番号・名前ごとの件数） |
| `finish_train_llm` の後始末 | 長さの記録のファイルを閉じてから（`stats["_batches"]` に入れておいたバッチの流れを `close()`）、sha256 を取る |
| `train_llm.py` の `--save` | `choices=["best", "last"]` |
| `test_backcompat.py` | `--slow` を付けないと BC6 は動かない（`--only BC6` だけだと止まる）。BC1 は「字下げが変わった行は、控えの 142〜145 行目だけ」も見る。BC2 は、控えにある引数の並びと、足した 5 つの書き方も見る |
| 検査を足した（1 回目） | M2：50 ステップの実行（`--forms chunk:1`・`--save` は既定。50 ステップごとの記録の行と、`--save best` の保存された更新数）、`setup_train_llm`・`finish_train_llm` を直接呼ぶ（読み取り部の重みを 1 つ変えると RuntimeError で、manifest を書かない）、`dev_set_forms`。M3：つなぎ部の重みを抜いたファイル、区切りの名前が違うファイル、段階②の重みで `lora` が真のもの・`lora_` 以外が足りないもの、`--hybrid`、`--forms` なしの `--max_stroke_frames`、出力が残っているとき、注意の表示。BC4：③b（`--forms` なしで `--save last --out_dir`。任意の段 `ctrl_old` の形） |
| 検査を足した（2 回目。M2 だけ） | ①`--overwrite` を付けた 2 回目の実行：終了コード 0、5 つとも書き直される、`_lengths.jsonl` は 3 行のまま、記録も書き直される、形ごとの数と 3 つのバッチが 1 回目と同じ（重みの差は表示だけ。今は 0）。②`finish_train_llm` を、`step` が 2 の作り物の重みで直接呼ぶ：記録の `extra.step` は 2、`extra.steps` は 3。記録が残っていると、`--overwrite` なしでは `FileExistsError`。③50 ステップの実行の、学習の損失（`step 50` の行）が有限 |

## 4. 次の段への注意（段 4：評価・見積もり・実行スクリプト・説明）

### 4.1 `train_llm.py --forms` の使い方と出力
- 入口の検査で止まるもの（終了コード 2。モデルを読み込む前）: `--name` なし／`--lr` なし／`--encoder` なし／`--hybrid`／`--forms` の書式／同じ名前の出力（5 つのどれか）があり `--overwrite` なし／`--encoder`・`--init` のファイルがない。`run_onestroke.sh` のコマンドは、仕様 4.1 の形（`--encoder`・`--name`・`--lr` を全部書く）なら通る。
- `--forms` なしで `--max_stroke_frames` を変えると止まる。`--forms` なしの `--save last`・`--out_dir` は使える（任意の段 `ctrl_old`）。**このときは manifest も長さの記録もできず、同じ名前の出力があっても止まらない（これまでどおり上書きする）。`run_onestroke.sh` の側で、出力があるかを先に確かめること。**
- `<名前>_manifest.json` で、`compare`・`guard run` が照合に使えるもの: `args`（`stage`・`steps`・`batch`・`lr`・`warmup`・`seed`・`workers`・`max_stroke_frames`・`max_sent_frames`・`save`・`forms`・`name`・`init`・`encoder` など、引数の全部。`args["forms"]` は書いたままの文字列）、`files.init.sha256`・`files.encoder.sha256`・`files.out.sha256`、`extra.step`（保存された更新数）・`extra.steps`・`extra.save`。
  `extra.encoder_hash_before`／`after` は「重みの辞書のハッシュ」（`runlog.state_hash`）で、ファイルの sha256（`files.encoder.sha256`）とは別の値。
- **manifest の `files.*.path` と `args["out_dir"]`・`args["init"]`・`args["encoder"]` は、書いたままの場所**（`--out_dir results/onestroke` のように相対パスで渡すと、`files.out.path` も相対パスになる。2 回目に確かめた）。照合は、場所ではなく sha256 で行うこと。
- 重みのファイルの形式は、これまでと同じ 8 つのキー。`args` に新しい引数 5 つ（`forms`・`max_stroke_frames`・`save`・`out_dir`・`overwrite`）が増えるだけ（`--forms` なしでも増える。値は既定）。控えの `eval_llm.load` で読める（BC4 の ⑤）。
- 評価の側: `eval_llm.load(ckpt, device, encoder)` のあとで `onestroke.check_trainable(model, ckpt, mode="eval")`（`ckpt` は場所でも辞書でもよい）。
- `_history.json` の項目は 4 種類: ①`{"step","loss","acc","read_acc"}`（50 ステップごと）、②`{"step","os_max_stroke","os_max_ctx","os_batches","os_emitted","os_skipped","os_n_lift"}`（`--forms` のとき、50 ステップごと。① の次）、③`{"step","dev_loss","dev_acc","dev_read_acc"}`（確認のたび）、④`{"step","dev_form","form_loss","form_acc","form_read_acc"}`（`--forms` のとき、確認のたびに chunk・one・lift1 の 3 件）。
- ログの行: `step N loss …` の次に `  形ごとの出した数／外した数: …`（50 ステップごと）。`  dev step N …` の次に `  dev[chunk] step N …`・`dev[one]`・`dev[lift1]`。`--save last` なら、最後に `  最後の重みを保存: step N`。
- 開発用データ（`--forms` のとき）: 文は `mon` の 200〜249 と 600〜649（`--dev_sent` が 100 を超えても 100 文まで）、単語は 100 個まで。`dev` の行は「単語＋文節ごと」、形ごとの行は同じ文の chunk・one・lift1。**N を決めるとき（仕様 7.1 の U1）に見るのは、この `dev[one]` などの値**（測る文は入っていない）。確認 1 回あたり、これまでの道（500 件）とほぼ同じ件数（200 ＋ 300 件）。
- `_lengths.jsonl` の `emitted`・`skipped` は、データの流れから取り出した分（先読みを含む）。`since_prev_s` は、確認のステップでは開発用の評価の時間も入る。
- 形ごとの外した数の行は、50 ステップごとにしか出ない。仕様 5.4 の「学習の最初の 200 例の外した割合」は、`_lengths.jsonl` の各行の `emitted`・`skipped` で見る。
- 小さい形の所要時間: `MINI=1` の形（3 ステップ・バッチ 2・CPU・子プロセスなし・`--dev_sent 4 --dev_word 2`）で 1 本 約 7〜8 秒。子プロセス 2 個・4 ステップだと 約 20 秒（BC4 は 7 本で 約 160 秒。子プロセスの起動が大半）。
- 同じ引数（種・子プロセスなし・CPU）で 2 回動かすと、形ごとの数もバッチも重みも同じになる（M2 の 2 回目の実行。重みの差 0）。

### 4.2 `test_onestroke.py`・`test_backcompat.py`
- M2 の出力は `<out_dir>/m2_new/`（`t_llm.pt`・`t_llm_manifest.json` など。検査のたびに作り直す）。M4 の (b) が使う `t_llm.pt` はこれ。**今は、`--overwrite` を付けた 2 回目の実行のもの**（`--save last`・step 3・manifest あり。`args["overwrite"]` が真になっているほかは、1 回目と同じ）。`--only M4` だけで動かすと、M2 の出力がないことがある（M4 の中で、なければ作るようにするとよい）。`m2_new/` の下には、ほかに `setup_new/`（`setup_train_llm` を直接呼ぶ検査の出力）と `t_llm50.*` がある。
- 使える道具（M2・M3 で足した）: `FIX`・`S2`・`ENC_RW`（重みの場所）、`M2_FORMS`、`CKPT_KEYS`、`finite(v)`、`FakeParser`（`precheck_train_llm` を直接呼ぶための、argparse の代わり）。
- `test_backcompat.py` は、この段で全部そろった（`PLANNED` は空）。段 4 は、最後に BC0・BC1・BC7 を通し直す。README に節を足すと、BC1 が「控えの行が全部残っているか」と「字下げが変わった行は 0」を見る。
- **`train_llm.py` をこれ以上変えると、BC1 の「字下げが変わった行は 142〜145 だけ」と BC2 の「足した引数は 5 つ」に当たる**（段 4 では変えない前提）。
- 所要時間: `test_onestroke.py --with_model` 約 6.5 分、`test_backcompat.py` 約 6 分（`--slow` で ＋約 4 分）。

### 4.3 そのほか
- 引数の省略形: `--max_stroke_frames` が増えたので、`--max_s` などの省略形は曖昧になり、argparse が止める（これまでは `--max_sent_frames` と読めた）。既存の `.sh`・`.py`・`.md` に省略形は 1 つもない（1 回目・2 回目とも確かめた）。新しいスクリプトでも、引数は全部の名前で書くこと。
- プロジェクトの中で `train_llm` を読み込むのは `finetune_llm_real.py`（`dev_set`・`token_acc`）だけ。どちらも変えていない（BC3 の指紋）。
- 段 1 の注意（`import onestroke` は torch を読み込む）は、そのまま残っている。`onestroke.py` は、この段から `runlog` も読み込む。
- `import train_llm` だけでは `onestroke` は読み込まれない（`--forms` のときに `main` の中で読み込む）。
- README の「引数の意味」に書く値: `--forms`（既定は空＝これまでの道）、`--max_stroke_frames`（256。`--forms` のときだけ）、`--save`（`best`／`last`）、`--out_dir`（空＝`results/`）、`--overwrite`（`--forms` のときだけ効く）。

## 5. 残った問題・気づいたこと

解決できなかった問題はない。以下は注意。

1. **BC4 の ③ が「最後の重みを保存しない」誤りを重みで見分けられるのは、② の「最も良い時点」が最後の更新でないとき**（今は step 2 なので見分けられる。書き換えて確かめた）。データや種が変わって ② の保存が step 4 になると、重みでは見分けられなくなる（ログの行「最後の重みを保存」では見分ける）。そのときは、検査の表示（「② の保存も step 4 なので…」）で分かる。
2. `--save best`（既定）で、開発用の損失が一度も有限にならなかったときは、重みが保存されず、`finish_train_llm` が「ファイルがない」で止まる（実験 1 の条件は、どれも `--save last` なので起きない）。
3. 一体型の 1 ステップの時間とメモリ（仕様 7.2 の Q3）は、まだ測っていない（MPS の 3 ステップの試しだけ）。`bench` の 3・4 で見ること。読み取り部のメモリ（Q1）も、段 2 のまま残っている。
4. 参考（測る文ではない。監視用の文の 4〜8 文だけの値。検査と試しのログから）: ほぼ `_fix` のままの重み（学習率の小さい 2〜3 ステップのあと）を、形ごとの開発用データに当てたときの、正解を与えたときの次のトークンの正解率（読みの部分）は、文節ごと 0.98〜1.00 に対して、一筆 0.75〜0.81、1 か所で離れた形 0.84〜0.90。同じ 4 文の一筆の損失は、3 ステップの時点で 0.34、別の試し（50 ステップ・バッチ 2・学習率 2e-4）の終わりで 0.25。件数が少ないので、道が動いていることを見るだけの値。
5. `setup_train_llm` は、`--init` の重みを 2 回読む（`train_llm.py` の `torch.load(args.init, …)`（控えの 132 行目）と、`check_trainable`）。13MB なので、時間には効かない。
6. 仕様 1.2 は「約 35 行」。実際に足した行は 30（＋字下げが変わった 4 行）。
7. BC6（`--slow`）は、2 回目には動かしていない（1 回目に合格。上の 2 の表）。段 4 の最後に `--slow` を付けて通すかどうかは、段 4 で決めること（`m1` の先頭 3 文を、これまでと同じ文節ごとの条件で復号する。仕様 5 章の前書きにある例外）。
8. 2 回目の確かめ直しで、プログラム（`onestroke.py`・`train_llm.py`・`train_encoder_os.py`・`runlog.py`・`test_backcompat.py`）に直す所は見つからなかった。見つけたのは検査の抜け 3 つだけ（0.2 の 6）。
