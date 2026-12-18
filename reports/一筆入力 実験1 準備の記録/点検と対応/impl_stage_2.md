# 一筆入力・実験 1 の準備 — 実装の段 2 の引き継ぎ

作成: 2026-12-13。担当: 段 2（学習データ・バッチ・読み取り部の学習）。
仕様: `/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/spec_final.md`（以下「仕様」）。段 1 の引き継ぎ: `/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/impl_stage_1.md`。

## 0. 始める前に、段 1 の成果を確かめた（誤りなし。直した所なし）

- 段 1 の検査を動かし直した: すべて合格（86.3 秒。`/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/stage2/stage1_rerun.log`）。
- 段 1 のコードを仕様と突き合わせて読み、別の書き方で確かめた（`/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/stage2/verify_stage1.py`。検査とは別の種・別の実装）:
  - `synth_form`（一筆・離れた形）＝ 仕様の乱数の順番どおりに自分で書いた合成（学習用 300 文 × 3 形。違い 0／900）
  - `chunk_bounds` の後ろ側 ＝ 後ろの文節だけをつないだ綴り（0／7,480）
  - `cut_traj`・`add_pauses` ＝ 仕様の文面どおりの別の実装（0／150 ずつ）
  - `overlap_flags` ＝ 総当たり（0／800）
  - `make_eval_items`：`chunk` は `eval_decode.py` の手順と同じ、`one` は `default_rng([seed, 1, idx])`、`cut1`・`onep` は `one` の軌跡の加工
- 段 1 のコードで変えたのは `onestroke.py` の先頭だけ（説明に 5 行、読み込みを足す、定数を 4 つ足す）。関数の中身は変えていない（指紋の検査 `T2_FP`・`T7_FP`・`T11_FP` はそのまま合格）。

## 1. 作ったもの

| ファイル | 新規／変更 | 中身 |
|---|---|---|
| `~/Downloads/人工知能演習/nazori/llm/onestroke.py` | 段 1 のファイルに足した（730 → 1,321 行） | 下の表 |
| `~/Downloads/人工知能演習/nazori/llm/train_encoder_os.py` | 新規（260 行） | 読み取り部を、長いなぞりを混ぜて学習する。`--real words`（代わりの手段）を含む |
| `~/Downloads/人工知能演習/nazori/llm/test_backcompat.py` | 新規（457 行） | 骨組み：写しを作る所（リンクを含む）、BC0、BC3、BC5、BC7 |
| `~/Downloads/人工知能演習/nazori/llm/test_onestroke.py` | 段 1 のファイルに足した | T4 の (b)〜(f)、T5、T6、M1（`--with_model`） |

既存のファイルは 1 バイトも変えていない（`train_llm.py`・`README.md` も、まだ控えと同じ sha256）。

`onestroke.py` に足したもの（節「一体型の学習データ」「読み取り部の学習データとバッチ」。「評価用の軌跡」と「試し画面の JSON」の間）:

| 名前 | 覚え書き |
|---|---|
| `parse_mix(text, allowed)` | 書いた順、合計 1。割合 0 の名前は残す |
| `MixedFormSamples` | 仕様の引数・既定のとおり。付け札 `{"form","n_lift","n","w","sid","sp","skipped"}` |
| `out_dir_of(args, here)` | `args` に `out_dir` がなくても動く |
| `new_stats()`（追加）、`strip_meta(it, stats)` | `stats` は空の辞書でもよい |
| `log_lengths(batches, stats, path, n_prompt, max_ctx, device=None)` | `device` は足した引数（下の 3.1） |
| `stats_snapshot(stats)`、`stats_line(snap)` | 控えのキーは `os_max_stroke`・`os_max_ctx`・`os_batches`・`os_emitted`・`os_skipped`・`os_n_lift` |
| `mps_mem(device=None)`（追加） | MPS の確保のメモリ。MPS でなければ None |
| `LongStrokeSamples`、`MixLongSamples` | 付け札 `{"kind","sid","skipped"}` |
| `budget_batches(sample_iter, cost, max_batch, pool_items, with_info, raw)` | `info` は `B`・`T`・`len_min`・`len_max`・`kinds`・`frames`・`skipped` |
| `real_mix_batches(replay_batches, real_items, rng, p_real, max_frames)` | `(x, lens, y, tl, info)` を返す。`info` に `n_replay`・`n_real_drawn`・`n_real` |
| `futo_over_rate(n, seed, max_frames)` | 今の値は 0.002（2,000 件中 4 件） |
| `long_dev_items(seed, n_sent)`、`dev_eval_long(model, items, device, cost)` | 種類は `chunk`・`span`・`whole`・`piece`（定数 `DEV_KINDS`）。長さの帯は定数 `LEN_BANDS` |
| 定数 | `SKIP_CHECK_N`=200、`SKIP_CHECK_RATE`=0.5、`LEN_BANDS`、`DEV_KINDS` |

まだないもの（段 3）: `dev_set_forms`、`check_trainable`、`precheck_train_llm`、`setup_train_llm`、`finish_train_llm`。`onestroke.py` は、まだ `runlog` を読み込んでいない。

## 2. テストの結果と所要時間（最後のコードで動かした値）

```
cd ~/Downloads/人工知能演習/nazori/llm
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ~/venvs/nazori/bin/python -B test_onestroke.py --with_model --out_dir /private/tmp/claude-501/s/624378577884/scratchpad/onestroke/test
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ~/venvs/nazori/bin/python -B test_backcompat.py --backup ~/Downloads/人工知能演習_控え_2026-12-13/nazori --work /private/tmp/claude-501/s/624378577884/scratchpad/onestroke/bc
```
どちらもすべて合格（終了コード 0）。CPU だけ。記録: `/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/stage2/test_run_full.log`、`/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/stage2/bc_run_full.log`。

| 検査 | 結果 | 秒 | 確かめた数 | 覚え書き |
|---|---|---|---|---|
| T4 長さと外した数（(a)〜(f)） | 合格 | 26.0 | 77 | (b) 上限 256 で一筆の 9 割以上が外れる／1,024 で 2% 未満。(c)(d) は、クラスを使わずに作り直した流れと、番号・外した印の並び・特徴量を突き合わせる |
| T5 データの流れ | 合格 | 173.1 | 68 | 子プロセス 2 個の `DataLoader` を 11 回作る（1 回 約 12 秒。子プロセスの起動が大半） |
| T6 バッチの形 | 合格 | 15.5 | 54 | 件数の表（384 まで 128、448 で 94、512 で 72、640 で 46、768 で 32、896 で 23、1,024 で 18）も確かめた |
| M1 読み取り部の数ステップ | 合格 | 11.9 | 31 | (a) 3 ステップ、(b) `--real words`、(c) 追加：`dev_eval_long` ＝ `train_encoder.dev_eval`（短いなぞり 100 件。損失は小数 6 桁まで同じ） |
| 段 1 の検査（T0〜T3、T7、T9〜T11、T13） | 合格 | 89.2 | 234 | 通し直した |
| `test_onestroke.py --with_model` の合計 | 合格 | 315.8 | | |
| BC0 変えないはずのファイルが控えと同じ | 合格 | 1.2 | 3 | 控えの 308 個が全部同じ。今のフォルダにだけあるのは新しいプログラム 5 つ |
| BC3 データ生成の指紋 | 合格 | 96.9 | 28 | 23 項目が控えと同じ |
| BC5 `train_encoder_os.py` を縮めると、既存の学習と同じ | 合格 | 89.4 | 14 | **重みは完全に同じ（差の最大 0）**。初期値からの動きは 1.0e-3。開発用の 4 つの値も同じ（仕様 7.2 の Q5 は、BC5 については成り立った） |
| BC7 触っていないこと | 合格 | 0.0 | 5 | |
| `test_backcompat.py` の合計 | 合格 | 187.5 | | |

検査が誤りを見つけるかも確かめた（どれも不合格になった）:
- 関数を差し替えた 12 通り（`/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/stage2/mutants.py`。記録は同じフォルダの `mutants_fast.log`・`mutants_t5.log`）：バッチの上限で 2 乗を忘れる／短い方から詰める／文脈の長さを 1 少なく数える／実データを揺らさない／実データの件数を切り上げる／上限を超えても外さない／理由の順番が違う／`strip_meta` が止まらない／`ctc_fits` がいつも True／形・種類をいつも最初のものにする／`short` で乱数を 1 つ余分に引く／`span` を文全体にする。
- BC0：scratch に作った偽の控え（1 ファイルの中身を変え、1 ファイルを足した）で、違うファイル・ないファイルを見つけて不合格になる。
- BC3：`feats.py` の複製の上限を 4→3 にした写しで、特徴量に関わる 12 項目の指紋が変わる。BC5：`--ja_mix short:0.9999,span:0.0001` にすると重みの差が 2.0e-3（基準 1e-6 の 2,000 倍）になる（`/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/stage2/bc_sens.sh`）。

段の終わりの確認（`/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/stage2/end_check.log`）:
- 控えの 308 ファイルは、今のフォルダに全部あり、sha256 も同じ。
- 段 2 の前後で、今のフォルダは 326 → 328 個。増えたのは `llm/train_encoder_os.py`・`llm/test_backcompat.py`、変わったのは `llm/onestroke.py`・`llm/test_onestroke.py`（段 1 の新しいファイル）だけ。`__pycache__` の中は 14 個のまま。`llm/results` は 175 個のまま（`results/onestroke/` は、まだない）。
- 控えのフォルダ（330 個）は、増えた・消えた・変わったファイル 0。`__pycache__` は 0 個のまま。

検査のほかに動かしたもの（どれも出力は scratch）:
- `train_encoder_os.py` を MPS で 3 ステップ（`bench --quick` の 4 と同じ形：`--steps 3 --eval_every 100000 --dev_n 50 --long_dev_n 8`、子プロセス 6 個、溜め 4,096。`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6`・`LOW=0.5`）。動いた（全体 40 秒、学習の所は 7 秒）。1 ステップ目（128 件 × 320 フレーム）のあとの MPS の確保は 4.14GB（下の 5 の 1）。出力は `/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/stage2/try_mps/`。

## 3. 仕様から変えた所・仕様に書いていなくて決めた所

### 3.1 仕様と違う所（理由つき）

| こと | 変えた中身 | 理由 |
|---|---|---|
| `log_lengths` の引数 | `device=None` を足した（`"mps"` のときだけメモリを測る。渡さなければ、MPS の上にテンソルがあるときだけ測る） | 仕様は「MPS でなければ null」。`torch.mps.driver_allocated_memory()` は、MPS を使っていなくても 0 にならない（この Mac で 475,136）。値だけでは見分けられない |
| `real_mix_batches` の「バッチ全体の計算量は上限を超えない」 | 関数の中では保証していない。`train_encoder_os.py` が、計算の前に `件数 × 長さ² > cost` なら RuntimeError で止まる | 実データが復習のバッチより長いと、詰めたあとの長さが伸びて上限を超えうる。今の P01 の単語モード（217 件。最長 260 フレーム、256 超は 1 件）では起きない（384 フレーム以下なら、128 件でも上限以内） |
| T4 の (b)「300 例」 | 「引いた数が 300」（出した数 ＋ 外した数）にした | 上限 256 だと出てくる例は 1 割ほど。「出した数 300」にすると、引く数が設定によって大きく変わる |
| T5 の (a)(b)(f) の上限 | 一体型は 1 本 700・1 文 1,024、読み取り部は 600 にした | 外れる例を混ぜるため（付け札の `skipped` が空でないこと、外れた例が抜けても `(w, n)` で突き合わせられることを見る）。(d)(e) は仕様どおり 1,024 |
| T6 の「`bucketed_batches` と同じ」 | 同じ 8,192 例のリストを、2 つの関数に渡して比べる | バッチの組み方だけを比べる。データのクラスが同じ列を出すことは T5 の (c) |
| `test_backcompat.py` の補助のスクリプト | BC3 の指紋のスクリプトと、BC5 の入口は、`test_backcompat.py` の中の文字列から `--work/run/` に書き出して動かす | 新しいファイルは 8 つだけ。入口のスクリプトを `llm/` に置くと、`sys.path` の先頭が今の `llm/` になり、写しではなく今のプログラムを読んでしまう |
| BC7 の「控えのフォルダ」 | `--backup` に渡したフォルダ（`…/nazori`）だけを見る | 引数で受け取るのがそのフォルダ。段の終わりの確認（`stage1/bc_check.py`）では、控えの全体（330 個）も見た |

### 3.2 仕様に書いていなくて決めたこと

| こと | 決めた中身 |
|---|---|
| 種類・形の選び方 | `rng.random()` を 1 回引いて、割合の累積で選ぶ（一体型の形の抽選と同じ）。丸めで累積が 1 に届かないときは、割合が正の最後の名前 |
| 割合 0 の種類 | `LongStrokeSamples` は、割合が正の種類が 1 つなら乱数を引かない（`short:1,whole:0` は `short:1` と同じ列）。一体型は、いつも形の乱数を引く |
| `piece` の切れ端の選び方 | 切る数 `rng.integers(1, 3)` → `choose_cuts` → 切れたときだけ `rng.integers` で 1 つ選ぶ（切れなければ、乱数を引かずに文全体） |
| `strip_meta` の「200 回引いた時点」 | 形ごと（`one`・`lift1`・`lift2`）に、出した数 ＋ 外した数が初めて 200 以上になった時点で、1 回だけ確かめる |
| `stats` の形 | `emitted`（形 → 数）、`skipped`（形 → 理由 → 数）、`n_lift`（`lift1`・`lift2` → 実際に切れた数 → 数）、`checked`、`batches`、`max_stroke`・`max_ctx`（区間）、`max_stroke_all`・`max_ctx_all`。`new_stats()` で作る（空の辞書でもよい） |
| `log_lengths` の 1 行 | `i`・`t`・`wait_s`・`since_prev_s`・`n_sent`・`n_strokes`・`max_stroke`・`max_sent`・`T`・`max_ctx`・`emitted`・`skipped`・`mps_mem`。上限を超えたバッチは、行を書いたあとで AssertionError |
| `budget_batches` の端 | 例が尽きたら、残りを同じ決まりでバッチにして終わる（仕様は、終わらない流れだけを想定）。`cost` より大きい例も 1 件のバッチで出す |
| `budget_batches` の `info["skipped"]` | 種類 → 理由 → 数。`raw=True` の例は、付け札を外した `(特徴量, 目標)` |
| `long_dev_items` | 綴りの方式は項目ごとに引く。項目に `sid`・`sp` を足した。`chunk` は文節 1 つを `rng.integers` で選ぶ |
| `dev_eval_long` の返り値 | `{"n", "all", "kind": {…}, "len": {…}, "ctc_nofit"}`。ます ＝ `{"n", "loss_per_token", "exact", "cer"}`（件数 0 は None）。区切りの件数の上限は 128。終わったら、モデルを呼ぶ前の状態（学習／評価）に戻す |
| `MixedFormSamples` の検査 | `retouch=True` と負の種は ValueError |
| `train_encoder_os.py` | (1) 種類別の記録の行は、100 ステップごとに加えて、最後のステップでも出す（3 ステップの検査でも記録が見える）。(2) `_lengths.jsonl` に `loss`・`lr`・`step_s`・`len_min`・`len_max`・`frames` も書く。(3) `--real words` の復習の流れの種は `seed + 50`（`finetune_real.py` と同じ式）。`--sched` が `const` でなければ注意を表示する。(4) `--real` のときも `--max_frames` を実データの上限に使う。(5) manifest の `extra`：`device`・`step`・`seconds`・`cost`・`data_seed`・`ja_mix`・`arch`・`batches`・`count`・`frames`・`weight`・`skipped`・`futo_over_rate`・`mps_mem_max`・`eval_seconds`・`dev_last`、`--real` なら `real`（`n_items`・`p_real`・`traces`・`n_drawn`・`n_used`）。(6) 入口の検査（`--ja_mix` の書式、数の範囲、同じ名前の出力）は、モデルを読む前。終了コード 2 |
| `test_backcompat.py` | `--backup` の既定は `~/Downloads/人工知能演習_控え_2026-12-13/nazori`。`--only`・`--list` を足した。`--work` の下の `old`・`new`・`run` は、始めに消して作り直す（`--work` が今のフォルダや控えの中・上なら止まる）。写しに入れるのは `.py`・`.sh` だけで、`llm/data`・`llm/results`・`webapp/data`・`rq1/results`・`decoder/results` の中は探さない |
| 検査を足した | M1 の (c)（`dev_eval_long` と `dev_eval` の突き合わせ、1 本ずつ入れた値との突き合わせ）、T6 の `real_mix_batches`・`long_dev_items`・編集の数、T4 の「きつい上限で 3 つの理由がどれも出る」 |

## 4. 次の段への注意

### 4.1 段 3（一体型の学習。`setup_train_llm` を書く人へ）
- 組み立て方（検査 T6 と同じ形）:
  ```python
  stats = osk.new_stats()
  dl = DataLoader(osk.MixedFormSamples(args.size, seed=args.seed, forms=…, max_stroke_frames=…, max_sent_frames=…, max_ctx=…, n_prompt=…),
                  batch_size=None, num_workers=args.workers, persistent_workers=args.workers > 0)
  batches = osk.log_lengths(batches_from(osk.strip_meta(iter(dl), stats), args.batch), stats, <出力先>/<名前>_lengths.jsonl, n_prompt, max_ctx, device=<装置>)
  ```
  `log_lengths` には `device` を渡す（`train_llm.py` では、この時点でモデルはもう装置の上にある）。
- `log_lengths` は、最初のバッチを頼まれたときにファイルを開く（上書き）。出力先のフォルダは先に作っておく。同じ名前があるかは `precheck_train_llm` が確かめる。
- `since_prev_s` は「前のバッチの計算の時間」（最後のバッチの分は記録に出ない。確認のステップでは、開発用の評価の時間も入る）。
- `stats_snapshot` の控えは、そのまま `hist.append({"step": step, **snap})` に入れられる（キーは `os_` で始まり、`step` と重ならない）。
- `stats` の出した数・外した数は「データの流れから取り出した分」（`batches_from` が 128 例を先読みする）。バッチまでの数ではない。
- `strip_meta` の RuntimeError と `log_lengths` の AssertionError は、`next(batches)` から上がる（学習が止まる）。
- `forms` は、文字列でも `parse_mix` の返り値でも渡せる（同じ流れになる）。
- `train_llm.py` を変えたあとも、`import train_llm` だけで `onestroke` を読み込まないこと（BC3 の指紋のスクリプトが、今の写しの `train_llm` を読み込む）。
- `test_onestroke.py` で使える道具: `run_script(script, args)`（`llm/` のスクリプトを別のプロセスで動かす）、`read_jsonl(path)`、`tokenizer()`、`take(ds, n, workers)`、`replay_stream(seed, forms, p_word, n_max)`（一体型の流れを、クラスを使わずに作り直す）、`arrays_equal`。M の検査は `MODEL_TESTS` に足し、`PLANNED` から消す。
- `test_backcompat.py` への足し方: 検査は `def bcN(c: Check, ctx: dict)`。`ctx` は `backup`・`before`・`old`・`new`・`run`（`old`・`new` は写しの `nazori` フォルダ）。`run_py(script, args, cwd)` は、`-B`・スレッド 1 つ・保存済みのモデルだけで動かす。`TESTS` に足すときは **BC7 を最後のまま**にする。`main` の `need_copies` に、写しを使う検査の名前（BC4 など）を足す。`PLANNED` から消す。
- **BC6（`--slow`）は、仕様 6 章の表のどの段にも入っていない。** 段 2 では作っていない（`--slow` を付けると「まだない」と表示する）。写しのリンク（`rq1/results/vocab`・`webapp/sentences*.json`・`webapp/data`）は、もう入っている。BC4 の ⑤ と一緒に、段 3 か 4 で足すのがよい。
- 所要時間: T5 が約 3 分（子プロセス 2 個の `DataLoader` が 1 回 約 12 秒）。`test_onestroke.py` 全体で約 5 分 15 秒、`test_backcompat.py` が約 3 分。

### 4.2 段 4（評価・見積もり・実行スクリプトの人へ）
- `train_encoder_os.py` の出力: `<名前>.pt`・`.log`・`_history.json`・`_lengths.jsonl`・`_manifest.json`。`guard`・`compare` が照合に使えるもの: manifest の `args`（`steps`・`lr`・`warmup`・`ja_mix`・`p_futo`・`max_frames`・`seed`・`sched`・`real`・`p_real`）、`files.init.sha256`、`extra.step`、`extra.real.n_items`（今は 217）と `extra.real.traces`（名前 → 大きさ・sha256）。
- `_history.json` の 1 件: `step`・`train_loss`・これまでと同じ 4 つ（`dev_loss_per_token`・`dev_greedy_exact`・`en_dev_loss_per_token`・`en_dev_greedy_exact`）・`long`（`dev_eval_long` の返り値）。
- 読み取り部の `_lengths.jsonl` の 1 行: `i`・`t`・`wait_s`・`step_s`（その更新の計算の秒）・`loss`・`lr`・`B`・`T`・`len_min`・`len_max`・`kinds`・`frames`・`skipped`・`mps_mem`（更新のあとの値）。`--real` なら `n_replay`・`n_real_drawn`・`n_real`。開発用の評価 1 回の秒は、manifest の `extra.eval_seconds` にもある。
- 一体型の `_lengths.jsonl`（`log_lengths`）は項目が違う（上の 3.2）。計算の秒は `since_prev_s`（1 つ後ろの行）。
- `MINI=1` の読み取り部の引数（`--max_batch 16 --pool_items 64 --dev_n 50 --long_dev_n 8 --eval_every 3 --device cpu --workers 0`）で、3 ステップが約 5 秒。`--real words` も同じ（`rwl` の 3 ステップ）。
- `train_encoder_os.py --real words` は `finetune_real` を読み込む（`webapp/wordlist.py` 経由で `rq1/results/vocab/ja_tanaka.csv` を読む）。
- 段 1 の注意（`import onestroke` は torch を読み込む）は、そのまま残っている。

## 5. 残った問題・気づいたこと

1. **MPS のメモリは、仕様の見込みの上の端に近い（仕様 7.2 の Q1 は、まだ残っている）。** MPS の 3 ステップの試しで、確保（`driver_allocated_memory` ÷ 2³⁰。仕様の値と同じ数え方）は、1 ステップ目（128 件 × 320 フレーム）のあとで 4.14GB、3 ステップ目のあとで 4.18GB だった。仕様 2.4 の見込みは「上限の形（128×384、72×512、…、18×1,024）で 3.2〜4.2GB」。この試しのバッチは、いちばん重い形（128×384）より軽いのに、もう見込みの上の端にいる。上限（`HIGH_WATERMARK_RATIO` 0.6 で 7.1GB）には収まっている。128×384 や、形の違うバッチが続いたときの値は測っていない（3 ステップだけ）。`bench` の 2・4 で必ず見ること。足りなければ `--cost` を下げる（対照も同じ値に）。
2. `real_mix_batches` は、長い実データが入ると上限を超えうる（3.1）。今のデータでは起きない。超えたら `train_encoder_os.py` が計算の前に止まる。
3. `budget_batches` が `bucketed_batches` と同じバッチになるのは、`pool_items` が `max_batch` の倍数のとき（既定の 4,096 と 128 は成り立つ）。
4. 英語の実データで外した数は数えていない（仕様どおり）。`futo_over_rate` は開発用の組・揺らしなしの値（0.2%）で、学習の流れ（train の組を揺らしたもの）と同じ値ではない。
5. 長いなぞりの開発用データには、CTC の目標が出力の長さに入らない項目が混ざりうる（損失が 0 に数えられる）。数は `dev_eval_long` の `ctc_nofit` に出る。今の 800 件では 0。
   800 件の長さの内訳（モデルなしで数えた）: `chunk` は 256 以下 194・257〜512 が 6。`span` は 67・121・513〜768 が 12。`whole` は 6・75・94・769〜1,024 が 25。`piece` は 121・66・12・1。1,025 以上は 0。フレーム数の中央値は `chunk` 111、`span` 294、`whole` 556、`piece` 217。
6. BC6 は、どの段の担当にもなっていない（4.1）。
