# 一筆入力・実験 1 の準備 — 実装の段 4 の引き継ぎ

作成: 2026-12-13。担当: 段 4（評価・見積もり・実行スクリプト・説明）。
仕様: `/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/spec_final.md`（以下「仕様」）。
前の段の引き継ぎ: `/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/impl_stage_1.md`、`impl_stage_2.md`、`impl_stage_3.md`（同じフォルダ）。

この段で、仕様の 8 つの新しいファイルがそろった。長い学習と、測る文（m1・m2）の評価は回していない（回したのは、仕様 5 章の検査、`run_onestroke.sh` の `test`・`smoke`、`QUICK=1` の `bench` だけ）。

## 0. 始める前に、段 1〜3 の成果を確かめた（誤りなし。直した所なし）

- 手を入れる前に、前の段までの検査を動かした: `test_onestroke.py --with_model` すべて合格（369.7 秒。`/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/stage4/test_run_pre.log`）、`test_backcompat.py` すべて合格（350.1 秒。BC4・BC5 の重みは完全に同じ。`/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/stage4/bc_run_pre.log`）。
- 段 1〜3 のコードのうち、この段が呼ぶ所（`make_eval_items`、`overlap_flags`、`check_trainable`、`load_pilot`・`pilot_*_stats`、`MixedFormSamples`・`strip_meta`・`log_lengths`、`train_encoder_os.py` と `train_llm.py --forms` の記録（manifest）の中身、`runlog`）を、仕様と突き合わせて読んだ。食い違いは見つからなかった。
- 前の段の成果を、この段の検査が別の道からも確かめている: M4 が「評価の結果の指紋・フレーム数 ＝ `make_eval_items` の軌跡」「`run` の予測 ＝ `decode.beam_decode` に直接入れた結果」「学習の記録が評価の結果に写る」を見る。M6 が、`train_encoder_os.py`（`--real words` も）・`train_llm.py --forms`（4 条件）の記録を、plan と照合する（`guard run`・`compare`）。
- 段 1〜3 のファイルで、この段で変えたのは `test_onestroke.py`（検査を足した）だけ。`onestroke.py`・`runlog.py`・`train_encoder_os.py`・`train_llm.py`・`test_backcompat.py` は変えていない。

## 1. 作ったもの

| ファイル | 新規／変更 | 中身 |
|---|---|---|
| `~/Downloads/人工知能演習/nazori/llm/eval_onestroke.py` | 新規（1,992 行） | `run`・`enc`・`compare`・`plan`・`guard`（`vars`・`run`・`real`・`rw`・`chosen`） |
| `~/Downloads/人工知能演習/nazori/llm/bench_onestroke.py` | 新規（512 行） | 見積もり（仕様 4.3 の 1〜6）。`--quick`・`--skip_pipeline` |
| `~/Downloads/人工知能演習/nazori/llm/run_onestroke.sh` | 新規（444 行） | 段：`test`・`smoke`・`bench`・`plan`・`A`・`enc`・`rw`・`encmon`・`rwl`・`enceval`・`B0`・`Bllm`・`ctrl`・`Bboth`・`ctlnew`・`compare`・`all`、任意の `noise`・`seeds`・`ctrl_old`・`encctl`・`real40`。変数 `TAG`・`CORE`・`MINI`・`DRY`・`QUICK` ほか |
| `~/Downloads/人工知能演習/nazori/llm/README.md` | **既存のファイルの変更（足しただけ）**。227 → 366 行 | 節「一筆入力の実験 1（文節の区切りなしで、一文を 1 本でなぞる。合成だけ）」を「VM」の節と「ファイル」の節の間に足した。「ファイル」の表に 7 行足した。消した行・書き換えた行は 0（BC1 で確認） |
| `~/Downloads/人工知能演習/nazori/llm/test_onestroke.py` | 段 3 のファイルに足した（2,112 → 3,317 行） | T8、T12、M4、M5、M6（`--with_script`）。`PLANNED` は空になった |

`eval_onestroke.py` の主な関数（検査が直接呼ぶもの）:

| 名前 | 中身 |
|---|---|
| `light()` | `onestroke.py` の定数・小さな関数（`parse_idx`・`parse_mix`・`kana_band`）・`LiftOpts` などの既定と、`compare_encoders.mcnemar` を、モジュールを読み込まずにソース（`ast`）から取り出す（下の 3.1 の 1） |
| `wilson`・`holm`・`diff_ci`・`sign_test`・`boot_cer_diff`・`edit_distance`・`h4_verdict`・`rw_forgot` | 統計と判定 |
| `cell(rows)`・`aggregate(rows)` | 集計（文ごとの記録のリスト → ますごとの数）。分け方は `SPLITTERS` の 13 通り |
| `pick_alpha`・`alpha_at_edge`・`choose_alpha(measure, alphas, extend)` | α の決まり |
| `check_against(ref, alpha_table, test_cell)`・`ref_alpha_label`・`out_names(…, mismatch)` | これまでの結果との突き合わせ |
| `eval_settings(args, kind)` | `run`・`enc` の入口の検査（モデルを読み込む前）。だめなら `Stop`（終了コード 2） |
| `train_record`・`check_llm_train`・`check_eval_settings`・`check_result_role`・`check_enc_manifest`・`check_rw_finetune`・`check_rwl_manifest` | 設定の照合（`guard run` と `compare` が同じ関数を使う） |
| `encoder_only`・`decode_items`・`decoded_fields`・`base_row`・`load_model`・`run_pilot` | `run`・`enc` の中身 |
| `paired`・`variants`・`h3_compare`・`result_rows` | 対応のある比較 |
| `main(argv)` | 入口。終了コードを返す（検査は、同じプロセスで呼ぶ） |

出力の形（どれも `--out_dir` の下。既定は `results/onestroke/`）:
- `os1_plan[_<札>].json`: `schema`・`tag`・`core`・`mini`・`train`（`encoder`・`llm`・`rw`・`rwl`）・`roles`・`inputs`（sha256）・`eval`・`comparisons`・`cond_pairs`・`margin`・`scope`・`rw_rule`・`extend_rule`。
- `os1_eval_<名前>.json`: `ckpt`・`encoder`（path・sha256・swapped）・`train`（記録があれば、引数・sha256・保存された更新数）・`plan`・`offplan`・`mismatch`・`settings`・`sets`・`alpha`（モードごとの表と選んだ値）・`summary[組][条件]`（`all` と `by`）・`also_alpha`・`check_against`・`pilot`・`rows`（文ごとの記録。`alpha_kind` が `main`・`also`・`check`）。`.md` に表。
- `os1_enceval_<名前>.json`: `encoders[]`（path・sha256・`summary`・`rows`）。
- `os1_compare_<名前>.json`: `settings_check`・`main`（主な比較。`by_scope` の `all`・`kana6_24`・`no_near_train`、H4 は `verdict` と `by_set`）・`models`（モデルどうし）・`conds`（条件どうし）。
- `os1_enc_rw_inputs.json`（`guard real`）、`os1_enc_choice.json`（`guard rw`）、`os1_eval_access.log`（追記）。

## 2. テストの結果と所要時間（最後のコードで動かした値）

```
cd ~/Downloads/人工知能演習/nazori/llm
SCRATCH=/private/tmp/claude-501/s/624378577884/scratchpad/onestroke bash run_onestroke.sh test
SCRATCH=/private/tmp/claude-501/s/624378577884/scratchpad/onestroke bash run_onestroke.sh smoke
QUICK=1 SCRATCH=/private/tmp/claude-501/s/624378577884/scratchpad/onestroke bash run_onestroke.sh bench
```

（この節と、4 の 8、5 の 2・3・7 は、段 4 の担当が結果を書き込む前に止まり、印だけが残っていた。点検のあとの直しの担当が、`/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/stage4/` の記録から分かる範囲で埋めた。記録にないものは「未記入」と書いた。点検のあとに直したコードでの結果は、下の 6。）

| 実行 | 記録（`stage4/` の下） | 結果 |
|---|---|---|
| `run_onestroke.sh test` | `run_test.log`（15:41〜15:52） | 終了コード 0。`test_onestroke.py` の T0〜T13 はすべて合格（323.0 秒。T5 176.5 秒、T3 42.6 秒、T4 26.8 秒、T7 24.8 秒、T1 18.4 秒、T6 16.7 秒、T8 10.5 秒、ほかは 4 秒以下）。`test_backcompat.py` の BC0〜BC5・BC7 もすべて合格（354.0 秒。BC4 162.0 秒と BC5 92.1 秒は「重みは完全に同じ」、BC3 98.4 秒）。BC6 は動かしていない（`--slow`） |
| `run_onestroke.sh smoke` | `run_smoke.log`（15:53〜16:04） | 終了コード 1。T0〜T13 と M1〜M5 は合格（M1 12.4 秒、M2 44.0 秒、M3 8.1 秒、M4 299.7 秒、M5 8.5 秒）。M6 だけ不合格（0.2 秒。plan のない `A` を動かして、その出力を読む所で例外）。合計 694.8 秒 |
| M6 だけ（直したあと） | `m6_try.log`（16:14） | 合格（確かめた数 42、489.6 秒。うち `MINI=1 all` の 13 段が 485 秒） |
| M4・M5 だけ | `m45_try.log`（15:22） | 合格（M4 322.2 秒、M5 8.3 秒） |
| `QUICK=1 … bench` | `bench_quick.log`（15:22〜15:25） | 終了コード 0（全体 150 秒。失敗した項目なし）。値は下の 5 の 2 |
| 書き換えの確認 | `mutants.log`、`mutants_m4.log` | 「見つけられなかった」の行は 0 件（`mutants_m4.log`：M4 に誤りを 6 つ入れた写しで、不合格 7 件）。`mutants_m6.log` は空（M6 の書き換えの確認の結果は、未記入） |

M6 を直したあとに `smoke` を通しで（M1〜M6 を 1 回で）回した記録はない（未記入）。

## 3. 仕様から変えた所・仕様に書いていなくて決めた所

### 3.1 仕様と違う所（理由つき）

| # | こと | 変えた中身 | 理由 |
|---|---|---|---|
| 1 | 「`plan`・`compare`・`guard` は torch を読み込まない」と「`onestroke` の定数・`compare_encoders.mcnemar` を使う」（仕様 0.1 の 15、1.1） | `eval_onestroke.light()` が、`onestroke.py` と `compare_encoders.py` のソースを `ast` で読み、定数・3 つの小さな関数・dataclass の既定・`mcnemar` だけを取り出して使う（モジュールは読み込まない）。`run`・`enc` は、これまでどおり `onestroke` を読み込む | `import onestroke` も `import compare_encoders` も、先頭で torch を読み込む（段 1 の指摘）。値を写して持つと、`onestroke.py` を変えたときに食い違う。取り出した値が本物と同じことは T12、torch が読み込まれないことは T8・T12（別のプロセス）で確かめている |
| 2 | `smoke` の中身（仕様 4.1 は「`--with_model` の検査 → `DRY=1` の `all` → `MINI=1` の `all`」の 3 つのコマンド） | `smoke` は `test_onestroke.py --with_model --with_script` の 1 つ。M6（`--with_script`）が、`DRY=1` の `all` と `MINI=1` の `all` を `SCRATCH=<out_dir>/m6` で動かして、結果を確かめる | M6 の合否（表示されたコマンド、出力の場所、照合が通ること、2 回目は飛ばすこと、`N=4` で止まること）は、検査のプログラムが要る。シェルの側でも同じ 2 つを動かすと、小さい形が 2 回になる（約 9 分） |
| 3 | `guard run` の役（仕様は `A`〜`ctlnew`・`enc`）と引数 | 役に `rw`（`--manifest` に `_finetune.json`）・`rwl`・`compare` を足した。`--enc_choice` を足した（新しい読み取り部を使う役の sha256 を照合する） | 仕様は「段を飛ばす前に、必ず `guard run` を呼ぶ」。`rw`・`rwl`・`compare` の出力にも、照合の入口が要る |
| 4 | `guard vars`・`guard chosen` の引数 | `guard vars` に `--sets`・`--mini`、`guard chosen` に `--peek`（読むだけ。ファイルの確認も書き足しもしない）と `--kind`（`after`／`fallback` を出す）を足した | `MINI=1` を小さい形でない plan に当てたとき・`SETS` が違うときも止める。`DRY=1` で選んだ記録がもうあるときと、段 `rwl` が「不要」かどうかを見るとき、書き込まない入口が要る |
| 5 | `enc` の引数と、`encmon`・`rwl` の `enc` のコマンド | `enc` に `--device`・`--overwrite`・`--offplan` を足した。`run_onestroke.sh` は、`encmon`・`rwl` の `enc` にも `--plan` を渡す（仕様のコマンドには付いていない）。`enc` の `--sets` は、plan ではなくコマンドで決める（既定 `mon`） | `MINI=1` は CPU で動かす。`--plan` を渡すと、軌跡の種と加工の値が plan の値にそろい、`guard run` で照合できる |
| 6 | plan が決める評価の設定 | 仕様の一覧（文の組、条件、参考の条件、種、α の候補と足す値、`n_alpha`、ビーム幅、加工の値）に、`limit`・`alpha_mode`・`conds2` を足した | `--limit 50` や `fixed:` を、うっかり付けた結果が、印なしで比較に入らないようにする。`noise` の段は、どちらも `--offplan` で使う |
| 7 | `enceval`（H3）の名前と文の組 | 文の組は「`SETS` の最初の組」。名前は、その組の名前（ふつうは `m1`。仕様と同じ `os1_enceval_m1`）。`SETS` の最初が `mon` のとき（`MINI=1`）だけ `h3mon` | `MINI=1` は測る文を `mon` にする。`encmon` の名前（`mon`）と重なる |
| 8 | H4 の判定の、仕様に書いていない場合 | (a) 入れ替わる文が 10 未満で区間が出ないとき →「区間なし」。(b) 下の端が幅より上で、かつ上の端が 0 より下のとき → 仕様の順番どおり「落ちていない」とし、`also_below_zero` の印と「幅の中。ただし差の区間は 0 より下」の注を付ける | 仕様の 3 通りでは決まらない |
| 9 | Holm の補正で、主な比較がそろっていないとき | ある分だけで補正し、`holm_complete: false`（表では「そろっていない」）を付ける | 仕様は、4 つ（`core` なら 3 つ）がそろっている前提 |
| 10 | `--check_against` の「一致」 | α の表の 6 つの値と、最初の組の `chunk` の値の、どれも「読みの一致で 2 文までのずれ」。文の数が違うとき・自分の側にない α があるときは「食い違い」。`_MISMATCH` の付いた出力は、次の実行で上書きする | 仕様は「2 文までのずれは一致」とだけ書いている。文の数が違えば、突き合わせそのものができない |
| 11 | `run` の入口の、仕様にない検査 | 記録（manifest）の「重みの sha256」が、読み込んだ重みと違えば止まる | `--overwrite` でやり直した学習が途中で止まると、新しい重みの横に、前の記録が残る。その記録を、新しい重みの設定として写してしまう |
| 12 | 学習の段の「出力があるので飛ばす」の目印 | 重み（`.pt`）ではなく、終わりに書く記録（`_manifest.json`）。記録がなくて `.pt`・`.log` だけ残っていれば、上書きせずに止まる（札を変えて回し直す） | `--save last` でも、途中の「最も良い時点」の重みが先に書かれる。`.pt` があるだけでは、最後まで終わったか分からない |
| 13 | `guard real` で、記録（`--out`）がもうあるとき | 中身（`traces` の sha256 と件数）が同じなら、書き直さずに通る。違えば止まる | 段 `rw` が途中で止まったあとの、やり直し。実データが変わっていれば気づける |
| 14 | `bench` の書くファイル | `os1_bench.json` は、測り直すたびに書き直す。時刻を付けた控え `os1_bench_<時刻>.json` も残す。`os1_bench.md` も書く | 見積もりは、何度も測り直すもの（仕様の「同じ名前があれば止まる」の例外）。4 の学習の出力は、仕様どおり時刻を付けた名前 |
| 15 | `bench` の 2 の特徴量と、測る順番 | 2 は乱数の特徴量（件数 × 長さの形は決まりどおり）。5 つの形を 1 つのプロセスで、間に `empty_cache` を挟んで測る。5（復号）を 4（本番と同じ道）の前に測る | 時間とメモリは形で決まる。4 は別のプロセスで学習を動かすので、親がモデルを持っていない最後に回す |
| 16 | `bench` の 4 の「開発用の評価 1 回の時間」（一体型） | 「記録の全体の秒 − 最後のバッチを渡した時刻 − 1 ステップの計算の中央値」。読み取り部は、記録の `eval_seconds` | `train_llm.py` のログの dev の行には、時刻がない |
| 17 | `run_onestroke.sh` に足したもの | 変数 `CMP`（比較の名前。既定 `exp1`）。`noise` の段の終わりに、比較 2 つ（`A` 対 `A_seed2`、`A_seed2` 対 `A_rep`）。`plan` の段は、plan がもうあれば `guard vars` だけ | 比較を途中の段階で 1 回出すと、あとの比較が「出力があるので飛ばす」になる。雑音の床は、比べて初めて数になる |
| 18 | M4 の進め方 | (a) の `--check_against` と `--pilot` は、条件を絞った別の実行で確かめる（`chunk` だけ／1 文と `fixed:0.5`）。(c) は `chunk`・`one` だけ。(b) の `guard run` は「小さい形の plan と違うのはウォームアップだけ」を確かめる | 時間（M4 は 5 分半）。M2 の `t_llm.pt` は `--warmup` が既定（100）で、plan（50）と違う。通る方は M6 で確かめている |
| 19 | T12 の (c) | `--expect` なし（`--ref` の `n_train` と比べる）は、今の件数が 217 のときだけ確かめる | 仕様は「217 でなければ知らせる（不合格にしない）」 |

### 3.2 仕様に書いていなくて決めたこと

| こと | 決めた中身 |
|---|---|
| `--sets` の書き方 | 「,」で組を分ける。組は、名前（`m1`・`mon` など）か範囲（`650:750`）。組の中は「+」でつなぐ（`m1+m2`）。組どうしが重なれば止まる |
| 「測る文」の見分け方 | 組の名前ではなく、文の番号（`m1`・`m2` の番号を 1 つでも含めば、plan が要る） |
| α を決める文 | `alpha` の組の後ろから `n_alpha` 文（`eval_decode.py` と同じ取り方）。`fixed:` のときは、重なりを見ない |
| `plan` の P01 の追加学習の設定 | `results/enc_en_mix_rw_finetune.json`（`--rw_ref`）から写す（単語・復習 mix・50 ステップ・2e-4・25%・バッチ 128・種 0・子プロセス 4・217 件）。なければ同じ値の既定 |
| `plan --mini` | 小さい形の値を書く：評価 3 文・α 2 値（0、0.5）・`n_alpha` 2、一体型のバッチ 2・子プロセス 0、読み取り部の `max_batch` 16・`pool_items` 64・子プロセス 0、`rwl` 3 ステップ。測る文（m1・m2）を組にすると止まる |
| `plan` の引数（足した） | `--margin_cer`（0.01）、`--rw_rel`（0.10）・`--rw_abs`（0.005）、`--fix`・`--enc0`・`--enc_rw`・`--rw_ref`（既定は `results/` の今のファイル） |
| 形の割合の比べ方 | 合計 1 に直して比べる。割合 0 の名前は無視。書いた順は区別する（順番で、乱数から形を選ぶ結果が変わるため） |
| 主な比較の 2 つの学習の引数（照合の 3） | 「違ってよい引数」（`forms`・`name`）のほかは、`out_dir`・`overwrite`・`eval_every` なども含めて、全部同じでなければ止まる |
| 役の名前でない結果（`--runs X=…`） | 評価の設定だけ plan と照合する。`--offplan` の印のある結果は、照合せずに「事後」として比べる |
| `compare` のモデルどうし | 渡した結果の全部の組（役の並びで、前が基準・後が新）× 両方にある組・条件。plan の表にない組は「事後」。共通の α（`--also_alpha`）の値は、両方にあるときだけ並べる |
| `compare` の「文の範囲を変えた値」 | どの比較にも `all`・`kana6_24`・`no_near_train` を並べる。`one` 対 `chunk` には `no_romaji_mismatch`、離れた形の条件どうしには「最長の 1 本が 256 以下／超」も |
| 文字誤り率の「幅」の判定 | 差の区間の上の端が +0.01 より下なら「落ちていない」、下の端が 0 より上なら「落ちた」（表に並べるだけ。主の判定は読みの一致） |
| 読み取り部だけの値 | なぞりごとの値は `meta["target_keys"]` と比べる。`lift1r` は、置き直したキーを読むと誤りに数わる（目標の綴りは `lift1` と同じ）。`cut1` は、つないだ値だけ |
| 復号しない項目（`ctx_over`） | 読みは空、編集の数 ＝ 正解のかなの数（文字誤り率 1.0）、`decoded: false` |
| `guard rw` の記録 | `values`（前・後・差・相対）、`forgot`、`also`（513 フレーム以上、`chunk`）、`before`・`after`・`fallback`（path・sha256）、`chosen`（`after`／`fallback`）、`chosen_path`、`chosen_sha256`（代わりの手段は、できてから `guard chosen` が書き足す）。読み取り部は sha256 で探す |
| `MINI=1` の `rw` の「飛ばす」目印 | `os1_enc_rw_inputs_mini.json` |
| 任意の段の「飛ばす」 | plan とわざと違う設定を使うもの（`seeds`・`encctl`・`ctrl_old`・`noise`）は、飛ばす前の照合をしない |
| 終了コード | 入口の検査・設定の食い違い・同じ名前の出力は 2（`Stop`）。`--check_against` の食い違いも 2 |

## 4. 次の人への注意（長い実行を回す前に）

1. **回す順番**: `bash run_onestroke.sh bench`（`QUICK` なし。15〜20 分の見込み）→ K・N を決める → `plan` → `A` → …。`bench` の `--quick` の値（下の 5 の 2）は、見積もりには使えない。
2. **`A` の段は MPS で動かす**（`--check_against` が、これまでの値（α の表 0.63／0.66／0.66／0.66／0.66／0.60、α=0.5 で 58.5%）と突き合わせる。これまでの値も MPS）。3 文以上ずれると `os1_eval_A_MISMATCH.*` を書いて終了コード 2 で止まる。この突き合わせは、まだ 1 回も実物では動かしていない（検査は、作り物の JSON と 3 文）。
3. **plan を作ったあとで K・N などを変えるなら、`TAG` を変える。** 同じ札のままだと、`guard vars` で止まる。
4. `MINI=1` の出力は `$SCRATCH/mini/onestroke`。`SCRATCH` の既定は `${TMPDIR:-/tmp}/nazori_onestroke`。小さい形の値に意味はない（3 文・3 更新）。
5. `finetune_real.py`（段 `rw`）は、`--device` がなく、出力先も `results/` に固定。段 `rw` は、`results/os1_enc_rw[_<札>].pt` があれば（`_finetune.json` を plan と照合してから）飛ばす。
6. 段 `rwl` は、`os1_enc_choice.json` が代わりの手段を選んだときだけ動く。そのあとの `enceval`・`B0`・`Bboth`・`ctlnew` は、`guard chosen` の出力（選ばれた読み取り部）を使う。選ばれたファイルがなければ止まる。
7. 比較を途中で 1 回出したあと、条件を足して比べ直すときは、`CMP=exp1b` のように名前を変える（同じ名前は「出力があるので飛ばす」）。
8. 検査の所要時間（CPU）: `test` 約 11 分（自己検査 5 分半 ＋ 後方互換 6 分）、`smoke` 約 20 分（記録の合計から：T0〜T13 と M1〜M5 で 694.8 秒 ＋ M6 489.6 秒。通しでは測っていない）。`test_backcompat.py --slow`（BC6）は ＋約 4 分。
9. `test_onestroke.py` の検査の足し方は、段 1 の引き継ぎの 4.3 のとおり。M6 は `SCRIPT_TESTS`（`--with_script`）。`call_eo(argv)` で `eval_onestroke.main` を同じプロセスで呼べる。作り物の結果は `fake_row`・`fake_result`・`fake_manifest`・`t8_scenario`。
10. `eval_onestroke.py` の `light()` が取り出す名前（`LIGHT_CONSTS`・`LIGHT_FUNCS`・`LIGHT_OPTS`）を `onestroke.py` で変えた・消したときは、`light()` が RuntimeError で知らせる。取り出す関数（`parse_idx`・`parse_mix`・`kana_band`）が、ほかのモジュールの名前を使うようになると、取り出せなくなる（T12 で分かる）。

## 5. 残った問題・気づいたこと

解決できなかった問題はない。以下は、まだ確かめられていないことと注意。

1. **読み取り部のメモリ（仕様 7.2 の Q1）と、一体型の 1 ステップの時間（Q3）は、まだ残っている。** この段で回してよいのは `QUICK=1` の `bench` だけ（1 ステップずつ。形の違うバッチを 250 ステップ続ける測定はしていない）。
2. `QUICK=1` の `bench` で見えた値（MPS。1 ステップだけなので、目安）: （`stage4/bench_quick.log`。全体 150 秒）
   - 読み取り部（1 ステップ・MPS の確保）: 128 件 × 256 フレーム 0.87 秒・3.13GB、128 × 384 0.87 秒・4.20GB、72 × 512 0.69 秒・4.19GB、32 × 768 0.56 秒・3.24GB、18 × 1,024 0.47 秒・3.27GB。
   - 一体型: B の「なぞりの本数 × 長さ² が最大」（18 本 × 896 フレーム、文脈 273 トークン）1.73 秒・1.22GB。ctrl の「文脈の長さが最大」（46 本 × 320 フレーム、272 トークン）1.38 秒・2.29GB。いちばん長い 8 文を一筆に（8 本 × 1,024 フレーム、313 トークン。参考）1.61 秒・2.28GB。
   - 本番と同じ道（3 ステップずつ）: 読み取り部 計算 0.99 秒 ＋ データ待ち 1.83 秒、MPS の最大 4.18GB。一体型 B 0.88 秒 ＋ 1.04 秒、1.27GB。ctrl 0.71 秒 ＋ 1.03 秒、1.24GB。
   - 復号（1 文ずつ）: chunk 0.76 秒、one 0.66 秒。
   - 見積もりの表（評価 1 モデル 35 分など）は、1〜3 ステップ・1 文の値から出したものなので、使えない。
3. M5（詰め物への依存。表示だけ）: `mon` の文の一筆 200 本で、詰め物を 32 フレーム足したときに greedy の綴りが変わったのは 1 本。長さを 32 で割った余りが 29・30・31・0 の 24 本では、出力の差の最大が 2.48、綴りが変わった数／本数は 余り 0 → 1/5、29 → 0/7、30 → 0/7、31 → 0/5。それ以外の 176 本は、出力の差の最大が 0（こちらは合否を付けている。1e-4 以下）。（`stage4/m45_try.log`・`run_smoke.log`）
4. 文脈の上限を超える入力を、そのまま復号に渡すと落ちる（M4 の書き換えの確認で、約 4,000 フレームの線を復号に渡したら、終了コード 1 で止まった）。合成では起きないが、実際の一筆で長く止まった線では起きうる。`eval_onestroke.py` は、復号の前に外して不正解に数える（`ctx_over`）。収集アプリの側で復号するときも、同じ確認が要る。
5. `--check_against`（段 `A`）は、実物の値では、まだ動かしていない（上の 4 の 2）。
6. `compare` の「学習の引数が全部同じ」の照合（3.2）は厳しい。片方だけ `--overwrite` を付けて回し直すと、止まる（`--allow_mismatch` で進めると「事後」になる）。`run_onestroke.sh` は `--overwrite` を付けないので、スクリプトどおりに回せば起きない。
7. BC6（`--slow`）: 未記入（動かした記録がない。`run_test.log`・`bc_run_pre.log` とも「動かしていない検査（--slow で動く）: BC6」）。
8. 任意の段（`noise`・`seeds`・`ctrl_old`・`encctl`・`real40`）は、`DRY=1` でコマンドの表示だけを確かめた（M6）。実際には 1 回も動かしていない。
9. 仕様 4.3 の `bench` の 4（250 ステップ・65 ステップ）と、5.4 の「長い学習の前に 1 回だけ見るもの」は、本番の前に人が回す。

## 6. 点検（段 4）のあとの直し（2026-12-13 夜。別の担当）

段 4 の点検（`review4_eval.md`・`review4_script.md`）の 18 件のうち 16 件を直し、2 件（`--check_against` の対応の照合、H4 の判定の決まり）は説明だけ足して残した。指摘ごとの対応と理由は `/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/fix4_report.md`。上の 1〜5 と違ってくる所だけ、ここに書く。

- 行数: `eval_onestroke.py` 2,099 行、`bench_onestroke.py` 523 行、`run_onestroke.sh` 482 行、`test_onestroke.py` 3,634 行、`README.md` 377 行（366 行から。変えたのは、節「一筆入力の実験 1」の中だけ）。
- `compare`: 役の名前で渡す結果・`--enc_runs`・`--enc_choice` は、**渡した plan そのもの（sha256）で測ったもの**でなければ止まる（`guard run --eval` も同じ）。plan なしで測った結果（`mon` の文）は、役の名前では渡せない（役でない名前なら「事後」として比べられる）。3.2 の「`compare` のモデルどうし」は、plan の表にある組は plan の向き、「主な比較」の印は向き・条件・組が合うものだけ、に変わった。`--allow_diff_traj` で進めた、軌跡が違う文のある比較は「事後」。主な比較にも共通の α の値（参考）が並ぶ。新しい読み取り部の学習の記録は、`--enc_runs` がなくても照合する。
- `guard run`: 役 `rw` に `--before`（この実行の os1_enc.pt から作ったものか）、役 `compare` に `--runs`・`--enc_runs`（今ある結果を全部比べたものか）を足した。`guard rw` は、判定に使う結果の設定と plan を確かめてから、選んだ記録を書く。
- `run_onestroke.sh`: 変数 `RETRY=1`（途中で止まった段だけを回し直す。残りは `$OUT/broken_<時刻>/` に移す）を足した。3.1 の 12 の「札を変えて回し直す」と、4 の 3 の前後の説明は、「`RETRY=1` を付けるか、札を変える」になった。4 の 7（`CMP`）は、同じ名前の比較が残っていて結果が増えていれば、飛ばさずに止まって知らせるようになった。段 `seeds` は `SEED2`＝`SEED` で止まる。段 `plan` は、既定と違う変数を表示する。長い実行の例は `nohup caffeinate -i bash run_onestroke.sh all >> results/os1_all.out 2>&1 &`。
- `bench_onestroke.py`: 見積もりに「上の端」（`--also_alpha` の分を足した値）を並べた。復号の時間を測る文は 20 文（`--quick` は 1 文）。
- 検査（最後のコードで）: `test_onestroke.py`（T0〜T13）すべて合格 354.3 秒（T8 の確かめた数 115 → 156、T12 91 → 102）。M6 合格 513.4 秒（確かめた数 42 → 51）。M4 合格 325.6 秒（45 → 46）。`test_backcompat.py`（`--slow` なし）すべて合格 360.3 秒。点検で見つけられなかった書き換え 14 個と、直しを元に戻す書き換え 17 個は、すべて T8・T12 が見つけた。M1〜M3・M5・BC6・`bench` は動かしていない。記録は `/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/fix4/`。
- 本番の前の順番（4 の 1 の言い直し）: `bench`（`QUICK` なし）→ K・N（と H4 の幅）を決める → `plan` → `A` だけ回して `--check_against` が通ることを見る → `all`。
