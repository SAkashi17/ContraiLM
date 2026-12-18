# 段 4 の点検（実行スクリプトと安全）

プロジェクトのファイルは変えていない。確認用のファイルは `/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/review4_script/` の下。
重大な問題は見つからなかった。中 2 件、軽 5 件。

## 確かめたこと

| 見た所 | 方法 | 結果 |
|---|---|---|
| 仕様 4.1・4.2 とコマンド | `DRY=1 bash run_onestroke.sh all`、`CORE=1 DRY=1 … all`、任意の段（`TAG=t2`）を表示して 1 行ずつ読んだ（`dry_all.txt`・`dry_core.txt`・`dry_opt.txt`） | 初期の重み・読み取り部・形の割合・更新数・学習率・種・上限・`--save last`・名前は、仕様の表と同じ。`Bllm` と `ctrl`、`Bboth` と `ctlnew` の学習のコマンドで違うのは `--forms` と `--name` だけ。`CORE=1` で増えるのは `--core`、減るのは `ctlnew` だけ |
| plan の前に測る文に触るか | スクリプトと `eval_onestroke.py` 922 行目を読んだ。`TAG=x` で plan のない `A` を動かした（代役のプログラムで） | `test`・`smoke`・`bench` は `mon` だけ。ほかの段は plan がなければ止まる |
| 変数の食い違い | 写しのスクリプト（`shadow/`。学習と評価は何もしない代役、`plan`・`guard` だけ本物）で、K・N・学習率・種・SETS・CORE・FORMS・JA_MIX を 1 つずつ変えた | どれも `guard vars` で止まる。`LR_LLM=0.0002` と、合計が 1 でない同じ割合は通る（意図どおり） |
| 環境変数 | 56 行目 | オフラインの 2 つ、MPS の上限 0.6／0.5、`PYTHONDONTWRITEBYTECODE` が付いている |
| `bench_onestroke.py` | 読んだ。`stage4/bench_quick.log` と突き合わせた | `--out_dir` が `results/` の下なら止まる。書くのは `--out_dir` の下だけ。復号は `mon`。式は「更新数 ×（計算＋待ち）＋ 確認の回数 × 1 回」で、待ちの二重の数えはない。復号の回数（3,000／2,400）は仕様 3.6 と同じ |
| README | 控えとの差分（足しただけ。消した行 0）と、各スクリプトの `--help`（`help_*.txt`） | 書いてある引数は全部ある。既定の値も同じ |
| 安全 | 控えにある 308 ファイルの sha256 を突き合わせた（`sha_backup.txt`・`sha_now.txt`） | 違うのは `llm/train_llm.py` と `llm/README.md` だけ。新しいファイルは 8 つのプログラムだけ（`__pycache__` は 12 日以前のもの）。`results/` に新しいファイルはない（`results/onestroke/` もまだない） |
| `train_llm.py` の差分 | `train_llm.diff` を読んだ | 足した行 34。もとの 4 行（データの 3 つの文）は字下げだけ変わった。`--forms` を付けなければ、足した分岐はどれも通らない（`os_stats`・`dev_parts` は None、`--save` は best、`--out_dir` は空）。仕様 1.2 と同じ |

## 問題

### 1.（中）段 `rw` の「出力があるので飛ばす」が、この実行の読み取り部と結び付いていない

- 場所: `run_onestroke.sh` 83 行目（`ENC_OS_RW=$PWD/results/os1_enc_rw$SFX.pt`）、265 行目。`eval_onestroke.py` 732〜733 行目（`check_rw_finetune(man, plan)`。`before_sha` を渡していない）。
- `results/os1_enc_rw<札>.pt` の名前は札だけで決まり、`OUT` によらない。`OUT` だけを変えて（札は同じまま）もう 1 回回すと、前の実行の `os1_enc_rw.pt` が残っているので、段 `rw` は照合を通って飛ばされる。新しい `os1_enc.pt` に P01 の追加学習がかからず、前の実行の読み取り部が「追加学習の後」として `encmon`・`B0`・`Bboth`・`ctlnew`・H3 に使われる。
- 確かめた: 写しのスクリプトで、`results/os1_enc_rw.pt` と、`--init` が別の場所を指す `_finetune.json` を置いて `OUT=o2 bash run_onestroke.sh plan rw`。「guard run: rw の設定は plan と同じ」「出力があるので飛ばす: results/os1_enc_rw.pt」と出た（`o2/os1_enc.pt` はまだないのに）。
- 気づけるのは最後の `compare`（1621 行目が `--init` の sha256 を見る）。それまでの数時間ぶんが使えなくなる。
- 同じ根の所: 任意の段 `encctl` の `results/os1_encctl_rw<札>.pt`（411 行目。照合なし）と、`real40` の `results/<名前>_decode.json`（427 行目）。`real40` は、前の実行の重みの結果が残っていると飛ばし、あとで気づく手段がない。
- 直し方: `guard run --role rw` に `--before "$ENC_OS"` を足して、`_finetune.json` の `--init` の sha256 を照合する（`check_rw_finetune` はもう対応している）。または、`results/os1_enc_rw<札>.pt` があるのに `$OUT/os1_enc_rw_inputs<札>.json` がなければ止める。`real40` は、残っている `_decode.json` の `ckpt` の場所が今の `$OUT` と同じかを見る。

### 2.（中）学習が途中で止まると、札を変えて全部を回し直すしかない

- 場所: `run_onestroke.sh` 144〜150 行目（`leftover`）、175・249・293 行目。
- 終わりの記録がなく `.pt`・`.log` が残っていると止まり、「札 TAG を変えて最初から」と出る。札は全部の名前に付き、`guard vars` が plan の札と照合するので、止まった 1 本だけを回し直す道がない。新しい札では plan・`A`・`enc`・学習済みの条件も全部やり直しになる。
- 確かめた: 写しのスクリプトで `o2/os1_llm_Bllm_s1.log` だけを置いて `Bllm` → 止まる。`TAG=r2` にすると「決めごとのファイルがない: o2/os1_plan_r2.json」。
- 仕様 4.1 の決まりどおりだが、読み取り部のメモリ（仕様 7.2 の Q1）はまだ確かめていないので、最初の本番で止まることはありうる。4 本目の学習で止まると、5 時間ぶんをやり直す。
- 直し方: 止まった段の残りを `$OUT/broken_<時刻>/` に移して（消さない）、その段だけ回し直す入口を足す（`_fix` から同じ引数で学習し直すので、条件は変わらない）。足さないなら、README に「`bench`（`QUICK` なし）でメモリを見てから `all` を回す」と、この代償を書く。

### 3.（軽）途中で 1 回出した比較が残っていると、最後の `compare` が黙って飛ばされる

- 場所: `run_onestroke.sh` 348 行目、`eval_onestroke.py` 746〜748 行目（plan の sha256 だけを見る）。
- 確かめた: 写しのスクリプトで、plan の sha256 だけを持つ `os1_compare_exp1.json` を置いて `compare` →「出力があるので飛ばす」。
- `Bllm ctrl` のあとに `compare` を 1 回動かし、そのあと `all` や `compare` を動かすと、H1・H5 のない前の比較のまま「終了」になる。名前を変える変数 `CMP` は、README に書いていない。
- 直し方: 残っている比較の `runs` と、今ある結果の一覧が違えば、飛ばさずに止めて「`CMP=<別の名前>` を付ける」と表示する。README に `CMP` を書く。

### 4.（軽）`SEED2` が `SEED` と同じだと、段 `seeds` が対照を自分自身と比べる

- 場所: `run_onestroke.sh` 379〜387 行目。
- 確かめた: `SEED=2 DRY=1 bash run_onestroke.sh seeds` → `compare --runs ctrl=…/os1_eval_ctrl_s2.json,ctrl_s2=…/os1_eval_ctrl_s2.json`。本番では学習も評価も「出力があるので飛ばす」になり、入れ替わり 0 文の表ができる。
- 直し方: 段の始めに、`SEED2` が `SEED` と同じなら止める。

### 5.（軽）README に、変数の渡し方と、出力先の変数の説明がない

- 場所: `README.md` の「実行方法」。
- 確かめた: `grep` で `K=`・`N=`・`CMP`・`SEED` は 0 件、`SCRATCH` は `MINI=1` の行に名前が出るだけ。
- `K=6000 bash run_onestroke.sh plan` のように前に書くこと、plan を作ったあとは、どの段にも同じ変数を付けないと `guard vars` で止まることが、README からは分からない。`test`・`bench` の出力先（`SCRATCH`。既定は `$TMPDIR/nazori_onestroke`。macOS が数日で片づける場所）も書いていない。
- `K`・`N`・`OUT`・`TAG`・`SEED` は短い名前なので、シェルに別の用途の値が残っていると、そのまま plan に入る（`N=10 DRY=1 … plan` で `--N 10` になるのを見た）。
- 直し方: 例を 1 行足す。`SCRATCH`・`CMP`・`SEED`・`SEED2` を箇条書きに足す。段 `plan` で、既定と違う変数を並べて表示する。

### 6.（軽）`all` の見積もりに、いつも付く `--also_alpha 0.5` の分が入っていない

- 場所: `bench_onestroke.py` 366〜378 行目、`run_onestroke.sh` 193 行目、`eval_onestroke.py` 1175〜1184 行目。
- 読んで確かめた（動かしていない）: スクリプトは全部の評価に `--also_alpha 0.5` を付ける。選ばれた α が 0.5 でない条件ごとに 200 回、最大 800 回（評価 1 モデルの 27%）増える。6 モデルで最大 1 時間ほど。注には書いてあるが、「all（合わせて）」の値は低めに出る。復号 1 回の時間は 5 文ずつ（10 回）から 3,000 回に延ばしている。
- 直し方: 見積もりの表に「`--also_alpha` を入れた上の端」を並べる。復号の文を 20 文ほどに増やす（1 分ほど）。

### 7.（軽・読んだだけ）長い実行の例が、ログを上書きする。スリープの注意がない

- 場所: `run_onestroke.sh` 5 行目、`README.md` の「まとめて」の行。
- `nohup … all > results/os1_all.out` は、止まったあとに同じ行で回し直すと、前のログを消す（前半の学習の表示がなくなる）。`caffeinate` がないので、Mac がスリープすると実行が止まったままになる。
- 段 `A` の `--check_against` は実物でまだ動かしていない（引き継ぎの 5 の 5）。食い違うと `all` は 2 段目で止まる。
- 直し方: `>>` にするか、名前に日時を付ける。`caffeinate -i` を前に付ける。`A` だけ先に回して通ることを見てから `all` を回す、と書く。
