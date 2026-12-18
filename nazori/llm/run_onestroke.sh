#!/usr/bin/env bash
# 一筆入力の実験 1（文節の区切りなしで、一文を 1 本でなぞる。合成だけ）を、段ごとに回す。VM・ssh は使わない。
#   bash run_onestroke.sh <段> [<段> …]        段を付けなければ、使い方を表示して終わる（何も回さない）
#   勧める順番: test → smoke → bench → plan → A（・noise）→ enc・rw・encmon（・rwl）・enceval → Bllm・ctrl → B0・Bboth・ctlnew → compare
#   長い実行の例: nohup caffeinate -i bash run_onestroke.sh all >> results/os1_all.out 2>&1 &
#     （>> は、止まったあとに同じ行で回し直しても、前のログを消さないため。caffeinate -i は、操作しない時間が続いても Mac がスリープしないようにする。
#       ふたを閉じるとスリープして止まるので、実行中はふたを閉じない。電源につないでおく）
#     先に bench（QUICK なし）でメモリと時間を見て、A だけを回して通ること（--check_against）を確かめてから、all を回す。
# 決まり:
#   ・test・smoke・bench・plan 以外の段は、始めに、変数が plan（決めごとのファイル）と同じことを確かめる（guard vars）。違えば止まる。
#   ・段ごとに、出力がすでにあれば飛ばす（上書きしない）。飛ばす前に、残っている出力の設定が plan と同じことを確かめる（guard run）。違えば止まる。
#   ・plan を作り直すとき（K や N を変えるなど）は、必ず札 TAG を変える。前の出力は消さない・上書きしない。
#     出力先 OUT を変えるときも、札 TAG を変える（P01 の追加学習の出力 results/os1_enc_rw<札>.pt の名前は、札だけで決まるため）。
#   ・学習が途中で止まったら、その段は止まる（途中の重みは使わない）。RETRY=1 を付けると、残りを $OUT/broken_<時刻>/ に移して（消さない）、
#     その段だけ、同じ設定で最初から学習し直す。付けないなら、札 TAG を変えて最初から回し直す。
#     RETRY=1 は、前の実行が終わっている（動いていない）ことを確かめてから付ける。P01 の追加学習（段 rw）には効かない。
#   ・既存のモデルに eval_decode.py・eval_llm.py を呼ばない（既存の結果ファイルを上書きするため）。
set -eu
cd "$(dirname "$0")"

usage() {
  cat <<'EOF'
使い方: bash run_onestroke.sh <段> [<段> …]
  検査と見積もり（plan は要らない）
    test     自己検査（test_onestroke.py）と後方互換の検査（test_backcompat.py）。CPU で 12 分ほど
    smoke    モデルを使う検査（M1〜M5）と、全部の段の小さい実行（M6：DRY=1 の all と MINI=1 の all）。CPU で 25 分ほど
    bench    1 ステップの時間とメモリ、所要時間の見積もり（QUICK=1 なら入口の確認だけ）
  本番（all = plan A enc rw encmon rwl enceval B0 Bllm ctrl Bboth ctlnew compare）
    plan     決めごとを固定する（測る文を見る前に 1 回だけ。あれば作り直さない）
    A        今のモデル（_fix）を測る              enc      新しい読み取り部を学習する（K 更新）
    rw       P01 の追加学習（50 ステップ）          encmon   読み取り部を mon の文で測り、長いなぞりを忘れたかを判定する
    rwl      代わりの手段（忘れていたときだけ）     enceval  読み取り部を、最初の測る組で測る（H3。1 回だけ）
    B0       _fix の読み取り部だけ差し替えて測る   Bllm     今の読み取り部のまま、形を混ぜて学習して測る
    ctrl     対照（文節ごとだけで学習して測る）     Bboth    新しい読み取り部で、形を混ぜて学習して測る
    ctlnew   新しい読み取り部の対照（CORE=1 なら飛ばす）   compare  対応のある比較（設定が plan と違えば止まる）
  任意の段（all には入っていない）
    noise    A を、一筆の軌跡の種を変えて測る（雑音の床）   seeds    対照を別の種でもう 1 回学習して測る
    ctrl_old これまでの道（--forms なし）の対照              encctl   読み取り部の対照（長いなぞりなし）
    real40   新しい重みを、P01 の実際の 40 文（文節ごと）で測る（eval_decode.py）
変数（既定）:
  OUT=results/onestroke  SCRATCH=${TMPDIR:-/tmp}/nazori_onestroke  K=4000  N=2500  LR_ENC=2e-4  LR_LLM=2e-4  SEED=1  SEED2=2
  FORMS=one:0.5,lift1:0.15,lift2:0.1,chunk:0.25  JA_MIX=short:0.4,span:0.2,whole:0.3,piece:0.1  SETS=m1,m2  CMP=exp1
  BACKUP=~/Downloads/人工知能演習_控え_2026-12-13/nazori
  TAG=（空）  名前の札。この実行が作る全部の名前の終わりに _<札> が付く。plan を作り直すときは、必ず変える
  CORE=1      ctlnew と参考の条件（lift1r・cut1・onep）を外した形。plan を CORE=1 で作ったときだけ使える
  MINI=1      全部の段を数分で通す小さい形（3 更新・3 文・CPU・測る文は mon）。出力は $SCRATCH/mini/onestroke、札は mini に固定
  DRY=1       コマンドを表示するだけで、実行しない
  QUICK=1     bench を短い形（入口の確認だけ）にする
  RETRY=1     学習が途中で止まった段を、その段だけ回し直す（残りは消さずに $OUT/broken_<時刻>/ に移し、同じ設定で最初から学習する）。
              前の実行が動いていないことを確かめてから付ける。P01 の追加学習（段 rw）には効かない
  CMP=<名前>  比較の名前（os1_compare_<名前>）。途中で 1 回比べたあと、結果が増えてから比べ直すときは、名前を変える（例 CMP=exp1b）
変数は、コマンドの前に書く（例 K=6000 TAG=k6000 bash run_onestroke.sh plan）。plan を作ったあとは、どの段にも同じ値を付ける（違えば止まる）。
K・N・OUT・TAG・SEED などは短い名前なので、シェルに別の用途の値が残っていないことを確かめる（段 plan が、既定と違う変数を表示する）。
EOF
}

if [ $# -eq 0 ]; then usage; exit 0; fi
STAGES_ALL="plan A enc rw encmon rwl enceval B0 Bllm ctrl Bboth ctlnew compare"
for s in "$@"; do
  case " test smoke bench all noise seeds ctrl_old encctl real40 $STAGES_ALL " in
    *" $s "*) ;;
    *) echo "知らない段: $s" >&2; usage >&2; exit 2 ;;
  esac
done

set +u; source ~/venvs/nazori/bin/activate; set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5 PYTHONDONTWRITEBYTECODE=1

# ---------------------------------------------------------------- 変数
MINI=${MINI:-0}; DRY=${DRY:-0}; CORE=${CORE:-0}; QUICK=${QUICK:-0}; RETRY=${RETRY:-0}
TMP_BASE=${TMPDIR:-/tmp}; SCRATCH=${SCRATCH:-${TMP_BASE%/}/nazori_onestroke}; SCRATCH=${SCRATCH%/}
if [ "$MINI" = 1 ]; then                              # 小さい形：札・測る文・出力先は固定する
  if [ -n "${TAG:-}" ] && [ "${TAG:-}" != mini ]; then echo "注意: MINI=1 では、札は mini に固定する（TAG=$TAG は使わない）" >&2; fi
  K=${K:-3}; N=${N:-3}; TAG=mini; SETS=mon; OUT=$SCRATCH/mini/onestroke
else
  K=${K:-4000}; N=${N:-2500}; TAG=${TAG:-}; SETS=${SETS:-m1,m2}; OUT=${OUT:-results/onestroke}
fi
OUT=${OUT%/}
LR_ENC=${LR_ENC:-2e-4}; LR_LLM=${LR_LLM:-2e-4}; SEED=${SEED:-1}; SEED2=${SEED2:-2}; CMP=${CMP:-exp1}
FORMS=${FORMS:-one:0.5,lift1:0.15,lift2:0.1,chunk:0.25}
JA_MIX=${JA_MIX:-short:0.4,span:0.2,whole:0.3,piece:0.1}
BACKUP=${BACKUP:-$HOME/Downloads/人工知能演習_控え_2026-12-13/nazori}
SFX=${TAG:+_$TAG}
case "$OUT" in /*) OUT_ABS=$OUT ;; *) OUT_ABS=$PWD/$OUT ;; esac
if [ "$MINI" = 1 ]; then
  case "$OUT_ABS/" in "$PWD"/results/*) echo "MINI=1 の出力先が results の下を指している（${OUT_ABS}）。SCRATCH を別の場所にする" >&2; exit 2 ;; esac
fi

# 重みは絶対パスで渡す
FIX=$PWD/results/llm_s3_small_en_mix_rw_fix.pt      # 今の一体型（A）
ENC0=$PWD/results/enc_en_mix.pt                     # P01 で調整する前の読み取り部（新しい読み取り部の初期値）
ENC_RW=$PWD/results/enc_en_mix_rw.pt                # 今の読み取り部
ENC_OS=$OUT_ABS/os1_enc$SFX.pt                      # 新しい読み取り部（P01 の追加学習の前）
ENC_OS_RW=$PWD/results/os1_enc_rw$SFX.pt            # 同（P01 の追加学習の後。finetune_real.py は出力先を results/ から変えられない）
ENC_OS_RWL=$OUT_ABS/os1_enc_rwl$SFX.pt              # 代わりの手段（長いなぞりを復習に入れた追加学習）
if [ "$MINI" = 1 ]; then ENC_OS_RW=$ENC_OS; fi      # 小さい形では、P01 の追加学習を実行しない。代わりに os1_enc を使う
PLAN=$OUT/os1_plan$SFX.json
CHOICE=$OUT/os1_enc_choice$SFX.json                 # 選んだ記録（新しい読み取り部 ENC_NEW は、ここから読む）
FIRST_SET=${SETS%%,*}                               # 最初の測る組（主な比較 H1〜H3・H5 の文）
H3TAG=$FIRST_SET; if [ "$FIRST_SET" = mon ]; then H3TAG=h3mon; fi     # 読み取り部だけの評価（H3）の名前。mon の評価（encmon）と重ならないようにする

PY=(python -B)
CORE_FLAG=(); if [ "$CORE" = 1 ]; then CORE_FLAG=(--core); fi
MINI_FLAG=(); EVAL_MINI=(); ENC_EVAL_MINI=(); LLM_MINI=(); ENC_MINI=(); LLM_BATCH=8
if [ "$MINI" = 1 ]; then
  MINI_FLAG=(--mini)
  EVAL_MINI=(--limit 3 --n_alpha 2 --alphas 0,0.5 --device cpu)
  ENC_EVAL_MINI=(--limit 3 --device cpu)
  LLM_MINI=(--dev_sent 4 --dev_word 2 --eval_every 3 --device cpu --workers 0)
  ENC_MINI=(--max_batch 16 --pool_items 64 --dev_n 50 --long_dev_n 8 --eval_every 3 --device cpu --workers 0)
  LLM_BATCH=2
fi

# ---------------------------------------------------------------- 道具
log() { echo "[$(date '+%H:%M:%S')] $*"; }
stop() { echo "止まる: $*" >&2; exit 2; }

show() {                                            # コマンドを 1 行で表示する（空白や日本語を含む引数は ' ' で囲む）
  local s="+" a q="'"
  for a in "$@"; do
    case "$a" in
      "") s="$s ''" ;;
      *[!A-Za-z0-9_@%+=:,./-]*) s="$s '${a//$q/$q\\$q$q}'" ;;
      *) s="$s $a" ;;
    esac
  done
  echo "$s"
}

run() {                                             # コマンドを表示して、実行する（DRY=1 なら表示だけ）
  show "$@"
  if [ "$DRY" != 1 ]; then "$@"; fi
}

need_plan() {                                       # 変数が plan と同じことを確かめる（plan がなければ止まる）
  local cmd=("${PY[@]}" eval_onestroke.py guard vars --plan "$PLAN" --K "$K" --N "$N" --lr_enc "$LR_ENC" --lr_llm "$LR_LLM"
             --forms "$FORMS" --ja_mix "$JA_MIX" --seed "$SEED" --tag "$TAG" --sets "$SETS"
             ${CORE_FLAG[@]+"${CORE_FLAG[@]}"} ${MINI_FLAG[@]+"${MINI_FLAG[@]}"})
  if [ "$DRY" = 1 ]; then show "${cmd[@]}"; return 0; fi
  if [ ! -f "$PLAN" ]; then stop "決めごとのファイルがない: ${PLAN}。先に bash run_onestroke.sh plan（測る文を見る前に 1 回だけ）"; fi
  "${cmd[@]}" || exit 2
  rw_foreign
}

rw_foreign() {                                      # 同じ札の追加学習の出力（results/os1_enc_rw<札>.pt）が、別の出力先の実行のものなら、早めに止まる
  if [ "$DRY" = 1 ] || [ "$MINI" = 1 ]; then return 0; fi
  if [ -e "results/os1_enc_rw$SFX.pt" ] && [ ! -e "$OUT/os1_enc_rw_inputs$SFX.json" ]; then
    stop "results/os1_enc_rw$SFX.pt が残っているが、この出力先（${OUT}）で作ったものではない（$OUT/os1_enc_rw_inputs$SFX.json がない）。results/ の下の名前は札だけで決まるので、出力先 OUT を変えるときは、札 TAG も変える"
  fi
}

rw_guard() {                                        # rw_guard <results の下の名前> <この実行の実データの記録> <もとの読み取り部の .pt>：残っている追加学習の出力が、この実行のものかを確かめる
  local name=$1 inputs=$2 before=$3
  if [ "$DRY" = 1 ]; then return 0; fi
  if [ ! -e "results/$name.pt" ]; then return 0; fi
  if [ ! -e "results/${name}_finetune.json" ]; then
    stop "results/$name.pt があるのに、終わりの記録（results/${name}_finetune.json）がない。追加学習が、記録を書く前に止まった（RETRY=1 は、この段には効かない）。results/$name.pt を人が別の場所に移してから、回し直す"
  fi
  if [ ! -e "$inputs" ]; then
    stop "results/$name.pt が残っているが、この出力先（${OUT}）で作ったものではない（${inputs} がない）。出力先 OUT を変えるときは、札 TAG も変える"
  fi
  if [ -e "$before" ] && [ "$before" -nt "results/$name.pt" ]; then
    stop "results/$name.pt が、もとの読み取り部（${before}）より古い。読み取り部を作り直す前の追加学習が残っている。results/$name.pt と results/${name}_finetune.json を人が別の場所に移してから、回し直す"
  fi
}

have() {                                            # have <出力> [guard run の引数…]：出力があれば、設定を確かめてから 0（飛ばす）。なければ 1
  local f=$1; shift
  if [ "$DRY" = 1 ]; then return 1; fi              # 表示だけの形では、出力があっても、コマンドを全部表示する
  if [ ! -e "$f" ]; then return 1; fi
  if [ $# -gt 0 ]; then
    "${PY[@]}" eval_onestroke.py guard run --plan "$PLAN" "$@" || exit 2
  fi
  log "出力があるので飛ばす: $f"
  return 0
}

leftover() {                                        # leftover <出力先> <名前>：終わりの記録がないのに、途中の出力が残っていたら止まる（途中で止まった実行の残り）
  local dir=$1 name=$2 f dst n=0
  local found=()
  if [ "$DRY" = 1 ]; then return 0; fi
  for f in "$dir/$name.pt" "$dir/$name.log" "$dir/${name}_history.json" "$dir/${name}_lengths.jsonl"; do
    if [ -e "$f" ]; then found[$n]=$f; n=$((n + 1)); fi
  done
  if [ "$n" = 0 ]; then return 0; fi
  if [ "$RETRY" != 1 ]; then
    stop "前の実行が途中で止まっている（${found[0]} など ${n} 個が残っていて、終わりの記録がない）。この段だけ回し直すなら RETRY=1 を付ける（残りは消さずに ${dir}/broken_<時刻>/ に移し、同じ設定で最初から学習し直す）。付けないなら、札 TAG を変えて最初から回し直す"
  fi
  if pgrep -f -- "--name $name( |\$)" >/dev/null 2>&1; then
    stop "RETRY=1: 同じ名前（${name}）の学習が、いま動いている。動いている学習の出力は移さない。前の実行が終わってから（または止めてから）回し直す"
  fi
  dst=$dir/broken_$(date '+%Y%m%d_%H%M%S')          # 途中の重みは使わない。消さずに移して、この段を最初から回し直す
  while [ -e "$dst" ]; do dst=${dst}x; done           # 同じ秒に 2 回移しても、前に移したものを上書きしない
  mkdir -p "$dst"
  for f in "${found[@]}"; do mv -n "$f" "$dst/"; done
  log "RETRY=1: 途中で止まった実行の残り ${n} 個を ${dst}/ に移した（消していない）。この段を、同じ設定で最初から回し直す"
}

nondefault() {                                      # 既定と違う変数を 1 行に並べる（シェルに残っていた別の用途の値が、気づかないまま plan に入らないように）
  local s="" pair k d v
  for pair in "K=4000" "N=2500" "LR_ENC=2e-4" "LR_LLM=2e-4" "SEED=1" "SETS=m1,m2" "OUT=results/onestroke" "TAG=" "CORE=0" \
              "FORMS=one:0.5,lift1:0.15,lift2:0.1,chunk:0.25" "JA_MIX=short:0.4,span:0.2,whole:0.3,piece:0.1"; do
    k=${pair%%=*}; d=${pair#*=}; v=${!k}
    if [ "$v" != "$d" ]; then s="$s $k=$v"; fi
  done
  echo "${s# }"
}

enc_new() {                                         # 選ばれた新しい読み取り部の場所（ふつうは ENC_OS_RW。長いなぞりを忘れていたら ENC_OS_RWL）
  if [ "$DRY" = 1 ]; then
    if [ -f "$CHOICE" ]; then "${PY[@]}" eval_onestroke.py guard chosen --choice "$CHOICE" --peek; else echo "<選ばれた読み取り部>"; fi
  else
    "${PY[@]}" eval_onestroke.py guard chosen --choice "$CHOICE"
  fi
}

CHOICE_ARGS=()
set_choice_args() {                                 # 新しい読み取り部を使う役の照合には、選んだ記録を渡す
  case "$1" in B0|Bboth|ctlnew) CHOICE_ARGS=(--enc_choice "$CHOICE") ;; *) CHOICE_ARGS=() ;; esac
}

train_llm() {                                       # train_llm <役> <形の割合> <読み取り部> <種> [noguard]
  local role=$1 forms=$2 enc=$3 seed=$4 mode=${5:-guard}
  local name=os1_llm_${role}_s$seed$SFX
  local man=$OUT/${name}_manifest.json
  if [ "$mode" = guard ]; then
    set_choice_args "$role"
    if have "$man" --role "$role" --manifest "$man" ${CHOICE_ARGS[@]+"${CHOICE_ARGS[@]}"}; then return 0; fi
  else
    if have "$man"; then return 0; fi
  fi
  leftover "$OUT" "$name"
  run "${PY[@]}" train_llm.py --stage 3 --size small --init "$FIX" --encoder "$enc" --forms "$forms" \
    --max_stroke_frames 1024 --max_sent_frames 1024 --steps "$N" --batch "$LLM_BATCH" --lr "$LR_LLM" --warmup 50 --seed "$seed" \
    --save last --out_dir "$OUT" --name "$name" ${LLM_MINI[@]+"${LLM_MINI[@]}"}
}

eval_run() {                                        # eval_run <役（- なら照合しない）> <名前> <重み> [追加の引数…]
  local role=$1 tag=$2 ckpt=$3; shift 3
  local out=$OUT/os1_eval_$tag.json
  if [ "$role" = - ]; then
    if have "$out"; then return 0; fi
  else
    set_choice_args "$role"
    if have "$out" --role "$role" --eval "$out" ${CHOICE_ARGS[@]+"${CHOICE_ARGS[@]}"}; then return 0; fi
  fi
  if [ "$DRY" != 1 ] && [ -e "$OUT/os1_eval_${tag}_MISMATCH.json" ]; then
    log "注意: 前の実行は --check_against が食い違った（os1_eval_${tag}_MISMATCH.json が残っている）。もう一度測る"
  fi
  run "${PY[@]}" eval_onestroke.py run --ckpt "$ckpt" --tag "$tag" --plan "$PLAN" --also_alpha 0.5 --out_dir "$OUT" "$@" ${EVAL_MINI[@]+"${EVAL_MINI[@]}"}
}

enc_eval() {                                        # enc_eval <名前> <文の組> <読み取り部（, でつなぐ）> [noguard]
  local tag=$1 sets=$2 encs=$3 mode=${4:-guard}
  local out=$OUT/os1_enceval_$tag.json
  if [ "$mode" = guard ]; then
    if have "$out" --role enc --eval "$out"; then return 0; fi
  else
    if have "$out"; then return 0; fi
  fi
  run "${PY[@]}" eval_onestroke.py enc --encoders "$encs" --sets "$sets" --plan "$PLAN" --tag "$tag" --out_dir "$OUT" ${ENC_EVAL_MINI[@]+"${ENC_EVAL_MINI[@]}"}
}

guard_real() {                                      # P01 の追加学習が読む実データが、enc_en_mix_rw のとき（217 件）と同じかを確かめて、記録する
  run "${PY[@]}" eval_onestroke.py guard real --ref results/enc_en_mix_rw_finetune.json --out "$1"
}

# ---------------------------------------------------------------- 段
stage_test() {
  run "${PY[@]}" test_onestroke.py --out_dir "$SCRATCH/test"
  run "${PY[@]}" test_backcompat.py --backup "$BACKUP" --work "$SCRATCH/bc"
}

stage_smoke() {                                     # M1〜M5 のあと、M6（DRY=1 の all と MINI=1 の all を、SCRATCH=$SCRATCH/test/m6 で通す）
  run "${PY[@]}" test_onestroke.py --with_model --with_script --out_dir "$SCRATCH/test"
}

stage_bench() {
  local quick=(); if [ "$QUICK" = 1 ]; then quick=(--quick); fi
  run "${PY[@]}" bench_onestroke.py --out_dir "$SCRATCH/bench" --K "$K" --N "$N" --forms "$FORMS" --ja_mix "$JA_MIX" ${quick[@]+"${quick[@]}"}
}

stage_plan() {
  if [ "$DRY" != 1 ] && [ -e "$PLAN" ]; then
    need_plan                                         # あれば作り直さない。変数が同じことだけ確かめる
    log "出力があるので飛ばす: ${PLAN}（作り直すなら、札 TAG を変える）"
    return 0
  fi
  rw_foreign
  if [ "$MINI" != 1 ]; then
    local nd; nd=$(nondefault)
    if [ -n "$nd" ]; then log "既定と違う変数: ${nd}（この値が plan に入る。あとの段にも、同じ値を付ける）"; else log "変数は、どれも既定の値"; fi
  elif [ "$K" != 3 ] || [ "$N" != 3 ]; then
    log "注意: MINI=1 なのに、更新数が小さい形の既定（3）と違う: K=$K N=${N}（シェルに値が残っていないかを確かめる。MINI=1 は CPU で動く）"
  fi
  run "${PY[@]}" eval_onestroke.py plan --out "$PLAN" --tag "$TAG" --K "$K" --N "$N" --lr_enc "$LR_ENC" --lr_llm "$LR_LLM" \
    --forms "$FORMS" --ja_mix "$JA_MIX" --seed "$SEED" --sets "$SETS" ${CORE_FLAG[@]+"${CORE_FLAG[@]}"} ${MINI_FLAG[@]+"${MINI_FLAG[@]}"}
}

stage_A() {
  need_plan
  if [ "$MINI" = 1 ]; then                            # 小さい形では、これまでの値（m1 の 200 文）との突き合わせをしない
    eval_run A "A$SFX" "$FIX"
  else
    eval_run A "A$SFX" "$FIX" --check_against results/llm_s3_small_en_mix_rw_fix_decode.json
  fi
}

stage_enc() {
  need_plan
  local name=os1_enc$SFX
  if have "$OUT/${name}_manifest.json" --role enc --manifest "$OUT/${name}_manifest.json"; then return 0; fi
  leftover "$OUT" "$name"
  run "${PY[@]}" train_encoder_os.py --init "$ENC0" --name "$name" --steps "$K" --lr "$LR_ENC" --warmup 200 --ja_mix "$JA_MIX" \
    --max_frames 1024 --seed "$SEED" --out_dir "$OUT" ${ENC_MINI[@]+"${ENC_MINI[@]}"}
}

stage_rw() {
  need_plan
  local name=os1_enc_rw$SFX
  local inputs=$OUT/os1_enc_rw_inputs$SFX.json
  if [ "$MINI" = 1 ]; then                            # finetune_real.py は出力先を results/ から変えられないので、小さい形では実行しない
    if have "$inputs"; then return 0; fi
    guard_real "$inputs"
    log "MINI=1: P01 の追加学習は実行しない（代わりに os1_enc を使う）。本番で動くコマンド:"
    show "${PY[@]}" finetune_real.py --init "$ENC_OS" --train words --replay mix --steps 50 --name "$name"
    return 0
  fi
  # results/os1_enc_rw<札>.pt の名前は、札だけで決まる（OUT によらない）。残っているものが、この実行の os1_enc.pt から作ったものかも確かめる（--before）。
  # 記録の --init は場所しか持たない（sha256 がない）ので、同じ場所で os1_enc.pt が入れ替わった場合は、rw_guard（実データの記録の有無と、時刻）で見る
  rw_guard "$name" "$inputs" "$ENC_OS"
  if have "results/$name.pt" --role rw --manifest "results/${name}_finetune.json" --before "$ENC_OS"; then return 0; fi
  if [ "$DRY" != 1 ] && [ ! -e "$OUT/os1_enc${SFX}_manifest.json" ]; then
    stop "新しい読み取り部の学習が終わっていない（$OUT/os1_enc${SFX}_manifest.json がない）。先に bash run_onestroke.sh enc"
  fi
  guard_real "$inputs"
  run "${PY[@]}" finetune_real.py --init "$ENC_OS" --train words --replay mix --steps 50 --name "$name"
}

stage_encmon() {
  need_plan
  enc_eval "mon$SFX" mon "$ENC0,$ENC_RW,$ENC_OS,$ENC_OS_RW"
  if have "$CHOICE"; then return 0; fi
  run "${PY[@]}" eval_onestroke.py guard rw --plan "$PLAN" --enc_run "$OUT/os1_enceval_mon$SFX.json" \
    --before "$ENC_OS" --after "$ENC_OS_RW" --fallback "$ENC_OS_RWL" --out "$CHOICE"
}

stage_rwl() {
  need_plan
  local name=os1_enc_rwl$SFX kind="?" steps=50
  if [ "$DRY" != 1 ] || [ -f "$CHOICE" ]; then
    kind=$("${PY[@]}" eval_onestroke.py guard chosen --choice "$CHOICE" --peek --kind) || exit 2
  fi
  if [ "$MINI" = 1 ]; then
    steps=3; log "MINI=1: 判定（${kind}）に関係なく、代わりの手段を 3 ステップだけ動かす（道を通すため）"
  elif [ "$kind" = after ]; then
    log "rwl: 不要（P01 の追加学習で、長いなぞりを忘れていない。$CHOICE の判定）"; return 0
  elif [ "$kind" = "?" ]; then
    log "rwl: 選んだ記録がまだない。代わりの手段が選ばれたときだけ、次のコマンドが動く"
  fi
  local man=$OUT/${name}_manifest.json
  if ! have "$man" --role rwl --manifest "$man"; then
    leftover "$OUT" "$name"
    if [ "$MINI" = 1 ]; then
      run "${PY[@]}" train_encoder_os.py --init "$ENC_OS" --real words --p_real 0.25 --sched const --steps "$steps" --lr 2e-4 --seed 0 \
        --ja_mix "$JA_MIX" --max_frames 1024 --name "$name" --out_dir "$OUT" "${ENC_MINI[@]}"
    else
      run "${PY[@]}" train_encoder_os.py --init "$ENC_OS" --real words --p_real 0.25 --sched const --steps "$steps" --lr 2e-4 --seed 0 --workers 4 \
        --ja_mix "$JA_MIX" --max_frames 1024 --name "$name" --out_dir "$OUT"
    fi
  fi
  enc_eval "mon_rwl$SFX" mon "$ENC_OS,$ENC_OS_RW,$ENC_OS_RWL"       # 記録のため（選び直しはしない）
}

stage_enceval() {                                   # H3。1 回だけ
  need_plan
  ENC_NEW=$(enc_new) || exit 2
  enc_eval "$H3TAG$SFX" "$FIRST_SET" "$ENC_RW,$ENC_NEW"
}

stage_B0() {
  need_plan
  ENC_NEW=$(enc_new) || exit 2
  eval_run B0 "B0$SFX" "$FIX" --encoder "$ENC_NEW"
}

stage_Bllm() {
  need_plan
  train_llm Bllm "$FORMS" "$ENC_RW" "$SEED"
  eval_run Bllm "Bllm_s$SEED$SFX" "$OUT/os1_llm_Bllm_s$SEED$SFX.pt"
}

stage_ctrl() {                                      # 上限も種も Bllm と同じ。違うのは形の割合だけ
  need_plan
  train_llm ctrl chunk:1 "$ENC_RW" "$SEED"
  eval_run ctrl "ctrl_s$SEED$SFX" "$OUT/os1_llm_ctrl_s$SEED$SFX.pt"
}

stage_Bboth() {
  need_plan
  ENC_NEW=$(enc_new) || exit 2
  train_llm Bboth "$FORMS" "$ENC_NEW" "$SEED"
  eval_run Bboth "Bboth_s$SEED$SFX" "$OUT/os1_llm_Bboth_s$SEED$SFX.pt"
}

stage_ctlnew() {
  if [ "$CORE" = 1 ]; then log "ctlnew: CORE=1 なので飛ばす"; return 0; fi
  need_plan
  ENC_NEW=$(enc_new) || exit 2
  train_llm ctlnew chunk:1 "$ENC_NEW" "$SEED"
  eval_run ctlnew "ctlnew_s$SEED$SFX" "$OUT/os1_llm_ctlnew_s$SEED$SFX.pt"
}

stage_compare() {
  need_plan
  local name=$CMP$SFX runs="" r f
  local out=$OUT/os1_compare_$name.json
  for r in A B0 Bllm ctrl Bboth ctlnew; do
    if [ "$r" = ctlnew ] && [ "$CORE" = 1 ]; then continue; fi
    case "$r" in A|B0) f=$OUT/os1_eval_$r$SFX.json ;; *) f=$OUT/os1_eval_${r}_s$SEED$SFX.json ;; esac
    if [ "$DRY" = 1 ] || [ -f "$f" ]; then runs="$runs${runs:+,}$r=$f"; fi      # ある分だけ
  done
  local extra=() now=()
  if [ "$DRY" = 1 ] || [ -f "$OUT/os1_enceval_$H3TAG$SFX.json" ]; then extra=(--enc_runs "$OUT/os1_enceval_$H3TAG$SFX.json"); fi
  now=(--runs "$runs" ${extra[@]+"${extra[@]}"})    # 今ある結果。残っている比較が、これと違う組み合わせを比べたものなら、飛ばさずに止まる（CMP=<別の名前> で比べ直す）
  if [ "$DRY" = 1 ] || [ -f "$CHOICE" ]; then extra=(${extra[@]+"${extra[@]}"} --enc_choice "$CHOICE"); fi
  if have "$out" --role compare --eval "$out" "${now[@]}"; then return 0; fi
  run "${PY[@]}" eval_onestroke.py compare --runs "$runs" ${extra[@]+"${extra[@]}"} --plan "$PLAN" --out "$name" --out_dir "$OUT"
}

# ---- 任意の段（all には入れない。plan の設定とわざと違う値を使うものは、飛ばす前の照合をしない）
stage_noise() {                                     # 雑音の床：軌跡の作り直しと、計算のゆらぎで、何文入れ替わるか
  need_plan
  local a=$OUT/os1_eval_A$SFX.json
  local common=(--offplan --seed 20261214 --conds one --conds_ref "" --sets "$FIRST_SET" --alpha_mode "from:$a")
  if ! have "$OUT/os1_eval_A_seed2$SFX.json"; then
    run "${PY[@]}" eval_onestroke.py run --ckpt "$FIX" --tag "A_seed2$SFX" --plan "$PLAN" --out_dir "$OUT" "${common[@]}"
  fi
  if ! have "$OUT/os1_eval_A_rep$SFX.json"; then      # 同じ設定で、先頭 50 文をもう一度復号する
    run "${PY[@]}" eval_onestroke.py run --ckpt "$FIX" --tag "A_rep$SFX" --plan "$PLAN" --out_dir "$OUT" "${common[@]}" --limit 50
  fi
  if ! have "$OUT/os1_compare_noise$SFX.json"; then
    run "${PY[@]}" eval_onestroke.py compare --runs "A=$a,A_seed2=$OUT/os1_eval_A_seed2$SFX.json" --plan "$PLAN" --allow_diff_traj --out "noise$SFX" --out_dir "$OUT"
  fi
  if ! have "$OUT/os1_compare_noise_rep$SFX.json"; then
    run "${PY[@]}" eval_onestroke.py compare --runs "A_seed2=$OUT/os1_eval_A_seed2$SFX.json,A_rep=$OUT/os1_eval_A_rep$SFX.json" --plan "$PLAN" --out "noise_rep$SFX" --out_dir "$OUT"
  fi
}

stage_seeds() {                                     # 学習の種で何文入れ替わるか
  if [ "$SEED2" = "$SEED" ]; then stop "SEED2（${SEED2}）が SEED と同じ。段 seeds は、対照を別の種でもう 1 回学習して比べる（同じ種では、対照を自分自身と比べることになる）。SEED2 を別の値にする"; fi
  need_plan
  train_llm ctrl chunk:1 "$ENC_RW" "$SEED2" noguard
  eval_run - "ctrl_s$SEED2$SFX" "$OUT/os1_llm_ctrl_s$SEED2$SFX.pt"
  if ! have "$OUT/os1_compare_seeds$SFX.json"; then
    run "${PY[@]}" eval_onestroke.py compare --runs "ctrl=$OUT/os1_eval_ctrl_s$SEED$SFX.json,ctrl_s$SEED2=$OUT/os1_eval_ctrl_s$SEED2$SFX.json" \
      --plan "$PLAN" --allow_mismatch --out "seeds$SFX" --out_dir "$OUT"
  fi
}

stage_ctrl_old() {                                  # これまでの道（--forms なし。記録（manifest）はできず、同じ名前があっても止まらないので、ここで先に確かめる）
  need_plan
  local name=os1_llm_ctrlold_s$SEED$SFX
  if [ "$DRY" != 1 ] && [ -e "$OUT/${name}_history.json" ]; then
    log "出力があるので飛ばす: $OUT/$name.pt（これまでの道の学習には記録がないので、設定は照合していない）"
  else
    leftover "$OUT" "$name"
    run "${PY[@]}" train_llm.py --stage 3 --init "$FIX" --encoder "$ENC_RW" --max_sent_frames 800 --steps "$N" --batch "$LLM_BATCH" --lr "$LR_LLM" \
      --warmup 50 --seed "$SEED" --save last --out_dir "$OUT" --name "$name" ${LLM_MINI[@]+"${LLM_MINI[@]}"}
  fi
  eval_run - "ctrlold_s$SEED$SFX" "$OUT/$name.pt"
}

stage_encctl() {                                    # 読み取り部の伸びが「長いなぞりを入れたこと」か「長く学習したこと」か（H3 の切り分け）
  need_plan
  if [ "$MINI" = 1 ]; then log "encctl: MINI=1 では回さない（finetune_real.py は出力先を results/ から変えられない）"; return 0; fi
  local name=os1_encctl$SFX rw=os1_encctl_rw$SFX
  if ! have "$OUT/${name}_manifest.json"; then
    leftover "$OUT" "$name"
    run "${PY[@]}" train_encoder_os.py --init "$ENC0" --name "$name" --steps "$K" --lr "$LR_ENC" --warmup 200 --ja_mix short:1 \
      --max_frames 256 --seed "$SEED" --out_dir "$OUT"
  fi
  rw_guard "$rw" "$OUT/os1_encctl_rw_inputs$SFX.json" "$OUT_ABS/$name.pt"
  if ! have "results/$rw.pt" --role rw --manifest "results/${rw}_finetune.json" --before "$OUT_ABS/$name.pt"; then
    guard_real "$OUT/os1_encctl_rw_inputs$SFX.json"
    run "${PY[@]}" finetune_real.py --init "$OUT_ABS/$name.pt" --train words --replay mix --steps 50 --name "$rw"
  fi
  ENC_NEW=$(enc_new) || exit 2
  enc_eval "mon_encctl$SFX" mon "$ENC_RW,$ENC_NEW,$PWD/results/$rw.pt" noguard
  enc_eval "${FIRST_SET}_encctl$SFX" "$FIRST_SET" "$ENC_RW,$ENC_NEW,$PWD/results/$rw.pt" noguard
}

stage_real40() {                                    # P01 の実際の 40 文（文節ごと）で落ちていないか。新しい重みだけ（新しい名前の結果になる）
  need_plan
  if [ "$MINI" = 1 ]; then log "real40: MINI=1 では回さない（eval_decode.py は results/ に書く）"; return 0; fi
  local r name
  for r in Bllm ctrl Bboth ctlnew; do
    name=os1_llm_${r}_s$SEED$SFX
    if [ "$DRY" != 1 ] && [ ! -f "$OUT/$name.pt" ]; then log "real40: 重みがないので飛ばす: $OUT/$name.pt"; continue; fi
    if [ "$DRY" != 1 ] && [ -e "results/${name}_decode.json" ]; then     # 名前は札だけで決まる（OUT によらない）。今の重みより古ければ、前の実行の重みの結果
      local got want
      got=$("${PY[@]}" -c 'import json, os, sys; print(os.path.realpath(json.load(open(sys.argv[1], encoding="utf-8")).get("ckpt") or "?"))' "results/${name}_decode.json") || exit 2
      want=$("${PY[@]}" -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$OUT/$name.pt") || exit 2
      if [ "$got" != "$want" ]; then
        stop "results/${name}_decode.json は、別の場所の重み（${got}）で測った結果。今の重みは ${want}。人が確かめて別の場所に移してから、回し直す"
      fi
      if [ "$OUT/$name.pt" -nt "results/${name}_decode.json" ]; then
        stop "results/${name}_decode.json が、今の重み（$OUT/$name.pt）より古い。前の実行（別の出力先）の重みで測った結果が残っている。人が確かめて別の場所に移してから、回し直す"
      fi
      log "出力があるので飛ばす: results/${name}_decode.json"; continue
    fi
    run "${PY[@]}" eval_decode.py --ckpt "$OUT/$name.pt"
  done
}

do_stage() {
  log "==== 段 $1 ===="
  "stage_$1"
}

for stage in "$@"; do
  if [ "$stage" = all ]; then
    for s in $STAGES_ALL; do do_stage "$s"; done
  else
    do_stage "$stage"
  fi
done
log "終了: $*"
